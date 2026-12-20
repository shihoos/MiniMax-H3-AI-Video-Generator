from __future__ import annotations

import tempfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    from pipeline.job_queue import ProductionJobQueue
    from pipeline.seed_lineage import ensure_plan_lineage, stable_seed
    from pipeline.storyboard_cache import StoryboardCache
    from pipeline.visual_state_observer import VisualStateObserver
    from pipeline.visual_feedback import VisualFeedbackEngine

    with tempfile.TemporaryDirectory(prefix="h3-scale-") as td:
        root = Path(td)
        queue = ProductionJobQueue(root / "jobs.sqlite3")
        job_id = queue.submit("prod", root / "plan.json", {"kind": "smoke"})
        check(queue.get(job_id)["status"] == "queued", "SQLite queue submit failed.")
        claimed = queue.claim_next()
        check(claimed and claimed["status"] == "running", "SQLite queue claim failed.")
        queue.complete(job_id, {"ok": True}, worker_token=claimed["worker_token"])
        check(queue.get(job_id)["status"] == "completed", "SQLite queue completion failed.")

        plan = {"shots": [{"shot_id": "shot_001", "scene_id": "scene_001", "order": 1, "location": "room", "action": "enter", "characters": [], "camera_shot": "wide", "camera_movement": "static", "lens_and_depth_of_field": "normal", "composition_notes": "centered", "lighting": "soft", "color_temperature": "neutral", "mood": "calm", "visual_prompt": "A cinematic entrance."}]}
        ensure_plan_lineage(plan, "prod")
        first = dict(plan["shots"][0])
        first_seed = stable_seed("prod", first)
        check(plan["shots"][0]["shot_uid"], "shot_uid missing.")
        plan["shots"][0]["order"] = 99
        check(stable_seed("prod", plan["shots"][0]) == first_seed, "Shot seed changed after order mutation.")
        digest_before = plan["shots"][0]["semantic_content_digest"]
        plan["shots"][0]["character_ids"] = ["char_other"]
        ensure_plan_lineage(plan, "prod")
        check(plan["shots"][0]["semantic_content_digest"] != digest_before,
              "Semantic content digest must change when authoritative character_ids change.")

        from pipeline.production_checkpoint import ProductionCheckpoint
        checkpoint_plan = {"shots": [{"shot_id": "S1", "action": "a", "character_ids": ["c1"]}]}
        digest_plan = ProductionCheckpoint.plan_digest(checkpoint_plan)
        checkpoint_plan["shots"][0]["quality_gate"] = {"status": "retake", "findings": ["x"]}
        checkpoint_plan["shots"][0]["h3_context_ir"] = {"context_ir_input": "derived"}
        checkpoint_plan["shots"][0]["observed_visual_state"] = {"sha256": "x"}
        check(ProductionCheckpoint.plan_digest(checkpoint_plan) == digest_plan,
              "plan_digest must ignore per-shot runtime telemetry and compiled artifacts.")
        for required_fingerprint in (
            "planner/legacy/qwen_director_dialogue.py",
            "planner/legacy/qwen_director_critic.py",
            "planner/legacy/qwen_director_shots.py",
            "planner/legacy/qwen_director_repair.py",
            "planner/legacy/qwen_director_diagnostics.py",
            "planner/legacy/qwen_director_story.py",
            "schemas/shot.py",
            "pipeline/continuity_ledger.py",
        ):
            check(required_fingerprint in ProductionCheckpoint.DIRECTOR_FINGERPRINT_FILES,
                  f"Director fingerprint omits {required_fingerprint}.")

        from planner.qwen_director_runtime import QwenDirectorRuntimeMixin
        class CacheProbe(QwenDirectorRuntimeMixin):
            _model_path = None
            _cache_namespace = "test-cache"
            def _vllm_model_name(self):
                return "test-model"
        cache_probe = CacheProbe()
        cache_args = dict(
            call_name="shot_batch",
            system_prompt="s",
            user_prompt="u",
            response_schema={"type": "object"},
            temperature=0.6,
            top_p=0.9,
            max_tokens=512,
            json_mode=True,
            disable_thinking=True,
        )
        key_a = cache_probe._cache_key(seed=11, **cache_args)
        key_b = cache_probe._cache_key(seed=22, **cache_args)
        check(key_a != key_b, "Qwen response cache key must include the per-request stage seed.")
        check(key_a == cache_probe._cache_key(seed=11, **cache_args), "Qwen cache key must be deterministic.")

        import yaml as _yaml
        from planner.legacy.qwen_director import QwenDirector
        director = QwenDirector.__new__(QwenDirector)
        provenance = {
            "_director_run_seed": 424242,
            "_director_stage_seeds": {"architect": 101, "production_critique": 202},
            "_director_plan_fingerprint": "abc123",
            "_director_schema_version": "4.2",
            "_canonical_story_plan": {"cast": []},
            "_story_semantic_audit": {"status": "verified"},
            "_canonical_character_roster_verified": True,
            "story": "A story.",
            "characters": [],
            "scenes": [],
            "shots": [],
        }
        director.generate = lambda **kwargs: {"enabled": True, "plan": provenance, "director_notes": ""}
        merged_plan = director.enrich_plan(
            mode="ai_story",
            user_input="premise",
            base_plan={"characters": [], "scenes": [], "shots": [], "story": ""},
        )
        for key in (
            "_director_run_seed",
            "_director_stage_seeds",
            "_director_plan_fingerprint",
            "_director_schema_version",
            "_canonical_story_plan",
            "_story_semantic_audit",
        ):
            check(merged_plan.get(key) == provenance[key],
                  f"enrich_plan dropped Director provenance field {key}.")

        cache = StoryboardCache(root)
        digest = cache.digest({"shot": "same"})
        image = root / "a.png"; manifest = root / "a.json"
        image.write_bytes(b"png"); manifest.write_text("{}", encoding="utf-8")
        cache.store(digest, image, manifest)
        image.unlink(); manifest.unlink()
        check(cache.restore(digest, image, manifest) is not None, "Storyboard cache restore failed.")

        from pipeline.storyboard_reference_builder import StoryboardReferenceBuilder
        storyboard_plan = {"shots": [{"shot_id": "s1", "scene_id": "sc1", "order": 1, "action": "a", "camera_shot": "wide", "camera_movement": "static", "lens_and_depth_of_field": "35mm", "location": "room"}]}
        digest_lens_a = StoryboardReferenceBuilder.structural_digest(storyboard_plan, [])
        storyboard_plan["shots"][0]["lens_and_depth_of_field"] = "85mm"
        check(StoryboardReferenceBuilder.structural_digest(storyboard_plan, []) != digest_lens_a,
              "Storyboard cache digest must change when the rendered camera lens changes.")

        observer = VisualStateObserver(root)
        check(callable(observer.observe_frame), "Visual observer is unavailable.")
        from pipeline.quality_gate import ProductionQualityGate
        configured_gate = ProductionQualityGate(accept_score=95, review_score=80, semantic_required=True)
        feedback = VisualFeedbackEngine(observer, quality_gate=configured_gate)
        check(feedback.quality_gate is configured_gate,
              "VisualFeedbackEngine must use the configured ProductionQualityGate instance.")
        high_scores = {"identity_score": 99, "continuity_score": 99, "prompt_compliance_score": 99, "findings": []}
        check(configured_gate.evaluate({"vision_state": {**high_scores, "recommended_action": "review"}, "observed_state": {}})["status"] == "review",
              "VLM requested review must not be downgraded to accept.")
        check(configured_gate.evaluate({"vision_state": {**high_scores, "recommended_action": "retake"}, "observed_state": {}})["status"] == "retake",
              "VLM requested retake must not be downgraded to review.")
        check(configured_gate.evaluate({"vision_state": {**high_scores, "status": "fail"}, "observed_state": {}})["status"] == "retake",
              "VLM fail status must not be accepted from aggregate scores.")
        incomplete_gate = ProductionQualityGate(accept_score=90, review_score=75).evaluate(
            {"vision_state": {"findings": []}, "observed_state": {}}
        )
        check(incomplete_gate["status"] == "review",
              "Missing semantic scores must not default to perfect accept.")
        untyped = ProductionQualityGate().evaluate(
            {"vision_state": {**high_scores, "findings": ["critical identity mismatch"]}, "observed_state": {}}
        )
        check(untyped["finding_classes"] == ["semantic"] and untyped["retake_severity"] == "low",
              "Unstructured finding text must not be keyword-classified or severity-guessed by Python.")
        typed = ProductionQualityGate().evaluate(
            {"vision_state": {**high_scores, "findings": [{"category": "identity", "severity": "high", "description": "x"}]}, "observed_state": {}}
        )
        check(typed["status"] == "retake" and typed["decision_reason"] == "identity_high_severity",
              "Structured high-severity identity finding must trigger retake.")

        # Queue ownership must fail closed when a stale/tokenless worker tries
        # to mutate a claimed job.
        owned_job = queue.submit("prod2", root / "plan2.json")
        claimed2 = queue.claim_next()
        check(claimed2 and claimed2["job_id"] == owned_job, "Second queue claim failed.")
        tokenless_rejected = False
        try:
            queue.fail(owned_job, "hijack")
        except RuntimeError:
            tokenless_rejected = True
        check(tokenless_rejected, "Tokenless stale worker must not be able to fail a leased job.")
        check(queue.get(owned_job)["status"] == "running", "Leased job state changed after rejected tokenless fail.")
        wrong_token_rejected = False
        try:
            queue.complete(owned_job, {"ok": False}, worker_token="wrong-token")
        except RuntimeError:
            wrong_token_rejected = True
        check(wrong_token_rejected, "Wrong worker token must not complete a leased job.")
        queue.complete(owned_job, {"ok": True}, worker_token=claimed2["worker_token"])
        check(queue.get(owned_job)["status"] == "completed", "Owned queue completion failed.")

    runner = (ROOT / "execution" / "production_runner.py").read_text(encoding="utf-8")
    check("self._manifest_lock = threading.RLock()" in runner, "ProductionRunner manifest lock is missing.")
    check("production_id=production_id" in runner, "ProductionRunner production-scoped initialization is missing.")

    print("Production scale contracts PASSED.")


if __name__ == "__main__":
    main()
