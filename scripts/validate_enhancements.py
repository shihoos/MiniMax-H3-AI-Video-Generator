from __future__ import annotations

import json
import sys
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import validate_runtime_contract as _vrc  # noqa: E402  (shared manifest checks)

from pipeline.context_ir import H3ContextIRCompiler
from execution.h3_workflow_builder import H3WorkflowBuilder
from pipeline.quality_gate import ProductionQualityGate
from pipeline.timeline import MAX_SEGMENT_SECONDS, MIN_SEGMENT_SECONDS, ProductionTimeline
from pipeline.vlm_analyzer import VLMAnalyzer


def _assert_raises(exc_type, fn):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised.")

def test_shot_reference_video_by_character_roundtrip() -> None:
    from schemas.shot import Shot

    shot = Shot(
        shot_id="shot_test_001",
        scene_id="scene_test_001",
        order=1,
        duration_seconds=4.0,
        characters=["Alice"],
        location="Test Location",
        action="Alice walks forward.",
        camera_shot="medium",
        camera_movement="static",
        lens_and_depth_of_field="35mm",
        composition_notes="centered",
        lighting="soft",
        color_temperature="neutral",
        mood="calm",
        visual_prompt="Alice walks forward.",
        reference_video_by_character={
            "Alice": ["/refs/alice_motion.mp4"],
        },
    )

    payload = shot.to_dict()

    assert (
        payload.get("reference_video_by_character")
        == {
            "Alice": ["/refs/alice_motion.mp4"],
        }
    ), "Shot.to_dict() dropped reference_video_by_character."

    roundtrip_payload = dict(payload)
    roundtrip_payload.pop("h3_prompt", None)
    rebuilt = Shot(**roundtrip_payload)

    assert (
        rebuilt.reference_video_by_character
        == {
            "Alice": ["/refs/alice_motion.mp4"],
        }
    ), "Shot serialization round-trip lost reference_video_by_character."


def main() -> None:
    test_shot_reference_video_by_character_roundtrip()
    print("PASS: Shot reference_video_by_character serialization round-trip")

    plan = {
        "production_id": "validation_enhancements",
        "story": "A scientist crosses a dark archive.",
        "characters": [
            {
                "name": "Alice",
                "role": "protagonist",
                "description": "adult scientist",
                "appearance": {"hair": "black hair"},
                "clothing": {"wardrobe": "dark field jacket"},
                "distinctive_features": ["small silver pendant"],
                "continuity_rules": ["preserve facial identity"],
            },
            {
                "name": "Bob",
                "role": "archivist",
                "description": "older archivist",
                "appearance": {"hair": "grey hair"},
                "clothing": {"wardrobe": "brown cardigan"},
            },
        ],
        "scenes": [
            {"scene_id": "scene_001", "location": "archive", "mood": "tense", "atmosphere": "quiet"}
        ],
        "shots": [
            {"shot_id": "shot_001", "scene_id": "scene_001", "order": 1, "duration_seconds": 5.2, "continuity_mode": "scene_reset", "characters": ["Alice"], "location": "archive", "time_of_day": "night", "action": "Alice crosses the archive."},
            {"shot_id": "shot_002", "scene_id": "scene_001", "order": 2, "duration_seconds": 4.5, "continuity_mode": "chained"},
            {"shot_id": "shot_003", "scene_id": "scene_002", "order": 3, "duration_seconds": 4.2, "continuity_mode": "hard_cut"},
        ],
    }
    ProductionTimeline(plan).build()
    ProductionTimeline.validate(plan)
    assert all(
        MIN_SEGMENT_SECONDS <= float(row[4]) <= MAX_SEGMENT_SECONDS
        for row in ProductionTimeline(plan).table()
    )
    assert plan["shots"][0]["is_scene_boundary"] is True

    # ------------------------------------------------------------------
    # Baseline Context-IR contract.
    # ------------------------------------------------------------------
    baseline_shot = plan["shots"][0]
    baseline_shot["h3_prompt"] = "A scientist crosses a dark archive."
    ctx = H3ContextIRCompiler().compile(plan, baseline_shot)
    assert ctx["version"] == 2
    prompt_text = ctx["context_ir_input"]
    assert prompt_text.strip()
    assert "Alice crosses the archive." in prompt_text
    assert ctx["shot"]["shot_id"] == "shot_001"

    # ------------------------------------------------------------------
    # Semantic reference regression: image + video + voice reference.
    # ------------------------------------------------------------------
    reference_shot = {
        "shot_id": "shot_ref_001",
        "scene_id": "scene_001",
        "duration_seconds": 5.2,
        "characters": ["Alice", "Bob"],
        "location": "archive",
        "time_of_day": "night",
        "action": "Alice enters the archive while Bob watches from the desk.",
        "camera_shot": "medium wide shot",
        "camera_movement": "slow dolly forward",
        "lens_and_depth_of_field": "50mm shallow depth of field",
        "composition_notes": "Alice centered in the midground, Bob in the right background.",
        "reference_images": ["/refs/alice.png", "/refs/archive_storyboard.png"],
        "reference_videos": ["/refs/alice_motion.mp4"],
        "reference_audio_paths": ["/refs/alice_voice.wav"],
        "reference_audio_by_character": {"Alice": ["/refs/alice_voice.wav"]},
        "reference_video_by_character": {"Alice": ["/refs/alice_motion.mp4"]},
        "reference_roles": [
            {
                "path": "/refs/alice.png",
                "role": "character_identity",
                "character_name": "Alice",
                "character_id": "char_alice",
                "description": "Canonical visual identity for Alice: face, hair, body structure and stable identity.",
                "priority": 80,
                "media_type": "picture",
            },
            {
                "path": "/refs/archive_storyboard.png",
                "role": "storyboard",
                "description": "Concrete storyboard frame for composition, blocking and environment.",
                "priority": 70,
                "media_type": "picture",
            },
        ],
        "dialogue_events": [
            {"speaker_id": "char_alice", "speaker_name": "Alice", "speaker": "Alice", "text": "We are late.", "start_seconds": 0.5, "end_seconds": 1.2},
            {"speaker_id": "char_bob", "speaker_name": "Bob", "speaker": "Bob", "text": "Then move.", "start_seconds": 1.4, "end_seconds": 1.9},
            {"speaker_id": "char_alice", "speaker_name": "Alice", "speaker": "Alice", "text": "I am moving.", "start_seconds": 2.0, "end_seconds": 2.8},
        ],
        "continuity_start_state": {"location": "archive", "lighting": "cool moonlight", "state_description": "quiet tense entry"},
        "overall_soundscape": "Soft room tone, paper movement and restrained footsteps.",
        "non_diegetic_music": "A low restrained pulse enters under the dialogue.",
        "continuity_mode": "chained",
    }
    reference_ctx = H3ContextIRCompiler().compile(plan, reference_shot)
    H3ContextIRCompiler.validate(reference_ctx)
    refs = {item["label"]: item for item in reference_ctx["references"]}
    assert refs["<Picture 1>"]["relationship"] == "fully_preserved"
    assert refs["<Picture 2>"]["relationship"] == "partially_preserved"
    assert refs["<Video 1>"]["relationship"] == "weak_reference"
    assert refs["<Audio 1>"]["relationship"] == "reference"
    assert "<Picture 1> =" not in reference_ctx["context_ir_input"]
    assert "<Picture 2> =" not in reference_ctx["context_ir_input"]
    assert "/refs/alice.png" not in reference_ctx["context_ir_input"]
    assert "(S1)" in reference_ctx["context_ir_input"]
    assert "(S2)" in reference_ctx["context_ir_input"]
    assert reference_ctx["context_ir_input"].count("(S1)") >= 2
    assert "<d>[English] We are late.</d>" in reference_ctx["context_ir_input"]
    assert "<d>[English] Then move.</d>" in reference_ctx["context_ir_input"]
    positions = [reference_ctx["context_ir_input"].index(f"{name}:\n") for name in H3ContextIRCompiler.REQUIRED_SECTIONS]
    assert positions == sorted(positions) and positions[0] == 0, "the render prompt must be the six sections in order"
    assert reference_ctx["context_ir_input"].count("<d>[English] We are late.</d>") == 1, "each line is written once"
    story_ctx = H3ContextIRCompiler().compile({**plan, "story": "UNRELATED STORY TEXT"}, baseline_shot)
    assert "UNRELATED STORY TEXT" not in story_ctx["context_ir_input"], "the whole story must not reach a shot prompt"
    cast = [{"character_id": "c1", "name": "Alice", "appearance": {"hair": "short silver hair"},
             "clothing": {"outfit": "green wool coat"}}]
    cast_prompt = H3ContextIRCompiler().compile(
        {**plan, "characters": cast}, {**baseline_shot, "character_ids": ["c1"]})["context_ir_input"]
    assert "short silver hair" in cast_prompt and "green wool coat" in cast_prompt, "appearance and wardrobe must reach H3"
    print("PASS: Context-IR six-section structure")
    print("PASS: Context-IR canonical reference/entity semantics")
    print("PASS: Context-IR stable speaker mapping and language markers")

    # Audio cannot be the only reference modality.
    audio_only = dict(reference_ctx)
    audio_only["references"] = [dict(refs["<Audio 1>"])]
    audio_only["context_ir_input"] = "Audio-only test <Audio 1>."
    _assert_raises(ValueError, lambda: H3ContextIRCompiler.validate(audio_only))
    print("PASS: Context-IR audio-only guard")

    # ------------------------------------------------------------------
    # Existing H3 workflow must consume Context-IR and keep the official API bridge.
    # ------------------------------------------------------------------
    class FakeClient:
        @staticmethod
        def convert_workflow(workflow):
            return workflow

    builder = H3WorkflowBuilder(ROOT, FakeClient())
    built = builder.build(
        mode="ref2va",
        prompt="this must be replaced by Context-IR",
        seed=1,
        reference_images=[],
        reference_videos=[],
        reference_audio=[],
        width=1344,
        height=768,
        duration_seconds=5.2,
        ref_image_size="match",
        context_ir=ctx,
    )
    prompt_nodes = [
        node for node in built.get("nodes", [])
        if node.get("type") == "PrimitiveStringMultiline"
        and "prompt" in str(node.get("title", "")).lower()
    ]
    assert prompt_nodes
    widgets = prompt_nodes[0].get("widgets_values", [])
    assert widgets and str(widgets[0]) == ctx["context_ir_input"]
    assert H3ContextIRCompiler.input_prompt(ctx) == ctx["context_ir_input"]
    ctx_nodes = [node for node in built.get("nodes", []) if node.get("type") == "MiniMaxH3ContextIR"]
    assert not ctx_nodes, "retired external Context-IR node must not be present"
    ref_node = next(node for node in built.get("nodes", []) if node.get("type") == "MiniMaxH3ReferenceToVideo")
    ref_prompt_slot = next(i for i, item in enumerate(ref_node.get("inputs", [])) if item.get("name") == "prompt")
    prompt_node = prompt_nodes[0]
    prompt_output = next(i for i, item in enumerate(prompt_node.get("outputs", [])) if str(item.get("name", "")).upper() == "STRING")
    direct_prompt_links = [
        row for row in built.get("links", [])
        if isinstance(row, list)
        and len(row) >= 6
        and str(row[5]).upper() == "STRING"
        and int(row[1]) == int(prompt_node["id"])
        and int(row[2]) == prompt_output
        and int(row[3]) == int(ref_node["id"])
        and int(row[4]) == ref_prompt_slot
    ]
    assert len(direct_prompt_links) == 1
    built_text = json.dumps(built)
    assert "MINIMAX_API_TOKEN" not in built_text
    assert "MINIMAX_API_BASE" not in built_text
    print("PASS: local Context-IR prompt is wired directly to Ref2VA without an external API")

    # Standard Ref2VA scheduler is deliberately tuned; Turbo stays simple.
    standard_scheduler = next(node for node in built["nodes"] if node.get("type") == "BasicScheduler")
    assert standard_scheduler.get("widgets_values", [None])[0] == "beta"
    with open(ROOT / "workflows" / "generation" / "H3_Turbo_Ref2VA_Production.json", encoding="utf-8") as handle:
        turbo_workflow = json.load(handle)
    turbo_scheduler = next(node for node in turbo_workflow["nodes"] if node.get("type") == "BasicScheduler")
    assert turbo_scheduler.get("widgets_values", [None])[0] == "simple"
    print("PASS: Ref2VA sampler scheduler tuning (standard=beta, Turbo=simple)")

    # ------------------------------------------------------------------
    # Runtime/config contract.
    # ------------------------------------------------------------------
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    # Pillow is installed last by the bootstrap (Gradio can cap Pillow below the patched release), so
    # its pin lives in runtime_versions.yaml; validate_runtime_contract verifies it agrees with requirements.txt.
    assert not _vrc._lock_check_manifests(ROOT), _vrc._lock_check_manifests(ROOT)
    assert "websocket-client==" in requirements
    runtime = (ROOT / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8")
    runtime_config = yaml.safe_load(runtime)
    director_runtime = runtime_config["director"]
    model_paths = yaml.safe_load((ROOT / "configs" / "model_paths.yaml").read_text(encoding="utf-8"))
    director_model = model_paths["director_model"]
    assert director_model["runtime"] == "vllm"
    assert Path(director_model["path"]).is_absolute()
    assert "dataset" not in director_model
    assert int(director_runtime["tensor_parallel_size"]) == 2
    assert float(director_runtime["gpu_memory_utilization"]) > 0
    assert "director_critic" not in runtime
    assert "timeline_version: 1" in runtime
    assert "ref2va_scheduler: beta" in runtime
    assert "turbo_scheduler: simple" in runtime
    print("PASS: Kaggle/runtime configuration contract")

    runtime_features = yaml.safe_load(runtime)["features"]
    assert runtime_features["context_ir_required"] is True
    assert runtime_features["context_ir_backend"] == "local_compiler"

    bootstrap = (ROOT / "kaggle" / "bootstrap.py").read_text(encoding="utf-8")
    assert "remove_legacy_context_ir_node" in bootstrap
    assert "MINIMAX_API_TOKEN" not in bootstrap
    assert "api.minimax.io" not in bootstrap
    live = (ROOT / "kaggle" / "verify_live_runtime.py").read_text(encoding="utf-8")
    assert "retired external Context-IR node is still present" in live

    production_policy = __import__("execution.execution_policy", fromlist=["ExecutionPolicy"]).ExecutionPolicy.from_runtime(mode="production", gpu_id=None)
    assert production_policy.require_context_ir is True
    assert production_policy.auto_retake is True
    assert production_policy.max_auto_retries >= 1
    assert production_policy.vram_profile is not None
    print("PASS: execution policy runtime alignment")

    gate = ProductionQualityGate().evaluate({"observed_state": {"sha256": "x"}}, technical_ok=True)
    assert gate["status"] == "accept"
    assert gate["evidence_level"] == "technical_only"
    vlm = VLMAnalyzer()
    assert vlm.enabled is True

    unavailable_gate = ProductionQualityGate(semantic_required=True).evaluate(
        {"observed_state": {"sha256": "x"}, "vision_warning": "VLM unavailable"},
        technical_ok=True,
    )
    assert unavailable_gate["status"] == "review"
    assert unavailable_gate["evidence_level"] == "technical_only"
    assert unavailable_gate["identity_score"] is None
    print("PASS: quality/VLM degradation policy")

    ui_source = (ROOT / "ui" / "storyboard_gradio.py").read_text(encoding="utf-8")
    expected_job_outputs = "outputs=[result_status, final_video, session_plan_path, job_monitor, job_status_timer]"
    assert expected_job_outputs in ui_source
    assert "job_status_timer.tick(" in ui_source
    print("PASS: Gradio render-status callback arity and automatic polling")

    print("Enhancement validation PASSED.")


if __name__ == "__main__":
    main()
