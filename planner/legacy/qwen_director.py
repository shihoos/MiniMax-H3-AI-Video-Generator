from __future__ import annotations
from planner.text_ops import (
    collapse_ws, find_scene_markers, identifier_slug, split_paragraph_parts, split_paragraphs,
    strip_emphasis_marker, trailing_digits, word_count,
)

from copy import deepcopy
import hashlib
import os
from pathlib import Path
import json
import random
from datetime import datetime, timezone
import time
import uuid

from planner.legacy.cinematic_compiler import CinematicCompiler
from planner.entity_resolver import EntityResolver
from planner.legacy.story_contracts import parse_cast, parse_scene_state, SceneRecord, StoryPlan
from pipeline.production_checkpoint import ProductionCheckpoint

from planner.config import AI_STORY_MODE, DIRECTOR_MAX_TOKENS, DIRECTOR_SHOTS_PER_SCENE, DIRECTOR_STORY_SCENES, STORY_ACCEPT_MIN_WORDS, EXPAND_USER_STORY_MODE, PRESERVE_USER_STORY_MODE, director_enabled

from planner.legacy.story_blueprint_schema import STORY_PLAN_SCHEMA_VERSION

from planner.qwen_director_runtime import QwenDirectorRuntimeMixin
from planner.legacy.qwen_director_prompts import QwenDirectorPromptMixin
from planner.legacy.qwen_director_scene import QwenDirectorSceneMixin
from planner.legacy.qwen_director_sanitize import QwenDirectorSanitizeMixin
from planner.legacy.qwen_director_dialogue import QwenDirectorDialogueMixin
from planner.legacy.qwen_director_critic import QwenDirectorCriticMixin
from planner.legacy.qwen_director_shots import QwenDirectorShotMixin
from planner.legacy.qwen_director_repair import QwenDirectorRepairMixin
from planner.legacy.qwen_director_diagnostics import QwenDirectorDiagnosticsMixin
from planner.legacy.qwen_director_story import QwenDirectorStoryMixin, _story_audit_required  # re-exported for validators




class QwenDirector(
    QwenDirectorRuntimeMixin,
    QwenDirectorPromptMixin,
    QwenDirectorSceneMixin,
    QwenDirectorSanitizeMixin,
    QwenDirectorDialogueMixin,
    QwenDirectorCriticMixin,
    QwenDirectorShotMixin,
    QwenDirectorRepairMixin,
    QwenDirectorDiagnosticsMixin,
    QwenDirectorStoryMixin,
):
    # Production planning limits. Keep the narrative rich, but bound the
    # production graph so an LLM cannot accidentally explode a short film
    # into dozens of scenes and therefore dozens of expensive Qwen calls.
    MAX_SCENES = DIRECTOR_STORY_SCENES
    SHOTS_PER_SCENE = DIRECTOR_SHOTS_PER_SCENE
    # Creative shot batching may cover up to four fresh adjacent scenes; exact token preflight can shrink it.
    # Exact chat-template preflight selects the largest safe batch; deterministic
    # fallbacks complete missing fields without per-scene Qwen recovery calls.
    MAX_SHOT_BATCH_SCENES = 4

    _MODE_LABELS = {
        AI_STORY_MODE: "AI STORY MODE",
        EXPAND_USER_STORY_MODE: "EXPAND STORY MODE",
        PRESERVE_USER_STORY_MODE: "PRESERVE STORY MODE",
    }

    def __init__(
        self,
        project_root: Path,
    ):

        self.project_root = (
            Path(
                project_root
            )
            .resolve()
        )

        self._vllm_session = None

        self._model_path = (
            self._find_model()
            if director_enabled()
            else None
        )

        self._fallback_planner = None
        self._entity_resolver = EntityResolver()
        self._reference_visual_context: dict[str, dict] = {}
        self._character_semantic_calls = 0
        self._semantic_spoken_dialogue: list[dict] = []
        self._last_story_draft: str = ""
        self._story_min_words: int = STORY_ACCEPT_MIN_WORDS
        self._last_story_blueprint_warnings: list[str] = []
        self._last_story_contract_warnings: list[str] = []
        self._last_story_quality_warnings: list[str] = []
        self._last_story_quality_errors: list[str] = []
        self._last_story_semantic_audit: dict = {"status": "not_run", "findings": [], "rejected_findings": []}
        self._canonical_story_plan_snapshot: dict = {}
        self._last_story_cleanup_events: list[str] = []
        self._last_story_word_counts: dict[str, int] = {}

        # Optional development diagnostics. Both are disabled unless the
        # corresponding environment variable is explicitly configured.
        self._trace_dir = self._optional_directory_env(
            "H3_DIRECTOR_TRACE_DIR"
        )
        self._trace_root_dir = self._trace_dir
        self._progress_callback = None
        self._story_run_id = ""
        self._story_mode = ""
        self._story_run_started_at = None
        self._run_seed = 0
        self._last_story_run_report: dict = {}
        self._entity_reference_diagnostic_stages: list[dict] = []
        self._last_entity_reference_diagnostic_paths: dict[str, str] = {}
        self._last_patch_result: dict = {}
        self._architect_patch_calls = 0
        self._cache_dir = self._optional_directory_env(
            "H3_DIRECTOR_CACHE_DIR"
        )
        self._cache_namespace = "minimax-h3-qwen-vllm-json-v1"

        # Runtime Qwen telemetry is intentionally lightweight: keep only
        # aggregate/per-call metrics needed to diagnose latency, token usage,
        # retries, cache behavior, and deterministic recovery decisions.
        self._qwen_telemetry = {
            "calls": [],
            "total_elapsed_seconds": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "retries": 0,
            "cache_hits": 0,
            "deterministic_recoveries": 0,
            "deterministic_fallbacks": 0,
            "qwen_repair_events": 0,
            "recovery_warnings": 0,
            "recovery_events": [],
            "architect_revision_cycles": 0,
            "author_revision_cycles": 0,
        }

    def set_progress_callback(self, callback=None) -> None:
        """Set an optional UI callback for truthful Director stage updates."""
        self._progress_callback = callback if callable(callback) else None

    def _emit_progress(self, stage: str, detail: str = "") -> None:
        callback = getattr(self, "_progress_callback", None)
        if not callable(callback):
            return
        message = str(stage or "Planning").strip()
        if detail:
            message += " · " + str(detail).strip()
        try:
            callback(message)
        except Exception:
            # UI telemetry must never break a production run.
            pass

    def set_reference_visual_context(self, context: dict[str, dict] | None) -> None:
        self._reference_visual_context = {
            str(key): dict(value)
            for key, value in (context or {}).items()
            if isinstance(value, dict)
        }

    def generate(
        self,
        *,
        mode: str,
        user_input: str,
        base_plan: dict,
        checkpoint_session_id: str | None = None,
        resume_state: dict | None = None,
    ) -> dict:

        self._character_semantic_calls = 0
        self._semantic_spoken_dialogue = []
        if not director_enabled():

            plan = deepcopy(base_plan)
            scenes = list(plan.get("scenes", []) or [])
            shots = list(plan.get("shots", []) or [])
            characters = {
                str(character.get("name", "")).strip()
                for character in plan.get("characters", []) or []
                if isinstance(character, dict)
                and str(character.get("name", "")).strip()
            }
            if scenes and shots:
                normalized_shots = []
                shots_by_scene = {}
                for raw_shot in shots:
                    if isinstance(raw_shot, dict):
                        shots_by_scene.setdefault(str(raw_shot.get("scene_id", "")).strip(), []).append(raw_shot)
                for scene in scenes:
                    if not isinstance(scene, dict):
                        continue
                    scene_id = str(scene.get("scene_id", "")).strip()
                    normalized_shots.extend(
                        self._sanitize_shots(
                            shots_by_scene.get(scene_id, []),
                            scene,
                            characters,
                        )
                    )
                plan["shots"] = CinematicCompiler(
                    character_names=characters
                ).compile_all(scenes, normalized_shots)

            return {
                "enabled": False,
                "plan": plan,
                "director_notes": "",
            }

        if mode not in (
            self._MODE_LABELS
        ):

            raise ValueError(
                f"Unsupported story mode: {mode}"
            )

        self._story_mode = str(mode)
        self._story_run_started_at = time.perf_counter()
        # One seed per story run. AI Story draws it once (or takes H3_DIRECTOR_RUN_SEED to replay a run) and every
        # stage derives its own seed from it, so a logged run can be reproduced. Expand keeps the fixed runtime seed.

        override = str(os.environ.get("H3_DIRECTOR_RUN_SEED", "")).strip()
        from planner.qwen_director_runtime import DIRECTOR_VLLM_SEED

        resume_director_plan = (resume_state or {}).get("director_plan", {}) or {}
        try:
            saved_run_seed = int(resume_director_plan.get("_director_run_seed", 0) or 0)
        except (TypeError, ValueError):
            saved_run_seed = 0
        if 0 < saved_run_seed < 2**31:
            self._run_seed = saved_run_seed
        elif mode == EXPAND_USER_STORY_MODE:
            self._run_seed = int(DIRECTOR_VLLM_SEED)
        elif override.isdigit() and 0 < int(override) < 2**31:
            self._run_seed = int(override)
        else:
            self._run_seed = random.randint(1, 2**31 - 1)
        saved_stage_seeds = resume_director_plan.get("_director_stage_seeds", {})
        self._stage_seeds = dict(saved_stage_seeds) if isinstance(saved_stage_seeds, dict) else {}
        self._plan_fingerprint = str(resume_director_plan.get("_director_plan_fingerprint", "") or "")
        self._canonical_story_plan_snapshot = deepcopy(resume_director_plan.get("_canonical_story_plan", {}) or {})
        if self._canonical_story_plan_snapshot:
            snapshot_fingerprint = hashlib.sha256(
                json.dumps(self._canonical_story_plan_snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if self._plan_fingerprint and snapshot_fingerprint != self._plan_fingerprint:
                raise RuntimeError(
                    "Canonical StoryPlan checkpoint fingerprint mismatch; refusing to resume a modified or incompatible narrative plan."
                )
        self._last_story_semantic_audit = deepcopy(
            resume_director_plan.get("_story_semantic_audit", {}) or
            {"status": "not_run", "findings": [], "rejected_findings": []}
        )
        print(f"[DIRECTOR] run_seed={self._run_seed}")
        source_run_id = str(checkpoint_session_id or "production").strip()
        safe_mode = identifier_slug(mode, strip_chars="_") or "story"
        safe_run_id = identifier_slug(source_run_id, strip_chars="_") or "production"
        self._story_run_id = f"{safe_run_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
        self._architect_patch_calls = 0
        self._shot_batch_number = 0
        self._last_patch_result = {}
        self._last_story_run_report = {}
        self._entity_reference_diagnostic_stages = []
        self._last_entity_reference_diagnostic_paths = {}
        self._trace_dir = (
            Path(self._trace_root_dir) / safe_mode / self._story_run_id
            if self._trace_root_dir is not None else None
        )
        if self._trace_dir is not None:
            self._trace_dir.mkdir(parents=True, exist_ok=True)
        self._emit_progress("Architect" if mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE) else "Character extraction")

        if (resume_state or {}).get("stage") in {
            "director_complete",
            "production_plan",
            "rendering",
            "render_complete",
        }:
            prior = deepcopy(
                (resume_state or {}).get("director_plan", {}) or {}
            )
            if (
                prior.get("story")
                and prior.get("scenes")
                and prior.get("shots")
            ):
                return {
                    "enabled": True,
                    "plan": prior,
                    "director_notes": str(
                        prior.get("director_notes", "") or ""
                    ),
                }

        self.load()

        if self._vllm_session is None:

            raise RuntimeError(
                "Qwen director model failed to load."
            )

        checkpoint_store = (
            ProductionCheckpoint(
                self.project_root
            )
            if checkpoint_session_id
            else None
        )

        prior_director_plan = (
            deepcopy(
                (resume_state or {}).get(
                    "director_plan",
                    {},
                )
                or {}
            )
        )

        prior_shots = list(
            prior_director_plan.get(
                "shots",
                [],
            )
            or []
        )

        resume_stage = str(
            (resume_state or {}).get(
                "stage",
                "",
            )
            or ""
        ).strip()

        resuming = bool(
            resume_state
            and prior_director_plan
            and resume_stage in {
                "initialized",
                "narrative",
                "metadata",
                "shots",
                "director_complete",
            }
        )
        if (
            resuming
            and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE)
            and prior_director_plan.get("story")
            and (
                not isinstance(prior_director_plan.get("_canonical_story_plan"), dict)
                or not prior_director_plan.get("_director_run_seed")
                or not prior_director_plan.get("_director_plan_fingerprint")
            )
        ):
            raise RuntimeError(
                "This AI/Expand checkpoint predates canonical StoryPlan/seed persistence. "
                "Restart from the narrative stage so the story is audited against a verifiable canonical plan."
            )

        if not resuming:
            self._last_story_semantic_audit = {"status": "not_run", "findings": [], "rejected_findings": []}
            self._canonical_story_plan_snapshot = {}

        # Each top-level plan gets an isolated telemetry session. On resume,
        # carry forward the semantic-call budget recorded in the checkpoint
        # instead of resetting the character extractor/adjudicator allowance.
        self._qwen_telemetry = {
            "calls": [],
            "total_elapsed_seconds": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "retries": 0,
            "cache_hits": 0,
            "deterministic_recoveries": 0,
            "deterministic_fallbacks": 0,
            "qwen_repair_events": 0,
            "recovery_warnings": 0,
            "recovery_events": [],
            "architect_revision_cycles": 0,
            "author_revision_cycles": 0,
        }
        if resuming:
            # For AI Story / Expand, the single semantic extraction call is required before resume.
            # All modes use the same single semantic extraction stage; resume restores its exact state.
            try:
                self._character_semantic_calls = max(
                    0,
                    min(1, int(prior_director_plan.get("_character_semantic_calls_used", 0) or 0)),
                )
            except (TypeError, ValueError):
                self._character_semantic_calls = 0

            restored_semantic_dialogue = prior_director_plan.get("_semantic_spoken_dialogue", [])
            if isinstance(restored_semantic_dialogue, list):
                self._semantic_spoken_dialogue = [
                    {
                        "text": str(item.get("text", "") or "").strip(),
                        "speaker": str(item.get("speaker", "") or "").strip(),
                        **({"speaker_id": str(item.get("speaker_id", "")).strip()} if str(item.get("speaker_id", "") or "").strip() else {}),
                        **({"quote_id": int(item["quote_id"])} if str(item.get("quote_id", "")).isdigit() else {}),
                    }
                    for item in restored_semantic_dialogue
                    if isinstance(item, dict)
                    and str(item.get("text", "") or "").strip()
                    and str(item.get("speaker", "") or "").strip()
                ]

        # Two distinct, bounded stages: Architect (thinking ON), then Author (thinking OFF).
        # Architect gets one primary plan and at most one bounded structured correction after
        # a returned plan fails a hard gate. Author gets one non-thinking completion with no
        # prose retry or revision. The semantic audit is a separate verification stage.
        # Infrastructure retries, best-of-N, and rescue calls remain disabled.
        temperature, top_p = self._sampling_for_mode(mode)

        # ----------------------------------------------------
        # PASS 1A: bounded-thinking Architect + single non-thinking Author
        # ----------------------------------------------------

        generated_story = False
        story_blueprint = None
        story_scene_purposes: dict[int, str] = {}
        # Only Expand Story has source-canon character anchors. AI Story must not
        # inherit a cast from a deterministic/template base plan: Qwen authors it.
        source_character_names: list[str] = (
            [
                str(character.get("name", "")).strip()
                for character in (base_plan.get("characters", []) or [])
                if isinstance(character, dict) and str(character.get("name", "")).strip()
            ]
            if mode == EXPAND_USER_STORY_MODE
            else []
        )

        if resuming and prior_director_plan.get(
            "story"
        ):
            saved_plan_snapshot = prior_director_plan.get("_canonical_story_plan")
            if isinstance(saved_plan_snapshot, dict) and saved_plan_snapshot:
                story_blueprint = StoryPlan.from_dict(saved_plan_snapshot)
                self._canonical_story_plan_snapshot = story_blueprint.to_dict()
                self._plan_fingerprint = story_blueprint.fingerprint
                story_scene_purposes = {
                    int(number): str(record.state.get("PURPOSE", "") or "")
                    for number, record in story_blueprint.scenes.items()
                }

            story = self._normalize_story(
                prior_director_plan.get(
                    "story",
                    "",
                )
            )


        elif mode == PRESERVE_USER_STORY_MODE:

            story = self._normalize_story(
                user_input
            )


        else:

            story = ""

            self._emit_progress("Architect", "initial story plan")

            # Architect request (thinking ON): one normalized 12-scene causal plan + CAST line.
            story_blueprint = self._generate_story_blueprint(
                mode,
                user_input,
                source_character_names=source_character_names,
            )
            if story_blueprint is not None:
                self._plan_fingerprint = story_blueprint.fingerprint
                self._canonical_story_plan_snapshot = story_blueprint.to_dict()
                print(f"[DIRECTOR] plan_fingerprint={self._plan_fingerprint[:16]}", flush=True)
            story_scene_purposes = {
                number: parse_scene_state(beat).get("PURPOSE", "").strip()
                for number, beat in self._blueprint_scene_beats(story_blueprint).items()
            }
            expected_purpose_scenes = set(range(1, DIRECTOR_STORY_SCENES + 1))
            if set(story_scene_purposes) != expected_purpose_scenes or any(
                not value for value in story_scene_purposes.values()
            ):
                raise RuntimeError(
                    "Architect scene PURPOSE map is incomplete or misnumbered; refusing to let the Shot Director invent missing dramatic intent."
                )
            # Author request (thinking OFF): one complete prose draft grounded in the plan.
            self._emit_progress("Author", "writing the approved 12-scene story")
            story_system = self._story_text_system(mode)
            story_user = self._story_text_user(
                mode,
                user_input,
                source_character_names=source_character_names,
                story_blueprint=story_blueprint,
            )
            story, generated_story = self._generate_story_once(
                mode,
                user_input,
                story_system,
                story_user,
                temperature=temperature,
                top_p=top_p,
                source_character_names=source_character_names,
                story_blueprint=story_blueprint,
            )

        # ----------------------------------------------------
        # PASS 1B: deterministic production foundation
        # ----------------------------------------------------
        #
        # Qwen supplies the final creative narrative AND semantic character roster.
        # ProductionPlanner performs only bounded safety validation/canonicalization
        # before binding those Qwen identities into scenes and shots.
        story = self._normalize_story(story)
        if mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE) and not generated_story:
            # Resume/checkpoint safety only: generated stories have already passed the
            # authoritative raw-story validation above. Older checkpoints may predate
            # the configured scene-paragraph contract; repair without changing prose.
            paragraphs = split_paragraphs(story)
            if len(paragraphs) != DIRECTOR_STORY_SCENES:
                story = self._coerce_story_to_scene_paragraphs(story)
            if mode == EXPAND_USER_STORY_MODE:
                self._validate_expand_story_cast(
                    user_input,
                    story,
                    source_character_names=source_character_names,
                    story_blueprint=story_blueprint,
                )

        metadata_source = (
            prior_director_plan
            if resuming
            else base_plan
        )
        director_notes = str(
            metadata_source.get("director_notes", "") or ""
        ).strip()

        visual_language = self._sanitize_visual_language(
            metadata_source.get("visual_language", {})
        )
        for key, value in self._baseline_visual_language().items():
            if not visual_language.get(key):
                visual_language[key] = value

        print("[DIRECTOR] resolving canonical roster", flush=True)
        self._emit_progress("Character extraction", "canonical on-screen cast and dialogue attribution")

        # ----------------------------------------------------
        # CANONICAL CHARACTERS / SCENES
        # ----------------------------------------------------
        #
        # AI Story / Expand Story:
        # Qwen first creates the final narrative. The canonical production
        # roster and scene topology must then be derived from THAT final story.
        #
        # Preserve Story:
        # the supplied user story remains the character/story source of truth;
        # the single semantic Qwen pass is used only for dialogue attribution.
        #
        # Qwen owns semantic character identity. ProductionPlanner performs
        # only bounded validation/canonicalization before production binding.

        planner = self._planner()

        if mode in (
            AI_STORY_MODE,
            EXPAND_USER_STORY_MODE,
        ):
            canonical_source_story = story
        else:
            canonical_source_story = user_input

        resume_roster = []
        if resuming and prior_director_plan.get("_canonical_character_roster_verified") is True:
            prior_roster = prior_director_plan.get("characters", []) or []
            if isinstance(prior_roster, list):
                resume_roster = [dict(item) for item in prior_roster if isinstance(item, dict)]

        if resume_roster:
            from schemas.character import Character
            canonical_characters = []
            for item in resume_roster:
                canonical_characters.append(Character.from_dict(deepcopy(item)))

            # The semantic dialogue contract is checkpoint state. Never re-run the semantic
            # Qwen extraction during resume: doing so would make checkpoint continuation
            # nondeterministic and could disagree with the roster already used by earlier shots.
            if "_semantic_spoken_dialogue" not in prior_director_plan:
                raise RuntimeError(
                    "Director checkpoint is incompatible with the semantic dialogue contract: "
                    "_semantic_spoken_dialogue was not persisted. Restart from the narrative stage."
                )
        else:
            def qwen_character_extractor(story_text, hints):
                result = self.extract_character_entities(story_text, deterministic_candidates=hints)
                if story_blueprint is not None:
                    blueprint_cast = []
                    for member in parse_cast(story_blueprint):
                        blueprint_cast.append({
                            "character_id": str(member.get("character_id", "") or "").strip(),
                            "name": str(member.get("name", "") or "").strip(),
                            "aliases": list(member.get("aliases", []) or []),
                            "is_character": True,
                            "entity_type": str(member.get("kind", "") or "").strip(),
                            "identity_type": "named_character",
                            "kind": str(member.get("kind", "") or "").strip(),
                            "embodiment": str(member.get("embodiment", "uncertain") or "uncertain"),
                            "role": str(member.get("role", "") or "").strip(),
                            "description": str(member.get("role", "") or "").strip(),
                            "fate_status": str(member.get("fate_status", "unknown") or "unknown"),
                            "death_scene": member.get("death_scene"),
                            "on_screen_scenes": list(member.get("on_screen_scenes", []) or []),
                            "appearances": [dict(item) for item in (member.get("appearances", []) or []) if isinstance(item, dict)],
                        })
                    result = dict(result or {})
                    result["candidates"] = blueprint_cast
                return result

            canonical_characters = planner.create_characters(
                canonical_source_story,
                qwen_character_extractor=qwen_character_extractor,
            )
            if mode == PRESERVE_USER_STORY_MODE and self._story_has_explicit_dialogue_surface(story) and not self._semantic_spoken_dialogue:
                self._record_recovery(
                    "preserve_semantic_dialogue_empty",
                    "Preserve Story contains an explicit dialogue surface, but the semantic extraction returned no anchored speech items.",
                )

        character_payloads = []
        for character in canonical_characters:
            if character is None:
                continue
            payload = character.to_dict()
            metadata = getattr(character, "_semantic_identity_metadata", None)
            if isinstance(metadata, dict) and metadata:
                profile = dict(payload.get("identity_profile", {}) or {})
                profile.update(metadata)
                payload["identity_profile"] = profile
            character_payloads.append(payload)

        characters = self._sanitize_characters(
            character_payloads
        )

        self._validate_generated_story_cast_size(mode, characters)

        character_names = {
            str(character.get("name", "")).strip().lower()
            for character in characters
            if isinstance(character, dict)
            and str(character.get("name", "")).strip()
        }

        scene_character_names = None
        scene_character_ids = None
        if story_blueprint is not None:
            cast_name_by_id = {
                str(member.get("character_id", "") or "").strip(): str(member.get("name", "") or "").strip()
                for member in parse_cast(story_blueprint)
            }
            roster_ids = {
                str(character.character_id or "").strip()
                for character in canonical_characters
                if str(character.character_id or "").strip()
            }
            scene_character_names = []
            scene_character_ids = []
            for number in range(1, DIRECTOR_STORY_SCENES + 1):
                record = story_blueprint.scenes.get(number)
                state = dict(record.state) if record is not None else {}
                ids = [part.strip() for part in str(state.get("ON_SCREEN_PRESENT", "") or "").split(",") if part.strip() and part.strip().lower() != "none"]
                missing_ids = [cid for cid in ids if cid not in cast_name_by_id or cid not in roster_ids]
                if missing_ids:
                    raise RuntimeError(
                        f"Architect scene {number:02d} references CAST character_id(s) absent from the Qwen roster: "
                        + ", ".join(missing_ids)
                    )
                scene_character_ids.append(ids)
                scene_character_names.append([cast_name_by_id[cid] for cid in ids])
        canonical_scenes = planner.create_scenes(
            canonical_source_story,
            canonical_characters,
            minimum_scenes=(1 if mode == PRESERVE_USER_STORY_MODE else 4),
            scene_character_names=scene_character_names,
            scene_character_ids=scene_character_ids,
        )

        raw_scene_dicts = [
            scene.to_dict()
            for scene in canonical_scenes
            if scene is not None
        ]
        if story_scene_purposes:
            if len(raw_scene_dicts) != DIRECTOR_STORY_SCENES:
                raise RuntimeError(
                    "ProductionPlanner scene topology no longer matches the Architect's 12-scene PURPOSE map."
                )
            for scene_index, raw_scene in enumerate(raw_scene_dicts, start=1):
                raw_scene_id = str(raw_scene.get("scene_id", "") or "").strip()
                scene_number = trailing_digits(raw_scene_id)
                if scene_number is None or scene_number != scene_index:
                    raise RuntimeError(
                        "ProductionPlanner scene IDs are not sequential; refusing to bind Architect PURPOSE by position."
                    )
                raw_scene["dramatic_purpose"] = story_scene_purposes[scene_index]

        scenes = self._sanitize_scenes(
            raw_scene_dicts,
            characters,
        )

        if not scenes:
            raise RuntimeError(
                "Deterministic base plan contains no canonical scenes."
            )

        minimum_scene_count = 1 if mode == PRESERVE_USER_STORY_MODE else 4
        if len(scenes) < minimum_scene_count or len(scenes) > self.MAX_SCENES:
            raise RuntimeError(
                "Deterministic base plan scene count is outside "
                f"the required {minimum_scene_count}-{self.MAX_SCENES} range for {mode}: {len(scenes)}"
            )

        # Preserve deterministic scene topology. AI Story/Expand dramatic purpose
        # was authored by the Architect and is carried by scene index into the
        # matching one-paragraph/one-scene source unit; Shot Director cannot replace it.
        scenes = self._annotate_scene_context(scenes)

        director_plan = {
            "story": story,
            "story_mode": mode,
            "director_notes": director_notes,
            "visual_language": visual_language,
            "characters": deepcopy(characters),
            # This marker is set only after ProductionPlanner has performed
            # deterministic extraction plus the bounded Qwen semantic pass.
            # enrich_plan may use this verified roster, but never raw Qwen
            # character metadata from the creative response.
            "_canonical_character_roster_verified": True,
            "_character_semantic_calls_used": int(self._character_semantic_calls),
            "_semantic_spoken_dialogue": deepcopy(self._semantic_spoken_dialogue),
            "_director_run_seed": int(getattr(self, "_run_seed", 0) or 0),
            "_director_stage_seeds": dict(getattr(self, "_stage_seeds", {}) or {}),
            "_director_plan_fingerprint": str(getattr(self, "_plan_fingerprint", "") or ""),
            "_director_schema_version": STORY_PLAN_SCHEMA_VERSION,
            "_canonical_story_plan": deepcopy(getattr(self, "_canonical_story_plan_snapshot", {}) or {}),
            "_story_semantic_audit": deepcopy(getattr(self, "_last_story_semantic_audit", {}) or {}),
            "scenes": deepcopy(scenes),
            "shots": prior_shots,
        }

        all_shots = self._run_shot_pipeline(
            mode=mode,
            user_input=user_input,
            base_plan=base_plan,
            story=story,
            characters=characters,
            character_names=character_names,
            scenes=scenes,
            visual_language=visual_language,
            director_plan=director_plan,
            prior_shots=prior_shots,
            checkpoint_store=checkpoint_store,
            checkpoint_session_id=checkpoint_session_id,
        )

        final_director_plan = {
            "story": story,
            "story_mode": mode,
            "director_notes": director_notes,
            "visual_language": visual_language,
            "characters": characters,
            # Preserve the verified canonical roster marker produced by the
            # planner. Without this marker, the orchestrator correctly falls
            # back to its pre-director roster, which is empty for AI_STORY
            # before Qwen has generated the final narrative.
            "_canonical_character_roster_verified": True,
            "_character_semantic_calls_used": int(self._character_semantic_calls),
            "_semantic_spoken_dialogue": deepcopy(self._semantic_spoken_dialogue),
            # Reproducibility/audit provenance must survive into the final
            # plan and every checkpoint, not only intermediate Director state.
            "_director_run_seed": int(getattr(self, "_run_seed", 0) or 0),
            "_director_stage_seeds": dict(getattr(self, "_stage_seeds", {}) or {}),
            "_director_plan_fingerprint": str(getattr(self, "_plan_fingerprint", "") or ""),
            "_director_schema_version": STORY_PLAN_SCHEMA_VERSION,
            "_canonical_story_plan": deepcopy(getattr(self, "_canonical_story_plan_snapshot", {}) or {}),
            "_story_semantic_audit": deepcopy(getattr(self, "_last_story_semantic_audit", {}) or {}),
            "_creative_shot_coverage": deepcopy(director_plan.get("_creative_shot_coverage", {}) or {}),
            "_production_degraded": bool(director_plan.get("_production_degraded", False)),
            "scenes": scenes,
            "shots": all_shots,
        }

        self._save_checkpoint(
            checkpoint_store,
            checkpoint_session_id,
            self._checkpoint_state(
                checkpoint_session_id or "",
                mode,
                user_input,
                base_plan,
                final_director_plan,
                "director_completed",
                "director_complete",
                [
                    str(scene.get("scene_id", "")).strip()
                    for scene in scenes
                    if str(scene.get("scene_id", "")).strip()
                ],
                "",
                "",
                checkpoint_store=checkpoint_store,
            ),
        )

        return {
            "enabled": True,
            "plan": final_director_plan,
            "director_notes": director_notes,
        }



    @staticmethod
    def _blueprint_scene_beats(story_blueprint: StoryPlan | None) -> dict[int, SceneRecord]:
        """The plan's numbered scene records."""
        return dict(story_blueprint.scenes) if story_blueprint is not None else {}

    @staticmethod
    def _blueprint_cast_names(story_blueprint: StoryPlan | None) -> list[str]:
        """The embodied story characters of the plan."""
        return [item["name"] for item in parse_cast(story_blueprint)] if story_blueprint is not None else []

    @staticmethod
    def _strip_story_markdown_emphasis(raw: str) -> str:
        """Remove leaked Markdown emphasis without rewriting narrative wording."""
        value = str(raw or "").replace("\r\n", "\n").replace("\r", "\n")
        value = strip_emphasis_marker(value, "*")
        value = strip_emphasis_marker(value, "_")
        return value

    @staticmethod
    def _strip_story_nonprose_tail(raw: str) -> tuple[str, str]:
        """Remove recognizable author commentary or an exact repeated story block.

        The writer is contractually prose-only. This sanitizer is intentionally narrow:
        it removes clear postscript markers after a substantial story, and an exact
        repeated run of three or more whole paragraphs. It never rewrites story prose.
        """
        value = str(raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        paragraphs = split_paragraphs(value)
        if not paragraphs:
            return "", ""

        def _is_separator_postscript(part: str) -> bool:
            stripped = part.strip()
            return len(stripped) >= 3 and any(
                all(char == marker for char in stripped)
                for marker in ("-", "_", "*")
            )

        def _is_meta_postscript(part: str) -> bool:
            low = collapse_ws(part).casefold()
            if low.startswith("("):
                low = low[1:].lstrip()
            if low.startswith(("word count", "paragraph count", "final word count")):
                return True
            if low.startswith("note") and "this story" in low[:48]:
                colon = low.find(":")
                if colon >= 0 and "this story" in low[colon + 1:colon + 30]:
                    return True
            if low.startswith(("story complete", "all requirements met")):
                return True
            if low.startswith("this concludes the ai-generated story") or low.startswith("this concludes the ai generated story"):
                return True
            if low.startswith("here is the "):
                rest = low[len("here is the "):]
                if rest.startswith(("story", "completed story")):
                    return True
            if low.startswith("["):
                close = low.find("]")
                if close > 0:
                    inner = collapse_ws(low[1:close])
                    if inner in {"end of story", "word count check"}:
                        return True
            if low.startswith("total"):
                colon = low.find(":")
                if 0 <= colon <= 8:
                    rest = low[colon + 1:].lstrip(" *_`")
                    digits = ""
                    for char in rest:
                        if char.isdigit():
                            digits += char
                        else:
                            break
                    if digits and rest[len(digits):].lstrip().startswith("words"):
                        return True
            return False

        kept: list[str] = []
        kept_word_count = 0
        for part in paragraphs:
            # Only treat a separator/checklist as a postscript after a meaningful story body.
            if len(kept) >= 6 and kept_word_count >= 350 and _is_separator_postscript(part):
                return "\n\n".join(kept), "removed_nonprose_postscript"
            if len(kept) >= 6 and kept_word_count >= 350 and _is_meta_postscript(part):
                return "\n\n".join(kept), "removed_nonprose_postscript"
            kept.append(part)
            kept_word_count += word_count(part)

        # Catch runaway exact duplication, e.g. multiple scenes emitted a second time
        # instead of completing distinct narrative events. Require >=3 repeated whole paragraphs.
        normalized = [collapse_ws(part).casefold() for part in kept]
        prefix_words = [0]
        for part in kept:
            prefix_words.append(prefix_words[-1] + word_count(part))
        for second in range(6, len(kept) - 2):
            if prefix_words[second] < 350:
                continue
            for first in range(0, second):
                run = 0
                max_run = min(second - first, len(kept) - second)
                while run < max_run and normalized[first + run] == normalized[second + run]:
                    run += 1
                if run >= 3:
                    return "\n\n".join(kept[:second]), "removed_exact_repeated_story_block"

        return "\n\n".join(kept), ""


    @staticmethod
    def _coerce_story_to_scene_paragraphs(text: str) -> str:
        """Remove explicit scene markers without inventing, merging, or splitting beats.

        New story drafts use ``[[SCENE_01]]`` ... ``[[SCENE_12]]`` at the start of
        each scene block. The marker is compiler scaffolding and is removed from the
        delivered story. Legacy/checkpoint prose without markers is accepted only when
        it already has exactly the configured number of paragraphs. A malformed marker
        sequence raises instead of silently manufacturing scene boundaries.
        """
        value = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not value:
            return ""

        markers = find_scene_markers(value)
        if markers:
            expected = list(range(1, DIRECTOR_STORY_SCENES + 1))
            actual = [marker["number"] for marker in markers]
            if actual != expected:
                raise ValueError(
                    "Story scene markers must appear exactly once and in order as "
                    f"[[SCENE_01]] through [[SCENE_{DIRECTOR_STORY_SCENES:02d}]]; "
                    f"found {actual}. No local reshaping was attempted; the outer Author policy may conditionally revise a returned draft."
                )
            scenes: list[str] = []
            for index, marker in enumerate(markers):
                content_start = marker["end"]
                content_end = markers[index + 1]["start"] if index + 1 < len(markers) else len(value)
                scene = collapse_ws(value[content_start:content_end])
                if not scene:
                    raise ValueError(
                        f"Story scene marker [[SCENE_{index + 1:02d}]] has no prose. "
                        "No local reshaping was attempted; the outer Author policy may conditionally revise a returned draft."
                    )
                scenes.append(scene)
            if len(scenes) != DIRECTOR_STORY_SCENES:
                raise ValueError(
                    f"Story must contain exactly {DIRECTOR_STORY_SCENES} marked scenes; "
                    f"found {len(scenes)}. No local reshaping was attempted; the outer Author policy may conditionally revise a returned draft."
                )
            return "\n\n".join(scenes)

        paragraphs = [
            collapse_ws(part)
            for part in split_paragraph_parts(value)
            if part.strip()
        ]
        # A legacy story can be normalized for whitespace only. Scene count is a hard
        # topology invariant; never split a prose paragraph at arbitrary sentence boundaries
        # and never merge independent beats just to reach the target count.
        if len(paragraphs) != DIRECTOR_STORY_SCENES:
            print(
                f"[DIRECTOR] story topology mismatch: got {len(paragraphs)} paragraphs, "
                f"expected {DIRECTOR_STORY_SCENES}; boundaries preserved (no split/merge)",
                flush=True,
            )
        return "\n\n".join(paragraphs)

    @staticmethod
    def _apply_scene_metadata(scene: dict, metadata: dict) -> None:
        """Apply Qwen-authored scene semantics while keeping structural IDs deterministic."""
        if not isinstance(scene, dict) or not isinstance(metadata, dict):
            return
        string_fields = (
            "location", "time_of_day", "weather", "atmosphere", "mood",
            "lighting", "color_temperature", "dramatic_purpose",
        )
        unset_values = {"", "n/a", "unknown", "not specified", "unspecified"}
        for field in string_fields:
            # AI Story/Expand: the Architect owns dramatic purpose. The Shot Director
            # must consume that decision, not silently replace it with a new interpretation.
            if field == "dramatic_purpose" and str(scene.get(field, "") or "").strip():
                continue
            raw = metadata.get(field)
            if not isinstance(raw, str):
                continue
            value = collapse_ws(raw)
            if field in {"time_of_day", "weather"} and value.casefold() in unset_values:
                value = "unspecified"
            elif value.casefold() in unset_values:
                value = ""
            if value:
                scene[field] = value
        for field in ("environment_details", "key_props"):
            raw_values = metadata.get(field)
            if isinstance(raw_values, list):
                scene[field] = list(dict.fromkeys(
                    collapse_ws(value)
                    for value in raw_values
                    if collapse_ws(value)
                ))

    @staticmethod
    def _enforce_scene_coherence(
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Enforce within-scene consistency without guessing semantics from vocabulary.

        Qwen-authored scene metadata wins when supplied. If legacy/fallback data has
        no scene metadata, the first usable Qwen shot value becomes the scene value.
        IDs, character canonicalization, and equality across shots are deterministic;
        no list of English place/weather/lighting words decides what a scene means.
        """
        canonical_by_norm = {
            str(c.get("name", "")).strip().casefold(): str(c.get("name", "")).strip()
            for c in (characters or [])
            if isinstance(c, dict) and str(c.get("name", "")).strip()
        }
        scene_by_id = {
            str(sc.get("scene_id", "") or "").strip(): sc
            for sc in (scenes or []) if isinstance(sc, dict)
        }
        by_scene: dict[str, list[dict]] = {}
        for shot in shots or []:
            if isinstance(shot, dict):
                by_scene.setdefault(str(shot.get("scene_id", "") or "").strip(), []).append(shot)

        scene_string_fields = (
            "location", "time_of_day", "weather", "atmosphere", "mood",
            "lighting", "color_temperature",
        )
        shot_shared_fields = {
            "location", "time_of_day", "weather", "mood", "lighting",
            "color_temperature",
        }
        for scene_id, group in by_scene.items():
            scene = scene_by_id.get(scene_id)
            if scene is None:
                continue
            # Scene-level Qwen direction owns shared fields. For older checkpoints or
            # deterministic fallback shots, inherit the first populated shot value.
            for field in scene_string_fields:
                value = str(scene.get(field, "") or "").strip()
                if field in {"time_of_day", "weather"} and value.casefold() in {"", "unknown", "not specified", "n/a"}:
                    value = "unspecified"
                if not value and field in shot_shared_fields:
                    value = next((str(shot.get(field, "") or "").strip() for shot in group
                                  if str(shot.get(field, "") or "").strip()), "")
                if field in {"time_of_day", "weather"} and not value:
                    value = "unspecified"
                if value:
                    scene[field] = value
                    if field in shot_shared_fields:
                        for shot in group:
                            shot[field] = value

            for shot in group:
                for state_key in ("continuity_start_state", "continuity_end_state"):
                    state = shot.get(state_key)
                    if not isinstance(state, dict):
                        continue
                    for field in ("location", "lighting", "environment"):
                        scene_field = "environment_details" if field == "environment" else field
                        value = scene.get(scene_field, "")
                        if field == "environment" and isinstance(value, list):
                            value = ", ".join(str(item) for item in value if str(item).strip())
                        if value:
                            state[field] = value
                names = shot.get("characters")
                if isinstance(names, list):
                    shot["characters"] = list(dict.fromkeys(
                        canonical_by_norm.get(str(name).strip().casefold(), str(name).strip())
                        for name in names if str(name).strip()
                    ))


    @staticmethod
    def _shot_batch_story_context_capacities(max_chars: int) -> list[int]:
        """Largest-first global-story context caps for fitting multi-scene batches.

        Per-scene descriptions, canonical cast, source-dialogue spans and local
        continuity notes are never changed by this strategy. Only the redundant
        global narrative recap is compacted, and only when the context budget
        requires it. The original configured cap is always tried first.
        """
        maximum = max(1, int(max_chars))
        candidates = [maximum, min(maximum, 2400), min(maximum, 1800), min(maximum, 1200)]
        result = []
        for value in candidates:
            if value not in result:
                result.append(value)
        return result

    @staticmethod
    def _shot_batch_completion_budget(scene_count: int) -> int:
        """Return the token cap for a batched shot request.

        The 350-token per-shot reserve is multiplied by the configured
        shots-per-scene and scene count. The latest traces show roughly
        460-500 completion tokens per scene for the compact three-shot response;
        350 per shot provides bounded headroom for four-scene batches when preflight fits.
        Exact chat-template preflight still decides whether a batch fits, and the
        deterministic base-plan fallback remains responsible for missing fields.
        """
        count = max(1, int(scene_count))
        return min(
            int(DIRECTOR_MAX_TOKENS),
            max(320, 350 * int(DIRECTOR_SHOTS_PER_SCENE) * count),
        )


    def enrich_plan(
        self,
        *,
        mode: str,
        user_input: str,
        base_plan: dict,
        checkpoint_session_id: str | None = None,
        resume_state: dict | None = None,
    ) -> dict:

        result = self.generate(
            mode=mode,
            user_input=user_input,
            base_plan=base_plan,
            checkpoint_session_id=checkpoint_session_id,
            resume_state=resume_state,
        )

        if not result.get(
            "enabled",
            False,
        ):

            return deepcopy(
                base_plan
            )

        creative = (
            result.get(
                "plan",
                {},
            )
            or {}
        )

        merged = deepcopy(
            base_plan
        )

        if mode == PRESERVE_USER_STORY_MODE:

            merged[
                "story"
            ] = user_input.strip()

        else:

            merged[
                "story"
            ] = str(
                creative.get(
                    "story",
                    merged.get(
                        "story",
                        user_input,
                    ),
                )
                or merged.get(
                    "story",
                    user_input,
                )
            ).strip()

        merged[
            "story_mode"
        ] = mode

        merged[
            "director_notes"
        ] = str(
            creative.get(
                "director_notes",
                "",
            )
            or ""
        )

        creative_visual_language = (
            creative.get(
                "visual_language",
                {},
            )
            or {}
        )

        # Visual language is creative metadata, not production identity.
        # Merge field-by-field so a partial Qwen response cannot erase
        # deterministic/default visual-language fields already present in
        # the base plan. Qwen never gets ownership of unrelated keys.
        base_visual_language = merged.get(
            "visual_language",
            {},
        )
        if not isinstance(base_visual_language, dict):
            base_visual_language = {}

        if isinstance(creative_visual_language, dict):
            for key in (
                "genre_tone",
                "color_palette",
                "lighting_philosophy",
                "camera_philosophy",
                "pacing",
            ):
                value = creative_visual_language.get(key)
                if value not in (None, "", [], {}):
                    base_visual_language[key] = deepcopy(value)

        merged["visual_language"] = base_visual_language

        # Canonical structure is never taken directly from raw creative Qwen
        # metadata. The only exception is the roster that generate() itself
        # marked as verified after deterministic + semantic reconciliation.
        base_characters = deepcopy(
            base_plan.get("characters", [])
            or []
        )

        creative_characters = deepcopy(
            creative.get("characters", [])
            or []
        )

        if creative.get("_canonical_character_roster_verified") is True:
            merged["characters"] = creative_characters or base_characters
        else:
            merged["characters"] = base_characters

        # Propagate the verification flag itself. Without this, the
        # orchestrator's boundary check (which relies on this exact key
        # to decide whether it may trust the roster just computed above)
        # always sees it missing and silently discards a correctly
        # verified, story-derived roster in favor of its own premise-
        # derived one -- which is empty for AI Story / Expand Story mode,
        # since the premise rarely names the characters Qwen goes on to
        # invent in the final story.
        merged["_canonical_character_roster_verified"] = (
            creative.get("_canonical_character_roster_verified") is True
        )

        if "_character_semantic_calls_used" in creative:
            merged["_character_semantic_calls_used"] = int(
                creative.get("_character_semantic_calls_used", 0) or 0
            )
        if "_semantic_spoken_dialogue" in creative:
            merged["_semantic_spoken_dialogue"] = deepcopy(
                creative.get("_semantic_spoken_dialogue", []) or []
            )
        for provenance_key in (
            "_director_run_seed",
            "_director_stage_seeds",
            "_director_plan_fingerprint",
            "_director_schema_version",
            "_canonical_story_plan",
            "_story_semantic_audit",
            "_creative_shot_coverage",
            "_production_degraded",
        ):
            if provenance_key in creative:
                merged[provenance_key] = deepcopy(creative.get(provenance_key))

        # Canonical scene topology defaults to the premise-derived base
        # plan, but a verified director pass (generate() succeeded and
        # derived its roster/topology from the FINAL story, not the
        # premise) produces its own scene topology that must take
        # priority. Without this, any scene beyond what the short
        # premise alone produces gets silently dropped later by the
        # valid_scene_ids filter -- discarding real, already-paid-for
        # Qwen shot-batch work for those scenes.
        verified_pass = (
            creative.get("_canonical_character_roster_verified") is True
        )

        creative_scenes = (
            creative.get("scenes", [])
            or []
        )

        premise_scenes = deepcopy(
            base_plan.get("scenes", [])
            or []
        )

        story_derived_scenes = [
            deepcopy(scene)
            for scene in creative_scenes
            if isinstance(scene, dict)
            and str(scene.get("scene_id", "") or "").strip()
        ]

        if verified_pass and story_derived_scenes:
            canonical_scenes = story_derived_scenes
        else:
            canonical_scenes = premise_scenes

        creative_by_id = {
            str(scene.get("scene_id", "") or "").strip(): scene
            for scene in creative_scenes
            if isinstance(scene, dict)
            and str(scene.get("scene_id", "") or "").strip()
        }

        # Creative scene fields may enrich an existing scene, but structural
        # identity/topology remains deterministic.
        protected_scene_fields = {
            "scene_id",
            "order",
            "characters",
            "shot_ids",
        }

        for scene in canonical_scenes:
            sid = str(
                scene.get("scene_id", "") or ""
            ).strip()

            creative_scene = creative_by_id.get(sid)

            if not isinstance(creative_scene, dict):
                continue

            for key, value in creative_scene.items():
                if key in protected_scene_fields:
                    continue
                if value in (None, "", [], {}):
                    continue
                scene[key] = deepcopy(value)

        merged["scenes"] = canonical_scenes

        creative_shots = (
            creative.get("shots", [])
            or []
        )

        if creative_shots:
            valid_scene_ids = {
                str(scene.get("scene_id", "") or "").strip()
                for scene in canonical_scenes
            }

            merged["shots"] = [
                deepcopy(shot)
                for shot in creative_shots
                if isinstance(shot, dict)
                and str(
                    shot.get("scene_id", "") or ""
                ).strip() in valid_scene_ids
            ]
        else:
            merged["shots"] = deepcopy(
                base_plan.get("shots", [])
                or []
            )

        return merged
