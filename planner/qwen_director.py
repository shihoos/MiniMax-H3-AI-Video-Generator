from __future__ import annotations

from copy import deepcopy
from contextlib import redirect_stdout
import io
from pathlib import Path
import copy
import json
import random
from datetime import datetime, timezone
from difflib import SequenceMatcher
import re
import shutil
import time
import uuid

from planner.cinematic_compiler import CinematicCompiler
from planner.entity_resolver import EntityResolver
from planner.story_contracts import (
    CONTRACTS_REVISION,
    HARD_PROSE_MARKERS,
    split_contract_findings,
    audit_story_against_blueprint,
    blueprint_beat_floor,
    blueprint_field_floor,
    parse_cast,
    parse_scene_state,
    ensure_cinematic_coverage,
    validate_blueprint_state_contract,
    _scene_local_transition_is_explained,
    _distinctive_plot_tokens,
    _name_is_present,
    _plot_event_anchor_is_grounded,
    _named_actor_plot_action_is_grounded,
    _event_acquires_key_object,
    _same_inventory_object,
    _tracked_key_object_items,
    _is_cast_identity_inventory_item,
    _OBJECT_DISPOSITION_RE,
    _object_identity_tokens,
    _stemmed_content_tokens,
    _event_sentences,
    _scene10_enacts_climax_choice,
    word_tokens,
    _inventory_items,
    reconcile_cast_scenes,
    _fields_and_beats,
    validate_cinematic_coverage,
)
from pipeline.production_checkpoint import ProductionCheckpoint
from pipeline.dialogue_timeline import DialogueTimeline

from planner.config import (
    AI_STORY_MODE,
    DIRECTOR_MAX_TOKENS,
    DIRECTOR_SHOTS_PER_SCENE,
    DIRECTOR_STORY_SCENES,
    STORY_WORDS_PER_SCENE,
    STORY_WRITER_WORDS_PER_SCENE,
    STORY_TARGET_WORDS,
    STORY_ACCEPT_MIN_WORDS,
    STORY_ARCHITECT_REVISION_RETRIES,
    STORY_SCENE_HARD_FLOOR_WORDS,
    STORY_ARCHITECT_STRUCTURED_OUTPUT,
    STORY_AUTHOR_REVISION_RETRIES,
    STORY_PLAN_BEAT_MIN_WORDS,
    STORY_PLAN_BEAT_MAX_WORDS,
    DIRECTOR_N_CTX,
    DIRECTOR_SHOT_STORY_CONTEXT_CHARS,
    DIRECTOR_STORY_MAX_TOKENS,
    DIRECTOR_STORY_PLAN_MAX_TOKENS,
    DIRECTOR_STORY_PLAN_THINKING_BUDGET,
    DIRECTOR_STORY_WRITER_MAX_TOKENS,
    DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS,
    DIRECTOR_STORY_THINKING_TEMPERATURE,
    DIRECTOR_STORY_THINKING_TOP_P,
    EXPAND_USER_STORY_MODE,
    PRESERVE_USER_STORY_MODE,
    director_enabled,
    director_critic_enabled,
    H3_FPS,
    H3_FRAMES_PER_SHOT,
)

from planner.story_blueprint_schema import (
    blueprint_response_format,
    parse_blueprint_json,
    render_blueprint_text,
)

from planner.qwen_director_runtime import (
    _with_faulthandler_watchdog,
    QwenDirectorRuntimeMixin,
)
from planner.qwen_director_prompts import (
    QwenDirectorPromptMixin,
)
from planner.qwen_director_scene import QwenDirectorSceneMixin
from planner.qwen_director_sanitize import QwenDirectorSanitizeMixin


_ENTRY_FIELD_RE = re.compile(r"\s*ENTRY_(?:LOCATION|PRESENT|KNOWS|OBJECTS)=.*?;(?=\s*[A-Z_]+=)", re.S)


def _strip_redundant_entry_fields(blueprint: str) -> str:
    """Drop ENTRY_* fields of scenes 2+ (identical to the previous EXIT_*) to shrink the revision prompt."""
    lines = []
    for line in str(blueprint or "").splitlines():
        match = re.match(r"\s*SCENE\s+(\d+)\s*:", line, re.I)
        if match and int(match.group(1)) > 1:
            line = _ENTRY_FIELD_RE.sub("", line)
        lines.append(line)
    return "\n".join(lines)


class QwenDirector(
    QwenDirectorRuntimeMixin,
    QwenDirectorPromptMixin,
    QwenDirectorSceneMixin,
    QwenDirectorSanitizeMixin,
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
        self._last_story_run_report: dict = {}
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
        source_run_id = str(checkpoint_session_id or "production").strip()
        safe_mode = re.sub(r"[^a-z0-9_-]+", "_", str(mode).casefold()).strip("_") or "story"
        safe_run_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", source_run_id).strip("_") or "production"
        self._story_run_id = f"{safe_run_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
        self._architect_patch_calls = 0
        self._shot_batch_number = 0
        self._last_patch_result = {}
        self._last_story_run_report = {}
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
                        **({"quote_id": int(item["quote_id"])} if str(item.get("quote_id", "")).isdigit() else {}),
                    }
                    for item in restored_semantic_dialogue
                    if isinstance(item, dict)
                    and str(item.get("text", "") or "").strip()
                    and str(item.get("speaker", "") or "").strip()
                ]

        # Two distinct, bounded stages: Architect (thinking ON), then Author (thinking OFF).
        # Each has one primary request and at most one conditional revision after a returned
        # artifact is rejected by a hard gate. Infrastructure retries, repairs, best-of-N,
        # and rescue calls remain disabled.
        temperature, top_p = self._sampling_for_mode(mode)

        # ----------------------------------------------------
        # PASS 1A: bounded-thinking Architect + single non-thinking Author
        # ----------------------------------------------------

        generated_story = False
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
            story_blueprint = self._restore_source_places(mode, user_input, story_blueprint)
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
            paragraphs = [
                part.strip()
                for part in re.split(r"\n\s*\n+", story)
                if part.strip()
            ]
            if len(paragraphs) != DIRECTOR_STORY_SCENES:
                story = self._coerce_story_to_scene_paragraphs(story)
            if mode == EXPAND_USER_STORY_MODE:
                self._validate_expand_story_cast(
                    user_input,
                    story,
                    source_character_names=source_character_names,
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
            if mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
                # Every creative story gets exactly one Qwen semantic character pass.
                # Never bypass it because a deterministic scan appears "named-only".
                canonical_characters = planner.create_characters(
                    canonical_source_story,
                    qwen_character_extractor=self.extract_character_entities,
                )
            else:
                # Preserve Story uses one semantic extraction pass for BOTH the complete
                # cast and dialogue, even when the source has no quote marks. Deterministic
                # name discovery is not authoritative and can miss aliases or late entrants.
                canonical_characters = planner.create_characters(
                    canonical_source_story,
                    qwen_character_extractor=self.extract_character_entities,
                )
                if self._story_has_explicit_dialogue_surface(story) and not self._semantic_spoken_dialogue:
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

        if not characters:
            raise RuntimeError(
                "No canonical characters could be derived from the final story."
            )
        self._validate_generated_story_cast_size(mode, characters)

        character_names = {
            str(character.get("name", "")).strip().lower()
            for character in characters
            if isinstance(character, dict)
            and str(character.get("name", "")).strip()
        }

        if not character_names:
            raise RuntimeError(
                "Canonical character extraction produced no usable names."
            )

        canonical_scenes = planner.create_scenes(
            canonical_source_story,
            canonical_characters,
            minimum_scenes=(1 if mode == PRESERVE_USER_STORY_MODE else 4),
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
                id_match = re.search(r"(\d+)$", raw_scene_id)
                if not id_match or int(id_match.group(1)) != scene_index:
                    raise RuntimeError(
                        "ProductionPlanner scene IDs are not sequential; refusing to bind Architect PURPOSE by position."
                    )
                raw_scene["dramatic_purpose"] = story_scene_purposes[scene_index]

        scenes = self._sanitize_scenes(
            raw_scene_dicts,
            character_names,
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
            "scenes": deepcopy(scenes),
            "shots": prior_shots,
        }

        completed_scene_ids = []
        prior_by_scene = {}

        for shot in prior_shots:
            if not isinstance(shot, dict):
                continue

            sid = str(
                shot.get("scene_id", "") or ""
            ).strip()

            if sid:
                prior_by_scene.setdefault(
                    sid,
                    [],
                ).append(shot)

        for scene in scenes:
            sid = str(
                scene.get("scene_id", "") or ""
            ).strip()

            if len(prior_by_scene.get(sid, [])) >= self.SHOTS_PER_SCENE:
                completed_scene_ids.append(sid)

        if checkpoint_store and checkpoint_session_id:
            self._save_checkpoint(
                checkpoint_store,
                checkpoint_session_id,
                self._checkpoint_state(
                    checkpoint_session_id,
                    mode,
                    user_input,
                    base_plan,
                    director_plan,
                    "running",
                    "shots",
                    completed_scene_ids,
                    completed_scene_ids[-1]
                    if completed_scene_ids
                    else "",
                    checkpoint_store=checkpoint_store,
                ),
            )

        print(f"[DIRECTOR] roster={len(characters)} scenes={len(scenes)}; scene count locked before shot batches", flush=True)

        # ----------------------------------------------------
        # PASS 2: cinematography
        #
        # Fresh scenes are planned in bounded creative batches of up to four (preflight may shrink).
        # Qwen supplies only
        # creative shot direction; deterministic compilation/rebinding
        # supplies all production identity and technical fields.
        # ----------------------------------------------------

        all_shots: list[dict] = []
        shot_temperature, shot_top_p = self._shot_sampling()

        scene_id = ""

        try:

            scene_index = 0

            while scene_index < len(scenes):

                scene = scenes[
                    scene_index
                ]

                scene_id = str(
                    scene.get(
                        "scene_id",
                        "",
                    )
                    or ""
                ).strip()

                existing_scene_shots = [
                    deepcopy(item)
                    for item
                    in prior_by_scene.get(
                        scene_id,
                        [],
                    )[: self.SHOTS_PER_SCENE]
                    if isinstance(
                        item,
                        dict,
                    )
                ]

                # Resumed scene: never regenerate completed work.
                if len(existing_scene_shots) >= self.SHOTS_PER_SCENE:

                    existing_scene_shots = (
                        existing_scene_shots[
                            : self.SHOTS_PER_SCENE
                        ]
                    )

                    all_shots.extend(
                        existing_scene_shots
                    )

                    scene_index += 1
                    continue

                # Build the largest safe batch of fresh adjacent scenes.
                # A partially completed/resumed scene is deterministic-only:
                # its existing shots are preserved and any shortage is filled
                # later from the canonical base plan. Fresh scenes receive
                # exactly one creative Qwen batch call.
                if existing_scene_shots:
                    batch_scenes = [scene]
                else:
                    max_count = min(
                        self.MAX_SHOT_BATCH_SCENES,
                        len(scenes) - scene_index,
                    )

                    batch_scenes = []
                    for offset in range(max_count):
                        candidate_scene = scenes[scene_index + offset]
                        candidate_id = str(
                            candidate_scene.get("scene_id", "") or ""
                        ).strip()

                        # Do not cross a checkpoint/resume boundary.
                        if prior_by_scene.get(candidate_id):
                            break

                        batch_scenes.append(candidate_scene)

                    if not batch_scenes:
                        batch_scenes = [scene]

                batch_number = int(getattr(self, "_shot_batch_number", 0) or 0) + 1
                self._shot_batch_number = batch_number
                batch_scene_numbers = [
                    str(item.get("scene_id", "") or "").strip()
                    for item in batch_scenes
                ]
                self._emit_progress(
                    "Shot planning",
                    f"batch {batch_number} · {', '.join(batch_scene_numbers)}",
                )

                generated_by_scene: dict[str, list[dict]] = {}

                # ------------------------------------------------
                # CREATIVE SHOT PASS
                # ------------------------------------------------
                # One fresh batch call for up to four adjacent scenes when exact
                # context preflight fits. No per-scene retry or missing-shot recovery.
                if existing_scene_shots:
                    generated_by_scene[scene_id] = list(
                        existing_scene_shots
                    )[: self.SHOTS_PER_SCENE]

                else:
                    # Fit the largest candidate batch first. If it does not fit,
                    # compact only the global story recap in stages; the per-scene
                    # descriptions, dialogue whitelist, canonical cast, and local
                    # continuity evidence remain intact. Shrink the batch only
                    # when the compact recap still cannot fit.
                    batch_context_fits = False
                    batch_user = ""
                    prompt_tokens = 0
                    desired_completion = 0
                    chosen_context_chars = None
                    while True:
                        base_user = self._shot_director_batch_user(
                            story,
                            characters,
                            batch_scenes,
                            visual_language,
                        )
                        desired_completion = self._shot_batch_completion_budget(
                            len(batch_scenes)
                        )
                        prompt_limit = int(DIRECTOR_N_CTX) - 128 - desired_completion
                        try:
                            base_payload = json.loads(base_user)
                        except (TypeError, json.JSONDecodeError):
                            base_payload = None

                        context_caps = (
                            self._shot_batch_story_context_capacities(
                                DIRECTOR_SHOT_STORY_CONTEXT_CHARS
                            )
                            if base_payload is not None
                            else [DIRECTOR_SHOT_STORY_CONTEXT_CHARS]
                        )
                        candidate_users = []
                        seen_candidate_users = set()
                        for context_chars in context_caps:
                            if base_payload is not None:
                                candidate_payload = dict(base_payload)
                                if context_chars != DIRECTOR_SHOT_STORY_CONTEXT_CHARS:
                                    candidate_payload["story_context"] = self._compact_story_context(
                                        story, context_chars
                                    )
                                candidate_user = json.dumps(
                                    candidate_payload,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                            else:
                                candidate_user = base_user
                            if candidate_user not in seen_candidate_users:
                                candidate_users.append((candidate_user, context_chars))
                                seen_candidate_users.add(candidate_user)

                        fitted_user = None
                        fitted_tokens = None
                        fitted_chars = None
                        for candidate_user, candidate_chars in candidate_users:
                            candidate_tokens = self._count_tokens(
                                self._shot_director_batch_system()
                                + "\n\n"
                                + candidate_user
                            )
                            if candidate_tokens <= prompt_limit:
                                fitted_user = candidate_user
                                fitted_tokens = candidate_tokens
                                fitted_chars = candidate_chars
                                break

                        if fitted_user is not None:
                            batch_user = fitted_user
                            prompt_tokens = int(fitted_tokens)
                            chosen_context_chars = fitted_chars
                            batch_context_fits = True
                            if (
                                len(batch_scenes) > 1
                                and chosen_context_chars is not None
                                and chosen_context_chars < DIRECTOR_SHOT_STORY_CONTEXT_CHARS
                            ):
                                print(
                                    "[DIRECTOR] compacted global story recap for shot batch "
                                    f"scenes={len(batch_scenes)} chars={chosen_context_chars}/"
                                    f"{DIRECTOR_SHOT_STORY_CONTEXT_CHARS} prompt_tokens={prompt_tokens} "
                                    f"limit={prompt_limit}; scene evidence/dialogue preserved",
                                    flush=True,
                                )
                            break

                        if len(batch_scenes) == 1:
                            break
                        batch_scenes = batch_scenes[:-1]

                    batch_ids = [
                        str(
                            item.get("scene_id", "") or ""
                        ).strip()
                        for item in batch_scenes
                    ]

                    batch_response = None
                    batch_dialogue_index: dict[str, dict[str, dict]] = {}
                    if not batch_context_fits:
                        self._record_recovery(
                            "shot_batch_context_budget_fallback",
                            "Even a single-scene prompt exceeded the context budget after "
                            "global-story recap compaction; used deterministic shot fallback.",
                        )
                    else:
                        batch_dialogue_index, _batch_dialogue_ids = self._shot_batch_dialogue_index(
                            batch_user
                        )
                        try:
                            batch_response = self._chat_json(
                                self._shot_director_batch_system(),
                                batch_user,
                                minimum_completion=320,
                                temperature=shot_temperature,
                                top_p=shot_top_p,
                                call_name=(
                                    "shot_batch:"
                                    + "_".join(batch_ids)
                                ),
                                max_completion=self._shot_batch_completion_budget(
                                    len(batch_scenes)
                                ),
                                json_mode=True,
                                disable_thinking=True,
                                response_schema=self._shot_batch_json_schema(
                                    scene_count=len(batch_scenes),
                                    dialogue_ids_by_scene={
                                        scene_id: list(source_index.keys())
                                        for scene_id, source_index in batch_dialogue_index.items()
                                    },
                                ),
                            )
                        except RuntimeError as batch_error:
                            self._record_recovery(
                                "shot_batch_deterministic_fallback",
                                str(batch_error),
                            )

                    # Model/runtime failure is the only recovery boundary here. Parsing,
                    # sanitization and invariant errors are intentionally outside the catch so
                    # programmer defects cannot be misclassified as an ordinary Qwen fallback.
                    if batch_response is not None:
                        scene_metadata_map = self._normalize_batch_scene_metadata_response(
                            batch_response
                        )
                        for target_scene in batch_scenes:
                            target_id = str(target_scene.get("scene_id", "") or "").strip()
                            self._apply_scene_metadata(
                                target_scene, scene_metadata_map.get(target_id, {})
                            )

                        batch_map = self._normalize_batch_shot_response(
                            batch_response
                        )

                        for target_scene in batch_scenes:
                            target_id = str(
                                target_scene.get("scene_id", "") or ""
                            ).strip()

                            referenced_shots = self._expand_shot_batch_dialogue_references(
                                batch_map.get(target_id, []),
                                batch_dialogue_index.get(target_id, {}),
                            )
                            candidate = self._sanitize_shots(
                                referenced_shots,
                                target_scene,
                                character_names,
                            )

                            if candidate:
                                generated_by_scene[target_id] = candidate[
                                    : self.SHOTS_PER_SCENE
                                ]

                # The deterministic repair pass after the loop owns missing
                # shots. Never launch another Qwen request here.
                # PERSIST THIS BATCH
                # ------------------------------------------------
                batch_added = []

                for target_scene in batch_scenes:

                    target_id = str(
                        target_scene.get(
                            "scene_id",
                            "",
                        )
                        or ""
                    ).strip()

                    scene_shots = list(
                        generated_by_scene.get(
                            target_id,
                            [],
                        )
                    )

                    # Missing shots are intentionally not regenerated with Qwen.
                    # The deterministic repair pass below fills them from base_plan.
                    if (
                        target_id == scene_id
                        and existing_scene_shots
                    ):

                        if not scene_shots:
                            scene_shots = existing_scene_shots

                        elif len(existing_scene_shots) == 1:
                            scene_shots = [
                                existing_scene_shots[0],
                                scene_shots[0],
                            ]

                    scene_shots = scene_shots[
                        : self.SHOTS_PER_SCENE
                    ]

                    batch_added.extend(
                        scene_shots
                    )

                    if len(scene_shots) >= self.SHOTS_PER_SCENE:
                        if target_id not in completed_scene_ids:
                            completed_scene_ids.append(
                                target_id
                            )

                all_shots.extend(
                    batch_added
                )

                if batch_added:

                    director_plan["shots"] = deepcopy(
                        all_shots
                    )

                    last_scene_id = str(
                        batch_scenes[-1].get(
                            "scene_id",
                            "",
                        )
                        or ""
                    ).strip()

                    self._save_checkpoint(
                        checkpoint_store,
                        checkpoint_session_id,
                        self._checkpoint_state(
                            checkpoint_session_id or "",
                            mode,
                            user_input,
                            base_plan,
                            director_plan,
                            "running",
                            "shots",
                            completed_scene_ids,
                            last_scene_id,
                            checkpoint_store=checkpoint_store,
                        ),
                    )

                scene_index += len(
                    batch_scenes
                )

        except Exception as exc:

            director_plan["shots"] = deepcopy(
                all_shots
            )

            self._save_checkpoint(
                checkpoint_store,
                checkpoint_session_id,
                self._checkpoint_state(
                    checkpoint_session_id or "",
                    mode,
                    user_input,
                    base_plan,
                    director_plan,
                    "failed",
                    "shots",
                    completed_scene_ids,
                    scene_id,
                    str(exc),
                    checkpoint_store=checkpoint_store,
                ),
            )

            raise

        # Deterministic shot fallback: if Qwen failed to provide enough
        # creative shots for a scene, reuse only the corresponding canonical
        # base-plan shots. This keeps the production structurally complete
        # without inventing entities or making another model call.
        base_shots_by_scene: dict[str, list[dict]] = {}

        for base_shot in (
            base_plan.get("shots", [])
            or []
        ):
            if not isinstance(base_shot, dict):
                continue

            sid = str(
                base_shot.get("scene_id", "") or ""
            ).strip()

            if sid:
                base_shots_by_scene.setdefault(
                    sid,
                    [],
                ).append(
                    deepcopy(base_shot)
                )

        shots_by_scene: dict[str, list[dict]] = {}

        for shot in all_shots:
            if not isinstance(shot, dict):
                continue

            sid = str(
                shot.get("scene_id", "") or ""
            ).strip()

            if sid:
                shots_by_scene.setdefault(
                    sid,
                    [],
                ).append(shot)

        repaired_shots: list[dict] = []

        for scene in scenes:
            sid = str(
                scene.get("scene_id", "") or ""
            ).strip()

            current = list(
                shots_by_scene.get(sid, [])
            )[: self.SHOTS_PER_SCENE]

            if len(current) < self.SHOTS_PER_SCENE:
                for fallback in base_shots_by_scene.get(sid, []):
                    if len(current) >= self.SHOTS_PER_SCENE:
                        break

                    candidate = deepcopy(fallback)

                    # Never let fallback structural identity conflict with
                    # the canonical scene.
                    candidate["scene_id"] = sid

                    existing_ids = {
                        str(
                            item.get("shot_id", "")
                        ).strip()
                        for item in current
                        if isinstance(item, dict)
                    }

                    candidate_id = str(
                        candidate.get("shot_id", "")
                    ).strip()

                    if candidate_id in existing_ids:
                        continue

                    current.append(candidate)

            # Final safety gate: deterministic fallback shots must traverse
            # the same sanitizer as Qwen-generated shots before compilation.
            # This prevents missing cinematography fields from reaching the
            # strict CinematicCompiler validator.
            current = self._sanitize_shots(
                current,
                scene,
                character_names,
            )[: self.SHOTS_PER_SCENE]

            if len(current) < self.SHOTS_PER_SCENE:
                # H3_STORY1300_GROUNDED_SHOT_FALLBACK: finish missing shot slots locally;
                # never issue another Qwen request. Keep actions grounded in this scene.
                scene_text_parts = [
                    scene.get("description", ""),
                    scene.get("scene_objective", ""),
                    scene.get("obligatory_moment", ""),
                    scene.get("story_summary", ""),
                ]
                scene_text = re.sub(r"\s+", " ", " ".join(
                    str(value or "").strip() for value in scene_text_parts if str(value or "").strip()
                )).strip()
                action_parts = [
                    part.strip() for part in re.split(r"(?<=[.!?])\s+", scene_text) if part.strip()
                ]
                if not action_parts and scene_text:
                    action_parts = [scene_text]
                if not action_parts:
                    action_parts = ["The established scene state remains visible without introducing a new event."]

                source_dialogue = scene.get("source_dialogue", [])
                if not isinstance(source_dialogue, list):
                    source_dialogue = []
                clean_dialogue = [
                    item for item in source_dialogue
                    if isinstance(item, dict)
                    and str(item.get("speaker", "") or "").strip()
                    and str(item.get("text", "") or "").strip()
                ]
                while len(current) < self.SHOTS_PER_SCENE:
                    fallback_index = len(current)
                    action = action_parts[min(fallback_index, len(action_parts) - 1)]
                    action = re.sub(r"\s+", " ", action).strip()[:500]
                    assigned_dialogue = [
                        item for item_index, item in enumerate(clean_dialogue)
                        if item_index % self.SHOTS_PER_SCENE == fallback_index
                    ]
                    visible_characters = list(dict.fromkeys(
                        str(item.get("speaker", "") or "").strip()
                        for item in assigned_dialogue
                        if str(item.get("delivery", "in_person") or "in_person").strip().lower() != "remote"
                        and str(item.get("speaker", "") or "").strip().lower() in character_names
                    ))
                    candidate = {
                        "scene_id": sid,
                        "shot_id": f"{sid}_shot_fallback_{fallback_index + 1}",
                        "duration_seconds": float(H3_FRAMES_PER_SHOT) / float(H3_FPS),
                        "characters": visible_characters,
                        "action": action,
                        "camera_shot": ("wide", "medium", "close-up")[fallback_index % 3],
                        "camera_movement": "static",
                        "lens_and_depth_of_field": "normal lens, moderate depth of field",
                        "composition_notes": "Clear subject separation and readable spatial depth.",
                        "mood": str(scene.get("mood", "") or "grounded").strip(),
                        "visual_prompt": (scene_text or action) + " The visible action stays consistent with the established scene and its motivated lighting.",
                        "dialogue_events": [
                            {
                                "speaker": str(item.get("speaker", "")).strip(),
                                "text": str(item.get("text", "")).strip(),
                                "delivery": str(item.get("delivery", "in_person") or "in_person").strip().lower(),
                                "continues_from_previous_shot": False,
                                "continues_to_next_shot": False,
                            }
                            for item in assigned_dialogue
                        ],
                    }
                    sanitized = self._sanitize_shots([candidate], scene, character_names)
                    if not sanitized:
                        break
                    current.append(sanitized[0])
                    fallback_index += 1
                if len(current) >= self.SHOTS_PER_SCENE:
                    self._record_recovery(
                        "scene_shots_restored_from_grounded_fallback",
                        f"scene={sid} count={len(current)} expected={self.SHOTS_PER_SCENE}",
                    )
                else:
                    self._record_recovery(
                        "shot_field_sanitization_incomplete",
                        f"scene={sid} count={len(current)} expected={self.SHOTS_PER_SCENE}",
                    )

            # Complementary coverage is an enforced camera contract, not a movement quota.
            # It may adjust framing metadata only; it never rewrites events, dialogue, or characters.
            current, camera_adjustments = ensure_cinematic_coverage(current, sid)
            for adjustment in camera_adjustments:
                self._record_recovery("cinematic_coverage_framing_normalized", adjustment)
            if len(current) != self.SHOTS_PER_SCENE:
                raise RuntimeError(
                    f"Cinematic coverage contract failed for {sid}: expected {self.SHOTS_PER_SCENE} shots, got {len(current)}."
                )
            camera_issues = validate_cinematic_coverage(current, sid)
            framing_errors = [issue for issue in camera_issues if "distinct framing" in issue]
            if framing_errors:
                raise RuntimeError("Cinematic coverage contract failed: " + "; ".join(framing_errors))
            for issue in camera_issues:
                self._record_recovery("cinematic_coverage_warning", issue)
            repaired_shots.extend(current)

        all_shots = repaired_shots

        # Scene-level coherence: one paragraph == one scene in one place under one
        # lighting setup. Qwen is free to vary framing, lens and movement between the
        # shots of a scene, but not to teleport the location or flip the light source.
        self._enforce_scene_coherence(
            scenes,
            all_shots,
            characters,
        )

        self._filter_quote_only_character_bindings(
            scenes,
            all_shots,
            characters,
        )

        # No Qwen-shot failure is fatal here: the deterministic compiler
        # completes production fields while preserving every valid creative
        # shot Qwen produced.
        # Canonicalize scene/shot IDs before the final dialogue-boundary pass.
        # This ordering is deliberate: the boundary pass groups shots by the
        # final canonical scene IDs, so temporary or legacy scene IDs cannot
        # cause dialogue continuation to leak across scene boundaries.
        self._normalize_ids(
            scenes,
            all_shots,
        )

        # Canonicalize continuation flags before semantic speaker filtering.
        # The pass is alias-aware, so a valid continuation may survive when Qwen
        # uses a safe alias (for example, a first-name form) for the same canonical
        # character. Speaker changes are never allowed to inherit continuation.
        # A second final pass is performed after filtering below because dialogue
        # normalization may remove boundary events.
        self._normalize_dialogue_continuations(
            scenes,
            all_shots,
            characters,
        )

        # Canonicalize and semantically filter dialogue BEFORE compilation so
        # CinematicCompiler can never embed invalid speech into h3_prompt.
        self._normalize_dialogue_speakers(
            story,
            scenes,
            all_shots,
            characters,
        )

        final_dialogue_count = sum(
            len(shot.get("dialogue_events", []) or [])
            for shot in all_shots
            if isinstance(shot, dict)
        )
        if self._semantic_spoken_dialogue and final_dialogue_count == 0:
            if mode == EXPAND_USER_STORY_MODE:
                recovery_code = "expand_semantic_dialogue_empty"
            elif mode == PRESERVE_USER_STORY_MODE:
                recovery_code = "preserve_semantic_dialogue_empty"
            else:
                recovery_code = "ai_story_semantic_dialogue_empty"
            self._record_recovery(
                recovery_code,
                "Semantic extraction returned spoken dialogue, but no dialogue events survived deterministic reconciliation.",
            )
        elif (
            mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE)
            and not self._semantic_spoken_dialogue
            and self._story_has_explicit_dialogue_surface(story)
        ):
            if mode == EXPAND_USER_STORY_MODE:
                recovery_code = "expand_semantic_dialogue_empty"
            else:
                recovery_code = "ai_story_semantic_dialogue_empty"
            self._record_recovery(
                recovery_code,
                "Story contains explicit dialogue surface, but the single semantic extraction returned no spoken dialogue items.",
            )

        # Dialogue speaker normalization may remove or replace events. That can
        # change which event is actually at a shot boundary, so continuation
        # flags must be canonicalized again against the FINAL dialogue event
        # lists before the timeline scheduler sees the plan. Without this second
        # pass, a removed boundary event can leave stale continuation metadata
        # on either side of a shot boundary.
        self._normalize_dialogue_continuations(
            scenes,
            all_shots,
            characters,
        )

        # Enforce the same H3 dialogue feasibility contract used downstream by
        # DialogueTimeline before the creative plan leaves the Director. This
        # pass never rewrites spoken text or invents dialogue; it only performs
        # deterministic, scene-local redistribution when two adjacent shots can
        # legally carry the existing dialogue in a different partition. A final
        # continuation-aware split is allowed only for an explicitly continuing
        # final event, preserving the original spoken text exactly in order.
        self._normalize_dialogue_h3_feasibility(
            scenes,
            all_shots,
            characters,
        )

        self._validate_dialogue_speaker_contract(
            all_shots,
            characters,
        )

        all_shots = CinematicCompiler(
            character_names=character_names,
        ).compile_all(
            scenes,
            all_shots,
        )

        fallback_shot_count = sum(
            1
            for shot in all_shots
            if "_shot_fallback_" in str(shot.get("shot_id", ""))
        )
        print(
            "[DIRECTOR] creative shot coverage: "
            f"{len(all_shots) - fallback_shot_count}/{len(all_shots)} Qwen-generated",
            flush=True,
        )
        if fallback_shot_count:
            self._record_recovery(
                "shot_fallback_templates_used",
                f"count={fallback_shot_count}",
            )

        for scene in scenes:

            scene["shot_ids"] = [
                shot["shot_id"]
                for shot in all_shots
                if shot.get("scene_id") == scene.get("scene_id")
            ]

        self._validate_shot_character_contract(
            all_shots,
            characters,
        )
        self._validate_dialogue_speaker_contract(
            all_shots,
            characters,
        )

        self._validate_production_quality(
            mode=mode,
            story=story,
            scenes=scenes,
            shots=all_shots,
            characters=characters,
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

    def _story_generation_accounting(self) -> dict[str, object]:
        """Report model requests, logical revisions and patch requests as separate units."""
        telemetry = getattr(self, "_qwen_telemetry", {}) or {}
        calls = list(telemetry.get("calls", []) or []) if isinstance(telemetry, dict) else []
        ai_architect = {"ai_story_architecture_pass", "ai_story_architecture_patch"}
        expand_architect = {"expand_story_architecture_pass", "expand_story_architecture_patch"}
        author_names = {"ai_story_text_pass", "expand_story_text_pass"}
        architect_names = ai_architect | expand_architect
        architect_sequence = [
            str(item.get("call_name", "unknown")) for item in calls
            if isinstance(item, dict) and str(item.get("call_name", "")) in architect_names
        ]
        patch_sequence = [
            str(item.get("call_name", "unknown")) for item in calls
            if isinstance(item, dict) and str(item.get("call_name", "")).endswith("_architecture_patch")
        ]
        author_sequence = [
            str(item.get("call_name", "unknown")) for item in calls
            if isinstance(item, dict) and str(item.get("call_name", "")) in author_names
        ]
        architect_cycles = max(0, int(telemetry.get("architect_revision_cycles", 0) or 0))
        author_cycles = max(0, int(telemetry.get("author_revision_cycles", 0) or 0))
        return {
            "architect_calls": len(architect_sequence),
            "architect_revision_cycles": architect_cycles,
            "architect_patch_calls": len(patch_sequence),
            "repair_calls": len(patch_sequence),
            "author_calls": len(author_sequence),
            "author_draft_calls": max(0, len(author_sequence) - author_cycles),
            "author_revision_cycles": author_cycles,
            "architect_revisions": architect_cycles,
            "author_revisions": author_cycles,
            "architect_revision_limit": int(STORY_ARCHITECT_REVISION_RETRIES),
            "author_revision_limit": int(STORY_AUTHOR_REVISION_RETRIES),
            "total_story_revisions": architect_cycles + author_cycles,
            "infrastructure_retries": max(0, int(telemetry.get("retries", 0) or 0)),
            "runtime_retry_calls": max(0, int(telemetry.get("retries", 0) or 0)),
            "cache_hits": max(0, int(telemetry.get("cache_hits", 0) or 0)),
            "deterministic_recoveries": max(0, int(telemetry.get("deterministic_recoveries", 0) or 0)),
            "architect_call_sequence": architect_sequence,
            "architect_patch_sequence": patch_sequence,
            "author_call_sequence": author_sequence,
        }

    def _story_run_ui_payload(self) -> dict:
        """Small JSON-safe summary for the Studio panel; full trace remains in diagnostics."""
        report = dict(getattr(self, "_last_story_run_report", {}) or {})
        if not report:
            report = {
                "run_id": str(getattr(self, "_story_run_id", "") or ""),
                "mode": str(getattr(self, "_story_mode", "") or ""),
                "status": "in_progress",
                "generation_policy": self._story_generation_accounting(),
            }
        return {
            "run_id": report.get("run_id", ""),
            "mode": report.get("mode", ""),
            "status": report.get("status", "unknown"),
            "final_word_count": report.get("final_word_count"),
            "scene_count": report.get("scene_count", DIRECTOR_STORY_SCENES),
            "wall_elapsed_seconds": report.get("wall_elapsed_seconds"),
            "qwen_usage": report.get("qwen_usage", {}),
            "stage_timings": report.get("stage_timings", {}),
            "generation_policy": report.get("generation_policy", {}),
            "quality_errors": report.get("quality_errors", []),
            "quality_warnings": report.get("quality_warnings", []),
            "diagnostics_json": report.get("diagnostics_json"),
            "diagnostics_text": report.get("diagnostics_text"),
        }

    def _save_failed_story_draft(
        self,
        story: str,
        *,
        reason: str,
        word_count: int | None = None,
        raw_story: str | None = None,
        processed_story: str | None = None,
        stage: str = "story_validation",
    ) -> None:
        """Atomically preserve raw Qwen output and the latest deterministic candidate."""
        try:
            root = Path(getattr(self, "project_root", None) or Path.cwd())
            root.mkdir(parents=True, exist_ok=True)
            destination = root / "story_author_last_failed.txt"
            temporary = destination.with_name(destination.name + ".tmp")
            raw_text = str(story if raw_story is None else raw_story or "")
            processed_text = str(story if processed_story is None else processed_story or "")
            accounting = self._story_generation_accounting()
            header = [
                "MINIMAX H3 — REJECTED AUTHOR DRAFT",
                f"stage: {stage}",
                f"reason: {reason}",
                f"usable_words: {word_count if word_count is not None else 'not measured'}",
                f"required_minimum: {getattr(self, '_story_min_words', STORY_ACCEPT_MIN_WORDS)}",
                (
                    "generation_policy: "
                    f"architect_calls={accounting['architect_calls']}; "
                    f"author_calls={accounting['author_calls']}; "
                    f"architect_revisions={accounting['architect_revisions']}; "
                    f"author_revisions={accounting['author_revisions']}; "
                    f"architect_revision_limit={accounting['architect_revision_limit']}; "
                    f"author_revision_limit={accounting['author_revision_limit']}; "
                    f"minimum_output_tokens={DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS}; "
                    f"total_story_revisions={accounting['total_story_revisions']}; "
                    f"runtime_retry_calls={accounting['runtime_retry_calls']}; "
                    f"repair_calls={accounting['repair_calls']}"
                ),
                "",
                "----- BEGIN RAW QWEN COMPLETION -----",
                raw_text,
                "----- END RAW QWEN COMPLETION -----",
                "",
                "----- BEGIN PROCESSED STORY CANDIDATE -----",
                processed_text,
                "----- END PROCESSED STORY CANDIDATE -----",
                "",
            ]
            temporary.write_text("\n".join(header), encoding="utf-8")
            temporary.replace(destination)
            trace_dir = getattr(self, "_trace_dir", None)
            if trace_dir is not None:
                trace_copy = Path(trace_dir) / destination.name
                trace_temporary = trace_copy.with_name(trace_copy.name + ".tmp")
                trace_temporary.write_text(destination.read_text(encoding="utf-8"), encoding="utf-8")
                trace_temporary.replace(trace_copy)
            print(f"[QWEN] rejected_story_saved={destination}", flush=True)
        except Exception:
            # A diagnostic write must never replace the real story-contract exception.
            pass

    def _save_story_run_diagnostics(
        self, *, status: str, stage: str, reason: str = "", word_count: int | None = None,
    ) -> None:
        """Write a complete, per-mode/per-run report without overwriting another mode's diagnostics."""
        try:
            telemetry = getattr(self, "_qwen_telemetry", {}) or {}
            calls = [dict(item) for item in (telemetry.get("calls", []) or []) if isinstance(item, dict)]
            accounting = self._story_generation_accounting()
            mode = str(getattr(self, "_story_mode", "") or "unknown")
            run_id = str(getattr(self, "_story_run_id", "") or "run_unknown")
            elapsed = (
                max(0.0, time.perf_counter() - float(self._story_run_started_at))
                if getattr(self, "_story_run_started_at", None) is not None else 0.0
            )
            architect_calls = [c for c in calls if str(c.get("call_name", "")).endswith(("architecture_pass", "architecture_patch"))]
            author_calls = [c for c in calls if str(c.get("call_name", "")).endswith("story_text_pass")]
            character_calls = [c for c in calls if "character_entity_extraction" in str(c.get("call_name", ""))]
            shot_calls = [c for c in calls if "shot_batch" in str(c.get("call_name", ""))]
            def seconds(items):
                return round(sum(float(x.get("elapsed_seconds", 0.0) or 0.0) for x in items), 2)
            stage_timings = {
                "architect_seconds": seconds(architect_calls),
                "author_seconds": seconds(author_calls),
                "character_extraction_seconds": seconds(character_calls),
                "shot_planning_seconds": seconds(shot_calls),
            }
            accounted_stage_time = sum(stage_timings.values())
            stage_timings["other_orchestration_seconds"] = round(max(0.0, elapsed - accounted_stage_time), 2)
            stage_timings["total_wall_seconds"] = round(elapsed, 2)
            author_failure_path = Path(getattr(self, "project_root", None) or Path.cwd()) / "story_author_last_failed.txt"
            rejected_draft_exists = author_failure_path.is_file()
            report = {
                "schema": 3,
                "contracts_revision": CONTRACTS_REVISION,
                "run_id": run_id,
                "mode": mode,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": str(status),
                "stage": str(stage),
                "reason": str(reason or ""),
                "wall_elapsed_seconds": round(elapsed, 2),
                "word_counts": dict(getattr(self, "_last_story_word_counts", {}) or {}),
                "scene_word_counts": dict(getattr(self, "_last_story_scene_word_counts", {}) or {}),
                "final_word_count": word_count,
                "required_minimum_words": int(getattr(self, "_story_min_words", STORY_ACCEPT_MIN_WORDS)),
                "required_scene_minimum_words": int(STORY_SCENE_HARD_FLOOR_WORDS),
                "scene_guidance_range_words": [120, 140],
                "scenes_at_least_120_words": sum(
                    1 for value in (getattr(self, "_last_story_scene_word_counts", {}) or {}).values()
                    if int(value) >= 120
                ),
                "scene_count": DIRECTOR_STORY_SCENES,
                "qwen_usage": {
                    "model_requests": len(calls),
                    "total_tokens": int(telemetry.get("prompt_tokens", 0) or 0) + int(telemetry.get("completion_tokens", 0) or 0),
                    "prompt_tokens": int(telemetry.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(telemetry.get("completion_tokens", 0) or 0),
                    "infrastructure_retries": accounting["infrastructure_retries"],
                    "cache_hits": accounting["cache_hits"],
                    "deterministic_recoveries": accounting["deterministic_recoveries"],
                },
                "stage_timings": stage_timings,
                "generation_policy": {
                    **accounting,
                    "architect_max_tokens": DIRECTOR_STORY_PLAN_MAX_TOKENS,
                    "author_max_tokens": DIRECTOR_STORY_WRITER_MAX_TOKENS,
                    "author_minimum_output_tokens": DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS,
                    "story_revision_policy": "one conditional Architect revision cycle and one conditional Author revision cycle",
                    "patch_call_budget": self._PATCH_MAX_CALLS,
                    "patch_calls_attempted": int(getattr(self, "_architect_patch_calls", 0) or 0),
                },
                "patch_result": dict(getattr(self, "_last_patch_result", {}) or {}),
                "rejected_draft_artifact": "story_author_last_failed.txt" if rejected_draft_exists else None,
                "recovered_after_architect_revision": bool(status == "passed" and accounting["architect_revision_cycles"] > 0),
                "recovered_after_author_revision": bool(status == "passed" and accounting["author_revision_cycles"] > 0 and rejected_draft_exists),
                "needs_review": {
                    "architect": list(getattr(self, "_architect_needs_review", []) or []),
                    "author": list(getattr(self, "_author_needs_review", []) or []),
                },
                "blueprint_warnings": list(getattr(self, "_last_story_blueprint_warnings", []) or []),
                "prose_audit_warnings": list(getattr(self, "_last_story_contract_warnings", []) or []),
                "quality_warnings": list(getattr(self, "_last_story_quality_warnings", []) or []),
                "quality_errors": list(getattr(self, "_last_story_quality_errors", []) or []),
                "cleanup_events": list(getattr(self, "_last_story_cleanup_events", []) or []),
                "call_trace": calls,
                "failed_draft_file": (
                    "story_author_last_failed.txt" if status != "passed" and "author" in str(stage).casefold() and author_failure_path.is_file() else None
                ),
            }
            project_root = Path(getattr(self, "project_root", None) or Path.cwd())
            mode_slug = re.sub(r"[^a-z0-9_-]+", "_", mode.casefold()).strip("_") or "story"
            diagnostic_root = project_root / "diagnostics" / mode_slug
            diagnostic_root.mkdir(parents=True, exist_ok=True)
            json_path = diagnostic_root / f"{run_id}_story_run_diagnostics.json"
            text_path = diagnostic_root / f"{run_id}_story_run_diagnostics.txt"
            trace_dir = getattr(self, "_trace_dir", None)
            if trace_dir is not None:
                trace_dir = Path(trace_dir)
                trace_dir.mkdir(parents=True, exist_ok=True)
                json_path = trace_dir / f"{run_id}_story_run_diagnostics.json"
                text_path = trace_dir / f"{run_id}_story_run_diagnostics.txt"
            report["diagnostics_json"] = str(json_path)
            report["diagnostics_text"] = str(text_path)
            lines = [
                "MINIMAX H3 — STORY RUN DIAGNOSTICS",
                f"run_id: {run_id}", f"mode: {mode}", f"status: {status}", f"stage: {stage}",
                f"reason: {reason or 'none'}", f"elapsed: {elapsed:.2f}s",
                f"words: {word_count if word_count is not None else 'not measured'}",
                f"Qwen requests: {report['qwen_usage']['model_requests']}",
                f"Tokens: {report['qwen_usage']['total_tokens']} total / {report['qwen_usage']['prompt_tokens']} prompt / {report['qwen_usage']['completion_tokens']} completion",
                f"Architect: {accounting['architect_calls']} requests · {accounting['architect_revision_cycles']} revision cycles · {accounting['architect_patch_calls']} patch requests",
                f"Author: {accounting['author_calls']} requests · {accounting['author_revision_cycles']} revision cycles",
                f"Retries: {accounting['infrastructure_retries']} · Cache hits: {accounting['cache_hits']} · Deterministic recoveries: {accounting['deterministic_recoveries']}",
                "Stage timings: " + json.dumps(stage_timings, sort_keys=True),
                (
                    "generation_policy: "
                    f"architect_calls={accounting['architect_calls']}; author_calls={accounting['author_calls']}; "
                    f"architect_revisions={accounting['architect_revision_cycles']}; author_revisions={accounting['author_revision_cycles']}; "
                    f"architect_revision_limit={accounting['architect_revision_limit']}; author_revision_limit={accounting['author_revision_limit']}; "
                    f"architect_max_tokens={DIRECTOR_STORY_PLAN_MAX_TOKENS}; author_max_tokens={DIRECTOR_STORY_WRITER_MAX_TOKENS}; "
                    f"author_minimum_output_tokens={DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS}; "
                    f"total_story_revisions={accounting['total_story_revisions']}; "
                    f"runtime_retry_calls={accounting['runtime_retry_calls']}; repair_calls={accounting['repair_calls']}"
                ),
                "", "[BLUEPRINT WARNINGS]", *[f"- {x}" for x in report["blueprint_warnings"]],
                "", "[PROSE AUDIT WARNINGS]", *[f"- {x}" for x in report["prose_audit_warnings"]],
                "", "[QUALITY WARNINGS]", *[f"- {x}" for x in report["quality_warnings"]],
                "", "[QUALITY ERRORS]", *[f"- {x}" for x in report["quality_errors"]],
                "", "[DETERMINISTIC CLEANUP]", *[f"- {x}" for x in report["cleanup_events"]],
            ]
            text_payload = "\n".join(lines) + "\n"
            for path, payload in ((json_path, json.dumps(report, indent=2, ensure_ascii=False)), (text_path, text_payload)):
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name + ".tmp")
                temporary.write_text(payload, encoding="utf-8")
                temporary.replace(path)
            self._last_story_run_report = report
            self._last_story_run_diagnostics_paths = {"json": str(json_path), "text": str(text_path)}
            # Stable aliases are safe inside the isolated per-run trace folder and convenient
            # for tooling that expects these conventional filenames.
            if trace_dir is not None:
                for alias_name, source_path in (("story_run_diagnostics.json", json_path), ("story_run_diagnostics.txt", text_path)):
                    alias_path = trace_dir / alias_name
                    alias_tmp = alias_path.with_name(alias_path.name + ".tmp")
                    alias_tmp.write_text(source_path.read_text(encoding="utf-8"), encoding="utf-8")
                    alias_tmp.replace(alias_path)
            # Attach the complete report to the newest matching story-stage trace when one exists.
            if trace_dir is not None:
                names = (
                    "ai_story_text_pass", "expand_story_text_pass",
                    "ai_story_architecture_pass", "expand_story_architecture_pass",
                    "ai_story_architecture_patch", "expand_story_architecture_patch",
                )
                traces = sorted(
                    [file for name in names for file in trace_dir.glob(name + "_*.json")],
                    key=lambda item: item.stat().st_mtime, reverse=True,
                )
                if traces:
                    trace_path = traces[0]
                    try:
                        trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
                        trace_payload["post_generation_validation"] = report
                        trace_payload["post_generation_validation_text"] = text_payload
                        rejected_artifact = trace_dir / "story_author_last_failed.txt"
                        if rejected_artifact.is_file():
                            trace_payload["rejected_story_artifact"] = rejected_artifact.read_text(encoding="utf-8")
                        temporary = trace_path.with_name(trace_path.name + ".tmp")
                        temporary.write_text(json.dumps(trace_payload, indent=2, ensure_ascii=False), encoding="utf-8")
                        temporary.replace(trace_path)
                    except Exception:
                        pass
        except Exception:
            # Telemetry must not replace the actual generation exception.
            pass

    def _validate_story_output_contracts(
        self,
        mode: str,
        user_input: str,
        story: str,
        source_character_names: list[str] | None = None,
        *,
        strict: bool = True,
    ) -> str:
        """Validate the current story without rewriting its topology.

        Raw model output is authoritative. Each strict validation attempt checks the current
        completion without rewriting it. A hard rejection may trigger the one conditional
        Author revision in the outer generation wrapper; this validator itself makes no calls,
        repairs, or paragraph reshaping.
        Paragraph topology is validated after explicit scene markers are normalized.
        """
        working = self._normalize_story(story)
        errors: list[str] = []
        # Prevent a warning from one draft leaking into a later resume/checkpoint.
        self._last_story_contract_warnings = []

        try:
            self._validate_mode_output(mode, user_input, working)
        except RuntimeError as exc:
            errors.append(str(exc))

        if errors:
            detail = " | ".join(errors)
            if strict:
                self._last_story_quality_errors = list(dict.fromkeys(errors))
                self._last_story_contract_warnings = []
                raise RuntimeError(detail)
            # Non-strict callers retain a complete diagnostic record; no warning text
            # is emitted to notebook/telemetry stdout.
            self._last_story_contract_warnings = list(dict.fromkeys(errors))
        return working

    @staticmethod
    def _validate_generated_story_cast_size(mode: str, characters: list[dict]) -> None:
        """Validate that a cast exists without imposing a numeric cast-size quota."""
        if mode not in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
            return
        names = []
        seen = set()
        for item in characters or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "") or "").strip()
            key = EntityResolver.normalize(name)
            if name and key and key not in seen:
                names.append(name)
                seen.add(key)
        if not names:
            raise RuntimeError(
                "Generated-story cast contract failed: no named character could be canonicalized. "
                "A non-empty cast is required for production planning; there is no numeric cast-size quota. "
                "No shot batches were launched and no story retry was attempted."
            )

    def _validate_expand_story_cast(
        self,
        source_story: str,
        generated_story: str,
        source_character_names: list[str] | None = None,
    ) -> None:
        """Compatibility check: established source anchors must survive Expand.

        New character identity is intentionally NOT restricted here. Qwen semantic
        extraction owns the final cast; this helper only checks source-anchor continuity.
        """
        required = [
            str(name).strip()
            for name in (source_character_names or [])
            if str(name).strip()
        ]
        if not required:
            return
        planner = self._planner()
        missing = [
            name
            for name in required
            if planner.identity_presence(generated_story, name) == "absent"
        ]
        if missing:
            raise RuntimeError(
                "Expand Story omitted established source character(s): "
                + ", ".join(missing)
            )

    # ------------------------------------------------------------------
    # Story generation: bounded Architect + Author, with hard-gate-only revisions
    # ------------------------------------------------------------------
    def _trim_to_last_sentence(self, text: str) -> str:
        """Cut a draft back to its last complete sentence; return empty if none exists."""
        value = str(text or "").replace("\r\n", "\n").strip()
        matches = list(re.finditer(r"[.!?][\"'\u2019\u201d\u00bb)\]]*(?=\s|$)", value))
        if not matches:
            return ""
        value = value[: matches[-1].end()].strip()
        return value

    @staticmethod
    def _trim_repeated_terminal_sentence(story: str) -> tuple[str, bool]:
        """Remove only an exact duplicate of the final sentence in its final paragraph.

        This is a narrow deterministic safeguard for the observed duplicated ending. It
        performs no semantic rewrite, does not remove repeated phrases elsewhere, and
        never triggers a second model call. Ambiguous or quoted boundaries fail closed.
        """
        value = str(story or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", value) if part.strip()]
        if not paragraphs:
            return value, False
        paragraph = paragraphs[-1]

        # Split only at sentence punctuation outside balanced straight/curly quotes.
        closing_for = {"“": "”", "‘": "’"}
        quote_stack: list[str] = []
        spans: list[str] = []
        start = 0
        for index, char in enumerate(paragraph):
            if char in closing_for:
                quote_stack.append(closing_for[char])
                continue
            if char in {"\"", "'", "”", "’"}:
                if char == "'" and index > 0 and index + 1 < len(paragraph):
                    if paragraph[index - 1].isalnum() and paragraph[index + 1].isalnum():
                        continue
                if quote_stack and char == quote_stack[-1]:
                    quote_stack.pop()
                elif not quote_stack and char in {"\"", "'"}:
                    previous = paragraph[index - 1] if index else " "
                    following = paragraph[index + 1] if index + 1 < len(paragraph) else " "
                    if (previous.isspace() or previous in "([{—–:;") and not following.isspace():
                        quote_stack.append(char)
                continue
            if char not in ".!?" or quote_stack:
                continue
            if index + 1 < len(paragraph) and paragraph[index + 1].isspace():
                span = paragraph[start:index + 1].strip()
                if span:
                    spans.append(span)
                cursor = index + 1
                while cursor < len(paragraph) and paragraph[cursor].isspace():
                    cursor += 1
                start = cursor
        tail = paragraph[start:].strip()
        if tail:
            spans.append(tail)
        if len(spans) < 2:
            return value, False

        def normalized(sentence: str) -> str:
            # Ignore only whitespace and capitalization; punctuation/content must match.
            return re.sub(r"\s+", " ", sentence.strip()).casefold()

        final_key = normalized(spans[-1])
        if len(final_key.split()) < 5 or not any(normalized(item) == final_key for item in spans[:-1]):
            return value, False

        # Remove the final sentence from the final paragraph only; preserve every
        # other sentence and all other paragraphs verbatim.
        cut = paragraph.rfind(spans[-1])
        if cut < 0:
            return value, False
        updated_paragraph = paragraph[:cut].rstrip()
        if not updated_paragraph:
            return value, False
        paragraphs[-1] = updated_paragraph
        return "\n\n".join(paragraphs), True

    @staticmethod
    def _remove_repeated_adjacent_scene_block(
        story: str, *, minimum_words: int = STORY_ACCEPT_MIN_WORDS,
    ) -> tuple[str, list[str]]:
        """Remove a substantial exact copied passage from the later of two adjacent scenes.

        A qualifying block must be at least four complete sentences and 32 words. This
        intentionally leaves isolated repeated lines/motifs alone. The edit is accepted
        only when all scene paragraphs remain and the story-wide hard word floor survives.
        """
        value = str(story or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", value) if part.strip()]
        if len(paragraphs) != DIRECTOR_STORY_SCENES:
            return value, []

        def split_sentences(paragraph: str) -> list[str]:
            return [part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph.strip()) if part.strip()]

        def normalized(sentence: str) -> str:
            return " ".join(re.findall(r"[a-z0-9']+", sentence.casefold()))

        def word_count(text: str) -> int:
            return len(re.findall(r"\b[\w'’-]+\b", text))

        events: list[str] = []
        for later_index in range(1, len(paragraphs)):
            prior = split_sentences(paragraphs[later_index - 1])
            later = split_sentences(paragraphs[later_index])
            prior_keys = [normalized(item) for item in prior]
            later_keys = [normalized(item) for item in later]
            best = None
            for current_start in range(len(later_keys)):
                for prior_start in range(len(prior_keys)):
                    run = 0
                    while (
                        current_start + run < len(later_keys)
                        and prior_start + run < len(prior_keys)
                        and later_keys[current_start + run]
                        and later_keys[current_start + run] == prior_keys[prior_start + run]
                    ):
                        run += 1
                    if run < 4:
                        continue
                    matched_words = sum(word_count(item) for item in later[current_start:current_start + run])
                    if matched_words < 32:
                        continue
                    candidate = (run, matched_words, current_start, current_start + run)
                    if best is None or candidate[:2] > best[:2]:
                        best = candidate
            if best is None:
                continue
            run, matched_words, start, end = best
            remaining = later[:start] + later[end:]
            if len(remaining) < 2:
                continue
            candidate_paragraphs = list(paragraphs)
            candidate_paragraphs[later_index] = " ".join(remaining).strip()
            candidate_story = "\n\n".join(candidate_paragraphs)
            if word_count(candidate_story) < int(minimum_words):
                continue
            paragraphs = candidate_paragraphs
            remaining_words = word_count(paragraphs[later_index])
            events.append(
                f"removed exact copied block of {run} sentences/{matched_words} words from scene {later_index + 1:02d}; "
                f"matched adjacent scene {later_index:02d}; scene now has {remaining_words} words"
            )
        return "\n\n".join(paragraphs), events

    def _normalize_story_quotes(self, story: str) -> str:
        """Normalize quote marks without deleting dialogue, speaker attribution, or story content.

        The former overflow handler removed complete dialogue clauses and adjacent attribution when a scene
        exceeded two short quoted lines. In the supplied trace this discarded 197 words before validation.
        Keep at most two concise spoken quote pairs per scene, but unquote overflow/long lines instead of
        deleting their words. Written/displayed text is also unquoted without content loss.
        """
        written_before = re.compile(
            r"(?:timestamp|label(?:ed|led)?|marked|sign|reads?|word|words|displaying|displays?|shows?|showing|"
            r"handwriting|journal|entry|note|screen|log|printed|etched|scrawled|inscribed|text|message|"
            r"countdown\s+(?:now\s+)?(?:hits|reads|shows)|titled|named|called)\s*[:,]?\s*$",
            re.IGNORECASE,
        )
        speech_verb = re.compile(
            r"\b(?:said|says|asked|asks|shouted|muttered|whispered|replied|demanded|growled|hissed|warned|snapped|called|"
            r"cried|yelled|barked|sneered|laughed|murmured|answered|added|insisted|declared|announced|explained|"
            r"exclaimed|breathed|sighed|screamed|urged|ordered|began|continued|stated|spoke|snarled|grunted|gasped|"
            r"pleaded|begged|agreed|chuckled|scoffed|retorted|countered|offered|suggested|conceded|stammered|thundered|"
            r"whimpered|radioed|transmitted)\b",
            re.IGNORECASE,
        )
        pair = re.compile(r"\u201c([^\u201c\u201d]*)\u201d|\"([^\"]*)\"")

        def is_written(inner: str, before: str, after: str) -> bool:
            value = inner.strip()
            if not value or not any(ch.islower() for ch in value if ch.isalpha()):
                return True
            if re.fullmatch(r"[\d:.,\s/-]+", value):
                return True
            if (len(re.findall(r"[\w'’-]+", value)) <= 4
                    and not re.search(r"[.!?…—]$", value)
                    and not speech_verb.search(before[-50:])
                    and not speech_verb.search(after[:40])):
                return True
            return bool(written_before.search(before[-50:]))

        value = re.sub(r"\(words to convey:\s*([^()]*?)\)", lambda m: m.group(1).strip(), str(story or ""))
        chunks = re.split(r"(\n\s*\n+)", value)
        total_normalized = 0
        for index, chunk in enumerate(chunks):
            if not chunk.strip() or re.fullmatch(r"\n\s*\n+", chunk):
                continue
            matches = list(pair.finditer(chunk))
            if not matches:
                continue
            spoken_kept = 0
            pieces = []
            cursor = 0
            for match in matches:
                inner = match.group(1) if match.group(1) is not None else match.group(2)
                before = chunk[:match.start()]
                after = chunk[match.end():]
                words = len(re.findall(r"[\w'’-]+", inner))
                written = is_written(inner, before, after)
                keep_as_dialogue = not written and spoken_kept < 2 and words <= 9
                pieces.append(chunk[cursor:match.start()])
                # Preserve every word and its attribution. Only the quotation marks are normalized.
                pieces.append(match.group(0) if keep_as_dialogue else inner)
                if keep_as_dialogue:
                    spoken_kept += 1
                else:
                    total_normalized += 1
                cursor = match.end()
            pieces.append(chunk[cursor:])
            chunks[index] = "".join(pieces)
        if total_normalized:
            print(
                f"[QWEN] story_cleanup=normalized quote marks on {total_normalized} written/overflow spans; "
                "preserved all dialogue text; no model call",
                flush=True,
            )
        return "".join(chunks)

    def _story_quality_issues(self, story: str) -> list[str]:
        """Log-only structural craft diagnostics; never fail or rewrite the story."""
        text = str(story or "")
        words = re.findall(r"[\w'’-]+", text.lower())
        if not words:
            return ["empty story"]

        issues: list[str] = []
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
        for scene_index, paragraph in enumerate(paragraphs, 1):
            scene_words = len(re.findall(r"[\w'’-]+", paragraph))
            if scene_words < 100:
                issues.append(f"scene {scene_index:02d} is concise after deterministic cleanup ({scene_words} words; under the 100-word drafting guide)")

        # Repetition metrics are intentionally structural: no stock-phrase or
        # English vocabulary blacklist is used here.
        trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
        if trigrams and (1 - len(set(trigrams)) / len(trigrams)) > 0.08:
            issues.append("repeated phrasing")

        vocabulary_ratio = len(set(words)) / len(words)
        if len(words) >= 420 and vocabulary_ratio < 0.46:
            issues.append("low vocabulary variety")

        sentences = [
            sentence
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]
        starts = [
            re.findall(r"[\w'’-]+", sentence.lower())[:1]
            for sentence in sentences
        ]
        run = 1
        for index in range(1, len(starts)):
            run = run + 1 if starts[index] and starts[index] == starts[index - 1] else 1
            if run >= 3:
                issues.append("three sentences in a row open with the same word")
                break

        lengths = [len(re.findall(r"[\w'’-]+", sentence)) for sentence in sentences]
        if len(lengths) >= 8 and (max(lengths) - min(lengths)) < 9:
            issues.append("monotone sentence rhythm")

        # Log repeated substantial quoted dialogue across different scene paragraphs.
        # This is deliberately advisory: repeated lines may be a purposeful callback,
        # so never delete dialogue or trigger an extra model call from this diagnostic.
        paragraphs = [part for part in re.split(r"\n\s*\n+", text) if part.strip()]
        quote_pattern = re.compile(
            r'"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’|(?<!\w)\'([^\'\n]+)\'(?!\w)',
            flags=re.UNICODE,
        )
        quote_scenes: dict[str, set[int]] = {}
        for scene_index, paragraph in enumerate(paragraphs):
            for match in quote_pattern.finditer(paragraph):
                quoted = next((value for value in match.groups() if value is not None), "")
                normalized = re.sub(r"[^a-z0-9]+", " ", quoted.casefold()).strip()
                if len(normalized.split()) < 5:
                    continue
                quote_scenes.setdefault(normalized, set()).add(scene_index)
        if any(len(scene_indexes) > 1 for scene_indexes in quote_scenes.values()):
            issues.append("substantial quoted dialogue repeats across scenes")

        return issues

    class _BlueprintRejected(RuntimeError):
        """A returned Architect plan failed a hard contract; retain the candidate for a targeted revision."""

        def __init__(self, message: str, blueprint: str = "") -> None:
            super().__init__(message)
            self.blueprint = str(blueprint or "")

    @staticmethod
    def _demote_non_embodied_systems(data: dict) -> tuple[dict, list[str]]:
        """Move disembodied AI/system voices out of physical cast and into operational opposition."""
        import copy

        candidate = copy.deepcopy(data)
        cast = [item for item in (candidate.get("cast") or []) if isinstance(item, dict)]
        scenes = candidate.get("scenes") if isinstance(candidate.get("scenes"), list) else []
        demoted: list[str] = []
        keep: list[dict] = []
        system_pattern = re.compile(
            r"\b(?:vault|station|ship|facility|security|control|terminal|shipboard)\s+"
            r"(?:AI|system|computer|voice|intelligence|interface)\b|"
            r"\b(?:automated system|operating system|system voice|robotic voice|"
            r"intercom system|terminal interface|control interface|station interface)\b",
            re.I,
        )
        embodiment_pattern = re.compile(
            r"\b(?:visible (?:robot|android|body|avatar|hologram)|physical (?:robot|chassis|body)|"
            r"robot(?:ic)? body|android body|embodied robot|hologram(?:matic)? (?:figure|avatar|body)|"
            r"projected avatar|avatar (?:appears|materiali[sz]es|stands|walks|moves)|"
            r"walks? on (?:its|two) (?:legs|feet)|physical embodiment)\b", re.I,
        )
        for member in cast:
            name = str(member.get("name", "") or "").strip()
            role = str(member.get("role", "") or "")
            voice = str(member.get("voice", "") or "")
            aliases = [str(value).strip() for value in (member.get("aliases") or []) if str(value).strip()]
            identity_text = " ".join([name, role, voice, *aliases])
            system_labeled = bool(
                system_pattern.search(name)
                or any(system_pattern.search(alias) for alias in aliases)
                or (name.casefold() in {"ai", "the ai", "system", "station system"}
                    and re.search(r"\b(?:voice|computer|interface|security|automated|station|vault)\b", identity_text, re.I))
                or re.search(r"\b(?:voice-only|disembodied|non-character)\s+(?:ai|system|computer|interface)\b", role, re.I)
            )
            if not system_labeled:
                keep.append(member)
                continue
            # A system is physical cast only if THIS identity has an explicit embodiment,
            # not merely because another robot/avatar appears somewhere in the film.
            identity_surfaces = [value for value in [name, *aliases] if value]
            identity_event_contexts = []
            for scene in scenes:
                if not isinstance(scene, dict):
                    continue
                event = str(scene.get("event", "") or "")
                for surface in identity_surfaces:
                    for match in re.finditer(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", event, re.I):
                        identity_event_contexts.append(event[max(0, match.start()-100):min(len(event), match.end()+160)])
            explicit_embodiment = bool(
                embodiment_pattern.search(identity_text)
                or any(embodiment_pattern.search(context) for context in identity_event_contexts)
            )
            if explicit_embodiment:
                keep.append(member)
                continue

            demoted.append(name or "unnamed system voice")
            hidden_names = {value.casefold() for value in [name, *aliases] if value}
            for state in ([candidate.get("opening")] + scenes):
                if not isinstance(state, dict):
                    continue
                for key in ("present", "entry_present", "on_screen_present", "exit_present"):
                    values = state.get(key)
                    if isinstance(values, list):
                        state[key] = [
                            value for value in values
                            if str(value).strip().casefold() not in hidden_names
                        ]
                    elif values and str(values).strip().casefold() in hidden_names:
                        state[key] = []
        candidate["cast"] = keep
        if demoted:
            opposition = str(candidate.get("opposition", "") or "").strip().rstrip(".;")
            for name in demoted:
                voice_note = (
                    f"{name}: non-character station/system voice; clipped synthetic/robotic audio through speakers, "
                    "intercom or terminal; operational pressure via access, locks, sensors or power; no physical body "
                    "or visual identity."
                )
                if name.casefold() not in opposition.casefold() or "non-character automated system voice" not in opposition.casefold():
                    opposition = (opposition + "; " + voice_note).strip(" ;")
            candidate["opposition"] = opposition
        return candidate, demoted

    @staticmethod
    def _prepare_blueprint_json_data(raw: str):
        data = parse_blueprint_json(raw)
        if data is None:
            return None
        data, demoted = QwenDirector._demote_non_embodied_systems(data)
        if demoted:
            print(f"[QWEN] story_architecture non_embodied_systems_demoted={demoted}", flush=True)
        return data

    @staticmethod
    def _blueprint_json_to_text(raw: str) -> str:
        """Schema-constrained JSON plan -> deterministic physical-cast text blueprint."""
        data = QwenDirector._prepare_blueprint_json_data(raw)
        if data is None:
            return str(raw or "")
        dropped: list[str] = []
        text = render_blueprint_text(data, DIRECTOR_STORY_SCENES, dropped)
        if dropped:
            print(f"[QWEN] story_architecture cast_not_on_screen_removed={dropped}", flush=True)
        return text

    @staticmethod
    def _story_blueprint_revision_context(blueprint: str, problems: list[str]) -> str:
        """Give Qwen the complete rejected plan so one revision can patch it without story drift."""
        original = str(blueprint or "").strip()
        fields, beats, cast_line = _fields_and_beats(original)
        if not beats or not cast_line:
            return ""
        affected: set[int] = set()
        field_notes: list[str] = []
        for problem in problems:
            patterns = (
                (r"scene\s+(\d+)\s+changes its physical location", "EVENT and EXIT_LOCATION"),
                (r"scene\s+(\d+)\s+(?:key-)?object state change", "EVENT and EXIT_OBJECTS"),
                (r"scene\s+(\d+)\s+has no NEXT_CAUSE handoff", "NEXT_CAUSE"),
                (r"scene\s+(\d+)\s+mid-scene (?:entry|exit)", "EVENT and boundary presence"),
                (r"scene\s+(\d+)\s+death of", "EVENT and EXIT_PRESENT"),
                (r"scene\s+(\d+)\s+repeats the preceding scene beat", "PURPOSE and EVENT"),
            )
            for pattern, label in patterns:
                match = re.search(pattern, problem, re.I)
                if match:
                    number = int(match.group(1))
                    if 1 <= number <= DIRECTOR_STORY_SCENES:
                        affected.add(number)
                        field_notes.append(f"S{number:02d}: repair only {label}")
            handoff = re.search(r"scene\s+(\d+)\s+event is not anchored to the previous scene's NEXT_CAUSE", problem, re.I)
            if handoff:
                number = int(handoff.group(1))
                if 1 <= number <= DIRECTOR_STORY_SCENES:
                    affected.add(number)
                    affected.add(max(1, number - 1))
                    field_notes.append(f"S{number - 1:02d}/S{number:02d}: repair the causal handoff")

        map_scenes: set[int] = set()
        if any("SETUP_PAYOFF_MAP" in problem for problem in problems):
            map_scenes.update(int(value) for value in re.findall(r"PLANT\s+Scene\s+(\d+)", fields.get("SETUP_PAYOFF_MAP", ""), re.I))
            map_scenes.update(int(value) for value in re.findall(r"PAYOFF\s+Scene\s+(\d+)", fields.get("SETUP_PAYOFF_MAP", ""), re.I))
            affected.update(n for n in map_scenes if 1 <= n <= DIRECTOR_STORY_SCENES)
            field_notes.append("SETUP_PAYOFF_MAP and the EVENT fields of its exact plant/payoff scenes")

        notes = "\n".join(dict.fromkeys(field_notes)) or "Only the exact validator findings listed in the revision request."
        return (
            "PREVIOUS PLAN — IMMUTABLE BASE. This is the complete rejected blueprint, not a suggestion.\n"
            "IDENTITY LOCK: copy the CAST line exactly, including every canonical name, kind, role, wants, pressure, "
            "voice, aliases and fate. Do not add, remove, rename, retype or reinterpret any cast member.\n"
            "PLOT LOCK: copy every global plot field exactly, except SETUP_PAYOFF_MAP only when a setup/payoff finding "
            "requires correcting the map. Preserve the original premise, story engine, reversal, climax choice and resolution.\n"
            "SCENE LOCK: keep every scene and every field unchanged unless it is explicitly listed below as affected. "
            "Do not move the climax, renumber scenes, merge scenes, or repeat a preceding EVENT.\n"
            "AFFECTED SCENES / ALLOWED PATCH SCOPE:\n" + notes + "\n\n"
            "FULL ORIGINAL BLUEPRINT (copy all unlisted lines/values verbatim; each scene's entry state equals the "
            "previous scene's exit state and is omitted):\n" + _strip_redundant_entry_fields(original)
        )

    @staticmethod
    def _merge_story_blueprint_revision(
        original_blueprint: str,
        revised_blueprint: str,
        problems: list[str],
        advisory_findings: list[str] | None = None,
    ) -> str:
        """Merge only validator-scoped corrections; preserve cast, plot frame and untouched scenes."""
        original = str(original_blueprint or "").strip()
        revised = str(revised_blueprint or "").strip()
        old_fields, old_beats, old_cast = _fields_and_beats(original)
        new_fields, new_beats, new_cast = _fields_and_beats(revised)
        expected = int(DIRECTOR_STORY_SCENES)
        required = set(range(1, expected + 1))
        if not old_cast or not new_cast or set(old_beats) != required or set(new_beats) != required:
            raise RuntimeError("Cannot safely merge Architect revision: original/revised blueprint structure is incomplete.")

        candidate_state_errors = validate_blueprint_state_contract(revised, expected)
        old_states = {n: parse_scene_state(old_beats[n]) for n in required}
        new_states = {n: parse_scene_state(new_beats[n]) for n in required}
        original_cast_entries = parse_cast(original)

        def normalize_event(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()

        def boundary_pair_matches(left: str, right: str) -> bool:
            """Only import a revised exit state when the candidate's next entry inherits it exactly."""
            return normalize_event(left) == normalize_event(right)

        def candidate_boundary_is_safe(scene_number: int, exit_key: str, next_entry_key: str) -> bool:
            if scene_number >= expected:
                return True
            return boundary_pair_matches(
                new_states[scene_number].get(exit_key, ""),
                new_states[scene_number + 1].get(next_entry_key, ""),
            )

        # Never import a revision event that duplicates its preceding scene, even when
        # the candidate happens to satisfy a different field-level validator.
        repeated_candidate_scenes = {
            n for n in range(2, expected + 1)
            if normalize_event(new_states[n].get("EVENT", ""))
            and normalize_event(new_states[n].get("EVENT", "")) == normalize_event(new_states[n - 1].get("EVENT", ""))
        }
        patched_fields = {key: value for key, value in old_fields.items()}
        patched_states = {n: dict(state) for n, state in old_states.items()}

        def candidate_has(pattern: str) -> bool:
            return any(re.search(pattern, item, re.I) for item in candidate_state_errors)

        # A changed payoff map is accepted only when every pair in the revised map is grounded
        # by the revised plant/payoff EVENTs. The cast and all other plot fields remain locked.
        has_map_problem = any("SETUP_PAYOFF_MAP" in item for item in problems)
        if has_map_problem:
            candidate_map_errors = [item for item in candidate_state_errors if "SETUP_PAYOFF_MAP" in item]
            pair_text = new_fields.get("SETUP_PAYOFF_MAP", "")
            map_scenes = set(int(x) for x in re.findall(r"(?:PLANT|PAYOFF)\s+Scene\s+(\d+)", pair_text, re.I))
            if pair_text and not candidate_map_errors and not (map_scenes & repeated_candidate_scenes):
                patched_fields["SETUP_PAYOFF_MAP"] = pair_text
                for number in map_scenes:
                    if number in required:
                        patched_states[number]["EVENT"] = new_states[number].get("EVENT", patched_states[number].get("EVENT", ""))

        for problem in problems:
            location = re.search(r"scene\s+(\d+)\s+changes its physical location", problem, re.I)
            if location:
                n = int(location.group(1))
                if (
                    n in required
                    and n not in repeated_candidate_scenes
                    and not candidate_has(rf"scene\s+{n:02d}\s+changes its physical location")
                    and boundary_pair_matches(new_states[n].get("ENTRY_LOCATION", ""), old_states[n].get("ENTRY_LOCATION", ""))
                    and candidate_boundary_is_safe(n, "EXIT_LOCATION", "ENTRY_LOCATION")
                    and (
                        n >= expected
                        or _scene_local_transition_is_explained(
                            new_states[n + 1].get("ENTRY_LOCATION", ""),
                            old_states[n + 1].get("EXIT_LOCATION", ""),
                            old_states[n + 1].get("EVENT", ""),
                            original_cast_entries,
                        )
                    )
                ):
                    patched_states[n]["EVENT"] = new_states[n].get("EVENT", patched_states[n].get("EVENT", ""))
                    patched_states[n]["EXIT_LOCATION"] = new_states[n].get("EXIT_LOCATION", patched_states[n].get("EXIT_LOCATION", ""))
                    if n < expected:
                        patched_states[n + 1]["ENTRY_LOCATION"] = new_states[n + 1].get("ENTRY_LOCATION", patched_states[n + 1].get("ENTRY_LOCATION", ""))

            obj = re.search(r"scene\s+(\d+)\s+(?:key-)?object state change", problem, re.I)
            if obj:
                n = int(obj.group(1))
                next_object_boundary_safe = candidate_boundary_is_safe(n, "EXIT_OBJECTS", "ENTRY_OBJECTS")
                next_object_boundary_clean = n >= expected or not candidate_has(
                    rf"scene\s+{n + 1:02d}\s+(?:object inventory drops|object inventory introduces|object state change|key-object state change)"
                )
                if (
                    n in required
                    and n not in repeated_candidate_scenes
                    and not candidate_has(rf"scene\s+{n:02d}\s+key-object state change|scene\s+{n:02d}\s+object state change")
                    and boundary_pair_matches(new_states[n].get("ENTRY_OBJECTS", ""), old_states[n].get("ENTRY_OBJECTS", ""))
                    and next_object_boundary_safe
                    and next_object_boundary_clean
                    and (
                        n >= expected
                        or boundary_pair_matches(new_states[n + 1].get("ENTRY_OBJECTS", ""), old_states[n + 1].get("EXIT_OBJECTS", ""))
                        or boundary_pair_matches(new_states[n + 1].get("ENTRY_OBJECTS", ""), old_states[n + 1].get("ENTRY_OBJECTS", ""))
                    )
                ):
                    patched_states[n]["EVENT"] = new_states[n].get("EVENT", patched_states[n].get("EVENT", ""))
                    patched_states[n]["EXIT_OBJECTS"] = new_states[n].get("EXIT_OBJECTS", patched_states[n].get("EXIT_OBJECTS", ""))
                    if n < expected:
                        patched_states[n + 1]["ENTRY_OBJECTS"] = new_states[n + 1].get("ENTRY_OBJECTS", patched_states[n + 1].get("ENTRY_OBJECTS", ""))

            handoff = re.search(r"scene\s+(\d+)\s+has no NEXT_CAUSE handoff", problem, re.I)
            if handoff:
                n = int(handoff.group(1))
                if n in required and new_states[n].get("NEXT_CAUSE", "").strip().casefold() not in {"", "none", "n/a", "resolved", "complete"}:
                    patched_states[n]["NEXT_CAUSE"] = new_states[n]["NEXT_CAUSE"]

            transition = re.search(
                r"""scene\s+(\d+)\s+mid-scene (entry|exit) for ['"]([^'"]+)['"] has no character-specific EVENT anchor""",
                problem, re.I,
            )
            if transition:
                n = int(transition.group(1))
                if n in required and n not in repeated_candidate_scenes and not candidate_has(rf"scene\s+{n:02d}\s+mid-scene"):
                    patched_states[n]["EVENT"] = new_states[n].get("EVENT", patched_states[n].get("EVENT", ""))
                    patched_states[n]["ON_SCREEN_PRESENT"] = new_states[n].get("ON_SCREEN_PRESENT", patched_states[n].get("ON_SCREEN_PRESENT", ""))
                    if candidate_boundary_is_safe(n, "EXIT_PRESENT", "ENTRY_PRESENT"):
                        patched_states[n]["EXIT_PRESENT"] = new_states[n].get("EXIT_PRESENT", patched_states[n].get("EXIT_PRESENT", ""))
                        if n < expected:
                            patched_states[n + 1]["ENTRY_PRESENT"] = new_states[n + 1].get("ENTRY_PRESENT", patched_states[n + 1].get("ENTRY_PRESENT", ""))
                    if transition.group(2).casefold() == "entry" and n > 1 and candidate_boundary_is_safe(n - 1, "EXIT_PRESENT", "ENTRY_PRESENT"):
                        patched_states[n - 1]["EXIT_PRESENT"] = new_states[n - 1].get("EXIT_PRESENT", patched_states[n - 1].get("EXIT_PRESENT", ""))
                        patched_states[n]["ENTRY_PRESENT"] = new_states[n].get("ENTRY_PRESENT", patched_states[n].get("ENTRY_PRESENT", ""))

            death = re.search(r"scene\s+(\d+)\s+death of", problem, re.I)
            if death:
                n = int(death.group(1))
                if n in required and n not in repeated_candidate_scenes and not candidate_has(rf"scene\s+{n:02d}\s+death of"):
                    patched_states[n]["EVENT"] = new_states[n].get("EVENT", patched_states[n].get("EVENT", ""))
                    if candidate_boundary_is_safe(n, "EXIT_PRESENT", "ENTRY_PRESENT"):
                        patched_states[n]["EXIT_PRESENT"] = new_states[n].get("EXIT_PRESENT", patched_states[n].get("EXIT_PRESENT", ""))
                        if n < expected:
                            patched_states[n + 1]["ENTRY_PRESENT"] = new_states[n + 1].get("ENTRY_PRESENT", patched_states[n + 1].get("ENTRY_PRESENT", ""))

            repeat = re.search(r"scene\s+(\d+)\s+repeats the preceding scene beat", problem, re.I)
            if repeat:
                n = int(repeat.group(1))
                new_event = normalize_event(new_states[n].get("EVENT", ""))
                prior_event = normalize_event(new_states[n - 1].get("EVENT", "")) if n > 1 else ""
                if n in required and n not in repeated_candidate_scenes and new_event and new_event != prior_event:
                    # Only replace the event/purpose; do not import a regenerated ending or identity.
                    patched_states[n]["EVENT"] = new_states[n].get("EVENT", old_states[n].get("EVENT", ""))
                    patched_states[n]["PURPOSE"] = new_states[n].get("PURPOSE", old_states[n].get("PURPOSE", ""))

        # Causal mismatch is wording-sensitive. Accept a revised cause/event pair only if the
        # candidate no longer produces the advisory finding for that exact transition.
        for item in advisory_findings or []:
            handoff = re.search(r"scene\s+(\d+)\s+event is not anchored to the previous scene's NEXT_CAUSE", item, re.I)
            if not handoff:
                continue
            n = int(handoff.group(1))
            if 1 <= n <= expected and n not in repeated_candidate_scenes and not any(
                re.search(rf"scene\s+{n:02d}\s+event is not anchored to the previous scene's NEXT_CAUSE", warning, re.I)
                for warning in candidate_state_errors
            ):
                patched_states[n]["EVENT"] = new_states[n].get("EVENT", patched_states[n].get("EVENT", ""))
                if n > 1:
                    patched_states[n - 1]["NEXT_CAUSE"] = new_states[n - 1].get("NEXT_CAUSE", patched_states[n - 1].get("NEXT_CAUSE", ""))

        # Emit the original CAST and global fields, with only explicitly approved field patches.
        field_order = list(old_fields)
        lines = [old_cast]
        for key in field_order:
            lines.append(f"{key}: {patched_fields.get(key, old_fields[key])}")
        scene_order = (
            "PURPOSE", "ENTRY_LOCATION", "ENTRY_PRESENT", "ON_SCREEN_PRESENT", "ENTRY_KNOWS", "ENTRY_OBJECTS",
            "EVENT", "EXIT_LOCATION", "EXIT_PRESENT", "EXIT_KNOWS", "EXIT_OBJECTS", "NEXT_CAUSE",
        )
        for number in range(1, expected + 1):
            state = patched_states[number]
            parts = [f"{key}={state.get(key, 'none') or 'none'}" for key in scene_order]
            lines.append(f"SCENE {number:02d}: " + "; ".join(parts))
        merged = "\n".join(lines)
        # Reconcile on-screen scene ranges without changing canonical identities/metadata.
        return reconcile_cast_scenes(merged, expected)

    @staticmethod
    def _revision_feedback(
        problems: list[str],
        subject: str,
        *,
        previous_plan_context: str = "",
        advisory_findings: list[str] | None = None,
    ) -> str:
        """Build a compact, actionable revision note without starving JSON completion tokens."""
        cleaned: list[str] = []
        for item in problems:
            value = re.sub(r"\s+", " ", str(item or "")).strip()
            value = re.sub(r"^(?:AI|Expand) Story generation failed validation:\s*", "", value)
            for part in re.split(r"\s+\|\s+", value):
                if part and part not in cleaned:
                    cleaned.append(part[:240])
        if not cleaned:
            return ""

        # Condense repetitive validator messages by contract. The exact affected scenes and
        # transitions remain visible, but the revision context supplies the original events.
        map_pairs: set[tuple[int, int]] = set()
        payoff_scenes: set[int] = set()
        location_details: list[str] = []
        object_scenes: set[int] = set()
        handoff_scenes: set[int] = set()
        other_findings: list[str] = []
        for problem in cleaned:
            link = re.search(
                r"payoff scene\s+(\d+)\s+does not (?:explicitly refer back to the planted evidence from scene|show a named character acting on the distinctive planted evidence from scene)\s+(\d+)",
                problem, re.I,
            )
            if link:
                payoff_scene, plant_scene = map(int, link.groups())
                map_pairs.add((plant_scene, payoff_scene))
                continue
            payoff = re.search(r"SETUP_PAYOFF_MAP payoff in scene (\d+)", problem, re.I)
            if payoff:
                payoff_scenes.add(int(payoff.group(1)))
                continue
            plant = re.search(r"SETUP_PAYOFF_MAP plant in scene (\d+)", problem, re.I)
            if plant:
                other_findings.append(f"plant in Scene {int(plant.group(1)):02d} is not grounded in its EVENT")
                continue
            location = re.search(
                r"scene (\d+) changes its physical location without an explicit transition \('([^']*)' to '([^']*)'\)",
                problem, re.I,
            )
            if location:
                number, origin, destination = location.groups()
                short = lambda value: value.rsplit(",", 1)[-1].strip()
                location_details.append(f"S{int(number):02d} {short(origin)} -> {short(destination)}")
                continue
            obj = re.search(r"scene (\d+) (?:key-)?object state change", problem, re.I)
            if obj:
                object_scenes.add(int(obj.group(1)))
                continue
            handoff = re.search(r"scene\s+(\d+)\s+has no NEXT_CAUSE handoff", problem, re.I)
            if handoff:
                handoff_scenes.add(int(handoff.group(1)))
                continue
            if "SETUP_PAYOFF_MAP" in problem:
                other_findings.append(problem)
            else:
                other_findings.append(problem)

        finding_lines = []
        if map_pairs or payoff_scenes:
            pairs = ", ".join(f"S{plant:02d}->S{payoff:02d}" for plant, payoff in sorted(map_pairs))
            payoff_text = ", ".join(f"S{number:02d}" for number in sorted(payoff_scenes))
            detail = f"; also ungrounded payoff event(s): {payoff_text}" if payoff_text else ""
            finding_lines.append("SETUP/PAYOFF: " + (pairs or "review the listed map pair(s)") + detail)
        if location_details:
            finding_lines.append("LOCATION TRANSITIONS: " + "; ".join(location_details))
        if object_scenes:
            finding_lines.append("OBJECT INVENTORY/ACTION mismatch: " + ", ".join(f"S{n:02d}" for n in sorted(object_scenes)))
        if handoff_scenes:
            finding_lines.append("Missing non-final NEXT_CAUSE: " + ", ".join(f"S{n:02d}" for n in sorted(handoff_scenes)))
        finding_lines.extend(other_findings[:4])
        feedback = (
            f"\n\nREVISION: the previous {subject} failed these hard checks:\n"
            + "\n".join(f"- {item}" for item in finding_lines[:10])
        )

        transitions: dict[tuple[str, str], set[str]] = {}
        for problem in cleaned:
            match = re.search(
                r"scene\s+(\d+)\s+mid-scene\s+(entry|exit)\s+for\s+['\"]([^'\"]+)['\"]\s+has no character-specific EVENT anchor",
                problem, re.I,
            )
            if match:
                scene, transition, character = match.groups()
                transitions.setdefault((scene, character), set()).add(transition.casefold())
        if transitions:
            feedback += "\n\nMANDATORY PRESENCE-LEDGER REPAIR (do this before finalizing the revised JSON):"
            for (scene, character), missing in sorted(transitions.items()):
                actions = []
                if "entry" in missing:
                    previous_scene = int(scene) - 1
                    boundary_target = (
                        f"Scene {previous_scene:02d} exit_present (the source of this scene's ENTRY_PRESENT)"
                        if previous_scene >= 1 else "the opening-state present list"
                    )
                    actions.append(
                        f"For {character} at the opening instant of Scene {int(scene):02d}, either include them in "
                        f"{boundary_target} if physically present at the start, OR keep them absent there and make "
                        "the current scene's EVENT explicitly name them performing their physical entrance/joining. "
                        "Do not invent an ENTRY_PRESENT JSON field; entry state is inherited from the previous scene."
                    )
                if "exit" in missing:
                    actions.append(
                        f"For {character} at the final instant of Scene {int(scene):02d}, either include them in "
                        "this scene's exit_present if physically present at the end, OR keep them absent there and "
                        "make this scene's EVENT explicitly name them performing their physical departure/withdrawal."
                    )
                if {"entry", "exit"}.issubset(missing):
                    actions.append(
                        "Because both transitions failed, if the character truly appears only mid-scene, EVENT must "
                        "name the exact canonical character and depict BOTH arrival and later departure; otherwise "
                        "correct the prior scene's exit_present and/or this scene's exit_present to show where the "
                        "character is actually present at the boundaries."
                    )
                feedback += "\n- " + " ".join(actions)
            feedback += (
                "\nDo not remove a valid CAST member or their planned scene merely to silence this error. "
                "Reconcile ENTRY_PRESENT, ON_SCREEN_PRESENT, EXIT_PRESENT, and EVENT for each affected person."
            )

        repairs = []
        map_problems = [item for item in cleaned if "SETUP_PAYOFF_MAP" in item]
        if map_problems:
            if any(" plant in scene " in item for item in map_problems):
                repairs.append(
                    "SETUP/PAYOFF PLANT: the named evidence/object/rule must visibly appear in that plant scene's EVENT; otherwise correct the map or add the actual planting action."
                )
            if any(" payoff in scene " in item for item in map_problems):
                repairs.append(
                    "SETUP/PAYOFF PAYOFF: the mapped payoff scene's EVENT must perform the listed action and reuse the same distinctive planted evidence; move the map entry if it happens elsewhere."
                )
            if map_pairs or any("does not explicitly refer back" in item for item in map_problems):
                repairs.append(
                    "SETUP/PAYOFF LINK: repeat the plant's concrete noun/feature in the payoff EVENT and show how it changes the plan."
                )
        if location_details:
            repairs.append(
                "LOCATION CONTINUITY: name a canonical character physically reaching the destination in EVENT; otherwise keep EXIT_LOCATION at ENTRY_LOCATION."
            )
        if object_scenes:
            repairs.append(
                "OBJECT STATE: name the exact object and completed physical action in EVENT; requirements are not completed states, and unchanged objects must carry forward."
            )
        if handoff_scenes:
            repairs.append(
                f"NEXT_CAUSE: each listed non-final scene needs a concrete cause that makes the following EVENT necessary; only Scene {DIRECTOR_STORY_SCENES:02d} may end with none."
            )
        if repairs:
            feedback += "\nMANDATORY REPAIRS: " + " ".join(repairs)

        advisory_scenes = sorted({
            int(match.group(1))
            for item in (advisory_findings or [])
            if (match := re.search(r"scene (\d+) event is not anchored to the previous scene's NEXT_CAUSE", item, re.I))
        })
        if advisory_scenes:
            feedback += "\nADVISORY handoffs to review: " + ", ".join(f"S{n:02d}" for n in advisory_scenes) + ". Each next EVENT should enact the previous NEXT_CAUSE."

        if previous_plan_context:
            feedback += "\n\n" + previous_plan_context
            feedback += (
                "\nREVISION OUTPUT RULE: return the complete required JSON object, but copy the locked CAST and all "
                "unaffected values exactly. Change only the named fields in the affected scenes. Do not change a "
                "character's kind/role/identity, do not delete a cast member, do not renumber/reorder scenes, and do "
                "not move the climax earlier. The application will preserve unapproved fields from the original plan."
            )
        feedback += f"\nReturn the complete revised {subject} in the required JSON schema only."
        return feedback

    _PATCH_SCENE_FIELDS = ("purpose", "event", "exit_location", "on_screen_present", "exit_present", "exit_knows", "exit_objects", "next_cause")

    @staticmethod
    def _patch_affected_scenes(problems: list[str], data: dict) -> list[int]:
        total = int(DIRECTOR_STORY_SCENES)
        affected: set[int] = set()
        for problem in problems:
            for value in re.findall(r"\bscenes?\s+0*(\d+)", str(problem), re.I):
                affected.add(int(value))
            for value in re.findall(r"\bS0*(\d+)\b", str(problem)):
                affected.add(int(value))
            # Only a causal-handoff finding needs the preceding scene patched as well.
            # Object-state findings also contain the word "anchored" but must not expand
            # their scope to the previous scene (e.g. a Scene 09 radiation-badge defect
            # must not pull Scene 08 into the repair request).
            if re.search(
                r"event is not anchored to the previous scene(?:'s|s)? NEXT_CAUSE|"
                r"anchored to the previous scene(?:'s|s)? NEXT_CAUSE",
                str(problem), re.I,
            ):
                for value in re.findall(r"\bscenes?\s+0*(\d+)", str(problem), re.I):
                    affected.add(max(1, int(value) - 1))
        for pair in data.get("setup_payoff_map") or []:
            if any("SETUP_PAYOFF_MAP" in str(p) for p in problems) and isinstance(pair, dict):
                for key in ("plant_scene", "payoff_scene"):
                    try:
                        affected.add(int(pair.get(key)))
                    except (TypeError, ValueError):
                        pass
        return sorted(n for n in affected if 1 <= n <= total)

    @staticmethod
    def _patch_affected_plot_fields(problems: list[str]) -> list[str]:
        """Select only global fields explicitly reported as missing or underdeveloped.

        A contract finding can mention CLIMAX_CHOICE while describing a Scene 10 EVENT
        defect. That does not mean the global choice field itself should be rewritten.
        CONTINUITY_LEDGER is application-derived and is never sent back to Qwen.
        """
        mapping = (
            ("LOGLINE", "logline"), ("PROTAGONIST_GOAL", "protagonist_goal"),
            ("OPPOSITION", "opposition"), ("PRESSURE", "pressure"),
            ("STORY_ENGINE", "story_engine"), ("REVERSAL", "reversal"),
            ("CLIMAX_CHOICE", "climax_choice"), ("RESOLUTION", "resolution"),
            ("RELATIONSHIPS", "relationships"), ("NAMED_ENTITIES", "named_entities"),
            ("KEY_OBJECTS", "key_objects"),
        )
        requested: set[str] = set()
        for problem in (str(value or "") for value in problems):
            upper = problem.upper()
            # Normalizer findings name one field directly.
            match = re.search(
                r"\bSTORY ARCHITECT FIELD\s+(LOGLINE|PROTAGONIST_GOAL|OPPOSITION|PRESSURE|"
                r"STORY_ENGINE|REVERSAL|CLIMAX_CHOICE|RESOLUTION|RELATIONSHIPS|NAMED_ENTITIES|KEY_OBJECTS)\b"
                r".{0,100}\b(?:UNDERDEVELOPED|MISSING|INVALID|TOO SHORT)\b",
                upper,
            )
            if match:
                requested.add(match.group(1))
            # Contract validators report genuinely absent global fields as a named list.
            for prefix in ("MISSING PLOT ARCHITECTURE FIELDS:", "MISSING STRUCTURED PLOT/CONTINUITY FIELDS:"):
                position = upper.find(prefix)
                if position >= 0:
                    tail = upper[position + len(prefix):].split(".", 1)[0]
                    for label, _key in mapping:
                        if re.search(rf"\b{re.escape(label)}\b", tail):
                            requested.add(label)
            # Older normalizer wording: FIELD is underdeveloped (...).
            for label, _key in mapping:
                if re.search(rf"\b{re.escape(label)}\s+IS\s+(?:UNDERDEVELOPED|MISSING|INVALID|TOO SHORT)\b", upper):
                    requested.add(label)
            # A survivor-fate finding means the climax/ending currently imply death despite
            # CAST saying the character survives. CAST is authoritative; repair both plot fields
            # in this same bounded Architect request instead of leaving contradictory fatal wording.
            if "SURVIVOR FATE IS UNRESOLVED" in upper:
                requested.update({"CLIMAX_CHOICE", "RESOLUTION"})
        return [key for label, key in mapping if label in requested]

    @staticmethod
    def _patch_response_format(
        scene_numbers: list[int],
        plot_fields: list[str] | None = None,
        *,
        include_setup_payoff_map: bool = False,
        extra_scenes: int = 0,
    ) -> dict:
        """Build a strict schema for scene-only, field-only, or combined bounded repairs.

        ``extra_scenes`` lets a setup/payoff map repair also return up to that many scenes beyond the failing ones
        (a payoff that actually happens elsewhere). The application accepts an extra scene only when the returned
        map names it, and then only its EVENT.
        """
        text = {"type": "string", "minLength": 1}
        names = {"type": "array", "items": text}
        scene_properties = {
            "scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
            "purpose": {"type": "string", "minLength": 56}, "event": text, "exit_location": text,
            "on_screen_present": names, "exit_present": names,
            "exit_knows": text, "exit_objects": text,
            # Only the final scene may say "none"; every earlier scene needs a real handoff sentence.
            "next_cause": text if int(DIRECTOR_STORY_SCENES) in scene_numbers else {"type": "string", "minLength": 12},
        }
        scene_required = [
            "scene", "purpose", "event", "exit_location", "on_screen_present",
            "exit_present", "exit_knows", "exit_objects", "next_cause",
        ]
        extra_scenes = max(0, int(extra_scenes)) if scene_numbers else 0
        if scene_numbers:
            allowed_numbers = (
                list(range(1, int(DIRECTOR_STORY_SCENES) + 1)) if extra_scenes else list(scene_numbers)
            )
            scene_properties["scene"] = {"type": "integer", "enum": allowed_numbers}
        scene = {
            "type": "object", "properties": scene_properties, "required": scene_required,
            "additionalProperties": False,
        }
        properties = {
            # With no scene failures this must be exactly [], and its item schema remains valid JSON Schema
            # (never emit an invalid enum: []).
            "scenes": {
                "type": "array", "minItems": len(scene_numbers),
                "maxItems": min(int(DIRECTOR_STORY_SCENES), len(scene_numbers) + extra_scenes), "items": scene,
            },
        }
        required = ["scenes"]
        selected_plot_fields = list(plot_fields or [])
        if selected_plot_fields:
            properties["plot_fields"] = {
                "type": "object",
                "properties": {key: text for key in selected_plot_fields},
                "required": selected_plot_fields,
                "additionalProperties": False,
            }
            required.append("plot_fields")
        if include_setup_payoff_map:
            pair = {
                "type": "object",
                "properties": {
                    "plant_scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "plant": text,
                    "payoff_scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "payoff": text,
                },
                "required": ["plant_scene", "plant", "payoff_scene", "payoff"],
                "additionalProperties": False,
            }
            properties["setup_payoff_map"] = {"type": "array", "minItems": 1, "items": pair}
            required.append("setup_payoff_map")
        schema = {
            "type": "object", "properties": properties, "required": required,
            "additionalProperties": False,
        }
        return {"type": "json_schema", "json_schema": {"name": "story_scene_patch", "strict": True, "schema": schema}}

    @staticmethod
    def _acquired_key_object_from_finding(finding: str) -> str:
        """Extract a quoted object label without truncating possessive apostrophes."""
        match = re.search(
            r"acquires key object ['\"](?P<object>.*?)['\"]\s+in EVENT",
            str(finding or ""), re.I,
        )
        return str(match.group("object") or "").strip() if match else ""

    @staticmethod
    def _event_has_grounded_named_plant_action(detail: str, event: str, cast: list[dict]) -> bool:
        """Use the shared sentence-local actor/evidence contract for map relocation."""
        return _named_actor_plot_action_is_grounded(
            str(detail or ""), str(event or ""), cast, physical_only=True,
        )

    @staticmethod
    def _reconcile_explicit_key_object_inventories(data: dict) -> dict:
        """Deterministically reconcile inventory facts already explicit in scene events.

        - A declared key object acquired in EVENT is added to that scene's EXIT_OBJECTS.
        - A key object present in ENTRY_OBJECTS remains in EXIT_OBJECTS unless the same EVENT
          explicitly disposes of that object. This prevents model omission from silently erasing it.
        - A cast member listed by name in an inventory is never treated as a prop.

        This changes only the structured state ledger; it never rewrites EVENT prose or invents
        an acquisition/disposition that the event does not state.
        """
        from planner.story_blueprint_schema import resolve_scenes

        if not isinstance(data, dict):
            return data
        fields = data
        key_objects = str(fields.get("key_objects", "") or "")
        declared = _inventory_items(key_objects)
        cast = [
            {"name": str(member.get("name", "")), "aliases": list(member.get("aliases") or [])}
            for member in (data.get("cast") or [])
            if isinstance(member, dict) and str(member.get("name", "")).strip()
        ]
        authored_scenes = data.get("scenes") or []
        for index in range(len(authored_scenes)):
            # Re-resolve after every scene write. resolve_scenes derives a later scene's
            # entry_objects from the previous scene's exit_objects; holding one initial
            # snapshot here would hide deterministic additions/removals from all later
            # scenes and could make a restored key object disappear one scene later.
            resolved_scenes = resolve_scenes(data)
            scene = resolved_scenes[index]
            if not isinstance(scene, dict) or not isinstance(authored_scenes[index], dict):
                continue
            event = str(scene.get("event", "") or "")
            entry = _inventory_items(str(scene.get("entry_objects", "") or ""))
            exit_items = _inventory_items(str(scene.get("exit_objects", "") or ""))
            # People and bare place labels belong in presence/location fields, not object custody.
            exit_items = [
                item for item in exit_items
                if not _is_cast_identity_inventory_item(item, cast) and _object_identity_tokens(item)
            ]
            tracked_entry = _tracked_key_object_items(", ".join(entry), key_objects, cast)
            tracked_exit = _tracked_key_object_items(", ".join(exit_items), key_objects, cast)
            additions: list[str] = []
            for item in tracked_entry:
                if any(_same_inventory_object(item, existing) for existing in tracked_exit):
                    continue
                disposed = any(
                    bool(_OBJECT_DISPOSITION_RE.search(sentence))
                    and bool(_object_identity_tokens(item) & _stemmed_content_tokens(sentence))
                    for sentence in _event_sentences(event)
                )
                if not disposed:
                    additions.append(item)
                    tracked_exit.append(item)
            for label in declared:
                if not _event_acquires_key_object(label, event):
                    continue
                if any(_same_inventory_object(label, existing) for existing in exit_items + additions):
                    continue
                additions.append(label)
            for item in additions:
                if not any(_same_inventory_object(item, existing) for existing in exit_items):
                    exit_items.append(item)
            # Persist both additions and deterministic removals (e.g. a character accidentally
            # emitted in EXIT_OBJECTS as though they were a prop).
            authored_scenes[index]["exit_objects"] = ", ".join(exit_items) if exit_items else "none"
        return data

    def _patch_scenes_once(
        self,
        mode: str,
        user_input: str,
        base_data: dict,
        problems: list[str],
        *,
        source_character_names: list[str] | None = None,
        scope: list[int] | None = None,
        validate: bool = True,
    ):
        """One small Architect call: rewrite only the scenes in ``scope`` (or every failing scene), then splice them in.

        With ``validate=False`` the spliced plan data is returned and the caller validates once at the end.

        Asking the model to re-emit the whole 12-scene plan made it return an identical copy (the findings were
        ignored), so nothing was ever repaired. Here it receives only the failing scenes, must return new text for
        exactly those scenes, and the application splices them in. Cast, plot fields and untouched scenes are
        never re-emitted, so they cannot drift, and entry state is re-derived from each previous exit.
        """
        import copy
        from planner.qwen_director_runtime import DIRECTOR_VLLM_SEED
        from planner.story_blueprint_schema import resolve_scenes

        call_name = "ai_story_architecture_patch" if mode == AI_STORY_MODE else "expand_story_architecture_patch"
        total = int(DIRECTOR_STORY_SCENES)
        data = copy.deepcopy(base_data)
        scenes = resolve_scenes(data)
        if len(scenes) != total:
            raise RuntimeError("Cannot patch Architect plan: it does not contain every scene.")
        affected = sorted(set(scope)) if scope else self._patch_affected_scenes(problems, data)
        plot_fields = self._patch_affected_plot_fields(problems)
        map_needs_patch = any("SETUP_PAYOFF_MAP" in str(problem) for problem in problems)
        # If a named CAST survivor has an unresolved apparent sacrifice in Scene 10,
        # repair both aftermath scenes in the same single call so presence cannot silently vanish.
        survivor_repairs: dict[int, dict] = {}
        for problem in problems:
            match = re.search(r"survivor fate is unresolved for '([^']+)'", str(problem), re.I)
            if not match:
                continue
            wanted = match.group(1).strip().casefold()
            for member in data.get("cast") or []:
                if not isinstance(member, dict) or str(member.get("fate", "")).casefold() != "survives":
                    continue
                known_names = [str(member.get("name", ""))] + [str(alias) for alias in (member.get("aliases") or [])]
                if any(
                    wanted in known.casefold() or known.casefold() in wanted
                    for known in known_names if known.strip()
                ):
                    scene_number = next(
                        (int(v) for v in re.findall(r"\bscene\s+0*(\d+)\b", str(problem), re.I)),
                        0,
                    )
                    if 1 <= scene_number <= total:
                        survivor_repairs[scene_number] = member
                        if scene_number == 10:
                            affected = sorted(set(affected) | {11, 12})
                    break
        if not affected and not plot_fields and not map_needs_patch:
            raise RuntimeError(
                "Cannot patch Architect plan: findings identify neither a scene nor a supported global field: "
                + "; ".join(str(problem) for problem in problems[:4])
            )

        cleaned = []
        for item in problems:
            for part in re.split(r"\s+\|\s+", re.sub(r"\s+", " ", str(item or "")).strip()):
                if part and part not in cleaned:
                    cleaned.append(part[:260])
        dying: dict[int, list[str]] = {}
        for member in data.get("cast") or []:
            if isinstance(member, dict) and str(member.get("fate", "")).casefold() == "dies":
                try:
                    dying.setdefault(int(member.get("death_scene") or 0), []).append(str(member.get("name", "")))
                except (TypeError, ValueError):
                    pass
        cast_names = ", ".join(str(m.get("name", "")) for m in (data.get("cast") or []) if isinstance(m, dict))

        def as_text(value: object) -> str:
            if isinstance(value, (list, tuple)):
                return ", ".join(str(v) for v in value)
            return str(value or "")

        patch_cast = parse_cast(render_blueprint_text(data, total, []))

        def anchor_words(detail: str) -> list[str]:
            """Literal words of a plant/payoff text that the contract accepts as its distinctive anchors."""
            words: list[str] = []
            for word in re.findall(r"[A-Za-z][A-Za-z0-9'\-]{3,}", str(detail or "")):
                if word.casefold() not in {w.casefold() for w in words} and _distinctive_plot_tokens(word, patch_cast):
                    words.append(word)
            return sorted(words, key=len, reverse=True)[:8]

        def named_actor_in_sentence(sentence: str) -> bool:
            # Canonical names and registered aliases both count (e.g. "Elara" for "Dr. Elara Voss").
            return any(
                _name_is_present(sentence, member)
                for member in patch_cast if isinstance(member, dict)
            )

        def grounded_actor_action(detail: str, event: str) -> bool:
            return self._event_has_grounded_named_plant_action(detail, event, patch_cast)

        # A plant can move only to an intervening scene that already shows the exact evidence
        # and a named character physically handling it in the same local EVENT window.
        # A payoff scene is never moved automatically.
        grounded_candidates_by_pair: dict[tuple[int, int], list[int]] = {}
        if map_needs_patch:
            for pair in data.get("setup_payoff_map") or []:
                if not isinstance(pair, dict):
                    continue
                try:
                    plant_scene = int(pair.get("plant_scene"))
                    payoff_scene = int(pair.get("payoff_scene"))
                except (TypeError, ValueError):
                    continue
                # Relocation is only relevant when the mapped plant scene itself failed.
                # A payoff-only defect must not cause the code to search other scenes for
                # alternate plants or move a valid setup merely because related evidence
                # appears elsewhere in the story.
                plant_is_failed = any(
                    re.search(rf"SETUP_PAYOFF_MAP plant in scene\s+0*{plant_scene}\b", finding, re.I)
                    for finding in cleaned
                )
                if not plant_is_failed:
                    continue
                detail = str(pair.get("plant") or "")
                candidates = [
                    number for number, candidate in enumerate(scenes, 1)
                    if plant_scene < number < payoff_scene
                    and grounded_actor_action(detail, as_text(candidate.get("event")))
                ]
                if candidates:
                    grounded_candidates_by_pair[(plant_scene, payoff_scene)] = candidates
            non_map_scene_numbers = {
                int(value)
                for finding in cleaned if "SETUP_PAYOFF_MAP" not in finding
                for value in re.findall(r"\bscenes?\s+0*(\d+)", finding, re.I)
            }
            for (plant_scene, _payoff_scene), candidates in grounded_candidates_by_pair.items():
                if plant_scene not in non_map_scene_numbers:
                    affected = [number for number in affected if number != plant_scene]
                affected = sorted(set(affected) | set(candidates))

        def scene_notes(number: int, scene: dict) -> list[str]:
            notes: list[str] = []
            mentions = [
                c for c in cleaned
                if re.search(rf"\bscene\s+0*{number}\b", c, re.I) and "SETUP_PAYOFF_MAP" not in c
            ]
            for item in mentions:
                notes.append(f"  FIX: {item}")
                # Object labels may legitimately contain apostrophes ("Dr. Varen's
                # biometric key", "the station's emergency seal"). Anchor the closing
                # quote to the validator's "in EVENT" suffix instead of stopping at
                # the first apostrophe inside the object name.
                obj = self._acquired_key_object_from_finding(item)
                if obj:
                    notes.append(
                        f"  ACQUISITION/INVENTORY FIX: EVENT already shows this scene acquiring '{obj}'. "
                        f"Add '{obj}' to EXIT_OBJECTS in THIS same scene, preserve all other starting objects, "
                        "and let the next scene inherit it. Do not backdate it to an earlier scene."
                    )
            if any("changes its physical location" in c for c in mentions):
                destination = as_text(scene.get("exit_location"))
                actor = next(
                    (
                        str(member.get("name", "")).strip()
                        for member in patch_cast
                        if _name_is_present(as_text(scene.get("entry_present")), member)
                    ),
                    "the named protagonist",
                )
                notes.append(
                    f"  FIX HOW: EVENT must explicitly show {actor} physically entering/crossing to the exact destination "
                    f"'{destination}' in a complete movement sentence. Naming, locating or opening the destination is not movement. "
                    "If no actual movement occurs, set exit_location back to the entry location."
                )
            for item in mentions:
                survivor_match = re.search(r"survivor fate is unresolved for '([^']+)'", item, re.I)
                if survivor_match:
                    requested_name = survivor_match.group(1).strip()
                    member = next(
                        (
                            candidate for candidate in survivor_repairs.values()
                            if requested_name.casefold() in str(candidate.get("name", "")).casefold()
                            or any(requested_name.casefold() in str(alias).casefold() for alias in (candidate.get("aliases") or []))
                        ),
                        None,
                    )
                    if member:
                        canonical = str(member.get("name", requested_name))
                        notes.append(
                            f"  AUTHORITATIVE SURVIVOR FIX: CAST fate for {canonical} is 'survives' and CAST is immutable. "
                            "The EVENT must explicitly show this character alive after the climax action; do not state or imply "
                            "that they die, are dead, or pay with their life. Keep them physically in the activation chamber and "
                            "include them in exit_present. Rewrite exit_knows to remove any claim that they are dead and explicitly "
                            "record their survival. Keep the climax costly but nonfatal."
                        )
            if survivor_repairs and number > min(survivor_repairs):
                canonical = str(survivor_repairs[min(survivor_repairs)].get("name", "the survivor"))
                notes.append(
                    f"  SURVIVOR CONTINUITY: {canonical} survived the previous scene and remains physically present at "
                    "this location. Include them in on_screen_present and exit_present, give them a visible plot-relevant "
                    "action, and do not describe another character as alone. Keep exit_knows consistent with their survival."
                )
            entry_names = as_text(scene.get("entry_present"))
            for item in mentions:
                presence = re.search(r"mid-scene (entry|exit) for '([^']+)'", item)
                if presence:
                    kind, name = presence.groups()
                    if kind == "exit":
                        notes.append(
                            f"  FIX HOW: {name} is present at the start of this scene but missing from exit_present, so the "
                            f"event must contain a sentence in which {name} (by name) leaves, withdraws, is carried away or dies; "
                            f"or else keep {name} in exit_present."
                        )
                    else:
                        notes.append(
                            f"  FIX HOW: {name} is absent at the start of this scene (present at start: {entry_names}) but is in "
                            f"exit_present, so the event must contain a sentence in which {name} (by name) arrives or enters; "
                            f"or else remove {name} from exit_present."
                        )
                death = re.search(r"death of '([^']+)' is not anchored", item)
                if death:
                    notes.append(
                        f"  FIX HOW: the event must contain a sentence naming {death.group(1)} and showing the death "
                        f"(for example \"<cause> kills {death.group(1)}\" or \"{death.group(1)} dies ...\"); "
                        f"{death.group(1)} must not be in exit_present."
                    )
                anchor = re.search(r"key-object state change is not anchored to the named object and a physical action \('([^']+)'\)", item)
                if anchor:
                    obj = anchor.group(1)
                    start_items = _inventory_items(as_text(scene.get("entry_objects")))
                    end_items = _inventory_items(as_text(scene.get("exit_objects")))
                    if obj in start_items and obj not in end_items:
                        notes.append(
                            f"  FIX HOW: '{obj}' is in the objects at the start but missing from exit_objects. Put '{obj}' back "
                            "into exit_objects exactly as written and keep every other entry, unless the event names the object "
                            "and shows it being lost, destroyed, handed over or left behind."
                        )
                    elif obj in end_items and obj not in start_items:
                        notes.append(
                            f"  FIX HOW: '{obj}' appears in exit_objects but not at the start. Remove it from exit_objects, unless "
                            "the event names the object and shows it being found, taken or created."
                        )
                    else:
                        notes.append(
                            f"  FIX HOW: the state of '{obj}' changes between start and end. The event must name the object and "
                            "show the physical action that changes it; otherwise restore its starting state in exit_objects."
                        )
            for item in cleaned:
                handoff = re.search(
                    r"scene\s+0*(\d+)\s+event is not anchored to the previous scene(?:'s|s)? NEXT_CAUSE",
                    item, re.I,
                )
                if handoff:
                    target_scene = int(handoff.group(1))
                    if number == target_scene:
                        prior = (data.get("scenes") or [])[number - 2] if number > 1 else {}
                        cause = as_text(prior.get("next_cause")) if isinstance(prior, dict) else ""
                        notes.append(
                            f"  CAUSAL HANDOFF FIX: this scene's EVENT must begin by visibly enacting the previous scene's "
                            f"NEXT_CAUSE ({cause or 'the preceding consequence'}). Name the carried object/person/condition "
                            "and show the next physical decision or consequence; repeating the same topic is insufficient."
                        )
                    elif number == target_scene - 1:
                        following = (data.get("scenes") or [])[number] if number < total else {}
                        next_event = as_text(following.get("event")) if isinstance(following, dict) else ""
                        notes.append(
                            f"  CAUSAL HANDOFF FIX: write this scene's NEXT_CAUSE as the concrete consequence that forces "
                            f"Scene {target_scene:02d}'s next action. The following EVENT is: {next_event[:240] or 'not supplied'}"
                        )
            if any("has no NEXT_CAUSE handoff" in c for c in mentions):
                following = ""
                try:
                    nxt = (data.get("scenes") or [])[number]
                    following = as_text(nxt.get("purpose")) or as_text(nxt.get("event"))
                except (IndexError, TypeError, AttributeError):
                    pass
                notes.append(
                    "  FIX HOW: next_cause must be a full sentence (never 'none', 'resolved' or 'n/a' for this scene) stating "
                    "the concrete result of this scene that the next scene starts from"
                    + (f"; the next scene is about: {following}" if following else "") + "."
                )
            if any("PURPOSE is too vague" in c for c in mentions):
                words_now = len(word_tokens(as_text(scene.get("purpose"))))
                notes.append(
                    f"  FIX HOW: the purpose currently counts {words_now} words; write 10-14 words (anything under 7 is rejected; "
                    "models usually undercount, so aim long) naming the one concrete change this scene causes, as "
                    "'<Name> <verb> <object>, <consequence that changes the next scene>'."
                )
            for (old_plant, payoff_scene), candidates in grounded_candidates_by_pair.items():
                if number in candidates:
                    pair_detail = next(
                        (
                            str(pair.get("plant", "") or "")
                            for pair in (data.get("setup_payoff_map") or [])
                            if isinstance(pair, dict)
                            and int(pair.get("plant_scene", 0) or 0) == old_plant
                            and int(pair.get("payoff_scene", 0) or 0) == payoff_scene
                        ),
                        "the mapped evidence",
                    )
                    notes.append(
                        f"  GROUNDED PLANT RELOCATION: this scene is a verified existing plant for evidence "
                        f"currently mapped to scene {old_plant:02d}. The exact named character already physically "
                        f"handles/inspects it here: {pair_detail}. Move only plant_scene to {number}; keep payoff_scene "
                        f"{payoff_scene} unless the replacement map explicitly proves another later consequential action."
                    )
            for pair in data.get("setup_payoff_map") or []:
                if not isinstance(pair, dict):
                    continue
                try:
                    plant_scene, payoff_scene = int(pair.get("plant_scene")), int(pair.get("payoff_scene"))
                except (TypeError, ValueError):
                    continue
                if number == plant_scene:
                    plant_words = anchor_words(pair.get('plant'))
                    notes.append(
                        "  PLANT REQUIREMENT: preserve this mapped plant scene unless a different scene is explicitly listed "
                        "under GROUNDED ALTERNATE CANDIDATES. Its EVENT must name the distinctive evidence/object itself "
                        f"({', '.join(plant_words) or str(pair.get('plant') or 'the mapped evidence')}) and show a named cast member "
                        "physically discovering, reading, inspecting, measuring, retrieving or testing it. A warning, topic "
                        "overlap, description of consequences, or statement of the same general fact is NOT the plant. "
                        "For example, warning about a structural limit does not show anyone reading station blueprints."
                    )
                if number == payoff_scene:
                    notes.append(
                        f"  PAYOFF REQUIREMENT (pays off scene {plant_scene:02d}): this EVENT must show a named cast member "
                        "acting on the exact planted evidence/object, and the action must change an option, plan, resource, "
                        "risk or outcome. Include the distinctive planted evidence and a completed action in the same "
                        "action sentence; then show the resulting payoff. Repeating a warning, stating that the station is "
                        "collapsing, or saying that the evidence matters is not a payoff. Do not move the payoff map merely "
                        "because another scene mentions a related topic."
                    )
            return notes

        allowed_by_scene: dict[int, set[str]] = {}
        for item in cleaned:
            low = item.casefold()
            numbers = [int(v) for v in re.findall(r"\bscenes?\s+0*(\d+)", item, re.I)]
            for number in numbers:
                bucket = allowed_by_scene.setdefault(number, set())
                if "changes its physical location" in low:
                    bucket |= {"event", "exit_location", "exit_present"}
                if "purpose is too vague" in low:
                    bucket.add("purpose")
                if "repeats the preceding" in low:
                    bucket |= {"purpose", "event"}
                if re.search(r"key-object|object state|object inventory|object identity|drops key object|introduces key object|acquires key object", low):
                    bucket |= {"event", "exit_objects"}
                if re.search(r"next_cause|handoff|anchored to the previous", low):
                    bucket |= {"event", "next_cause"}
                    if "anchored to the previous" in low and number > 1:
                        allowed_by_scene.setdefault(number - 1, set()).update({"event", "next_cause"})
                if re.search(r"cast fate|death of|dies here|mid-scene|presence|exit_present|physical appearances", low):
                    bucket |= {"event", "exit_present", "on_screen_present"}
                if "survivor fate" in low:
                    bucket |= {"event", "exit_present", "exit_knows", "on_screen_present"}
                if re.search(r"knowledge|exit_knows", low):
                    bucket |= {"event", "exit_knows"}
                if "setup_payoff_map" in low:
                    bucket.add("event")
        for pair in data.get("setup_payoff_map") or []:
            if map_needs_patch and isinstance(pair, dict):
                for key in ("plant_scene", "payoff_scene"):
                    try:
                        allowed_by_scene.setdefault(int(pair.get(key)), set()).add("event")
                    except (TypeError, ValueError):
                        pass
        for number in affected:
            if not allowed_by_scene.get(number):
                allowed_by_scene[number] = {"event", "next_cause"}
            if survivor_repairs and number > min(survivor_repairs):
                allowed_by_scene[number] |= {"on_screen_present", "exit_present", "exit_knows"}

        blocks = []
        for number in affected:
            scene = scenes[number - 1]
            entry_present = list(scene.get("entry_present") or [])
            for survivor_scene, survivor_member in survivor_repairs.items():
                if number > survivor_scene:
                    survivor_name = str(survivor_member.get("name", "")).strip()
                    if survivor_name and not any(str(value).casefold() == survivor_name.casefold() for value in entry_present):
                        entry_present.append(survivor_name)
            lines = [
                f"SCENE {number:02d} (currently starts in: {as_text(scene.get('entry_location'))}; "
                f"present at start: {as_text(entry_present)})",
                f"  purpose: {as_text(scene.get('purpose'))}",
                f"  objects at start: {as_text(scene.get('entry_objects'))}",
                f"  event: {as_text(scene.get('event'))}",
                f"  exit_location: {as_text(scene.get('exit_location'))}",
                f"  on_screen_present: {as_text(scene.get('on_screen_present'))}",
                f"  exit_present: {as_text(scene.get('exit_present'))}",
                f"  exit_knows: {as_text(scene.get('exit_knows'))}",
                f"  exit_objects: {as_text(scene.get('exit_objects'))}",
                f"  next_cause: {as_text(scene.get('next_cause'))}",
            ]
            if dying.get(number):
                lines.append(
                    f"  DEATH SCENE: {', '.join(dying[number])} die(s) here. The event must show the death and "
                    "exit_present must NOT list them."
                )
            lines.extend(scene_notes(number, scene))
            if "exit_objects" in allowed_by_scene.get(number, set()):
                lines.append(
                    "  EXIT_OBJECTS RULE: write exit_objects by starting from 'objects at start' above, adding only what the "
                    "event shows being gained and removing only what the event shows being lost; keep every other entry "
                    "with its exact text. Never replace the list with just the one item you are fixing."
                )
            lines.append(
                "  ALLOWED TO CHANGE: " + ", ".join(sorted(allowed_by_scene.get(number, {"event"})))
                + " (copy every other field exactly; unlisted fields are ignored)"
            )
            blocks.append("\n".join(lines))
        map_text = " | ".join(
            f"PLANT S{int(x.get('plant_scene', 0)):02d}: {x.get('plant')}; PAYOFF S{int(x.get('payoff_scene', 0)):02d}: {x.get('payoff')}"
            for x in (data.get("setup_payoff_map") or []) if isinstance(x, dict)
        )
        system_prompt = (
            f"You are the Story Architect repairing a rejected {total}-scene short-film plan. Return only the requested "
            "scene patches and/or global plot-field patches. The application preserves the original CAST and every "
            "unrequested scene/field unchanged.\n"
            "For each requested scene, correct every named finding, changing only the fields listed under ALLOWED TO CHANGE. Rewrite PURPOSE when it is named as vague; PURPOSE "
            "must state one specific scene-caused change in 10-14 words (count them; anything under 7 is rejected), not a generic label. Rewrite EVENT when continuity, object action, "
            "causal handoff, death, survivor outcome or setup/payoff findings require it. Returning a failing field unchanged is a failure. "
            "CAST fate is authoritative and immutable in this patch: when a finding says a character with fate='survives' has an unresolved apparent sacrifice, "
            "make the climax and resolution nonfatal, show that character alive, and keep presence/knowledge continuous through the aftermath scenes. "
            "Keep the same characters, premise and story direction; keep each event 25-45 words.\n"
            "RULES: (1) If exit_location differs from where the scene starts, the event must name the cast member who "
            "physically moves, describe the actual passage (enter, cross, climb down, leave, flee, return) and name the "
            "destination place in that same movement sentence; opening a door or finding a place is not entering it. "
            "Otherwise set exit_location equal to where the scene starts. (2) exit_present lists only people physically "
            "present at the end of the scene; a character who dies in the scene is shown dying and is removed. "
            "(3) exit_objects lists every plot-critical object with owner, location and condition; an object changes state "
            "only through a completed action in the event that names that exact object. (4) next_cause is a concrete "
            "result that forces the next scene (only scene 12 may be 'none'); the following scene's event must act on it. (5) For a setup/payoff finding, "
            "the plant scene's event must visibly show the planted object/fact, and the payoff scene's event must repeat that "
            "same distinctive evidence and a named character must take a consequential action because of it. Fix a setup/payoff finding "
            "with the smallest change that is true. Never move a plant/payoff scene based on shared topic words, generic vocabulary, "
            "a warning, an inference or a consequence description. Move a map location only when the exact distinctive evidence "
            "and a named character's physical discovery/inspection/use action are already present in the alternative EVENT and "
            "that scene is listed under GROUNDED ALTERNATE CANDIDATES; otherwise preserve the original map location and rewrite "
            "the original plant/payoff EVENT. Never satisfy it by only editing exit_knows. When a map correction is requested, return the "
            "complete corrected non-empty `setup_payoff_map` with plain wording and no scene references such as (S03) inside the "
            "plant or payoff text; otherwise omit that key entirely.\n"
            "If no scenes are requested, return scenes as []. If no setup/payoff correction is requested, omit that key. "
            "Keep every event sentence that already shows a tracked object being used, moved or changed unless a finding names it: "
            "rewriting an event must not drop an object action that exit_objects or the next scene depends on. "
            "Return setup_payoff_map only when the map itself is named in the findings. Do not use semicolons or pipe "
            "characters inside values. JSON only."
        )
        other_scenes_text = ""
        if map_needs_patch:
            def short(value: str, limit: int = 26) -> str:
                words = str(value or "").split()
                return " ".join(words[:limit]) + (" ..." if len(words) > limit else "")
            candidate_lines = []
            for pair in (data.get("setup_payoff_map") or []):
                if not isinstance(pair, dict):
                    continue
                try:
                    plant_scene = int(pair.get("plant_scene"))
                    payoff_scene = int(pair.get("payoff_scene"))
                except (TypeError, ValueError):
                    continue
                detail = str(pair.get("plant") or "")
                for candidate_number, candidate in enumerate(scenes, 1):
                    if candidate_number == plant_scene or not (1 <= candidate_number < payoff_scene):
                        continue
                    event = as_text(candidate.get("event"))
                    # Require the exact distinctive anchor, an evidence/action verb, and a named actor
                    # in the same EVENT sentence. Loose word overlap is deliberately insufficient.
                    if grounded_actor_action(detail, event):
                        candidate_lines.append(
                            f"  S{candidate_number:02d}: exact evidence/action appears with a named actor — "
                            f"{short(event)}"
                        )
            alternatives = "\n".join(dict.fromkeys(candidate_lines)) or "  none"
            others = [
                f"  S{n:02d}: {short(as_text(scenes[n - 1].get('event')))}"
                for n in range(1, total + 1) if n not in affected
            ]
            other_scenes_text = (
                "GROUNDED ALTERNATE CANDIDATES (deterministically checked; only these may justify relocating a plant):\n"
                + alternatives + "\n\n"
                + "OTHER SCENES (context only; shared topic words are not evidence and do not justify relocation):\n"
                + "\n".join(others) + "\n"
                + "Preserve the current plant/payoff scene numbers unless a grounded candidate above proves the exact mapped "
                "evidence is already physically discovered/inspected/used there by a named character. If no candidate is listed, "
                "rewrite the originally mapped scene event; do not relocate the map.\n\n"
            )
        field_lines = [f"{key}: {as_text(data.get(key))}" for key in plot_fields]
        if survivor_repairs:
            field_lines.extend([
                "REQUIRED CONSISTENCY: CAST fate says the named survivor lives. Rewrite CLIMAX_CHOICE and RESOLUTION "
                "so the sacrifice is costly but explicitly nonfatal; do not say the survivor pays with their life."
            ])
        # Spell out, from the Architect's own map and climax text, what each failing scene's EVENT must literally show.
        # Qwen tends to edit the map or leave the scene unchanged instead; the application invents no story text here.
        def short_text(value, limit: int = 30) -> str:
            words = as_text(value).split()
            return " ".join(words[:limit]) + (" ..." if len(words) > limit else "")
        required_event_lines: list[str] = []
        joined_findings = "\n".join(cleaned)
        for pair in (data.get("setup_payoff_map") or []):
            if not isinstance(pair, dict):
                continue
            try:
                plant_scene, payoff_scene = int(pair.get("plant_scene")), int(pair.get("payoff_scene"))
            except (TypeError, ValueError):
                continue
            if plant_scene in affected and re.search(rf"plant in scene 0*{plant_scene}\b", joined_findings, re.I):
                required_event_lines.append(
                    f"S{plant_scene:02d} EVENT must show a named cast member physically finding, reading, inspecting or testing the distinctive evidence of this plant: "
                    f"{short_text(pair.get('plant'))}"
                )
            if payoff_scene in affected and re.search(
                rf"payoff (?:in )?scene 0*{payoff_scene}\b", joined_findings, re.I
            ):
                required_event_lines.append(
                    f"S{payoff_scene:02d} EVENT must show a named cast member physically USING the planted evidence from "
                    f"scene {plant_scene:02d} ({short_text(pair.get('plant'), 14)}) to cause a visible consequence. "
                    "Repeat at least two distinctive evidence/object terms from the plant in the same action sentence; "
                    "do not substitute a merely related object. If the planned payoff is phrased as 'realizes', "
                    "'understands' or 'decides', turn that insight into an observable action that changes a plan, "
                    "access state, resource, risk or outcome; a thought alone fails. "
                    f"Planned payoff: {short_text(pair.get('payoff'))}"
                )
        for match in re.finditer(r"scene 0*(\d+) EVENT does not enact a distinctive option from CLIMAX_CHOICE", joined_findings, re.I):
            number = int(match.group(1))
            if number in affected:
                required_event_lines.append(
                    f"S{number:02d} EVENT must show the protagonist physically carrying out one exact alternative in "
                    f"CLIMAX_CHOICE as an irreversible action in THIS scene. Use the selected alternative's actual "
                    f"physical action and object (for example, breaking a containment seal is not the same as merely "
                    f"bypassing an access lock); do not enact it in an earlier scene, and do not substitute an intention "
                    f"or discovery: {short_text(data.get('climax_choice'), 40)}"
                )
                # The climax contract reserves the irreversible choice for Scene 10. Any
                # earlier scene included in this same patch may prepare access or verify
                # evidence, but must leave the decisive seal/choice unresolved.
                if number == 10:
                    required_event_lines.append(
                        "PRE-CLIMAX ORDER: no scene before Scene 10 may already break, release or open the same "
                        "containment seal, or retrieve the protected cure as the result of that choice. Earlier scenes "
                        "may inspect logs, verify evidence and prepare access, but leave the containment seal intact "
                        "until Scene 10 enacts the irreversible alternative."
                    )
        for survivor_scene, survivor_member in survivor_repairs.items():
            canonical = str(survivor_member.get("name", "the survivor"))
            required_event_lines.append(
                f"S{survivor_scene:02d} EVENT must explicitly show {canonical} survives the activation and remains "
                "physically in the Vault activation chamber; EXIT_PRESENT and EXIT_KNOWS must agree."
            )
        required_events_text = (
            "REQUIRED EVENT CONTENT (rewrite these scenes' EVENT; do not satisfy this by editing the map or leaving the "
            "scene unchanged):\n- " + "\n- ".join(dict.fromkeys(required_event_lines)) + "\n\n"
        ) if required_event_lines else ""
        user_prompt = (
            "PREMISE: " + self._compact_story_context(user_input, 600) + "\n"
            f"CAST (canonical names only): {cast_names}\n"
            f"STORY ENGINE: {as_text(data.get('story_engine'))}\n"
            f"CLIMAX CHOICE: {as_text(data.get('climax_choice'))}\n"
            f"SETUP_PAYOFF_MAP: {map_text}\n\n"
            "VALIDATION FINDINGS TO FIX:\n- " + "\n- ".join(cleaned) + "\n\n"
            + required_events_text +
            "GLOBAL PLOT FIELDS TO REWRITE (return only these exact keys):\n"
            + ("\n".join(field_lines) if field_lines else "none") + "\n\n"
            + other_scenes_text +
            "SCENES TO REWRITE (return exactly these scene numbers, in order: "
            + (", ".join(str(n) for n in affected) if affected else "none") + "):\n\n"
            + "\n\n".join(blocks)
        )
        try:
            prompt_tokens, _effective = self._available_output_tokens(
                system_prompt,
                user_prompt,
                minimum_completion=400,
                enable_thinking=True,
            )
            room = int(DIRECTOR_N_CTX) - prompt_tokens - 128
        except RuntimeError as exc:
            reason = f"{call_name} scene-patch exact token preflight failed: {exc}"
            self._last_story_quality_errors = [reason]
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_budget", reason=reason)
            raise RuntimeError(reason) from exc
        # Each patched scene returns event + location/presence/knowledge/object snapshots + handoff.
        # Reserve proportionally so a 10-12-scene repair is not sent with a 1,200-token reply budget.
        # This completion budget includes reasoning tokens. Reserve the configured bounded
        # patch thinking allowance first, then enough visible JSON for each requested scene,
        # selected global field, and optional replacement map.
        patch_thinking_reserve = int(DIRECTOR_STORY_PLAN_THINKING_BUDGET)
        required_completion = min(
            int(DIRECTOR_STORY_PLAN_MAX_TOKENS),
            max(
                1200,
                patch_thinking_reserve
                + 250 * len(affected)
                + 250 * len(plot_fields)
                + (450 if map_needs_patch else 0),
            ),
        )
        print(
            f"[QWEN] story_architecture scene_patch scenes={affected} context={int(DIRECTOR_N_CTX)} "
            f"prompt_tokens={prompt_tokens} completion_room={room} required_completion={required_completion} "
            f"thinking_reserve={patch_thinking_reserve}",
            flush=True,
        )
        patch_thinking = True
        if room < required_completion:
            # The single repair must still go out: drop the reasoning reserve and answer directly.
            required_direct = min(int(DIRECTOR_STORY_PLAN_MAX_TOKENS), max(900, required_completion - patch_thinking_reserve))
            if room >= required_direct:
                patch_thinking = False
                print(
                    f"[QWEN] story_architecture scene_patch thinking=off (room {room} < {required_completion}); "
                    f"direct JSON needs about {required_direct}",
                    flush=True,
                )
        if patch_thinking and room < required_completion:
            reason = (
                f"{call_name} scene-patch prompt is {prompt_tokens} exact chat-template tokens and leaves only "
                f"{room} completion tokens; {len(affected)} affected scenes require a conservative "
                f"{required_completion}-token patch budget. Refusing a predictably truncated repair."
            )
            self._last_story_quality_errors = [reason]
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_budget", reason=reason)
            raise RuntimeError(reason)

        self._architect_patch_calls = int(getattr(self, "_architect_patch_calls", 0) or 0) + 1
        self._emit_progress(
            "Architect",
            f"patch {self._architect_patch_calls}/{self._PATCH_MAX_CALLS} · scenes {','.join(f'{n:02d}' for n in affected) or 'map'}",
        )
        raw = self._chat_text(
            system_prompt,
            user_prompt,
            minimum_completion=400,
            temperature=float(DIRECTOR_STORY_THINKING_TEMPERATURE),
            top_p=float(DIRECTOR_STORY_THINKING_TOP_P),
            call_name=call_name,
            max_completion=min(int(DIRECTOR_STORY_PLAN_MAX_TOKENS), int(DIRECTOR_STORY_MAX_TOKENS)),
            disable_thinking=not patch_thinking,
            seed=(DIRECTOR_VLLM_SEED if mode == EXPAND_USER_STORY_MODE else random.randint(1, 2**31 - 1)),
            creative=False,
            thinking_token_budget=int(DIRECTOR_STORY_PLAN_THINKING_BUDGET),
            response_format=self._patch_response_format(
                affected, plot_fields, include_setup_payoff_map=map_needs_patch,
                extra_scenes=2 if map_needs_patch else 0,
            ),
        )
        try:
            patch = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError as exc:
            raise RuntimeError(f"Scene patch returned malformed JSON ({exc}).") from exc
        patched = {int(item.get("scene", 0)): item for item in (patch or {}).get("scenes", []) if isinstance(item, dict)}
        new_map = [x for x in (patch or {}).get("setup_payoff_map", []) if isinstance(x, dict)]
        missing_scenes = sorted(set(affected) - set(patched))
        extra_returned = sorted(set(patched) - set(affected))
        if missing_scenes and not (set(affected) & set(patched)):
            raise RuntimeError(f"Scene patch covered scenes {sorted(patched)}; expected {affected}.")
        if missing_scenes:
            # The model skipped some requested scenes. They stay exactly as planned and the single final validation
            # judges the plan; a partial repair is not thrown away.
            print(f"[QWEN] story_architecture scene_patch warning=scenes_not_returned scenes={missing_scenes}", flush=True)
        map_scene_numbers: set[int] = set()
        for item in new_map:
            for key in ("plant_scene", "payoff_scene"):
                try:
                    map_scene_numbers.add(int(item.get(key)))
                except (TypeError, ValueError):
                    pass
        # An extra scene is legitimate only when the corrected map now names it (a relocated plant/payoff).
        if extra_returned and not (map_needs_patch and set(extra_returned) <= map_scene_numbers):
            dropped = [n for n in extra_returned if not (map_needs_patch and n in map_scene_numbers)]
            print(f"[QWEN] story_architecture scene_patch warning=unrequested_scenes_ignored scenes={dropped}", flush=True)
            for n in dropped:
                patched.pop(n, None)
            extra_returned = [n for n in extra_returned if n not in dropped]
        returned_fields = (patch or {}).get("plot_fields") or {}
        if set(returned_fields) != set(plot_fields):
            raise RuntimeError(f"Global field patch covered {sorted(returned_fields)}; expected {sorted(plot_fields)}.")
        unchanged = []
        changed_fields_by_scene = {}
        for n in affected:
            if n not in patched:
                continue
            allowed = allowed_by_scene.get(n) or {"event"}
            changed_fields = [
                key for key in allowed
                if str(patched[n].get(key, "") or "").strip() != str(scenes[n - 1].get(key, "") or "").strip()
            ]
            changed_fields_by_scene[str(n)] = changed_fields
            if not changed_fields:
                unchanged.append(n)
        self._last_patch_result = {
            "requested_scenes": list(affected),
            "returned_scenes": sorted(patched),
            "missing_scenes": missing_scenes,
            "unchanged_scenes": unchanged,
            "changed_fields_by_scene": changed_fields_by_scene,
            "map_requested": bool(map_needs_patch),
            "map_returned": bool(new_map),
        }
        if unchanged:
            print(f"[QWEN] story_architecture scene_patch warning=unchanged_scenes scenes={unchanged}", flush=True)
        if extra_returned:
            print(f"[QWEN] story_architecture scene_patch relocated_map_scenes={extra_returned}", flush=True)
        for number in sorted(patched):
            target = data["scenes"][number - 1]
            allowed_fields = allowed_by_scene.get(number) or ({"event"} if number in extra_returned else set())
            for key in self._PATCH_SCENE_FIELDS:
                if key not in allowed_fields:
                    continue          # only fields the findings name may change; the rest stay as planned
                value = patched[number].get(key)
                if key in {"exit_present", "on_screen_present"}:
                    target[key] = [str(v).strip() for v in (value or []) if str(v).strip()]
                elif str(value or "").strip():
                    target[key] = str(value).strip()
        for key, value in ((patch or {}).get("plot_fields") or {}).items():
            if key in plot_fields and str(value or "").strip():
                data[key] = str(value).strip()
        if map_needs_patch:
            if not new_map:
                raise RuntimeError("Setup/payoff repair was requested, but the Architect returned no replacement map.")
            for item in new_map:
                for key in ("plant", "payoff"):
                    item[key] = re.sub(r"\s*\(\s*S\d{1,2}\s*\)", "", str(item.get(key, ""))).strip()
            data["setup_payoff_map"] = new_map
        # Earlier boundaries are re-derived: drop any explicit entry_* so every scene starts where the previous ended.
        for scene in data["scenes"]:
            for key in ("entry_location", "entry_present", "entry_knows", "entry_objects"):
                scene.pop(key, None)
        if not validate:
            self._last_patch_result["applied_scenes"] = sorted(patched)
            return data
        blueprint = ""
        try:
            self._last_blueprint_data = data
            blueprint = self._normalize_story_blueprint(render_blueprint_text(data, total, []), total)
            self._validate_story_blueprint_contract(
                mode, blueprint, user_input, source_character_names=source_character_names,
            )
        except RuntimeError as rejection:
            if self._accept_bookkeeping_remainder(blueprint):
                return blueprint
            # Nothing is invented or silently adjusted to satisfy a validator: a plan that still fails is rejected.
            if not getattr(self, "_last_story_quality_errors", None) or not blueprint:
                self._last_story_quality_errors = [str(rejection)]
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_validation", reason=str(rejection))
            raise self._BlueprintRejected(str(rejection), blueprint=blueprint) from rejection
        return blueprint

    _PATCH_BATCH_SCENES = 12  # the single repair request carries every affected scene

    def _patch_batches(self, problems: list[str], data: dict) -> list[tuple[list[int], bool]]:
        """Return ONE repair batch containing only scenes with a diagnosed defect.

        A setup/payoff finding is local to the endpoint it names: a plant finding targets
        its plant scene; a payoff or plant-to-payoff linkage finding targets the payoff
        scene. The counterpart remains in the prompt as context through SETUP_PAYOFF_MAP,
        but is not re-emitted or counted as a repair target unless it has its own finding.
        This prevents valid plants from being rewritten just because their payoff needs work.
        """
        total = int(DIRECTOR_STORY_SCENES)
        map_problems = [str(p) for p in problems if "SETUP_PAYOFF_MAP" in str(p)]
        other_problems = [p for p in problems if "SETUP_PAYOFF_MAP" not in str(p)]
        map_scenes: set[int] = set()
        parsed_map_target = False
        for problem in map_problems:
            plant = re.search(r"SETUP_PAYOFF_MAP plant in scene\s+0*(\d+)", problem, re.I)
            if plant:
                number = int(plant.group(1))
                if 1 <= number <= total:
                    map_scenes.add(number)
                parsed_map_target = True
            payoff = re.search(r"SETUP_PAYOFF_MAP payoff in scene\s+0*(\d+)", problem, re.I)
            if payoff:
                number = int(payoff.group(1))
                if 1 <= number <= total:
                    map_scenes.add(number)
                parsed_map_target = True
            # A linked-evidence failure says the payoff EVENT is wrong. Keep the plant
            # scene untouched unless it also has its own explicit plant finding.
            linked = re.search(
                r"payoff scene\s+0*(\d+)\s+does not (?:explicitly refer back to the planted evidence from scene|show a named character acting on the distinctive planted evidence from scene)\s+0*(\d+)",
                problem,
                re.I,
            )
            if linked:
                number = int(linked.group(1))
                if 1 <= number <= total:
                    map_scenes.add(number)
                parsed_map_target = True
            if not any((plant, payoff, linked)):
                # Unknown map-level findings have no safe scene-local target. Fall back
                # only to endpoints named in this individual finding, not every pair.
                named = {int(v) for v in re.findall(r"\bscenes?\s+0*(\d+)", problem, re.I)}
                for pair in (data.get("setup_payoff_map") or []):
                    try:
                        endpoints = {int(pair.get("plant_scene")), int(pair.get("payoff_scene"))}
                    except (TypeError, ValueError):
                        continue
                    map_scenes.update(n for n in endpoints & named if 1 <= n <= total)
        scene_scenes = set(self._patch_affected_scenes(other_problems, data))
        combined = sorted(map_scenes | scene_scenes)
        if combined:
            return [(combined, bool(map_problems))]
        if map_problems:
            # Map-level fields can still be corrected when there is no scene-specific
            # target. The response schema permits a map-only patch.
            return [(sorted(map_scenes), True)]
        return []

    _POST_REVISION_ADVISORY = (
        "changes its physical location without an explicit transition",
        "key-object state change is not anchored",
        "object state change is not anchored",
        # The same kind of wording gap for people: the plan lists who is present, but the EVENT sentence that shows
        # someone arriving or leaving is missing. More characters mean more of these, and the Author writes the
        # arrival/departure from the presence lists.
        "mid-scene entry for",
        "mid-scene exit for",
        "without a character-specific arrival EVENT anchor",
        "without a character-specific departure EVENT anchor",
        "changes location without a route/time transition",
    )

    # Findings that mean the plan itself is unusable. They stay fatal. Every other finding is a narrative or
    # bookkeeping judgement made by deterministic text rules; after the single repair it is recorded for review and
    # production continues, so a good story is never discarded over wording.
    _STRUCTURAL_FINDINGS = (
        "missing structured plot/continuity fields", "missing plot architecture fields", "missing canonical CAST line",
        "expected exactly", "CAST contains no named", "CAST line has no valid named people",
        "duplicate canonical character", "is underdeveloped", "blueprint beat is too short",
        "repeats the preceding scene beat", "missing state fields", "contains unrostered identity",
        "event is too thin to dramatize", "Architect dropped source character", "has an out-of-range on-screen scene",
        "unsupported fate metadata",
    )

    # Narrative/continuity judgements that may be recorded after the single repair. A finding that matches neither list
    # is treated as structural, so a new kind of defect can never be downgraded by accident.
    _SEMANTIC_FINDINGS = (
        "SETUP_PAYOFF_MAP", "CLIMAX_CHOICE", "does not enact", "survivor fate", "CAST fate says", "death of ",
        "kills ", "physical appearances after their planned death", "death scene must be included",
        "NEXT_CAUSE", "CONTINUITY_LEDGER", "PURPOSE is too vague", "changes its physical location",
        "changes location without", "changes established knowledge", "removes established knowledge",
        "not anchored", "acquires key object", "object inventory", "object identity", "drops terminal object",
        "key object is missing", "mid-scene", "character-specific", "has no planned on-screen scenes",
        "repeats an on-screen scene",
    )

    def _is_structural_finding(self, finding) -> bool:
        text = str(finding)
        if any(marker in text for marker in self._STRUCTURAL_FINDINGS):
            return True
        return not any(marker in text for marker in self._SEMANTIC_FINDINGS)

    def _only_bookkeeping_left(self) -> bool:
        errors = list(getattr(self, "_last_story_quality_errors", None) or [])
        return bool(errors) and not any(self._is_structural_finding(e) for e in errors)

    def _accept_bookkeeping_remainder(self, blueprint: str) -> bool:
        if not blueprint or not self._only_bookkeeping_left():
            return False
        remaining = [str(e) for e in self._last_story_quality_errors]
        print(
            f"[QWEN] story_architecture needs_review unresolved_findings={len(remaining)} "
            "(non-structural; the single repair is spent, production continues and the findings are recorded)",
            flush=True,
        )
        for item in remaining:
            print(f"[QWEN]   unresolved: {item[:220]}", flush=True)
        self._last_story_contract_warnings = list(getattr(self, "_last_story_contract_warnings", None) or []) + remaining
        self._architect_needs_review = list(dict.fromkeys([*getattr(self, "_architect_needs_review", []), *remaining]))
        self._last_story_quality_errors = []
        return True

    _PATCH_MAX_CALLS = 1     # ONE Architect repair request, carrying every repairable finding
    _PATCH_MAX_TOUCHES = _PATCH_MAX_CALLS

    def _reconcile_fates_and_map(self, mode: str, user_input: str, data: dict, findings: list[str], source_character_names):
        """No-model reconciliation of two pure data contradictions inside the Architect's own plan.

        1. CAST fate says a character dies in scene N but scene N's EXIT_PRESENT still lists them: remove them from that
           list (the plan's own declared fate wins). Whether the death is shown in the EVENT stays a separate gate.
        2. Setup/payoff map scene numbers are never moved here. A map correction requires an evidence-specific
           repair request; an aggregate reduction in validator findings is not proof of a valid plant or payoff.
        The application writes no story text.
        """
        import copy
        advisory = self._POST_REVISION_ADVISORY
        current = list(findings)
        for item in list(current):
            match = re.search(r"scene\s+0*(\d+)\s+CAST fate says '([^']+)' dies here but EXIT_PRESENT still includes", str(item), re.I)
            if not match:
                continue
            number, name = int(match.group(1)), match.group(2).strip().casefold()
            scenes = data.get("scenes") or []
            if not (1 <= number <= len(scenes)) or not isinstance(scenes[number - 1], dict):
                continue
            present = scenes[number - 1].get("exit_present")
            if not isinstance(present, list):
                continue
            def same_person(who) -> bool:
                label = str(who).strip().casefold()
                return bool(label) and (label == name or name in label or label in name)
            kept = [who for who in present if not same_person(who)]
            if len(kept) == len(present):
                continue
            trial = copy.deepcopy(data)
            trial["scenes"][number - 1]["exit_present"] = kept
            trial_findings = self._blueprint_findings(mode, user_input, trial, source_character_names)
            old_set = set(current)
            introduced = [f for f in trial_findings if f not in old_set and not any(m in str(f) for m in advisory)]
            blocking = lambda items: sum(1 for f in items if not any(m in str(f) for m in advisory))
            # A hard finding replaced by a non-blocking one is progress even though the total count is unchanged.
            if blocking(trial_findings) < blocking(current) and not introduced:
                print(
                    f"[QWEN] story_architecture fate_reconciled scene={number} removed_from_exit_present={match.group(2)!r}; no model call",
                    flush=True,
                )
                data, current = trial, trial_findings
        # The previous automatic map relocation searched candidate scene numbers until the aggregate
        # validator returned fewer map errors. That can mistake a related topic for a completed plant/payoff
        # (e.g. a relay inspection becomes the payoff for a broken-keycard discovery). Keep the map unchanged;
        # the evidence-anchored repair request below is the only path allowed to change it.
        return data, current

    def _relocate_map_scenes(self, mode: str, user_input: str, data: dict, findings: list[str], source_character_names):
        """Deprecated no-op.

        Setup/payoff scene numbers are never inferred from a reduction in validator counts. The bounded
        patch request may move a plant only when the exact evidence and named physical action are grounded
        in an intervening EVENT; payoff scenes are rewritten/selected explicitly by the Architect.
        """
        return data, list(findings)

    def _blueprint_findings(self, mode: str, user_input: str, data: dict, source_character_names) -> list[str]:
        """Deterministic validation of the current plan (no model call). Empty when the plan passes."""
        from planner.story_blueprint_schema import render_blueprint_text
        total = int(DIRECTOR_STORY_SCENES)
        try:
            self._last_blueprint_data = data
            blueprint = self._normalize_story_blueprint(render_blueprint_text(data, total, []), total)
            self._validate_story_blueprint_contract(mode, blueprint, user_input, source_character_names=source_character_names)
        except RuntimeError as problem:
            return list(getattr(self, "_last_story_quality_errors", None) or [str(problem)])
        return []

    def _patch_story_blueprint(
        self,
        mode: str,
        user_input: str,
        base_data: dict,
        problems: list[str],
        *,
        source_character_names: list[str] | None = None,
        advisory_findings: list[str] | None = None,
    ) -> str:
        """Use one logical Architect revision and one bounded scene-patch request.

        Every patch is followed by deterministic re-validation. Omitted or unchanged requested
        scenes remain unresolved and are naturally requeued from the validator's current findings;
        a response is never treated as complete merely because it contained valid JSON.
        """
        import copy
        from planner.story_blueprint_schema import render_blueprint_text

        total = int(DIRECTOR_STORY_SCENES)
        data = copy.deepcopy(base_data)
        current = list(problems or [])
        advisory_current = list(dict.fromkeys(str(x) for x in (advisory_findings or []) if str(x).strip()))
        data, current = self._reconcile_fates_and_map(mode, user_input, data, current, source_character_names)
        request_attempts = 0
        self._last_patch_preflight_blocked = False
        touches: dict[int, int] = {}
        last_signature = None

        while (current or advisory_current) and request_attempts < int(self._PATCH_MAX_CALLS):
            repair_queue = list(dict.fromkeys([*current, *advisory_current]))
            batches = self._patch_batches(repair_queue, data)
            if not batches and self._patch_affected_plot_fields(current):
                batches = [([], False)]  # a global-field-only correction is a valid bounded patch request
            if not batches:
                break
            scope, is_map = batches[0]
            eligible_scope = [
                number for number in sorted(set(scope))
                if touches.get(number, 0) < int(self._PATCH_MAX_TOUCHES)
            ]
            if scope and not eligible_scope:
                print(
                    "[QWEN] story_architecture patch_queue exhausted_per_scene_touch_limit="
                    + str(sorted(set(scope))), flush=True,
                )
                break
            scope_set = set(eligible_scope)
            relevant = []
            requested_plot_fields = set(self._patch_affected_plot_fields(repair_queue))
            for finding in repair_queue:
                text = str(finding)
                numbers = {int(v) for v in re.findall(r"\bscenes?\s+0*(\d+)", text, re.I)}
                if "SETUP_PAYOFF_MAP" in text:
                    if is_map and (not numbers or numbers & scope_set):
                        relevant.append(text)
                elif scope_set and (numbers & scope_set):
                    relevant.append(text)
                elif not scope_set and requested_plot_fields:
                    if any(re.search(rf"\b{re.escape(key.upper())}\b", text, re.I) for key in requested_plot_fields):
                        relevant.append(text)
            if not relevant:
                # The first batch may have become obsolete after an earlier patch. Ask the
                # validator for a fresh queue; if it is identical, stop rather than spin.
                signature = (tuple(current), tuple(scope), bool(is_map))
                if signature == last_signature:
                    break
                last_signature = signature
                batches = self._patch_batches(current, data)
                if len(batches) <= 1:
                    break
                continue

            request_attempts += 1
            print(
                f"[QWEN] story_architecture patch_request={request_attempts}/{self._PATCH_MAX_CALLS} "
                f"scenes={eligible_scope} map={bool(is_map)} findings={len(relevant)}",
                flush=True,
            )
            try:
                data = self._patch_scenes_once(
                    mode, user_input, data, relevant,
                    source_character_names=source_character_names,
                    scope=eligible_scope,
                    validate=False,
                )
                data = self._reconcile_explicit_key_object_inventories(data)
            except RuntimeError as unusable:
                message = str(unusable)
                # Exact-context preflight failures are deterministic for an unchanged prompt. Do not
                # spend the remaining five slots retrying the same oversized request without a model call.
                if "scene-patch prompt is" in message and "completion tokens" in message:
                    request_attempts -= 1  # no Qwen request was sent; _architect_patch_calls is unchanged
                    print(
                        f"[QWEN] story_architecture patch_preflight=blocked; no model request sent; "
                        f"not retrying identical oversized batch: {message[:220]}",
                        flush=True,
                    )
                    self._last_patch_preflight_blocked = True
                    break
                # Malformed/model-returned patches consume one bounded repair slot; unresolved
                # findings are revalidated and requeued only if the next batch is different.
                print(
                    f"[QWEN] story_architecture patch_request={request_attempts} incomplete: {message[:200]}",
                    flush=True,
                )
            for number in eligible_scope:
                touches[number] = touches.get(number, 0) + 1
            current = self._blueprint_findings(mode, user_input, data, source_character_names)
            advisory_current = list(getattr(self, "_last_story_blueprint_warnings", []) or [])
            data, current = self._reconcile_fates_and_map(mode, user_input, data, current, source_character_names)
            patch_result = dict(getattr(self, "_last_patch_result", {}) or {})
            patch_result["request_attempt"] = request_attempts
            patch_result["actual_model_patch_calls"] = int(getattr(self, "_architect_patch_calls", 0) or 0)
            patch_result["remaining_findings"] = list(current)
            patch_result["advisory_findings_requested"] = list(advisory_findings or [])
            patch_result["advisory_findings_remaining"] = list(advisory_current)
            patch_result["scene_touch_counts"] = {str(k): v for k, v in touches.items()}
            self._last_patch_result = patch_result
            if not current and not advisory_current:
                print(
                    f"[QWEN] story_architecture patch_repair=complete requests={request_attempts} "
                    f"model_patch_calls={int(getattr(self, '_architect_patch_calls', 0) or 0)}",
                    flush=True,
                )
                break
            missing = patch_result.get("missing_scenes", []) or []
            unchanged = patch_result.get("unchanged_scenes", []) or []
            if missing or unchanged:
                print(
                    f"[QWEN] story_architecture patch_requeue missing={missing} unchanged={unchanged} "
                    f"remaining_budget={self._PATCH_MAX_CALLS - request_attempts}",
                    flush=True,
                )

        blueprint = ""
        try:
            self._last_blueprint_data = data
            blueprint = self._normalize_story_blueprint(render_blueprint_text(data, total, []), total)
            self._validate_story_blueprint_contract(
                mode, blueprint, user_input, source_character_names=source_character_names,
            )
        except RuntimeError as rejection:
            if self._accept_bookkeeping_remainder(blueprint):
                return blueprint
            if not getattr(self, "_last_story_quality_errors", None) or not blueprint:
                self._last_story_quality_errors = list(current or [str(rejection)])
            self._last_patch_result = {
                **dict(getattr(self, "_last_patch_result", {}) or {}),
                "request_attempts": request_attempts,
                "request_budget": int(self._PATCH_MAX_CALLS),
                "preflight_blocked": bool(getattr(self, "_last_patch_preflight_blocked", False)),
                "remaining_findings": list(getattr(self, "_last_story_quality_errors", []) or []),
                "completed": False,
            }
            reason = (
                f"Architect repair remained incomplete after {request_attempts}/{self._PATCH_MAX_CALLS} "
                f"patch request attempts: {rejection}"
            )
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_validation", reason=reason)
            raise self._BlueprintRejected(reason, blueprint=blueprint) from rejection
        self._last_patch_result = {
            **dict(getattr(self, "_last_patch_result", {}) or {}),
            "request_attempts": request_attempts,
            "request_budget": int(self._PATCH_MAX_CALLS),
            "remaining_findings": [],
            "advisory_findings_remaining": list(getattr(self, "_last_story_blueprint_warnings", []) or []),
            "hard_contracts_passed": True,
            "completed": not bool(getattr(self, "_last_story_blueprint_warnings", []) or []),
        }
        return blueprint

    def _generate_story_blueprint(
        self,
        mode: str,
        user_input: str,
        *,
        source_character_names: list[str] | None = None,
    ) -> str:
        """One primary Architect pass; at most one revision after a returned plan fails a hard gate."""
        self._architect_needs_review = []
        self._author_needs_review = []
        feedback = ""
        revision_base = None
        revision_problems: list[str] | None = None
        revision_advisories: list[str] | None = None
        for attempt in range(int(STORY_ARCHITECT_REVISION_RETRIES) + 1):
            try:
                return self._generate_story_blueprint_attempt(
                    mode, user_input, source_character_names=source_character_names, feedback=feedback,
                    revision_base=revision_base,
                    revision_problems=revision_problems,
                    revision_advisories=revision_advisories,
                )
            except self._BlueprintRejected as rejection:
                if attempt >= int(STORY_ARCHITECT_REVISION_RETRIES):
                    raise
                problems = list(getattr(self, "_last_story_quality_errors", None) or []) or [str(rejection)]
                previous_context = self._story_blueprint_revision_context(rejection.blueprint, problems)
                advisory_findings = list(getattr(self, "_last_story_blueprint_warnings", None) or [])
                revision_base = rejection.blueprint
                if isinstance(getattr(self, "_qwen_telemetry", None), dict):
                    self._qwen_telemetry["architect_revision_cycles"] = int(
                        self._qwen_telemetry.get("architect_revision_cycles", 0) or 0
                    ) + 1
                revision_problems = problems
                revision_advisories = advisory_findings
                base_data = getattr(self, "_last_blueprint_data", None)
                if STORY_ARCHITECT_STRUCTURED_OUTPUT and isinstance(base_data, dict):
                    affected = self._patch_affected_scenes(problems, base_data)
                    plot_fields = self._patch_affected_plot_fields(problems)
                    revision_mode = (
                        "scene_field_map_patch" if affected and plot_fields and any("SETUP_PAYOFF_MAP" in str(p) for p in problems)
                        else "scene_and_field_patch" if affected and plot_fields
                        else "scene_map_patch" if affected and any("SETUP_PAYOFF_MAP" in str(p) for p in problems)
                        else "scene_patch" if affected
                        else "field_map_patch" if plot_fields and any("SETUP_PAYOFF_MAP" in str(p) for p in problems)
                        else "field_patch" if plot_fields
                        else "map_patch"
                    )
                    print(
                        f"[QWEN] story_architecture revision={attempt + 1}/{int(STORY_ARCHITECT_REVISION_RETRIES)} "
                        f"reason_count={len(problems)} mode={revision_mode} scenes={affected} fields={plot_fields}",
                        flush=True,
                    )
                    return self._patch_story_blueprint(
                        mode, user_input, base_data, problems,
                        source_character_names=source_character_names,
                        advisory_findings=advisory_findings,
                    )
                feedback = self._revision_feedback(
                    problems,
                    "story plan",
                    previous_plan_context=previous_context,
                    advisory_findings=advisory_findings,
                )
                print(
                    f"[QWEN] story_architecture revision={attempt + 1}/{int(STORY_ARCHITECT_REVISION_RETRIES)} "
                    f"reason_count={len(problems)}",
                    flush=True,
                )
        raise RuntimeError("Story Architect produced no plan.")  # unreachable; keeps the type checker honest

    def _generate_story_blueprint_attempt(
        self,
        mode: str,
        user_input: str,
        *,
        source_character_names: list[str] | None = None,
        feedback: str = "",
        revision_base: str | None = None,
        revision_problems: list[str] | None = None,
        revision_advisories: list[str] | None = None,
    ) -> str:
        """Create one compact 12-scene plan with a hard Qwen reasoning-token budget."""
        from planner.qwen_director_runtime import DIRECTOR_VLLM_SEED, NO_THINK_SUFFIX, StoryTruncated

        call_name = (
            "ai_story_architecture_pass"
            if mode == AI_STORY_MODE
            else "expand_story_architecture_pass"
        )
        try:
            (Path(getattr(self, "project_root", None) or Path.cwd()) / "story_architect_last_failure.txt").unlink(missing_ok=True)
        except OSError:
            pass
        structured = bool(STORY_ARCHITECT_STRUCTURED_OUTPUT)
        is_revision = bool(revision_base)
        if is_revision and structured:
            system_prompt = self._story_blueprint_revision_system(mode)
        else:
            system_prompt = self._story_blueprint_system(mode, structured=structured)
        user_prompt = self._story_blueprint_user(
            mode,
            user_input,
            source_character_names=source_character_names,
        ) + feedback
        if is_revision:
            # The revision must still fit a complete 12-scene JSON reply in the context window.
            # Log the exact budget and shed optional text before the call rather than being truncated mid-JSON.
            needed = 3600
            def _budget() -> tuple[int, int]:
                # This text-mode compatibility path disables thinking on revision, so count the exact
                # no-think user suffix and the same chat template that _post_chat will send.
                counted_user = user_prompt.rstrip() + NO_THINK_SUFFIX
                prompt_count, _effective = self._available_output_tokens(
                    system_prompt,
                    counted_user,
                    minimum_completion=400,
                    enable_thinking=False,
                )
                return prompt_count, int(DIRECTOR_N_CTX) - prompt_count - 128
            prompt_tokens, room = _budget()
            if room < needed:
                user_prompt = re.sub(r"\nADVISORY handoffs to review:[^\n]*", "", user_prompt)
                prompt_tokens, room = _budget()
            print(
                f"[QWEN] story_architecture revision_budget context={int(DIRECTOR_N_CTX)} "
                f"prompt_tokens={prompt_tokens} completion_room={room} needed_minimum={needed} thinking=False",
                flush=True,
            )
            if room < needed:
                reason = (
                    f"{call_name} revision prompt is {prompt_tokens} exact chat-template tokens and leaves only {room} "
                    f"for the completion in a {int(DIRECTOR_N_CTX)}-token context; the complete 12-scene revision "
                    f"requires approximately {needed}. Refusing a revision that would be predictably truncated."
                )
                self._last_story_quality_errors = [reason]
                self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_budget", reason=reason)
                raise RuntimeError(reason)
        self._emit_progress(
            "Architect",
            "conditional revision plan" if is_revision else "initial 12-scene blueprint",
        )
        print(
            f"[QWEN] story_architecture=bounded thinking_budget={DIRECTOR_STORY_PLAN_THINKING_BUDGET} "
            f"max_tokens={DIRECTOR_STORY_PLAN_MAX_TOKENS} "
            f"scenes={DIRECTOR_STORY_SCENES} output={'json_schema' if structured else 'text'} "
            f"revise_on_rejection={bool(STORY_ARCHITECT_REVISION_RETRIES)}",
            flush=True,
        )
        try:
            raw = self._chat_text(
                system_prompt,
                user_prompt,
                minimum_completion=400,
                temperature=float(DIRECTOR_STORY_THINKING_TEMPERATURE),
                top_p=float(DIRECTOR_STORY_THINKING_TOP_P),
                call_name=call_name,
                max_completion=min(
                    int(DIRECTOR_STORY_PLAN_MAX_TOKENS),
                    int(DIRECTOR_STORY_MAX_TOKENS),
                ),
                disable_thinking=is_revision,
                seed=(
                    DIRECTOR_VLLM_SEED
                    if mode == EXPAND_USER_STORY_MODE
                    else random.randint(1, 2**31 - 1)
                ),
                creative=False,
                thinking_token_budget=int(DIRECTOR_STORY_PLAN_THINKING_BUDGET),
                response_format=blueprint_response_format(DIRECTOR_STORY_SCENES) if structured else None,
            )
        except StoryTruncated as exc:
            # Accept a complete 12-beat plan salvaged from a capped response; never
            # make another planning request. Incomplete plans fail explicitly.
            raw = str(exc.partial or "")
            try:
                blueprint = self._normalize_story_blueprint(self._blueprint_json_to_text(raw), DIRECTOR_STORY_SCENES)
                if revision_base:
                    blueprint = self._merge_story_blueprint_revision(
                        revision_base, blueprint, revision_problems or [], revision_advisories,
                    )
                self._validate_story_blueprint_contract(
                    mode,
                    blueprint,
                    user_input,
                    source_character_names=source_character_names,
                )
                return blueprint
            except RuntimeError as plan_error:
                reason = (
                    f"{call_name} hit its token ceiling and the partial output was not a complete "
                    f"{DIRECTOR_STORY_SCENES}-scene blueprint. This infrastructure/truncation failure "
                    f"is not eligible for a content revision. Underlying validation: {plan_error}"
                )
                self._last_story_quality_errors = [reason]
                try:
                    (Path(getattr(self, "project_root", None) or Path.cwd()) / "story_architect_last_failure.txt").write_text(
                        f"{reason}\n\n----- raw Architect output -----\n{raw}\n", encoding="utf-8"
                    )
                except OSError:
                    pass
                self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_validation", reason=reason)
                raise RuntimeError(reason) from plan_error
        blueprint = ""
        if not is_revision:
            self._last_blueprint_data = self._prepare_blueprint_json_data(raw) if structured else None
        try:
            blueprint = self._normalize_story_blueprint(self._blueprint_json_to_text(raw), DIRECTOR_STORY_SCENES)
            if revision_base:
                blueprint = self._merge_story_blueprint_revision(
                    revision_base, blueprint, revision_problems or [], revision_advisories,
                )
            self._validate_story_blueprint_contract(
                mode,
                blueprint,
                user_input,
                source_character_names=source_character_names,
            )
        except RuntimeError as rejection:
            # Failure only: keep the exact Architect output and a complete trace report.
            # This also covers normalization errors that occur before the contract validator runs.
            if not getattr(self, "_last_story_quality_errors", None):
                self._last_story_quality_errors = [str(rejection)]
            try:
                (Path(getattr(self, "project_root", None) or Path.cwd()) / "story_architect_last_failure.txt").write_text(
                    f"{rejection}\n\n----- raw Architect output -----\n{raw}\n", encoding="utf-8"
                )
            except OSError:
                pass
            self._save_story_run_diagnostics(
                status="failed", stage="ai_story_architect_validation", reason=str(rejection),
            )
            raise self._BlueprintRejected(str(rejection), blueprint=blueprint) from rejection
        return blueprint

    def _validate_story_blueprint_contract(
        self,
        mode: str,
        blueprint: str,
        source_story: str,
        *,
        source_character_names: list[str] | None = None,
    ) -> None:
        """Fail before the long Author pass when the causal plan is incomplete or self-contradictory."""
        # A new Architect pass starts a new story run. Clear stale Author artifacts and
        # all diagnostics except those deliberately populated during this same pass.
        self._last_story_blueprint_warnings = []
        self._last_story_contract_warnings = []
        self._last_story_quality_errors = []
        self._last_story_quality_warnings = []
        self._last_story_cleanup_events = []
        self._last_story_word_counts = {}
        self._last_story_scene_word_counts = {}
        project_root = Path(getattr(self, "project_root", None) or Path.cwd())
        stale_artifacts = [project_root / "story_author_last_failed.txt"]
        trace_dir = getattr(self, "_trace_dir", None)
        if trace_dir is not None:
            stale_artifacts.append(Path(trace_dir) / "story_author_last_failed.txt")
        for stale_artifact in stale_artifacts:
            try:
                stale_artifact.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            (project_root / "story_architect_last_failure.txt").unlink(missing_ok=True)
        except OSError:
            pass
        fields: dict[str, str] = {}
        beats: dict[int, str] = {}
        cast_line = ""
        for line in str(blueprint or "").splitlines():
            if line.startswith("CAST:"):
                cast_line = line
                continue
            field_match = re.match(
                r"^(LOGLINE|PROTAGONIST_GOAL|OPPOSITION|PRESSURE|STORY_ENGINE|REVERSAL|CLIMAX_CHOICE|RESOLUTION|RELATIONSHIPS|NAMED_ENTITIES|KEY_OBJECTS|SETUP_PAYOFF_MAP|CONTINUITY_LEDGER):\s*(.+)$",
                line,
            )
            if field_match:
                fields[field_match.group(1)] = field_match.group(2).strip()
                continue
            scene_match = re.match(r"^SCENE\s+(\d{2}):\s*(.+)$", line)
            if scene_match:
                beats[int(scene_match.group(1))] = scene_match.group(2).strip()

        required = (
            "LOGLINE", "PROTAGONIST_GOAL", "OPPOSITION", "PRESSURE",
            "STORY_ENGINE", "REVERSAL", "CLIMAX_CHOICE", "RESOLUTION",
            "RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS", "SETUP_PAYOFF_MAP", "CONTINUITY_LEDGER",
        )
        errors: list[str] = []
        missing = [name for name in required if not fields.get(name)]
        if missing:
            errors.append("missing plot architecture fields: " + ", ".join(missing))
        for name, value in fields.items():
            count = len(re.findall(r"\b[\w'’-]+\b", value))
            if name in {"RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS"} and value.casefold() in {"none", "n/a", "-"}:
                count = 0
            minimum = blueprint_field_floor(name)
            if count < minimum and not (name in {"RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS"} and value.casefold() == "none"):
                errors.append(f"{name} is underdeveloped ({count} words; minimum {minimum})")
        if len(beats) != DIRECTOR_STORY_SCENES or set(beats) != set(range(1, DIRECTOR_STORY_SCENES + 1)):
            errors.append(f"expected exactly {DIRECTOR_STORY_SCENES} unique scene beats")
        else:
            for number, beat in beats.items():
                count = len(re.findall(r"\b[\w'’-]+\b", beat))
                if count < blueprint_beat_floor(STORY_PLAN_BEAT_MIN_WORDS):
                    errors.append(f"scene {number:02d} blueprint beat is too short ({count} words)")
                # No upper word-count rejection: AI Story and Expand share this validator.
                # Fuller events and cumulative continuity snapshots are valid when story needs them.
            normalized = [re.sub(r"[^a-z0-9]+", " ", beats[i].casefold()).strip() for i in range(1, DIRECTOR_STORY_SCENES + 1)]
            for index in range(1, len(normalized)):
                a, b = normalized[index - 1], normalized[index]
                if a and b and a == b:
                    errors.append(f"scene {index + 1:02d} repeats the preceding scene beat")
            # Scene-state fields can differ while the actual EVENT is repeated verbatim.
            # An identical consecutive event is a structural duplicate, especially damaging in S10-S12.
            event_texts = [parse_scene_state(beats[i]).get("EVENT", "") for i in range(1, DIRECTOR_STORY_SCENES + 1)]
            for index in range(1, len(event_texts)):
                normalize_event = lambda value: re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()
                left, right = normalize_event(event_texts[index - 1]), normalize_event(event_texts[index])
                if left and right and left == right:
                    finding = f"scene {index + 1:02d} repeats the preceding scene beat"
                    if finding not in errors:
                        errors.append(finding)

        cast_names = self._blueprint_cast_names(blueprint)
        if not cast_line or not cast_names:
            errors.append("CAST line has no valid named people")
        # A source character is a continuity anchor, not an optional suggestion.
        if mode == EXPAND_USER_STORY_MODE:
            known = set()
            for name in cast_names:
                known.add(EntityResolver.normalize(name))
                known.add(EntityResolver.normalize(EntityResolver.strip_honorific(name)))
            missing_sources = [
                name for name in (source_character_names or [])
                if EntityResolver.normalize(name) not in known
                and EntityResolver.normalize(EntityResolver.strip_honorific(name)) not in known
            ]
            if missing_sources:
                errors.append("Architect dropped source character(s): " + ", ".join(missing_sources))
        errors.extend(validate_blueprint_state_contract(blueprint, DIRECTOR_STORY_SCENES))
        errors, soft_findings = split_contract_findings(errors)
        if soft_findings:
            # Full warning details are persisted in story_run_diagnostics.json/.txt and
            # the existing call trace. Do not leak them into notebook/telemetry stdout.
            self._last_story_blueprint_warnings = list(dict.fromkeys(soft_findings))
        if errors:
            self._last_story_quality_errors = list(dict.fromkeys(errors))
            reason = (
                f"Story Architect rejected before prose generation [contracts {CONTRACTS_REVISION}]: "
                + "; ".join(self._last_story_quality_errors[:16])
                + "."
            )
            self._save_story_run_diagnostics(
                status="failed", stage="ai_story_architect_validation", reason=reason,
            )
            raise RuntimeError(reason)
        self._last_story_quality_errors = []
        self._save_story_run_diagnostics(status="passed", stage="ai_story_architect_validation")

    def _generate_story_once(
        self,
        mode: str,
        user_input: str,
        story_system: str,
        story_user: str,
        *,
        temperature: float,
        top_p: float,
        source_character_names: list[str],
        story_blueprint: str | None = None,
    ) -> tuple[str, bool]:
        """Run one primary Author pass, with one conditional hard-gate revision and draft preservation."""
        self._last_story_raw_output = ""
        self._last_story_draft = ""
        self._last_story_quality_errors = []
        self._last_story_quality_warnings = []
        self._last_story_contract_warnings = []
        self._last_story_cleanup_events = []
        self._last_story_word_counts = {}
        self._last_story_scene_word_counts = {}
        for previous_failure in (
            Path(getattr(self, "project_root", Path.cwd())) / "story_author_last_failed.txt",
            (Path(getattr(self, "_trace_dir")) / "story_author_last_failed.txt") if getattr(self, "_trace_dir", None) else None,
            Path(getattr(self, "project_root", Path.cwd())) / "story_author_first_failed.txt",
        ):
            if previous_failure is not None:
                try:
                    previous_failure.unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            result = self._run_author_with_one_revision(
                mode,
                user_input,
                story_system,
                story_user,
                temperature=temperature,
                top_p=top_p,
                source_character_names=source_character_names,
                story_blueprint=story_blueprint,
            )
            self._save_story_run_diagnostics(
                status="passed", stage="ai_story_author_validation" if mode == AI_STORY_MODE else "expand_story_author_validation",
                word_count=len(re.findall(r"\b[\w'’-]+\b", result[0] or "")),
            )
            return result
        except Exception as exc:
            if not getattr(self, "_last_story_quality_errors", None):
                self._last_story_quality_errors = [str(exc)]
            raw_text = str(getattr(self, "_last_story_raw_output", "") or "")
            processed_text = str(getattr(self, "_last_story_draft", "") or "")
            if raw_text or processed_text:
                self._save_failed_story_draft(
                    raw_text,
                    raw_story=raw_text,
                    processed_story=processed_text,
                    reason=f"{type(exc).__name__}: {exc}",
                    word_count=len(re.findall(r"\b[\w'’-]+\b", processed_text or raw_text)),
                    stage="author_post_generation_rejection",
                )
            self._save_story_run_diagnostics(
                status="failed", stage="ai_story_author_validation" if mode == AI_STORY_MODE else "expand_story_author_validation",
                reason=f"{type(exc).__name__}: {exc}",
                word_count=len(re.findall(r"\b[\w'’-]+\b", processed_text or raw_text)),
            )
            raise

    # Hard because they are production limits (scene topology, spoken-line length for the 141-frame shots).
    _STRUCTURAL_STORY_FINDINGS = (
        "scene paragraphs", "near-duplicate scene blocks", "spoken quote pairs", "spoken line longer than",
        "unrostered", "title-contaminated", "out-of-range", "unseeded named person",
    )
    _SEMANTIC_STORY_FINDINGS = (
        "CAST continuity", "Author plant in scene", "Author payoff in scene", "climax choice", "does not enact",
        "substantial dialogue is repeated", "unseeded relationship", "unseeded/altered relationship",
        "unseeded named project", "dead character", "does not show",
    )

    def _is_structural_story_finding(self, finding) -> bool:
        text = str(finding)
        if any(marker in text for marker in self._STRUCTURAL_STORY_FINDINGS):
            return True
        return not any(marker in text for marker in self._SEMANTIC_STORY_FINDINGS)

    @staticmethod
    def _author_revision_eligible(problems) -> bool:
        return any(
            (
                "CAST continuity:" in str(problem)
                and ("disappears from planned scenes" in str(problem) or "never appears in the story" in str(problem))
            )
            or "substantial dialogue is repeated across scenes" in str(problem)
            or "Author plant in scene" in str(problem)
            or "Author payoff in scene" in str(problem)
            or "scene 10 climax choice" in str(problem).casefold()
            or "scene 10 does not enact" in str(problem).casefold()
            or "dead character" in str(problem)
            or "unseeded relationship" in str(problem)
            for problem in problems
        )

    def _run_author_with_one_revision(self, mode, user_input, story_system, story_user, **kwargs):
        """One primary Author pass; after a returned draft fails validation, allow one informed revision.

        A first draft that passes with a healthy ending costs exactly one model call (a passing draft with a
        starved ending may spend the one revision on a safe, fall-back-protected tail rebalance). Infrastructure failures (HTTP errors, a hit
        token ceiling, no draft at all) are never retried, because a revision would not change them.
        """
        from planner.qwen_director_runtime import StoryTruncated

        # Never let stale state from an earlier run turn an infrastructure/format failure into a content revision.
        self._last_story_draft = ""
        self._last_story_raw_output = ""
        self._last_story_quality_errors = []
        self._last_story_quality_warnings = []
        self._author_revision_spent = False
        self._author_needs_review = []
        try:
            return self._generate_story_once_impl(mode, user_input, story_system, story_user, **kwargs)
        except RuntimeError as first:
            draft = str(getattr(self, "_last_story_draft", "") or "").strip()
            problems = list(getattr(self, "_last_story_quality_errors", None) or []) or [str(first)]
            revision_eligible = self._author_revision_eligible(problems)
            if (
                int(STORY_AUTHOR_REVISION_RETRIES) < 1
                or not draft
                or not revision_eligible
                or isinstance(first, StoryTruncated)
                or "vLLM request failed" in str(first)
            ):
                raise
            self._save_failed_story_draft(
                str(getattr(self, "_last_story_raw_output", "") or draft),
                raw_story=str(getattr(self, "_last_story_raw_output", "") or draft),
                processed_story=draft,
                reason=f"first draft rejected, one revision follows: {first}",
                word_count=len(re.findall(r"\b[\w'’-]+\b", draft)),
                stage="author_first_draft_rejected",
            )
            # The revision's own rejection overwrites story_author_last_failed.txt; keep the first draft too.
            try:
                first_copy = Path(getattr(self, "project_root", Path.cwd())) / "story_author_last_failed.txt"
                if first_copy.exists():
                    shutil.copyfile(first_copy, first_copy.with_name("story_author_first_failed.txt"))
            except OSError:
                pass
            if isinstance(getattr(self, "_qwen_telemetry", None), dict):
                self._qwen_telemetry["author_revision_cycles"] = int(
                    self._qwen_telemetry.get("author_revision_cycles", 0) or 0
                ) + 1
            self._emit_progress("Author", "conditional quality revision 1/1")
            locked_prefix = ""
            revision_user = ""
            continuation = self._story_continuation_plan(draft, problems, base_user=story_user)
            if continuation:
                revision_user, locked_prefix = continuation
                print(
                    "[QWEN] story_author revision=1/1 mode=continue_second_half "
                    f"locked_scenes={DIRECTOR_STORY_SCENES // 2}; first half kept verbatim, no repair call",
                    flush=True,
                )
            else:
                revision_user = self._story_expansion_user(draft, base_user=story_user)
            if continuation:
                pass
            elif revision_user:
                # Rebuild from the validated Architect plan. Do not lock the revision to a defective draft's
                # duplicated/unfinished events; use the failed prose only to target thin or repeated scenes.
                print("[QWEN] story_author revision=1/1 mode=rebuild_from_validated_architecture", flush=True)
            elif (scene_plan := self._story_scene_patch_plan(draft, problems, base_user=story_user)):
                revision_user, patch_scenes = scene_plan
                kwargs = {**kwargs, "scene_patch": {"draft": draft, "scenes": patch_scenes}}
                print(
                    f"[QWEN] story_author revision=1/1 mode=rewrite_flagged_scenes scenes={patch_scenes}; "
                    "all other scenes kept verbatim, no repair call",
                    flush=True,
                )
            else:
                revision_user = story_user + self._revision_feedback(problems, "story")
                revision_user = revision_user.replace("Return the complete revised story in the required JSON schema only.", "")
                found = [int(m) for m in re.findall(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\]", draft)]
                if found and found != list(range(1, DIRECTOR_STORY_SCENES + 1)):
                    spent = len(re.findall(r"\b[\w'’-]+\b", draft)) // max(1, len(found))
                    per_scene = int(STORY_WORDS_PER_SCENE)
                    revision_user += (
                        f"\nPACING: the previous draft contained only {len(found)} complete scene markers and averaged "
                        f"about {spent} words per scene. Return all {DIRECTOR_STORY_SCENES} scenes at about "
                        f"{per_scene} words each, with a complete final resolution."
                    )
                prev_words = len(re.findall(r"\b[\w'’-]+\b", draft))
                revision_user += (
                    f"\nLENGTH GUARD: the previous draft had {prev_words} words. Fix ONLY the findings above; keep every "
                    f"other scene's events and detail, and do not shorten or summarize. The corrected story must again "
                    f"have all {DIRECTOR_STORY_SCENES} scenes at about {int(STORY_WORDS_PER_SCENE)} words each and at least "
                    f"{int(STORY_ACCEPT_MIN_WORDS) + 100} words in total. Do not mention any wife, husband, child, parent "
                    f"or other relative unless the Architect's RELATIONSHIPS field lists it, and do not let a character who "
                    f"has died act or speak after their death scene."
                )
                print(f"[QWEN] story_author revision=1/1 mode=rewrite reason_count={len(problems)}", flush=True)
            self._last_story_raw_output = ""
            self._last_story_draft = ""
            self._last_story_quality_errors = []
            self._last_story_scene_word_counts = {}
            if locked_prefix:
                kwargs = {**kwargs, "locked_prefix": locked_prefix}
            self._author_revision_spent = True
            return self._generate_story_once_impl(
                mode, user_input, story_system, revision_user, **kwargs,
            )

    @staticmethod
    def _splice_scene_patch(draft: str, model_text: str, scenes: list[int]) -> str:
        """Re-attach every approved scene of the first draft verbatim and take only the requested scenes from the model."""
        marker = re.compile(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\][ \t]*(?:\n|[ \t]+|$)")
        old = [re.sub(r"^\s*\[\[SCENE_\d{2}\]\]\s*", "", part.strip()) for part in re.split(r"\n\s*\n+", str(draft or "")) if part.strip()]
        wanted = sorted(set(int(n) for n in scenes))
        hits = list(marker.finditer(model_text))
        found = [int(m.group(1)) for m in hits]
        if len(old) != int(DIRECTOR_STORY_SCENES) or found != wanted:
            raise ValueError(
                f"Scene revision must contain exactly scene markers {wanted} (found {found}). "
                "The approved scenes were not changed and nothing was repaired locally."
            )
        new_text: dict[int, str] = {}
        for index, hit in enumerate(hits):
            end = hits[index + 1].start() if index + 1 < len(hits) else len(model_text)
            body = re.sub(r"\s*\n\s*", " ", model_text[hit.end():end].strip())
            if not body:
                raise ValueError(f"Scene revision returned an empty SCENE_{found[index]:02d}.")
            new_text[found[index]] = body
        return "\n\n".join(
            f"[[SCENE_{number:02d}]] {new_text.get(number, old[number - 1])}"
            for number in range(1, int(DIRECTOR_STORY_SCENES) + 1)
        )

    @staticmethod
    def _story_scene_patch_plan(draft: str, problems: list[str], *, base_user: str) -> tuple[str, list[int]] | None:
        """Plan an Author revision that rewrites only the scenes the hard gate named (one request, local splice).

        A full re-ask makes Qwen summarize: the last run shrank from 1,660 to 1,036 words and died on the 1,400 floor.
        Returns (revision_user, scene_numbers) or None when any finding cannot be tied to specific scenes.
        """
        if not base_user.strip():
            return None
        paragraphs = [
            re.sub(r"^\s*\[\[SCENE_\d{2}\]\]\s*", "", part.strip())
            for part in re.split(r"\n\s*\n+", str(draft or "")) if part.strip()
        ]
        total = int(DIRECTOR_STORY_SCENES)
        if len(paragraphs) != total:
            return None
        targets: set[int] = set()
        for problem in problems:
            text = str(problem)
            found = False
            for pattern in (
                r"Author (?:payoff|plant) in scene\s+0*(\d+)",
                r"^Scene\s+0*(\d+)\s+does not (?:show|enact)",
                r"scene\s+0*(\d+)\s+climax choice",
                r"scene\s+0*(\d+)\s+does not enact",
            ):
                match = re.search(pattern, text, re.I)
                if match:
                    targets.add(int(match.group(1)))
                    found = True
                    break
            if found:
                continue
            term = re.search(r"unseeded[^:]*(?:relationship|relative)[^:]*:\s*([A-Za-z' -]+?)\s*$", text, re.I)
            if term:
                word = term.group(1).strip().split()[-1]
                hit = [i for i, para in enumerate(paragraphs, 1) if re.search(rf"\b{re.escape(word)}s?\b", para, re.I)]
                if not hit:
                    return None
                targets.update(hit)
                continue
            cast = re.search(r"CAST continuity: '[^']+' disappears from planned scenes? ([\d,\- and]+?) and reappears in scene\s+0*(\d+)", text, re.I)
            if cast:
                span = [int(v) for v in re.findall(r"\d+", cast.group(1))]
                hit = list(range(min(span), max(span) + 1)) if span else []
                if not hit or len(hit) > 3:
                    return None
                targets.update(hit)
                continue
            dead = re.search(r"dead character '([^']+)' physically acts/speaks after scene\s+0*(\d+)", text, re.I)
            if dead:
                names = [n for n in re.split(r"\s+", dead.group(1)) if len(n) >= 3]
                after = int(dead.group(2))
                hit = [
                    i for i, para in enumerate(paragraphs, 1)
                    if i > after and any(re.search(rf"\b{re.escape(n)}\b", para) for n in names)
                ]
                if not hit:
                    return None
                targets.update(hit)
                continue
            return None
        targets = {n for n in targets if 1 <= n <= total}
        if not targets or len(targets) > 5:
            return None
        order = sorted(targets)
        findings = "\n".join("- " + " ".join(str(p).split())[:300] for p in problems)
        current = []
        for n in order:
            current.append(f"CURRENT SCENE {n:02d} ({len(paragraphs[n - 1].split())} words):\n{paragraphs[n - 1]}")
        context = []
        for n in order:
            if n > 1 and (n - 1) not in targets:
                context.append(f"Scene {n - 1:02d} ends: ...{' '.join(paragraphs[n - 2].split()[-45:])}")
            if n < total and (n + 1) not in targets:
                context.append(f"Scene {n + 1:02d} begins: {' '.join(paragraphs[n].split()[:45])}...")
        wanted_words = max(int(STORY_WORDS_PER_SCENE), max(len(paragraphs[n - 1].split()) for n in order))
        wanted_words = min(wanted_words, int(STORY_WRITER_WORDS_PER_SCENE))
        revision_user = (
            base_user.rstrip()
            + "\n\nAUTHOR SCENE REVISION — THIS OVERRIDES THE EARLIER INSTRUCTION TO WRITE ALL "
            + f"{total} BLOCKS. The draft is approved except for the scenes named below; every other scene is kept "
            + "word for word by the application. These hard checks failed:\n"
            + findings
            + "\n\nREWRITE ONLY SCENE " + ", ".join(f"{n:02d}" for n in order) + ".\n\n"
            + "\n\n".join(current)
            + ("\n\nCONTEXT (do not rewrite):\n" + "\n".join(context) if context else "")
            + f"\n\nFor each rewritten scene follow the VALIDATED PLOT ARCHITECTURE for that scene. Show the named "
            + "character physically doing the required action inside the scene itself, with its visible consequence "
            + "(an intention or a later claim does not count). Keep what already works in the current text. "
            + f"Write about {wanted_words} words per scene (firm ceiling {int(STORY_WRITER_WORDS_PER_SCENE)}), one "
            + "paragraph each. Do not mention a wife, husband, child, parent or other relative unless the "
            + "architecture's RELATIONSHIPS lists it, and never let a dead character act or speak after their "
            + "death scene. Return ONLY the rewritten scene blocks, each starting with its [[SCENE_NN]] marker, in order."
        )
        return revision_user, order

    @staticmethod
    def _splice_locked_prefix(locked_text: str, model_text: str) -> str:
        """Combine locked scenes with the model's continuation, guaranteeing the locked scenes are untouched.

        The model must return exactly the continuation markers. If it ignores the instruction and returns
        every scene, its versions of the locked scenes are discarded; only the continuation scenes are kept.
        """
        marker = re.compile(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\][ \t]*(?:\n|[ \t]+|$)")
        total = int(DIRECTOR_STORY_SCENES)
        locked_count = len(marker.findall(locked_text))
        wanted = list(range(locked_count + 1, total + 1))
        found = [int(m.group(1)) for m in marker.finditer(model_text)]
        if found == list(range(1, total + 1)):
            cut = list(marker.finditer(model_text))[locked_count].start()
            model_text = model_text[cut:]
        elif found != wanted:
            raise ValueError(
                f"Continuation must contain exactly scene markers {wanted[0]:02d}-{wanted[-1]:02d} "
                f"(found {found}). The locked scenes were not changed and nothing was repaired locally."
            )
        return locked_text.strip() + "\n\n" + model_text.lstrip()

    @staticmethod
    def _story_continuation_plan(
        draft: str, problems: list[str], *, base_user: str, force: bool = False,
    ) -> tuple[str, str] | None:
        """Plan a revision that keeps a healthy first half and rewrites only the collapsed second half.

        Observed failure: a single non-thinking completion degrades in its second half (copied scenes,
        looping countdowns, 75-word endings). Re-asking for all twelve scenes repeats the same collapse.
        This still costs exactly one model request: the revision writes only scenes 07-12, with scenes
        01-06 supplied verbatim as locked context, and the first half is re-attached locally.
        Returns (revision_user, locked_prefix) or None when a full rebuild is the safer choice.
        """
        if not base_user.strip():
            return None
        # Only length/duplication failures are safe to carry a locked first half through.
        if not force and (not problems or not all(
            re.search(r"below the (?:configured )?minimum|minimum accepted length|near-duplicate", str(p), re.I)
            for p in problems
        )):
            return None
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", str(draft or "")) if part.strip()]
        total_scenes = int(DIRECTOR_STORY_SCENES)
        if len(paragraphs) != total_scenes or total_scenes < 4:
            return None
        split = total_scenes // 2
        counts = [len(re.findall(r"\b[\w'’-]+\b", part)) for part in paragraphs]
        if min(counts[:split]) < max(70, int(STORY_SCENE_HARD_FLOOR_WORDS)):
            return None
        norm = [re.sub(r"[^a-z0-9]+", " ", part.casefold()).strip() for part in paragraphs]
        for left in range(split):
            for right in range(left + 1, split):
                if SequenceMatcher(None, norm[left], norm[right]).ratio() >= 0.90:
                    return None
        locked_words = sum(counts[:split])
        remaining = total_scenes - split
        # Ask for the configured allocation, kept close to the locked half's own pace (so the tail is not
        # starved) and large enough to clear the floor with margin for under-delivery. The writer soft
        # maximum caps the request; it is not a mandatory per-scene target.
        head_avg = locked_words / split
        per_scene = max(int(STORY_WORDS_PER_SCENE), int(0.85 * head_avg + 0.999))
        needed = int(STORY_ACCEPT_MIN_WORDS) + 250 - locked_words
        per_scene = max(per_scene, -(-needed // remaining))
        per_scene = min(per_scene, max(int(STORY_WRITER_WORDS_PER_SCENE), -(-needed // remaining)))
        locked_blocks = "\n\n".join(
            f"[[SCENE_{index:02d}]] {text}" for index, text in enumerate(paragraphs[:split], 1)
        )
        last_marker = f"[[SCENE_{total_scenes:02d}]]"
        revision_user = (
            base_user.rstrip()
            + "\n\nAUTHOR CONTINUATION — THIS OVERRIDES THE EARLIER INSTRUCTION TO WRITE ALL "
            + f"{total_scenes} BLOCKS. Scenes 01-{split:02d} below are approved and locked; do not repeat, "
            + "summarize or rewrite them. The previous draft's second half failed (too short, copied scenes or "
            + "looping beats).\n\nLOCKED SCENES:\n"
            + locked_blocks
            + f"\n\nWrite ONLY [[SCENE_{split + 1:02d}]] through {last_marker} ({remaining} blocks). Continue "
            + f"directly from the final situation of Scene {split:02d} and follow the VALIDATED PLOT ARCHITECTURE "
            + f"for scenes {split + 1:02d}-{total_scenes:02d} as the authority for events, order, locations, object "
            + f"states, climax and resolution. Write about {per_scene} words per scene "
            + f"(up to {int(STORY_WRITER_WORDS_PER_SCENE)} when a scene needs more room). Every scene dramatizes its "
            + "own planned event with new action, evidence and consequence; never reuse a sentence, action, "
            + "countdown reading or setup from any earlier scene, and keep any timer, count or damage state "
            + f"moving in one consistent direction. Give Scenes {total_scenes - 4:02d}-{total_scenes:02d} the same "
            + f"depth as the locked scenes and finish the full resolution and aftermath in {last_marker}. Do not add "
            + "characters outside the validated CAST. Return only the "
            + f"{remaining} scene blocks, each starting with its [[SCENE_NN]] marker."
        )
        return revision_user, locked_blocks

    @staticmethod
    def _story_expansion_user(draft: str, *, base_user: str = "") -> str:
        """Build one targeted revision from the validated architecture, not from defective prose."""
        source = str(draft or "").strip()
        marker_matches = list(re.finditer(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\][ \t]*(?:\n|$)", source))
        markers = [int(match.group(1)) for match in marker_matches]
        if markers:
            if markers != list(range(1, DIRECTOR_STORY_SCENES + 1)):
                return ""
            paragraphs = [
                source[match.end():(marker_matches[index + 1].start() if index + 1 < len(marker_matches) else len(source))].strip()
                for index, match in enumerate(marker_matches)
            ]
        else:
            paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", source) if part.strip()]
        if len(paragraphs) != DIRECTOR_STORY_SCENES or not base_user.strip():
            return ""
        counts = [len(re.findall(r"\b[\w'’-]+\b", part)) for part in paragraphs]
        normalized = [re.sub(r"[^a-z0-9]+", " ", part.casefold()).strip() for part in paragraphs]
        duplicate_pairs = []
        for left in range(len(normalized)):
            for right in range(left + 1, len(normalized)):
                if min(counts[left], counts[right]) < 45:
                    continue
                similarity = SequenceMatcher(None, normalized[left], normalized[right]).ratio()
                if similarity >= 0.90:
                    duplicate_pairs.append((left + 1, right + 1, similarity))
        if (sum(counts) >= STORY_ACCEPT_MIN_WORDS
                and min(counts) >= STORY_SCENE_HARD_FLOOR_WORDS
                and not duplicate_pairs):
            return ""
        thin = [f"Scene {i:02d}: {count} words" for i, count in enumerate(counts, 1) if count < 115]
        listing = "; ".join(f"{i:02d}={count}" for i, count in enumerate(counts, 1))
        duplicates = (
            "; ".join(f"Scenes {a:02d} and {b:02d} are near-duplicates ({ratio:.0%} similarity)"
                       for a, b, ratio in duplicate_pairs)
            if duplicate_pairs else "none detected"
        )
        thin_text = "; ".join(thin) if thin else "none"
        return (
            base_user.rstrip()
            + "\n\nAUTHOR REVISION — REBUILD FROM THE VALIDATED ARCHITECTURE. The previous prose draft failed its "
            + f"length/scene-depth contract: {sum(counts)} words after normalization; the required floor is "
            + f"{STORY_ACCEPT_MIN_WORDS}. Scene lengths (01-12): {listing}. Underdeveloped scenes: {thin_text}. "
            + f"Repeated-scene check: {duplicates}.\n"
            + f"Return a complete new version of all {DIRECTOR_STORY_SCENES} scenes using the VALIDATED PLOT ARCHITECTURE "
            + "above as the authority for cast, events, scene order, locations, object states, climax, and resolution. "
            + f"Target {STORY_TARGET_WORDS} words overall, roughly {STORY_WORDS_PER_SCENE} per scene on average "
            + f"(up to {STORY_WRITER_WORDS_PER_SCENE} when a scene needs more room); never fall "
            + f"below {STORY_ACCEPT_MIN_WORDS} words overall. Give every scene enough room for its full event and handoff; "
            + "prioritize the underdeveloped scenes and rewrite any repeated scene as its own distinct planned event. "
            + "Do not pad, duplicate paragraphs, repeat the same unresolved action, or compress Scenes 08-12. Preserve "
            + "every Architect-approved cast member and give each visible character a concrete action or reaction in "
            + "their listed scenes. Do not add new characters beyond the validated CAST. Keep the source's defining "
            + "facts and outcome. Return only the twelve scene markers and finished prose."
        )

    def _author_write_part(
        self, system: str, user: str, *, mode: str, call_name: str, failure_prefix: str, budget: int,
        min_tokens: int, temperature: float, top_p: float,
    ) -> tuple[str, str]:
        """One non-thinking Author request. Returns (usable text, text as generated)."""
        from planner.qwen_director_runtime import DIRECTOR_VLLM_SEED, StoryTruncated

        try:
            raw = self._chat_text(
                system,
                user,
                minimum_completion=350,
                minimum_output_tokens=min_tokens,
                temperature=temperature,
                top_p=top_p,
                call_name=call_name,
                max_completion=budget,
                disable_thinking=True,
                seed=(DIRECTOR_VLLM_SEED if mode == EXPAND_USER_STORY_MODE else random.randint(1, 2**31 - 1)),
                creative=True,
            )
        except StoryTruncated as exc:
            # A token-capped response is an infrastructure/output-completeness failure, not a returned
            # story-quality draft. Preserve it for diagnosis but never salvage it into a draft or spend
            # the one conditional quality revision on it.
            original = str(exc.partial or "")
            self._last_story_raw_output = original
            self._last_story_draft = ""
            reason = f"{failure_prefix}Author completion hit its {budget}-token ceiling before a complete story was returned. The conditional quality revision is reserved for genuine cast-continuity, repeated substantial dialogue, or unshown decisive-payoff failures; truncation is not eligible."
            self._last_story_quality_errors = [reason]
            try:
                self._save_failed_story_draft(
                    original, raw_story=original, processed_story="", reason=reason,
                    word_count=len(re.findall(r"\b[\w'’-]+\b", original)), stage="author_truncated_output",
                )
            except Exception:
                pass
            raise StoryTruncated(reason, partial=original) from exc
        return str(raw or ""), str(raw or "")

    def _generate_story_once_impl(
        self,
        mode: str,
        user_input: str,
        story_system: str,
        story_user: str,
        *,
        temperature: float,
        top_p: float,
        source_character_names: list[str],
        story_blueprint: str | None = None,
        locked_prefix: str = "",
        scene_patch: dict | None = None,
    ) -> tuple[str, bool]:
        """Write one complete story completion in non-thinking mode from the causal blueprint.

        The outer wrapper may issue one conditional revision only after this returned draft
        fails a hard contract. Each invocation of this method is exactly one completion; it
        never retries internally. Paragraph topology is normalized deterministically.
        """
        call_name = (
            "ai_story_text_pass"
            if mode == AI_STORY_MODE
            else "expand_story_text_pass"
        )
        failure_prefix = (
            "AI Story generation failed validation: "
            if mode == AI_STORY_MODE
            else "Expand Story generation failed validation: "
        )
        # The YAML global ceiling remains authoritative; the dedicated non-thinking
        # author cap keeps output bounded without spending its allowance on reasoning.
        # The runtime further clamps each request to available 8K-context headroom.
        story_min_output_tokens = DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS
        story_budget = min(
            int(DIRECTOR_STORY_MAX_TOKENS),
            int(DIRECTOR_STORY_WRITER_MAX_TOKENS),
        )
        temperature = float(temperature)
        top_p = float(top_p)
        print(
            f"[QWEN] story_writer=nonthinking max_tokens={story_budget} temperature={temperature:.2f} "
            f"top_p={top_p:.2f} min_tokens={story_min_output_tokens} "
            f"request_mode=single_completion author_revision_limit={STORY_AUTHOR_REVISION_RETRIES} "
            "revision=conditional_on_returned_draft_rejection infrastructure_retries=0 repairs=0",
            flush=True,
        )
        part_kwargs = dict(
            mode=mode, call_name=call_name, failure_prefix=failure_prefix, budget=story_budget,
            min_tokens=story_min_output_tokens, temperature=temperature, top_p=top_p,
        )
        self._emit_progress(
            "Author",
            "conditional quality revision" if "AUTHOR REVISION" in str(story_user or "") else "writing 12 scene blocks",
        )
        raw, original = self._author_write_part(story_system, story_user, **part_kwargs)
        self._last_story_raw_output = original

        locked_text = str(locked_prefix or "").strip()
        if locked_text:
            self._last_story_raw_output = locked_text + "\n\n" + str(original or "")
        raw = self._strip_story_markdown_emphasis(raw)
        raw, cleanup_reason = self._strip_story_nonprose_tail(raw)
        if cleanup_reason:
            self._last_story_cleanup_events.append(cleanup_reason)
            print(f"[QWEN] story_cleanup={cleanup_reason}", flush=True)
        raw = self._reflow_story_paragraphs(raw)
        if locked_text:
            # Continuation revision: accept ONLY the continuation scenes from the model and re-attach the
            # approved first half verbatim, locally (no model call).
            try:
                raw = self._splice_locked_prefix(locked_text, str(raw or ""))
            except ValueError as exc:
                self._last_story_draft = str(raw or "")
                raise RuntimeError(failure_prefix + str(exc)) from exc
        if scene_patch:
            # Scene revision: accept ONLY the rewritten scenes from the model; every other scene of the first draft
            # is re-attached verbatim, locally (no model call). A rejected scene cannot shrink the whole story.
            try:
                raw = self._splice_scene_patch(str(scene_patch.get("draft") or ""), str(raw or ""), list(scene_patch.get("scenes") or []))
            except ValueError as exc:
                self._last_story_draft = str(raw or "")
                raise RuntimeError(failure_prefix + str(exc)) from exc
        self._last_story_draft = str(raw or "")
        try:
            raw = self._coerce_story_to_scene_paragraphs(raw)
        except ValueError as exc:
            raise RuntimeError(failure_prefix + str(exc)) from exc
        if not str(raw or "").strip():
            raise RuntimeError(failure_prefix + "Qwen returned an empty story after non-prose cleanup.")
        initial_scene_count = len([part for part in re.split(r"\n\s*\n+", raw) if part.strip()])
        self._last_story_draft = str(raw or "")
        if initial_scene_count != DIRECTOR_STORY_SCENES:
            raise RuntimeError(
                failure_prefix
                + f"Author returned {initial_scene_count} scene paragraphs; exactly {DIRECTOR_STORY_SCENES} are required. "
                "Scene boundaries were preserved; no local split, merge, or repair was applied. "
                "The outer Author policy may issue one conditional revision for this rejected draft."
            )
        self._last_story_draft = raw

        # Log output length before cleanup. The acceptance floor is checked after cleanup,
        # so harmless deterministic cleanup cannot leave a too-short story marked successful.
        usable_words = len(re.findall(r"\b[\w'’-]+\b", raw))
        self._last_story_word_counts["after_raw_prose_normalization"] = usable_words
        self._last_story_scene_word_counts = {
            f"scene_{index:02d}": len(re.findall(r"\b[\w'’-]+\b", paragraph))
            for index, paragraph in enumerate(re.split(r"\n\s*\n+", raw), 1) if paragraph.strip()
        }
        print(
            f"[QWEN] story_length words={usable_words} "
            f"target_guidance={STORY_TARGET_WORDS} "
            f"average_scene_guidance={STORY_WORDS_PER_SCENE} "
            f"scene_firm_cap={STORY_WRITER_WORDS_PER_SCENE}",
            flush=True,
        )
        # One paragraph per configured scene is enforced before quality checks. The
        # scene marker parser above never manufactures missing beats from prose.
        candidate = str(raw or "").strip()

        self._last_story_contract_warnings = []
        try:
            candidate = self._validate_story_output_contracts(
                mode,
                user_input,
                candidate,
                source_character_names=source_character_names,
                strict=True,
            )
            self._last_story_draft = str(candidate or "")
        except RuntimeError:
            raise

        # Never accept a dangling generation tail; retain only complete sentence boundaries.
        candidate, removed_duplicate_ending = self._trim_repeated_terminal_sentence(candidate)
        if removed_duplicate_ending:
            self._last_story_cleanup_events.append("removed exact duplicate terminal sentence")
            print("[QWEN] story_cleanup=removed_exact_duplicate_terminal_sentence", flush=True)

        candidate = self._normalize_story_quotes(candidate)
        candidate, duplicate_block_events = self._remove_repeated_adjacent_scene_block(
            candidate, minimum_words=self._story_min_words,
        )
        if duplicate_block_events:
            self._last_story_cleanup_events.extend(duplicate_block_events)
            for event in duplicate_block_events:
                print(f"[QWEN] story_cleanup={event}", flush=True)
        candidate = self._scrub_stock_phrases(candidate)
        candidate = re.sub(r"\s*[:;]\s*(?=[.!?])", "", self._scrub_unsourced_years(candidate, user_input))
        self._last_story_draft = str(candidate or "")
        word_count = len(re.findall(r"\b[\w'’-]+\b", candidate))
        self._last_story_word_counts["after_cleanup"] = word_count
        print(f"[QWEN] story_length_after_cleanup words={word_count}", flush=True)
        if candidate and not self._ends_cleanly(candidate):
            trimmed = self._trim_to_last_sentence(candidate)
            if not trimmed:
                raise RuntimeError(
                    failure_prefix + "The cleaned story ends mid-sentence and cannot be safely trimmed "
                    "without a safe complete-sentence boundary. No local retry or repair was attempted; "
                    "the outer Author revision policy may issue one conditional revision."
                )
            candidate = trimmed
            self._last_story_draft = str(candidate or "")
            word_count = len(re.findall(r"\b[\w'’-]+\b", candidate))
        self._last_story_scene_word_counts = {
            f"scene_{index:02d}": len(re.findall(r"\b[\w'’-]+\b", paragraph))
            for index, paragraph in enumerate(re.split(r"\n\s*\n+", candidate), 1) if paragraph.strip()
        }
        if word_count < self._story_min_words:
            reason = (
                f"Final story has {word_count} words, below the configured minimum of "
                f"{self._story_min_words}. The current completion was not locally repaired; "
                "the outer Author revision policy may issue one conditional revision."
            )
            self._last_story_quality_errors = [reason]
            raise RuntimeError(failure_prefix + reason)
        paragraph_count = len([
            part for part in re.split(r"\n\s*\n+", candidate) if part.strip()
        ])
        if paragraph_count != DIRECTOR_STORY_SCENES:
            raise RuntimeError(
                failure_prefix
                + f"Final story topology must contain exactly {DIRECTOR_STORY_SCENES} scene paragraphs "
                f"(got {paragraph_count}). No local paragraph reshaping was attempted; "
                "the outer Author revision policy may issue one conditional revision."
            )
        # Run the completion contract again after deterministic quote/stock cleanup.
        # It is local validation only; no repair request is ever sent.
        self._validate_story_completion_contract(mode, candidate)
        blocking = self._story_hard_quality_errors(candidate, story_blueprint, user_input)
        self._last_story_quality_errors = list(blocking)
        if blocking and not any(self._is_structural_story_finding(b) for b in blocking) and (
            getattr(self, "_author_revision_spent", False)
            or int(STORY_AUTHOR_REVISION_RETRIES) < 1
            or not self._author_revision_eligible(blocking)
        ):
            print(
                f"[QWEN] story_author needs_review unresolved_findings={len(blocking)} "
                "(non-structural; the one revision is spent or not applicable, the story is kept and findings are recorded)",
                flush=True,
            )
            for item in blocking:
                print(f"[QWEN]   unresolved: {item[:220]}", flush=True)
            self._author_needs_review = list(dict.fromkeys([*getattr(self, "_author_needs_review", []), *blocking]))
            self._last_story_quality_warnings = list(dict.fromkeys([
                *(getattr(self, "_last_story_quality_warnings", []) or []), *blocking,
            ]))
            self._last_story_quality_errors = []
            blocking = []
        if blocking:
            raise RuntimeError(
                failure_prefix + "hard story-quality gate rejected the single Author draft: "
                + "; ".join(blocking[:12])
                + ". No local repair was attempted; the outer Author revision policy may issue one conditional revision."
            )
        issues = self._story_quality_issues(candidate)
        issues.extend(self._story_cast_contract_issues(candidate, story_blueprint))
        issues.extend(self._story_sentence_contract_issues(candidate))
        issues.extend(self._story_craft_issues(candidate))
        self._last_story_quality_warnings = list(dict.fromkeys([
            *(getattr(self, "_last_story_quality_warnings", []) or []), *issues,
        ]))
        # Advisory detail is available in story_run_diagnostics.json/.txt only.
        # Keep notebook/telemetry output reserved for concise stage and failure status.
        return candidate, True

    def _story_hard_quality_errors(
        self,
        story: str,
        story_blueprint: str | None,
        source_story: str = "",
    ) -> list[str]:
        """Deterministic hard gates for duplication, dialogue fit and grounding.

        Style heuristics (stock phrasing, repeated sentence openers, a cast member absent from one scene) are advisory:
        they must not discard a complete draft and trigger a revision. A hard rejection may receive one
        conditional Author revision; no wording-only revision is permitted.
        """
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", str(story or "")) if p.strip()]
        errors: list[str] = []
        advisories: list[str] = []
        if len(paragraphs) != DIRECTOR_STORY_SCENES:
            return [f"expected {DIRECTOR_STORY_SCENES} scene paragraphs, got {len(paragraphs)}"]

        # A scene copied into another numbered slot is a structural failure, not a stylistic motif.
        scene_norms = [re.sub(r"[^a-z0-9]+", " ", p.casefold()).strip() for p in paragraphs]
        scene_counts = [len(re.findall(r"\b[\w'’-]+\b", p)) for p in paragraphs]
        for left in range(len(scene_norms)):
            for right in range(left + 1, len(scene_norms)):
                if min(scene_counts[left], scene_counts[right]) < 60:
                    continue
                similarity = SequenceMatcher(None, scene_norms[left], scene_norms[right]).ratio()
                if similarity >= 0.90:
                    errors.append(
                        f"scenes {left + 1:02d} and {right + 1:02d} are near-duplicate scene blocks "
                        f"({similarity:.0%} similarity); each scene must dramatize its own planned event"
                    )

        # Repeated substantial dialogue is a story-level defect, not a prose-style preference.
        # Short catchphrases/motifs remain allowed; compare only spoken lines with 5+ words.
        quote_pattern_for_repetition = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
        quoted_lines = []
        for scene_index, paragraph in enumerate(paragraphs, 1):
            for match in quote_pattern_for_repetition.finditer(paragraph):
                quote = next((group for group in match.groups() if group is not None), "")
                tokens = re.findall(r"[a-z0-9']+", quote.casefold())
                if len(tokens) >= 5:
                    quoted_lines.append((scene_index, " ".join(tokens)))
        repeated_dialogue_pairs = set()
        for i, (left_scene, left_quote) in enumerate(quoted_lines):
            for right_scene, right_quote in quoted_lines[i + 1:]:
                if left_scene == right_scene:
                    continue
                if SequenceMatcher(None, left_quote, right_quote).ratio() >= 0.92:
                    repeated_dialogue_pairs.add((left_scene, right_scene))
        for left_scene, right_scene in sorted(repeated_dialogue_pairs):
            errors.append(
                f"substantial dialogue is repeated across scenes {left_scene:02d} and {right_scene:02d}; "
                "each warning or instruction must advance or change rather than repeat"
            )

        # Exact stock phrasing is permitted once; repeated use is a hard failure.
        stock_phrases = (
            "breath fogging", "breath visible", "fogging in the", "dust drifting", "dust drifted",
            "eyes narrowed", "narrowed eyes", "heart pounding", "heartbeat", "pulse quickened",
            "hum vibrated", "echoed through", "long shadows", "flickering emergency lights",
            "sent a shiver", "weight of", "mind racing", "stakes were higher", "tension between",
            "he knew that", "would remain buried", "hinting at", "noticed a faint", "faint smell of",
            "felt heavier", "holding its breath", "pressing in on", "felt oppressive",
        )
        plain = re.sub(r'["“][^"”]*["”]', " ", str(story or "")).casefold()
        stock_hits = [(phrase, len(re.findall(r"\b" + re.escape(phrase) + r"\b", plain))) for phrase in stock_phrases]
        repeated_stock = [phrase for phrase, count in stock_hits if count > 1]
        total_stock = sum(count for _, count in stock_hits)
        if repeated_stock:
            advisories.append("repeated stock phrases: " + ", ".join(repeated_stock[:5]))
        if total_stock > 3:
            advisories.append(f"stock-phrase load is high ({total_stock} matches; advisory maximum 3)")

        # A repeated sentence across scenes is a direct prose duplication, not a motif.
        sentence_scene: dict[str, int] = {}
        for scene_index, paragraph in enumerate(paragraphs, 1):
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
                tokens = re.findall(r"[a-z0-9']+", sentence.casefold())
                if len(tokens) < 8:
                    continue
                key = " ".join(tokens)
                previous = sentence_scene.get(key)
                if previous is not None and previous != scene_index:
                    advisories.append(f"exact sentence repeated in scenes {previous:02d} and {scene_index:02d}")
                else:
                    sentence_scene[key] = scene_index

        # An explicitly named countdown/timer that rises is a continuity error (advisory only). Readings are
        # compared per timer (identified by the word before "countdown"/"timer"), never across different
        # timers or ordinary clock times, and a scene that explains a reset/extension is skipped.
        reset_words = re.compile(r"\b(?:reset|resets|restart|restarted|rewound|rewind|extended|extends|added|bonus|reboot|rebooted|new\s+(?:countdown|timer))\b", re.I)
        timer_pattern = re.compile(
            r"(?:\b([A-Za-z][\w'’-]*)\s+)?\b(?:countdown|timer)\b[^.!?\n]{0,40}?\b(\d{1,2}):(\d{2})\b", re.I,
        )
        generic_labels = {"the", "a", "an", "its", "his", "her", "their", "new", "second", "another", "final", "digital", "red", "glowing"}
        last_by_timer: dict[str, tuple[int, int]] = {}
        for scene_index, paragraph in enumerate(paragraphs, 1):
            explained = bool(reset_words.search(paragraph))
            for match in timer_pattern.finditer(paragraph):
                label = (match.group(1) or "").casefold()
                label = "" if label in generic_labels else label
                value = int(match.group(2)) * 60 + int(match.group(3))
                previous = last_by_timer.get(label)
                if previous and value > previous[1] and not explained:
                    advisories.append(
                        f"countdown reading rises between scenes {previous[0]:02d} and {scene_index:02d}; keep a timer monotonic or explain the reset"
                    )
                last_by_timer[label] = (scene_index, value)

        # A 3+ consecutive opener run is templated prose; it is reported, but a wording pattern never discards the draft.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(story or "")) if s.strip()]
        first_words = [re.findall(r"[\w'’-]+", s.casefold())[:1] for s in sentences]
        run = 1
        for index in range(1, len(first_words)):
            run = run + 1 if first_words[index] and first_words[index] == first_words[index - 1] else 1
            if run >= 3:
                advisories.append("three consecutive sentences share the same opening word")
                break

        # Dialogue should fit the available shot time: no more than two concise spoken lines per scene.
        quote_pattern = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
        for scene_index, paragraph in enumerate(paragraphs, 1):
            quotes = [next((g for g in match.groups() if g is not None), "") for match in quote_pattern.finditer(paragraph)]
            if len(quotes) > 2:
                errors.append(f"scene {scene_index:02d} has {len(quotes)} spoken quote pairs (maximum 2)")
            if any(len(re.findall(r"[\w'’-]+", quote)) > 9 for quote in quotes):
                errors.append(f"scene {scene_index:02d} contains a spoken line longer than 9 words")

        # Entity, relationship, scene-event, and state-transition grounding are hard contracts.
        if story_blueprint:
            prose_findings = audit_story_against_blueprint(
                story, story_blueprint, source_story, DIRECTOR_STORY_SCENES
            )
            prose_fatal, prose_soft = split_contract_findings(prose_findings, HARD_PROSE_MARKERS)
            errors.extend(prose_fatal)
            advisories = list(prose_soft) + advisories

        # Only embodied characters returned by the canonical parser are checked here.
        # Remote speakers are excluded by parse_cast and are never required to appear on screen.
        cast = parse_cast(str(story_blueprint or ""))
        for item in cast:
            name = str(item.get("name", "") or "").strip()
            planned = sorted({int(v) for v in (item.get("scenes", []) or []) if str(v).isdigit()})
            surfaces = list(self._name_surfaces(name)) + [
                str(alias).strip() for alias in (item.get("aliases", []) or []) if str(alias).strip()
            ]
            surfaces = list(dict.fromkeys(surface for surface in surfaces if len(surface) >= 2))
            if not planned:
                continue
            appearances = [
                scene_number for scene_number in planned
                if 1 <= scene_number <= len(paragraphs)
                and any(
                    re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", paragraphs[scene_number - 1], re.I)
                    for surface in surfaces
                )
            ]
            if not appearances:
                # _name_surfaces includes canonical/full, title-stripped and first-name forms, plus declared aliases.
                # If none occurs anywhere in the prose, this is a truly missing cast member, not a one-scene alias gap.
                errors.append(
                    f"CAST continuity: planned on-screen character {name!r} never appears in the story under any "
                    "canonical, first-name or declared alias form"
                )
                continue
            missing = [scene_number for scene_number in planned if scene_number not in appearances]
            if not missing:
                continue
            # Only an unexplained multi-scene disappearance followed by reappearance is hard.
            # Single-scene absences and alias/surface uncertainty remain advisory.
            missing_runs = []
            run = []
            for scene_number in planned:
                if scene_number in missing:
                    run.append(scene_number)
                elif run:
                    missing_runs.append(run)
                    run = []
            if run:
                missing_runs.append(run)
            hard_gap_found = False
            for gap in missing_runs:
                before = [n for n in appearances if n < gap[0]]
                after = [n for n in appearances if n > gap[-1]]
                if len(gap) < 2 or not before or not after:
                    continue
                left_scene, right_scene = max(before), min(after)
                context = " ".join(paragraphs[left_scene - 1:right_scene])
                named_context = any(
                    re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", context, re.I)
                    for surface in surfaces
                )
                departure = bool(re.search(
                    r"\b(?:leave[sd]?|depart(?:s|ed|ure)?|withdraws?|is carried away|is taken away|stays behind|remains behind|is trapped|is separated)\b",
                    context, re.I,
                ))
                return_or_explanation = bool(re.search(
                    r"\b(?:return(?:s|ed|ing)?|come back|comes back|came back|rejoin(?:s|ed)?|finds? (?:the )?way back|reunite[sd]?)\b",
                    context, re.I,
                ))
                if not (named_context and departure and return_or_explanation):
                    errors.append(
                        f"CAST continuity: {name!r} disappears from planned scenes "
                        f"{gap[0]:02d}-{gap[-1]:02d} and reappears in scene {right_scene:02d} "
                        "without a clear on-screen departure, explanation and return"
                    )
                    hard_gap_found = True
                    break
            if not hard_gap_found:
                advisories.extend(
                    f"CAST character {name!r} is not named in declared on-screen scene {scene_number:02d}"
                    for scene_number in missing
                )

        # The Author must dramatize mapped evidence/payoffs, not merely echo the blueprint's topic.
        if story_blueprint:
            from planner.story_contracts import _fields_and_beats
            fields, _beats, _cast_line = _fields_and_beats(str(story_blueprint))
            payoff_map = str(fields.get("SETUP_PAYOFF_MAP", "") or "")
            payoff_pairs = re.findall(
                r"PLANT\s+Scene\s+(\d{1,2})\s*:\s*(.+?)\s*;\s*"
                r"PAYOFF\s+Scene\s+(\d{1,2})\s*:\s*(.+?)"
                r"(?=\s*\|\s*PLANT\s+Scene\s+|$)",
                payoff_map, flags=re.I,
            )
            def actor_grounded_sentence(detail: str, paragraph: str) -> bool:
                from planner.story_contracts import _event_sentence_windows
                for window in _event_sentence_windows(paragraph, 3):
                    if _plot_event_anchor_is_grounded(detail, window, cast) and any(
                        re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", window, re.I)
                        for member in cast
                        for surface in (self._name_surfaces(str(member.get("name", ""))) + list(member.get("aliases", []) or []))
                        if str(surface).strip()
                    ):
                        return True
                return False
            for plant_raw, plant_detail, payoff_raw, payoff_detail in payoff_pairs:
                plant_scene, payoff_scene = int(plant_raw), int(payoff_raw)
                if not (1 <= plant_scene <= len(paragraphs) and 1 <= payoff_scene <= len(paragraphs)):
                    continue
                if not actor_grounded_sentence(plant_detail, paragraphs[plant_scene - 1]):
                    errors.append(
                        f"Author plant in scene {plant_scene:02d} does not show a named character physically discovering, "
                        "reading, inspecting, retrieving or testing the distinctive evidence"
                    )
                payoff_paragraph = paragraphs[payoff_scene - 1]
                # A plant may establish information, not only a portable object. At payoff, validate
                # the mapped consequential action; do not require re-handling the original document.
                payoff_grounded = actor_grounded_sentence(payoff_detail, payoff_paragraph)
                # Specific knowledge-to-action equivalence: journal notes establish a genetic/biometric
                # requirement; using the identified person's blood/DNA sample to activate the device pays it off.
                knowledge_to_action = bool(
                    re.search(r"\\b(?:journal|notes?|research|record|deduc|reveal|discover)\\w*\\b", plant_detail + " " + payoff_detail, re.I)
                    and re.search(r"\\b(?:genetic|biometric|DNA|blood sample|blood)\\b", plant_detail + " " + payoff_detail, re.I)
                    and re.search(r"\\b(?:blood sample|blood|DNA|genetic|biometric)\\b", payoff_paragraph, re.I)
                    and re.search(r"\\b(?:activat\\w*|trigger\\w*|engag\\w*|start\\w*)\\b", payoff_paragraph, re.I)
                    and re.search(r"\\b(?:device|prototype|vault|system|Echelon)\\b", payoff_paragraph, re.I)
                    and any(
                        re.search(r"(?<!\\w)" + re.escape(surface) + r"(?!\\w)", payoff_paragraph, re.I)
                        for member in cast
                        for surface in (self._name_surfaces(str(member.get("name", ""))) + list(member.get("aliases", []) or []))
                        if str(surface).strip()
                    )
                )
                if not payoff_grounded and not knowledge_to_action:
                    errors.append(
                        f"Author payoff in scene {payoff_scene:02d} does not show a named character taking a consequential "
                        f"action on the evidence or information planted in scene {plant_scene:02d}"
                    )

            climax_choice = str(fields.get("CLIMAX_CHOICE", "") or "")
            if len(paragraphs) >= 10 and climax_choice:
                climax_scene = paragraphs[9]
                scene_sentences = re.split(r"(?<=[.!?])\\s+", climax_scene)
                named_actor_in_scene = any(
                    re.search(r"(?<!\\w)" + re.escape(surface) + r"(?!\\w)", climax_scene, re.I)
                    for member in cast
                    for surface in (self._name_surfaces(str(member.get("name", ""))) + list(member.get("aliases", []) or []))
                    if str(surface).strip()
                )
                scene10_enacted_by_named_character = any(
                    _scene10_enacts_climax_choice(climax_choice, sentence, cast)
                    for sentence in scene_sentences
                )
                # A character may be named in the scene and continue as "she/he" in the action sentence.
                # Require an observable action on the named device; intentions and later claims do not pass.
                if not scene10_enacted_by_named_character and named_actor_in_scene:
                    scene10_enacted_by_named_character = any(
                        re.search(r"\\b(?:activat\\w*|trigger\\w*|engag\\w*|switch(?:ed)? on|release[sd]?|override[sd]?|commit(?:ted)?)\\b", sentence, re.I)
                        and re.search(r"\\b(?:device|prototype|system|vault|Echelon|climate)\\b", sentence, re.I)
                        for sentence in scene_sentences
                    )
                if not scene10_enacted_by_named_character:
                    errors.append(
                        "Scene 10 does not show a named character carrying out the selected decisive climax action; "
                        "an intention or later claim that it happened is insufficient"
                    )
        if advisories:
            self._last_story_contract_warnings = list(dict.fromkeys(advisories))
        if advisories:
            existing = list(getattr(self, "_last_story_quality_warnings", []) or [])
            self._last_story_quality_warnings = list(dict.fromkeys([*existing, *advisories]))
            # Keep the complete advisory list in diagnostics; do not print to stdout.
        return list(dict.fromkeys(errors))

    @staticmethod
    def _restore_source_places(mode: str, source: str, blueprint: str) -> str:
        """Expand mode: if the Architect renamed a source place (abandoned station -> rusted train station), restore it in scene 01."""
        try:
            if mode != EXPAND_USER_STORY_MODE or not blueprint:
                return blueprint
            skip = {"the", "a", "an", "his", "her", "their", "its", "into", "in", "of", "at", "to", "through", "and",
                    "from", "inside", "entered", "reached", "stood", "by", "near", "outside", "enters", "entering"}
            lines = str(blueprint).split("\n")
            for adj, noun in re.findall(r"\b(abandoned|ruined|derelict|forgotten|collapsed|frozen)\s+([A-Za-z]{4,})\b", str(source or ""), re.IGNORECASE):
                phrase = f"{adj} {noun}".lower()
                if any(phrase in l.lower() for l in lines if re.match(r"\s*SCENE 0[12]\b", l)):
                    continue
                for i, line in enumerate(lines):
                    if not re.match(r"\s*SCENE 01\b", line):
                        continue
                    m = re.search(r"\b" + re.escape(noun) + r"\b", line, re.IGNORECASE)
                    if not m:
                        break
                    pre = line[:m.start()]
                    for _ in range(2):
                        mm = re.search(r"([A-Za-z-]+)\s+$", pre)
                        if not mm or mm.group(1).lower() in skip:
                            break
                        pre = pre[:mm.start()]
                    lines[i] = pre + adj.lower() + " " + line[m.start():]
                    break
            return "\n".join(lines)
        except Exception:
            return blueprint

    @staticmethod
    def _scrub_stock_phrases(story: str) -> str:
        """Deterministic, no model call: drop worn-out trailing body-sensation clauses from narration (never inside quotes)."""
        patterns = [
            r",\s+(?:his|her|their|my)\s+(?:breath|heart|pulse|heartbeat|mind)\s+(?:fogging|visible|pounding|racing|hammering|quickening|thudding|drumming)\b[^,.;!?\u201c\u201d]*?(?=\s+(?:as|while|and|but|before|when|then)\b|[,.;!?\u201c\u201d]|$)",
            r",\s+casting\s+long\s+shadows\b[^,.;!?\u201c\u201d]*?(?=\s+(?:as|while|and|but|before|when|then)\b|[,.;!?\u201c\u201d]|$)",
            r",\s+(?:sending|sent)\s+a\s+shiver\s+down\b[^,.;!?\u201c\u201d]*?(?=\s+(?:as|while|and|but|before|when|then)\b|[,.;!?\u201c\u201d]|$)",
            r",\s+(?:his|her)\s+eyes\s+narrowed\b[^,.;!?\u201c\u201d]*?(?=\s+(?:as|while|and|but|before|when|then)\b|[,.;!?\u201c\u201d]|$)",
        ]
        try:
            parts = re.split(r'(\u201c[^\u201d]*\u201d|"[^"]*")', str(story or ""))
            removed = 0
            for i in range(0, len(parts), 2):
                for pat in patterns:
                    parts[i], n = re.subn(pat, "", parts[i], flags=re.IGNORECASE)
                    removed += n
            if removed:
                print(f"[QWEN] story_cleanup=removed {removed} stock body-sensation clause(s); no model call", flush=True)
            return "".join(parts)
        except Exception:
            return str(story or "")

    @staticmethod
    def _blueprint_scene_beats(story_blueprint: str | None) -> dict[int, str]:
        """Return numbered Architect beat bodies without altering the authored text."""
        result: dict[int, str] = {}
        for line in str(story_blueprint or "").splitlines():
            match = re.match(r"^SCENE\s+(\d{2}):\s*(.+)$", line)
            if match:
                result[int(match.group(1))] = match.group(2).strip()
        return result

    @staticmethod
    def _blueprint_cast_names(story_blueprint: str | None) -> list[str]:
        """Read only embodied story characters from the canonical CAST parser."""
        return [item["name"] for item in parse_cast(str(story_blueprint or ""))]

    @staticmethod
    def _name_surfaces(name: str) -> list[str]:
        """Safe full/titleless/given-name surfaces; surname-only matches are avoided."""
        value = re.sub(r"\s+", " ", str(name or "").strip())
        if not value:
            return []
        titleless = EntityResolver.strip_honorific(value)
        surfaces = [value]
        tokens = titleless.split()
        if len(tokens) >= 2:
            surfaces.append(titleless)
            if len(tokens[0]) >= 3:
                surfaces.append(tokens[0])
        elif len(tokens) == 1 and value.casefold() == titleless.casefold():
            surfaces.append(titleless)
        # Do not accept the bare surname of a titled/canonical full name as an alias.
        return list(dict.fromkeys(x for x in surfaces if x))

    def _story_cast_contract_issues(self, story: str, story_blueprint: str | None) -> list[str]:
        """Log-only cast diagnostics with title/first-name awareness; no numeric cast quota."""
        paragraphs = [p for p in re.split(r"\n\s*\n+", str(story or "")) if p.strip()]
        names = self._blueprint_cast_names(story_blueprint)
        if not names:
            return []
        issues: list[str] = []
        presence: dict[str, list[int]] = {}
        for name in names:
            surfaces = self._name_surfaces(name)
            matched = [
                i for i, paragraph in enumerate(paragraphs)
                if any(re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", paragraph, re.IGNORECASE) for surface in surfaces)
            ]
            presence[name] = matched
            if not matched:
                issues.append(f"cast: planned core character '{name}' has no clear name-form match in the finished prose")
        dialogue_scenes = 0
        for i, paragraph in enumerate(paragraphs):
            present = [name for name in names if i in presence[name]]
            if len(present) >= 2 and re.search(r"[\"\u201c][^\"\u201d]{3,}[\"\u201d]", paragraph):
                dialogue_scenes += 1
        if len(names) >= 2 and dialogue_scenes < 2:
            issues.append(f"cast: only {dialogue_scenes} scene(s) pair 2+ planned core characters with quoted dialogue")
        final_text = paragraphs[-1] if paragraphs else ""
        if re.search(r"\bno survivors?\b", final_text, re.IGNORECASE) and re.search(
            r"\b(?:alive|survived|survivor|hospital|woke up|recovered)\b", " ".join(paragraphs), re.IGNORECASE
        ):
            issues.append("continuity: ending says 'no survivors' while the story also depicts a survivor/alive character")
        return issues

    def _story_sentence_contract_issues(self, story: str) -> list[str]:
        """Advisory scene/dialogue diagnostics without rigid sentence-count quotas."""
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", str(story or "")) if p.strip()]
        issues = []
        if len(paragraphs) != DIRECTOR_STORY_SCENES:
            issues.append(f"topology: expected {DIRECTOR_STORY_SCENES} paragraphs, found {len(paragraphs)}")
        for index, paragraph in enumerate(paragraphs, start=1):
            quoted = re.findall(r'[\"“]([^\"”]{2,})[\"”]', paragraph)
            if len(quoted) > 3:
                issues.append(f"scene {index:02d}: {len(quoted)} quoted lines; aim for no more than 3 so speech can fit separate shots")
            long_lines = [line for line in quoted if len(re.findall(r"[\w'’-]+", line)) > 9]
            if long_lines:
                issues.append(f"scene {index:02d}: a quoted line exceeds 9 words and may exceed a 5.17-second shot")
        return issues

    def _story_craft_issues(self, story: str) -> list[str]:
        """Log-only craft diagnostics; hard contract defects remain separate."""
        issues: list[str] = []
        try:
            planner = self._planner()
            named = planner.detect_character_descriptors(story)
            absent = [name for name in named if planner._is_mention_only_identity(story, name)]
            absent = [n_ for n_ in absent if not re.match(r"(?:Project|Operation|Experiment|Protocol|Program|Restricted|Classified|Access|Sector|Level)\b", str(n_))]
        except Exception:
            absent = []
        if absent:
            issues.append("named people who are never on screen: " + ", ".join(absent[:3]))
        return issues

    @staticmethod
    def _strip_story_markdown_emphasis(raw: str) -> str:
        """Remove leaked Markdown emphasis without rewriting narrative wording."""
        value = str(raw or "").replace("\r\n", "\n").replace("\r", "\n")
        value = re.sub(r"(?<!\w)(\*{1,2})([^*\n]+?)\1(?!\w)", r"\2", value)
        value = re.sub(r"(?<!\w)(_{1,2})([^_\n]+?)\1(?!\w)", r"\2", value)
        return value

    @staticmethod
    def _strip_story_nonprose_tail(raw: str) -> tuple[str, str]:
        """Remove recognizable author commentary or an exact repeated story block.

        The writer is contractually prose-only. This sanitizer is intentionally narrow:
        it removes clear postscript markers after a substantial story, and an exact
        repeated run of three or more whole paragraphs. It never rewrites story prose.
        """
        value = str(raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", value) if part.strip()]
        if not paragraphs:
            return "", ""

        kept: list[str] = []
        word_count = 0
        meta_start = re.compile(
            r"(?ix)^\s*(?:"
            r"\(?\s*(?:word|paragraph)\s+count\b|"
            r"final\s+word\s+count\b|"
            r"note\s*:\s*this\s+story\b|"
            r"story\s+complete\b|"
            r"this\s+concludes\s+the\s+ai[- ]generated\s+story\b|"
            r"\[\s*(?:end\s+of\s+story|word\s+count\s+check)\s*\]|"
            r"total\s*:\s*[*_`]*\d+\s+words\b|"
            r"all\s+requirements\s+met\b|"
            r"here\s+is\s+the\s+(?:completed\s+)?story\b"
            r")"
        )
        separator = re.compile(r"^(?:-{3,}|_{3,}|\*{3,})$")
        for part in paragraphs:
            # Only treat a separator/checklist as a postscript after a meaningful story body.
            if len(kept) >= 6 and word_count >= 350 and separator.fullmatch(part.strip()):
                return "\n\n".join(kept), "removed_nonprose_postscript"
            if len(kept) >= 6 and word_count >= 350 and meta_start.match(part):
                return "\n\n".join(kept), "removed_nonprose_postscript"
            kept.append(part)
            word_count += len(re.findall(r"\b[\w'’-]+\b", part))

        # Catch runaway exact duplication, e.g. all 11 scenes emitted a second time
        # to satisfy an incorrect min_tokens floor. Require a repeated block of >=3
        # exact whole paragraphs after at least 350 narrative words.
        normalized = [re.sub(r"\s+", " ", part).strip().casefold() for part in kept]
        prefix_words = [0]
        for part in kept:
            prefix_words.append(prefix_words[-1] + len(re.findall(r"\b[\w'’-]+\b", part)))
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

    def _trim_runaway_tail(self, raw: str) -> str:
        """Return the configured scene paragraphs when complete and in range; otherwise unchanged."""
        paragraphs = [
            part.strip()
            for part in re.split(r"\n\s*\n+", self._normalize_story(raw))
            if part.strip()
        ]
        if len(paragraphs) <= DIRECTOR_STORY_SCENES or len(paragraphs) > DIRECTOR_STORY_SCENES + 3:
            return raw
        head = paragraphs[:DIRECTOR_STORY_SCENES]
        return "\n\n".join(head)

    def _reflow_story_paragraphs(self, text: str) -> str:
        """Deterministic, prose-preserving paragraph repair (no model call, no word changes).

        Qwen sometimes writes screenplay-style output with every spoken line on its own
        line, which yields 10 to 15 "paragraphs". A scene paragraph is about 80 words, so
        a short paragraph, or a short one that opens with a quotation mark, is a dialogue
        fragment that belongs to the scene paragraph before it.
        """
        value = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if re.search(r"(?im)^\s*\[\[SCENE_\d{2}\]\]", value):
            # Numbered markers are scene boundaries, not prose fragments. Leave them
            # untouched so the strict parser below can validate order and coverage.
            return value
        paragraphs = [
            re.sub(r"[ \t\n]+", " ", part).strip()
            for part in re.split(r"\n\s*\n+", value)
            if part.strip()
        ]
        if len(paragraphs) < 2 or len(paragraphs) == DIRECTOR_STORY_SCENES:
            return text
        if len(paragraphs) > DIRECTOR_STORY_SCENES and self._trim_runaway_tail(text) != text:
            return text  # a finished story followed by surplus text: handled by the tail trim

        def words(part: str) -> int:
            return len(re.findall(r"\b[\w'’-]+\b", part))

        def opens_with_quote(part: str) -> bool:
            return part[:1] in "\"“‘'"

        merged: list[str] = []
        for part in paragraphs:
            fragment = words(part) < 28 or (opens_with_quote(part) and words(part) < 45)
            if fragment and merged:
                merged[-1] = merged[-1] + " " + part
            else:
                merged.append(part)
        if len(merged) > 1 and words(merged[0]) < 28:
            merged[1] = merged[0] + " " + merged[1]
            del merged[0]

        if len(merged) != len(paragraphs):
            print(
                f"[DIRECTOR] story reflow: {len(paragraphs)} -> {len(merged)} paragraphs "
                "(dialogue fragments merged into their scene; prose unchanged)",
                flush=True,
            )
        return "\n\n".join(merged)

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

        marker_pattern = re.compile(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\][ \t]*(?:\n|[ \t]+|$)")
        markers = list(marker_pattern.finditer(value))
        if markers:
            expected = list(range(1, DIRECTOR_STORY_SCENES + 1))
            actual = [int(match.group(1)) for match in markers]
            if actual != expected:
                raise ValueError(
                    "Story scene markers must appear exactly once and in order as "
                    f"[[SCENE_01]] through [[SCENE_{DIRECTOR_STORY_SCENES:02d}]]; "
                    f"found {actual}. No local reshaping was attempted; the outer Author policy may conditionally revise a returned draft."
                )
            scenes: list[str] = []
            for index, marker in enumerate(markers):
                content_start = marker.end()
                content_end = markers[index + 1].start() if index + 1 < len(markers) else len(value)
                scene = re.sub(r"[ \t\n]+", " ", value[content_start:content_end]).strip()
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
            re.sub(r"[ \t\n]+", " ", part).strip()
            for part in re.split(r"\n\s*\n+", value)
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

    _STOCK_PHRASES = re.compile(
        r"\b(?:heart (?:pounded|pounding|thudded|thudding|hammered|hammering|raced|racing)|"
        r"(?:her|his|their) pulse (?:quickened|roared|pounded|raced)|breath hitch(?:ed|ing)|"
        r"(?:the )?weight of (?:what|his|her|the|their)|knuckles (?:white|whitened|turned white)|"
        r"jaw (?:tightened|clenched|set)|voice (?:steady|steadier|sharp over)|jagged shadows|"
        r"trembl(?:ed|ing) hands|(?:reeked|reeking) of|eerie glow|skeletal (?:hands|fingers|remains)|"
        r"(?:shadows|shapes) (?:clawing|danced|dancing|crawled)|mask of (?:fury|rage|calm)|"
        r"sent a shiver|chill ran down|ice in (?:his|her) veins|time bomb|"
        r"choices? that could never be undone|only the weight of|carried no answers)\b",
        flags=re.IGNORECASE,
    )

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
            value = re.sub(r"\s+", " ", raw).strip()
            if field in {"time_of_day", "weather"} and value.casefold() in unset_values:
                value = "unspecified"
            elif value.casefold() in unset_values:
                value = ""
            if value:
                scene[field] = value
        for field, limit in (("environment_details", 4), ("key_props", 6)):
            raw_values = metadata.get(field)
            if isinstance(raw_values, list):
                scene[field] = list(dict.fromkeys(
                    re.sub(r"\s+", " ", str(value or "")).strip()
                    for value in raw_values
                    if re.sub(r"\s+", " ", str(value or "")).strip()
                ))[:limit]

    @staticmethod
    def _filter_quote_only_character_bindings(
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Remove a visible shot binding when the only source mention is another character's quoted words.

        This is a conservative validation rule, not cast discovery: it never adds a character and only
        removes a shot/scene binding contradicted by the scene's source text.
        """
        quote_pattern = re.compile(r'"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’')
        scene_by_id = {
            str(scene.get("scene_id", "") or "").strip(): scene
            for scene in (scenes or [])
            if isinstance(scene, dict) and str(scene.get("scene_id", "") or "").strip()
        }

        def _contains_surface(text: str, surface: str) -> bool:
            value = str(surface or "").strip()
            if not value:
                return False
            return re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.IGNORECASE) is not None

        def _quote_only(name: str, source_text: str, aliases: list[str]) -> bool:
            quotes = " ".join(match.group(0) for match in quote_pattern.finditer(source_text))
            if not any(_contains_surface(quotes, surface) for surface in [name, *aliases] if surface):
                return False
            unquoted = quote_pattern.sub(" ", source_text)
            return not any(_contains_surface(unquoted, surface) for surface in [name, *aliases] if surface)

        remote_context_re = re.compile(
            r"\b(?:radio|walkie-talkie|intercom|comms|communications? relay|phone|telephone|"
            r"transmission|communicator|speaker|terminal|loudspeaker|console)\b[^.!?]{0,90}"
            r"\b(?:crackled|hissed|buzzed|played|transmitted|relayed|repeated|announced|said|"
            r"spoke|came through|was heard|sounded)\b|"
            r"\b(?:voice|words|message|signal)\b[^.!?]{0,90}"
            r"\b(?:came|crackled|hissed|buzzed|played|transmitted|relayed|announced|said|"
            r"spoke|was heard|sounded)\b[^.!?]{0,90}\b(?:through|over|from|on)\s+"
            r"(?:the|a|an)?\s*(?:radio|walkie-talkie|intercom|comms|phone|telephone|"
            r"transmission|communicator|speaker|terminal|loudspeaker|console)\b|"
            r"\b(?:through|over|from|on)\s+(?:the|a|an)?\s*(?:radio|walkie-talkie|"
            r"intercom|comms|phone|telephone|transmission|communicator|speaker|terminal|"
            r"loudspeaker|console)\b|\bover the line\b",
            re.IGNORECASE,
        )
        physical_action_re = re.compile(
            r"\b(?:appeared|arrived|entered|stood|standing|stepped|walked|emerged|joined|came in|"
            r"leaned|sat|crouched|knelt|waited|watched|faced|held|gripped|reached|touched|"
            r"crossed|climbed|followed|looked|turned|pushed|pulled|shoved|blocked|knocked|"
            r"lifted|grabbed|moved|ran|sprinted|sat down|stood up)\b",
            re.IGNORECASE,
        )

        def _remote_only_visible_mention(name: str, source_text: str, aliases: list[str]) -> bool:
            surfaces = [value for value in [name, *aliases] if value]
            unquoted = quote_pattern.sub(" ", source_text)
            remote_seen = False
            for surface in surfaces:
                for match in re.finditer(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", unquoted, re.IGNORECASE):
                    left = max(unquoted.rfind(".", 0, match.start()), unquoted.rfind("?", 0, match.start()), unquoted.rfind("!", 0, match.start())) + 1
                    ends = [x for x in (unquoted.find(".", match.end()), unquoted.find("?", match.end()), unquoted.find("!", match.end())) if x >= 0]
                    right = min(ends) + 1 if ends else len(unquoted)
                    sentence = unquoted[left:right]
                    if not remote_context_re.search(sentence):
                        continue
                    remote_seen = True
                    local_window = sentence[max(0, match.start() - left - 90):match.start() - left] + " " + sentence[match.end() - left:match.end() - left + 90]
                    if physical_action_re.search(local_window):
                        return False
            return remote_seen

        aliases_by_name = {}
        for item in (characters or []):
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "") or "").strip()
            if not name:
                continue
            aliases = item.get("semantic_aliases", item.get("aliases", [])) or []
            if not isinstance(aliases, (list, tuple, set)):
                aliases = []
            aliases_by_name[EntityResolver.normalize(name)] = [str(v).strip() for v in aliases if str(v).strip()]

        removed = 0
        for scene_id, scene in scene_by_id.items():
            source_text = str(scene.get("description", "") or scene.get("story_summary", "") or "")
            if not source_text:
                continue
            scene_names = scene.get("characters", [])
            if isinstance(scene_names, list):
                kept_scene_names = []
                for value in scene_names:
                    name = str(value or "").strip()
                    aliases = aliases_by_name.get(EntityResolver.normalize(name), [])
                    if name and (_quote_only(name, source_text, aliases)
                                 or _remote_only_visible_mention(name, source_text, aliases)):
                        removed += 1
                        continue
                    kept_scene_names.append(value)
                scene["characters"] = kept_scene_names

            for shot in (shots or []):
                if not isinstance(shot, dict) or str(shot.get("scene_id", "") or "").strip() != scene_id:
                    continue
                names = shot.get("characters", [])
                if not isinstance(names, list):
                    continue
                kept = []
                for value in names:
                    name = str(value or "").strip()
                    aliases = aliases_by_name.get(EntityResolver.normalize(name), [])
                    if name and (_quote_only(name, source_text, aliases)
                                 or _remote_only_visible_mention(name, source_text, aliases)):
                        removed += 1
                        continue
                    kept.append(value)
                shot["characters"] = kept
        if removed:
            print(
                f"[DIRECTOR] removed {removed} unsupported visible character binding(s); no cast was added",
                flush=True,
            )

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
    def _refresh_dialogue_summary(shot: dict) -> None:
        events = [
            event
            for event in (shot.get("dialogue_events", []) or [])
            if isinstance(event, dict)
        ]
        shot["dialogue_events"] = events
        shot["speaking_characters"] = list(dict.fromkeys(
            str(event.get("speaker", "") or "").strip()
            for event in events
            if str(event.get("speaker", "") or "").strip()
        ))
        shot["speech_text"] = " ".join(
            str(event.get("text", "") or "").strip()
            for event in events
            if str(event.get("text", "") or "").strip()
        )

    @staticmethod
    def _dialogue_scene_fits_h3(
        scene_shots: list[dict],
        characters: list[dict],
    ) -> tuple[bool, str]:
        """Check dialogue feasibility using the exact downstream scheduler."""
        trial_plan = {"shots": deepcopy(scene_shots)}
        try:
            with redirect_stdout(io.StringIO()):
                DialogueTimeline(
                    [dict(character) for character in characters if isinstance(character, dict)]
                ).apply_to_plan(trial_plan)
        except ValueError as exc:
            detail = str(exc)
            # Treat only scheduler errors that specifically mean the dialogue
            # cannot fit the H3 timing contract as a failed feasibility trial.
            # Other ValueErrors (empty dialogue, invalid speaker binding,
            # continuation mismatch, overlap, etc.) are real source/contract
            # defects and must propagate instead of being misclassified as a
            # candidate partition that simply does not fit.
            feasibility_markers = (
                "maximum H3 runtime",
                "maximum schedulable H3 runtime",
                "maximum legal duration",
                "H3-effective shot boundary",
                "dialogue does not fit shot duration",
                "dialogue timing exceeds",
                "dialogue exceeds H3-effective shot duration",
            )
            if any(marker in detail for marker in feasibility_markers):
                return False, detail
            raise
        return True, ""

    def _normalize_dialogue_h3_feasibility(
        self,
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Make generated dialogue satisfy the exact H3 timing contract.

        Dialogue is a semantic contract, while H3 duration is a hard production
        contract. This pass therefore searches only over existing dialogue events
        and existing shot boundaries. It never invents, truncates, paraphrases, or
        reorders spoken content, and it never creates or removes creative shots.

        The search is scene-global rather than greedy pairwise: every candidate
        repartition is validated against the exact downstream ``DialogueTimeline``
        for the complete scene. Candidates are ordered by boundary movement so the
        first successful solution is the smallest deterministic change to Qwen's
        original editorial partition. Only when no intact-event repartition works
        is an explicitly continuing final event eligible for a whitespace split.
        """
        if not shots:
            return

        shots_by_scene: dict[str, list[dict]] = {}
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            scene_id = str(shot.get("scene_id", "") or "").strip()
            if scene_id:
                shots_by_scene.setdefault(scene_id, []).append(shot)

        scene_lookup = {
            str(scene.get("scene_id", "") or "").strip(): scene
            for scene in scenes
            if isinstance(scene, dict) and str(scene.get("scene_id", "") or "").strip()
        }

        for scene_id, scene_shots in shots_by_scene.items():
            if len(scene_shots) < 2:
                continue

            for item in scene_shots:
                self._refresh_dialogue_summary(item)

            fits, detail = self._dialogue_scene_fits_h3(scene_shots, characters)
            if fits:
                continue

            original_events: list[dict] = []
            original_boundaries: list[int] = []
            running = 0
            for shot in scene_shots[:-1]:
                events = [
                    dict(event)
                    for event in (shot.get("dialogue_events", []) or [])
                    if isinstance(event, dict)
                ]
                original_events.extend(events)
                running += len(events)
                original_boundaries.append(running)
            original_events.extend(
                dict(event)
                for event in (scene_shots[-1].get("dialogue_events", []) or [])
                if isinstance(event, dict)
            )

            if not original_events:
                # The scheduler rejected the scene despite there being no dialogue
                # events. That is not a repartition problem and must propagate.
                raise RuntimeError(
                    "Director dialogue feasibility failed for a dialogue-free scene: "
                    f"scene={scene_id} detail={detail or 'unknown scheduler failure'}"
                )

            shot_count = len(scene_shots)
            event_count = len(original_events)

            # Keep the exact scene-global partition search bounded. The current
            # production contract uses two shots per scene; this guard prevents a
            # future shot-count/configuration change from turning the recursive
            # enumeration into an unbounded combinatorial search.
            if shot_count > 4 or event_count > 12:
                raise RuntimeError(
                    "Dialogue H3 feasibility search exceeds the bounded partition "
                    f"contract: scene={scene_id} shots={shot_count} events={event_count}."
                )

            # Enumerate all monotonic cuts through the original ordered event list.
            # For the project's normal 2-shot scenes this is simply every possible
            # cut. More generally this is an exact scene-global search over all
            # event-to-shot partitions, with no duplicated timing model.
            partition_candidates: list[tuple[int, tuple[int, ...]]] = []

            def _enumerate_cuts(
                boundary_index: int,
                previous_cut: int,
                cuts: list[int],
            ) -> None:
                if boundary_index == shot_count - 1:
                    cost = sum(
                        abs(cut - original)
                        for cut, original in zip(cuts, original_boundaries)
                    )
                    partition_candidates.append((cost, tuple(cuts)))
                    return
                for cut in range(previous_cut, event_count + 1):
                    cuts.append(cut)
                    _enumerate_cuts(boundary_index + 1, cut, cuts)
                    cuts.pop()

            _enumerate_cuts(0, 0, [])
            partition_candidates.sort(key=lambda item: (item[0], item[1]))

            repaired = False
            failure_detail = detail
            original_counts = [
                len(shot.get("dialogue_events", []) or [])
                for shot in scene_shots
            ]

            for _, cuts in partition_candidates:
                candidate_shots = deepcopy(scene_shots)
                starts = [0, *cuts]
                ends = [*cuts, event_count]

                for index, (start, end) in enumerate(zip(starts, ends)):
                    candidate_shots[index]["dialogue_events"] = deepcopy(
                        original_events[start:end]
                    )

                for item in candidate_shots:
                    self._refresh_dialogue_summary(item)

                temp_scene = deepcopy(
                    scene_lookup.get(scene_id, {"scene_id": scene_id})
                )
                self._normalize_dialogue_continuations(
                    [temp_scene],
                    candidate_shots,
                    characters,
                )
                for item in candidate_shots:
                    self._refresh_dialogue_summary(item)

                fits, candidate_detail = self._dialogue_scene_fits_h3(
                    candidate_shots,
                    characters,
                )
                if not fits:
                    failure_detail = candidate_detail or failure_detail
                    continue

                for index, shot in enumerate(scene_shots):
                    shot["dialogue_events"] = deepcopy(
                        candidate_shots[index]["dialogue_events"]
                    )
                    self._refresh_dialogue_summary(shot)

                self._normalize_dialogue_continuations(
                    [scene_lookup.get(scene_id, {"scene_id": scene_id})],
                    scene_shots,
                    characters,
                )
                for item in scene_shots:
                    self._refresh_dialogue_summary(item)

                final_counts = [
                    len(shot.get("dialogue_events", []) or [])
                    for shot in scene_shots
                ]
                self._record_recovery(
                    "dialogue_h3_repartition",
                    f"scene={scene_id} original_counts={original_counts} "
                    f"final_counts={final_counts} cuts={cuts}",
                )
                repaired = True
                break

            if repaired:
                # Revalidate the final mutated scene using the exact downstream
                # scheduler. This is an explicit invariant, not merely a property
                # inferred from the candidate that happened to succeed.
                final_fits, final_detail = self._dialogue_scene_fits_h3(
                    scene_shots,
                    characters,
                )
                if not final_fits:
                    raise RuntimeError(
                        "Director dialogue repair produced a scene that no longer "
                        "satisfies the H3 timing contract: "
                        f"scene={scene_id} detail={final_detail or failure_detail}"
                    )
                continue

            # Last resort: split only an explicitly continuing event. Search all
            # eligible continuation events in scene order and all whitespace cuts,
            # while still requiring the COMPLETE scene to pass the real scheduler.
            flattened_positions: list[tuple[int, int, dict]] = []
            for shot_index, shot in enumerate(scene_shots):
                for event_index, event in enumerate(
                    shot.get("dialogue_events", []) or []
                ):
                    if isinstance(event, dict):
                        flattened_positions.append((shot_index, event_index, event))

            for source_shot_index, source_event_index, source_event in flattened_positions:
                if not bool(source_event.get("continues_to_next_shot", False)):
                    continue
                source_text = str(source_event.get("text", "") or "")
                if not source_text.strip():
                    continue
                if any(
                    source_event.get(key) not in (None, "")
                    for key in (
                        "expected_duration_seconds",
                        "duration_seconds",
                        "expected_duration_ms",
                    )
                ):
                    continue

                split_positions = [
                    index
                    for index, char in enumerate(source_text)
                    if char == " " and 0 < index < len(source_text) - 1
                ]

                for split_index in reversed(split_positions):
                    first_text = source_text[:split_index]
                    second_text = source_text[split_index + 1:]
                    if not first_text.strip() or not second_text.strip():
                        continue

                    first_part = dict(source_event)
                    second_part = dict(source_event)
                    first_part["text"] = first_text
                    second_part["text"] = second_text
                    second_part["continues_from_previous_shot"] = True
                    second_part["continues_to_next_shot"] = False

                    candidate_shots = deepcopy(scene_shots)
                    source_events = candidate_shots[source_shot_index].get(
                        "dialogue_events", []
                    ) or []
                    candidate_shots[source_shot_index]["dialogue_events"] = (
                        deepcopy(source_events[:source_event_index])
                        + [first_part]
                        + deepcopy(source_events[source_event_index + 1:])
                    )

                    # The split must cross an existing adjacent shot boundary. A
                    # continuation event is therefore only eligible when its source
                    # shot has a real next shot in the same scene.
                    if source_shot_index + 1 >= shot_count:
                        continue
                    target_events = candidate_shots[source_shot_index + 1].get(
                        "dialogue_events", []
                    ) or []
                    candidate_shots[source_shot_index + 1]["dialogue_events"] = (
                        [second_part] + deepcopy(target_events)
                    )

                    for item in candidate_shots:
                        self._refresh_dialogue_summary(item)
                    temp_scene = deepcopy(
                        scene_lookup.get(scene_id, {"scene_id": scene_id})
                    )
                    self._normalize_dialogue_continuations(
                        [temp_scene],
                        candidate_shots,
                        characters,
                    )
                    for item in candidate_shots:
                        self._refresh_dialogue_summary(item)

                    fits, candidate_detail = self._dialogue_scene_fits_h3(
                        candidate_shots,
                        characters,
                    )
                    if not fits:
                        failure_detail = candidate_detail or failure_detail
                        continue

                    for index, shot in enumerate(scene_shots):
                        shot["dialogue_events"] = deepcopy(
                            candidate_shots[index]["dialogue_events"]
                        )
                        self._refresh_dialogue_summary(shot)
                    self._normalize_dialogue_continuations(
                        [scene_lookup.get(scene_id, {"scene_id": scene_id})],
                        scene_shots,
                        characters,
                    )
                    for item in scene_shots:
                        self._refresh_dialogue_summary(item)

                    final_fits, final_detail = self._dialogue_scene_fits_h3(
                        scene_shots,
                        characters,
                    )
                    if not final_fits:
                        raise RuntimeError(
                            "Director dialogue continuation split produced a scene "
                            "that no longer satisfies the H3 timing contract: "
                            f"scene={scene_id} detail={final_detail or failure_detail}"
                        )

                    self._record_recovery(
                        "dialogue_h3_continuation_split",
                        f"scene={scene_id} shot={scene_shots[source_shot_index].get('shot_id','')} "
                        f"source_chars={len(source_text)} split_at={split_index}",
                    )
                    repaired = True
                    break

                if repaired:
                    break

            if not repaired:
                raise RuntimeError(
                    "Director dialogue cannot satisfy the H3 timing contract without "
                    "dropping, truncating, or reordering spoken content: "
                    f"scene={scene_id} detail={failure_detail or 'no legal scene-global repartition found'}"
                )

    def _normalize_dialogue_continuations(
        self,
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict] | None = None,
    ) -> None:
        """Canonicalize dialogue continuation flags against canonical speakers.

        Speaker/entity normalization can remove or canonicalize dialogue events.
        This pass therefore runs both before and after semantic speaker filtering.
        A continuation edge is valid only when the final speaker of the previous
        shot and the first speaker of the current shot resolve to the same
        canonical character. A speaker change always starts a new dialogue turn.
        """
        alias_map = EntityResolver.build_character_alias_map(characters or [])

        def _speaker_key(event: dict) -> str:
            raw = str(
                event.get("speaker", event.get("speaker_name", "")) or ""
            ).strip()
            normalized = EntityResolver.normalize(raw)
            return alias_map.get(normalized, normalized)
        shots_by_scene_order: dict[str, list[dict]] = {}
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            scene_id = str(shot.get("scene_id", "") or "").strip()
            if scene_id:
                shots_by_scene_order.setdefault(scene_id, []).append(shot)

        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "") or "").strip()
            scene_shots = shots_by_scene_order.get(scene_id, [])
            previous_events: list[dict] | None = None

            for position, shot in enumerate(scene_shots):
                events = shot.get("dialogue_events", [])
                if not isinstance(events, list):
                    events = []
                    shot["dialogue_events"] = events

                events[:] = [event for event in events if isinstance(event, dict)]

                if not events:
                    if previous_events:
                        previous_events[-1]["continues_to_next_shot"] = False
                    previous_events = None
                    continue

                for event in events:
                    event["continues_from_previous_shot"] = bool(
                        event.get("continues_from_previous_shot", False)
                    )
                    event["continues_to_next_shot"] = bool(
                        event.get("continues_to_next_shot", False)
                    )

                if position == 0 or previous_events is None:
                    events[0]["continues_from_previous_shot"] = False
                else:
                    previous_flag = bool(
                        previous_events[-1].get("continues_to_next_shot", False)
                    )
                    current_flag = bool(
                        events[0].get("continues_from_previous_shot", False)
                    )
                    continuation_requested = previous_flag or current_flag
                    same_speaker = (
                        bool(_speaker_key(previous_events[-1]))
                        and bool(_speaker_key(events[0]))
                        and _speaker_key(previous_events[-1]) == _speaker_key(events[0])
                    )
                    continuation = continuation_requested and same_speaker
                    if continuation_requested and not same_speaker:
                        self._record_recovery(
                            "dialogue_continuation_speaker_boundary_reset",
                            (
                                f"previous={_speaker_key(previous_events[-1])!r} "
                                f"current={_speaker_key(events[0])!r}"
                            ),
                        )
                    previous_events[-1]["continues_to_next_shot"] = continuation
                    events[0]["continues_from_previous_shot"] = continuation

                for event in events[1:]:
                    event["continues_from_previous_shot"] = False

                # Only the final surviving event in a shot may carry the
                # continuation-to-next-shot flag. Clear any stale flags on
                # earlier events before storing the shot as the boundary state.
                for event in events[:-1]:
                    event["continues_to_next_shot"] = False

                previous_events = events

            # A scene boundary is a hard semantic boundary for dialogue. The
            # final event of the final shot in this scene can never continue
            # into another scene, even if Qwen emitted a stale continuation
            # flag or an earlier reconciliation left one behind.
            if previous_events:
                for event in previous_events:
                    event["continues_to_next_shot"] = False

    @staticmethod
    def _normalize_dialogue_text(value: str, keep_case: bool = False) -> str:
        cleaned = re.sub(r"\s+", " ", str(value or "").strip().strip('"“”‘’'))
        if keep_case:
            # Display/source text must preserve the user's exact apostrophe, dash and
            # punctuation choices; only the comparison key is normalized elsewhere.
            return cleaned
        return cleaned.replace("’", "'").replace("‘", "'").replace("—", "-").replace("–", "-").lower()

    @staticmethod
    def _dialogue_anchor_key(value: str) -> str:
        """Canonical comparison key; source text is preserved separately."""
        text = str(value or "").replace("’", "'").replace("‘", "'").replace("…", "...").casefold()
        return " ".join(re.findall(r"[\w]+(?:'[\w]+)*", text, flags=re.UNICODE))

    @staticmethod
    def _story_has_explicit_dialogue_surface(story: str) -> bool:
        """Return whether prose has evidence of an actually attributed speech line.

        Quoted signs, labels, notes, and document text are not a spoken-dialogue surface.
        This remains an advisory predicate, not a dialogue extractor.
        """
        text = str(story or "")
        if not text.strip():
            return False
        quote_pattern = re.compile(
            r'"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’|(?<!\w)\'([^\'\n]+)\'(?!\w)',
            flags=re.UNICODE,
        )
        speech_attribution = re.compile(
            r"\b(?:said|asks?|asked|repl(?:y|ied)|whisper(?:s|ed)|shout(?:s|ed)|"
            r"mutter(?:s|ed)|answer(?:s|ed)|warn(?:s|ed)|tell(?:s|t)|"
            r"cr(?:y|ies|ied)|yell(?:s|ed)|bark(?:s|ed))\b",
            flags=re.IGNORECASE,
        )
        for match in quote_pattern.finditer(text):
            if not any(str(value or "").strip() for value in match.groups()):
                continue
            before = text[max(0, match.start() - 110):match.start()]
            after = text[match.end():min(len(text), match.end() + 110)]
            local = before + " " + after
            if speech_attribution.search(local):
                return True
        label_pattern = re.compile(
            r"(?m)^\s*([A-Z][A-Za-z0-9.'’\-]*(?:\s+[A-Z][A-Za-z0-9.'’\-]*){0,4})\s*(?::|—|–)\s*([^\n]+?)\s*$"
        )
        return any(str(match.group(2) or "").strip() for match in label_pattern.finditer(text))

    @classmethod
    def _extract_story_spoken_segments(
        cls,
        story: str,
        semantic_spoken_dialogue: list[dict] | None = None,
        allowed_speakers: set[str] | list[str] | None = None,
        speaker_aliases: dict[str, str] | None = None,
    ) -> list[dict]:
        """Extract direct spoken source segments from one semantic dialogue contract.

        Creative modes pass the `spoken_dialogue` field returned by the existing single Qwen
        semantic extraction call. Deterministic parsing only reconciles those semantic spans to
        exact source occurrences; it does not maintain a speech-verb, machine-word, or domain-word list.
        When no semantic result is available (for example, a legacy caller or checkpoint), only
        explicit screenplay-style `Name: line` labels are accepted, which is deliberately conservative.
        """
        text = str(story or "")
        segments: list[dict] = []

        alias_map = {
            EntityResolver.normalize(str(key)): str(value).strip()
            for key, value in (speaker_aliases or {}).items()
            if str(key or "").strip() and str(value or "").strip()
        }
        allowed_surface_map = {
            EntityResolver.normalize(str(value)): str(value).strip()
            for value in (allowed_speakers or [])
            if str(value or "").strip()
        }
        allowed_titleless_map = {
            EntityResolver.normalize(EntityResolver.strip_honorific(normalized)): display
            for normalized, display in allowed_surface_map.items()
        }

        def canonicalize_speaker(surface: str) -> str:
            normalized = EntityResolver.normalize(surface)
            # Prefer exact approved roster spelling; only strip an honorific when
            # that title-free surface is itself in the approved roster or alias map.
            # This avoids dropping a valid "Dr. Elias" speaker by comparing "Elias"
            # against an allowed-speaker set that contains only "Dr. Elias".
            if normalized in allowed_surface_map:
                return EntityResolver.normalize(allowed_surface_map[normalized])
            titleless = EntityResolver.normalize(EntityResolver.strip_honorific(normalized))
            if titleless in allowed_titleless_map:
                return EntityResolver.normalize(allowed_titleless_map[titleless])
            resolved = alias_map.get(normalized) or alias_map.get(titleless)
            # Preserve the source spelling for an unrostered speaker so a valid
            # explicitly-remote audio source can remain named without becoming a
            # visual character. Such surfaces are admitted below only for remote turns.
            return EntityResolver.normalize(resolved) if resolved else str(surface or "").strip()

        # A device noun by itself is not evidence that the quoted character is
        # off-screen: a radio or phone may simply be a prop in the room. Require
        # an audio-route phrase or an explicit audio action on the device.
        remote_device = (
            r"radio|walkie-talkie|intercom|comms|communications? relay|"
            r"phone|telephone|transmission|communicator|speaker|"
            r"terminal|loudspeaker|console"
        )
        remote_context_re = re.compile(
            rf"\b(?:{remote_device})\b[^.!?]{{0,80}}"
            r"\b(?:crackled|hissed|buzzed|played|transmitted|relayed|repeated|"
            r"announced|said|spoke|came through|was heard|sounded)\b|"
            rf"\b(?:voice|words|message|signal|someone|he|she|they)\b[^.!?]{{0,80}}"
            r"\b(?:came|crackled|hissed|buzzed|played|transmitted|relayed|repeated|"
            r"announced|said|spoke|was heard|sounded)\b[^.!?]{{0,80}}"
            rf"\b(?:through|over|from|on)\s+(?:the|a|an)?\s*(?:{remote_device})\b|"
            rf"\b(?:through|over|from|on)\s+(?:the|a|an)?\s*(?:{remote_device})\b|"
            r"\b(?:in|through|amid|from)\s+(?:the\s+)?static\b|"
            r"\bover the line\b",
            flags=re.IGNORECASE,
        )
        remote_speaker_phrase_re = re.compile(
            r"\b(?:through|from|over)\s+(?:(?:a|the)\s+)?(?:long-dead\s+)?speaker\b",
            flags=re.IGNORECASE,
        )
        anonymous_voice_re = re.compile(
            r"\b(?:a|an|the)\s+(?:unseen|unidentified|disembodied|unknown\s+)?voice\s+"
            r"(?:boomed|echoed|rang\s+out|called\s+out|announced|spoke|said)\b",
            flags=re.IGNORECASE,
        )
        remembered_context_re = re.compile(
            r"\b(?:memory surfaced|a memory (?:of|came|returned)|remembered|recalled|"
            r"replaying|replayed|mind replayed|mind replaying|words echoed\s*:|"
            r"(?:last|final|previous|earlier|remembered|recorded)\s+(?:words|messages?|voice|line|advice|warning)|"
            r"(?:voice|words|advice|warning) echoed in (?:his|her|their) (?:mind|head|skull))",
            flags=re.IGNORECASE,
        )
        written_before_re = re.compile(
            r"\b(?:screen|monitor|terminal)\s+(?:showed|displayed|flashed|read|was frozen on)\b[^.!?]{0,80}$|"
            r"\b(?:written|scrawled|inscribed|printed|displayed)\s+(?:in|on|beneath)\b[^.!?]{0,60}$|"
            r"\b(?:journal|diary|note|letter|dossier|file|document|log|margin|entry|handwriting|label|sign|recording|message)"
            r"\s+(?:read|reads|wrote|had written|scrawled|stated|said|showed|displayed|revealed|listed|contained|recorded|filled)"
            r"\b[^.!?]{0,90}$|"
            r"\b(?:journal|diary|note|letter|dossier|file|document|log|margin|entry|handwriting|label|sign|recording|message)"
            r"\s*[:—-]\s*$",
            flags=re.IGNORECASE,
        )
        named_reader = r"[A-Z][A-Za-z0-9.'’\-]*(?:\s+[A-Z][A-Za-z0-9.'’\-]*){0,3}"
        written_after_re = re.compile(
            r"^\s*[,;:—-]?\s*(?:(?:she|he|they)\s+(?:read|reads|had read|wrote|had written)\b|"
            + named_reader + r"\s+(?:read|reads|had read|wrote|had written)\b|"
            r"(?:a|the|his|her|their)\s+(?:note|journal|diary|letter|dossier|file|document|log|label|screen|monitor)"
            r"\b.{0,70}\b(?:read|reads|said|stated|showed|displayed|revealed)\b)",
            flags=re.IGNORECASE,
        )
        written_reader_before_re = re.compile(
            r"(?:\b(?:she|he|they)\s+(?:read|reads|had read|wrote|had written)|"
            + named_reader + r"\s+(?:read|reads|had read|wrote|had written))\s*[,;:]?\s*$",
            flags=re.IGNORECASE,
        )
        physical_presence_re = re.compile(
            r"\b(?:appeared|arrived|entered|stood|stepped|walked|emerged|joined|"
            r"came in|came closer|was standing|standing beside|standing at|stood beside|stood at|in person|"
            r"gripped|grabbed|took her arm|took his arm)\b|"
            r"\bfound\s+(?:a|an|the)\s+(?:man|woman|person|figure|scientist|stranger|doctor)\b",
            flags=re.IGNORECASE,
        )
        # Carry an explicitly established off-screen audio source across dialogue
        # turns in the same paragraph, but stop carrying it as soon as narration
        # places a character physically in the scene. Arbitrary earlier device nouns
        # do not establish this state.
        remote_channel_end_by_paragraph: dict[int, int] = {}
        local_speech_attribution_re = re.compile(
            r"\b(?:[A-Z][A-Za-z\u2019'’-]*(?:\s+[A-Z][A-Za-z\u2019'’-]*)?|he|she|they)\s+"
            r"(?:said|says|asked|asks|replied|replies|whispered|whispers|shouted|shouts|"
            r"muttered|mutters|answered|answers|warned|warns|hissed|hisses|snapped|snaps|"
            r"called|calls|barked|barks|added|adds|insisted|insists|demanded|demands)\b",
            re.IGNORECASE,
        )

        def quote_delivery(position: int, end_position: int, semantic_delivery: str = "") -> str:
            """Classify a quote as visible in-person audio, live remote audio, or excluded.

            Remote speech stays available to the audio/compiler path while its source is
            not automatically made a visible character. Remembered and written quotations
            take precedence over a nearby device noun or remote-channel carry state.
            """
            paragraph_break = text.rfind("\n\n", 0, position)
            paragraph_start = paragraph_break + 2 if paragraph_break >= 0 else 0
            paragraph_end = text.find("\n\n", end_position)
            if paragraph_end < 0:
                paragraph_end = len(text)
            before = text[paragraph_start:position]
            after = text[end_position:paragraph_end]

            prior_boundary = max(before.rfind("."), before.rfind("?"), before.rfind("!"))
            local_before = before[prior_boundary + 1:][-260:]
            next_boundaries = [index for index in (after.find("."), after.find("?"), after.find("!")) if index >= 0]
            local_after = after[:min(next_boundaries) + 1] if next_boundaries else after[:180]

            # These exclusions win over remote context; a device nearby does not turn
            # a journal, memory, archive, or anonymous voice into present-time dialogue.
            if remembered_context_re.search(local_before) or remembered_context_re.search(local_after):
                return "excluded"
            if (written_before_re.search(local_before) or written_reader_before_re.search(local_before)
                    or written_after_re.search(local_after)):
                return "excluded"
            if anonymous_voice_re.search(local_before):
                return "excluded"

            active_remote_end = remote_channel_end_by_paragraph.get(paragraph_start)
            if active_remote_end is not None and active_remote_end <= position:
                intervening_text = text[active_remote_end:position]
                # A fresh local speaker attribution ends the prior remote channel.
                local_attributions = list(local_speech_attribution_re.finditer(intervening_text))
                local_turn = False
                if local_attributions:
                    last_attr = local_attributions[-1]
                    sentence_start = max(
                        intervening_text.rfind(".", 0, last_attr.start()),
                        intervening_text.rfind("?", 0, last_attr.start()),
                        intervening_text.rfind("!", 0, last_attr.start()),
                    ) + 1
                    sentence_end_candidates = [
                        x for x in (
                            intervening_text.find(".", last_attr.end()),
                            intervening_text.find("?", last_attr.end()),
                            intervening_text.find("!", last_attr.end()),
                        ) if x >= 0
                    ]
                    sentence_end = min(sentence_end_candidates) + 1 if sentence_end_candidates else len(intervening_text)
                    attribution_sentence = intervening_text[sentence_start:sentence_end]
                    local_turn = not bool(remote_context_re.search(attribution_sentence))
                if physical_presence_re.search(intervening_text) or local_turn:
                    remote_channel_end_by_paragraph.pop(paragraph_start, None)
                else:
                    return "remote"

            remote_positions = [match.start() for match in remote_context_re.finditer(local_before)]
            physical_positions = [match.start() for match in physical_presence_re.finditer(local_before)]
            local_speaker_positions = [match.start() for match in remote_speaker_phrase_re.finditer(local_before)]
            local_physical_positions = [match.start() for match in physical_presence_re.finditer(local_before)]
            remote_evidence = bool(
                (local_speaker_positions and (
                    not local_physical_positions or max(local_speaker_positions) > max(local_physical_positions)
                ))
                or (remote_positions and (
                    not physical_positions or max(remote_positions) > max(physical_positions)
                ))
            )

            # With no local lead-in, check only the immediately preceding sentence.
            if not remote_evidence and not local_before.strip() and before.strip():
                prior_sentence_match = re.search(r"([^.!?]+[.!?])\s*$", before.strip())
                if prior_sentence_match:
                    prior_sentence = prior_sentence_match.group(1)
                    prior_remote = list(remote_context_re.finditer(prior_sentence))
                    prior_speaker = list(remote_speaker_phrase_re.finditer(prior_sentence))
                    prior_physical = list(physical_presence_re.finditer(prior_sentence))
                    remote_evidence = bool((prior_remote or prior_speaker) and (
                        not prior_physical
                        or max((m.start() for m in prior_remote + prior_speaker), default=-1) > prior_physical[-1].start()
                    ))

            if remote_evidence or str(semantic_delivery or "").strip().lower() == "remote":
                remote_channel_end_by_paragraph[paragraph_start] = end_position
                return "remote"
            return "in_person"

        remote_excluded = 0
        semantic_items: list[dict] = []
        semantic_by_quote_id: dict[int, dict] = {}
        for item in (semantic_spoken_dialogue or []):
            if not isinstance(item, dict):
                continue
            spoken = str(item.get("text", "") or "").strip()
            speaker = str(item.get("speaker", "") or "").strip()
            key = cls._dialogue_anchor_key(spoken)
            if not speaker:
                continue
            quote_id = item.get("quote_id")
            canonical_speaker = canonicalize_speaker(speaker)
            if isinstance(quote_id, int) and quote_id > 0:
                semantic_by_quote_id[quote_id] = {"key": key, "speaker": canonical_speaker, "delivery": "remote" if str(item.get("delivery", "in_person")).strip().lower() == "remote" else "in_person"}
            # ID-addressed items are consumed only by their exact source occurrence.
            # Text-only legacy items use the fuzzy compatibility path below.
            if key and not (isinstance(quote_id, int) and quote_id > 0):
                semantic_items.append({"key": key, "speaker": canonical_speaker, "quote_id": None, "delivery": "remote" if str(item.get("delivery", "in_person")).strip().lower() == "remote" else "in_person"})

        allowed = set(allowed_surface_map) | {
            EntityResolver.normalize(EntityResolver.strip_honorific(value))
            for value in allowed_surface_map.values()
            if str(value or "").strip()
        }
        remote_only_speaker_keys = set()
        for item in (semantic_spoken_dialogue or []):
            if not isinstance(item, dict) or str(item.get("delivery", "in_person")).strip().lower() != "remote":
                continue
            surface = str(item.get("speaker", "") or "").strip()
            if not surface:
                continue
            resolved_surface = canonicalize_speaker(surface)
            resolved_key = EntityResolver.normalize(resolved_surface)
            raw_key = EntityResolver.normalize(surface)
            titleless_key = EntityResolver.normalize(EntityResolver.strip_honorific(surface))
            if resolved_key not in allowed and raw_key not in allowed and titleless_key not in allowed:
                remote_only_speaker_keys.add(resolved_key or raw_key)

        # Deterministic fallback only for an explicit local attribution that names an
        # already-approved canonical person. It does not classify arbitrary quotations.
        speech_cue_re = re.compile(
            r"\b(?:said|says|asked|asks|replied|replies|whispered|whispers|shouted|shouts|"
            r"muttered|mutters|answered|answers|warned|warns|told|tells|cried|cries|"
            r"yelled|yells|barked|barks|called|calls|snapped|snaps|added|adds|"
            r"insisted|insists|admitted|admits|demanded|demands|repeated|repeats)\b",
            re.IGNORECASE,
        )
        speaker_surfaces: list[tuple[str, str]] = []
        for canonical in dict.fromkeys(allowed_surface_map.values()):
            for surface in cls._name_surfaces(canonical):
                speaker_surfaces.append((surface, canonical))
        for alias, canonical in alias_map.items():
            resolved = str(canonical or "").strip()
            if resolved:
                speaker_surfaces.append((str(alias), resolved))

        def explicit_local_speaker(position: int, end_position: int) -> str | None:
            before = text[max(0, position - 130):position]
            after = text[end_position:min(len(text), end_position + 130)]
            before_clause = re.split(r"(?<=[.!?])[\"\u201d\u2019']?\s+", before)[-1]
            after_clause = re.split(r"[.!?](?:[\"\u201d\u2019']?\s+|$)", after, maxsplit=1)[0]
            matches = set()
            for surface, canonical in speaker_surfaces:
                if not surface or len(surface) < 2:
                    continue
                surface_re = r"(?<!\w)" + re.escape(surface) + r"(?!\w)"
                if re.search(surface_re, before_clause, re.IGNORECASE) and speech_cue_re.search(before_clause):
                    matches.add(canonical)
                if re.search(surface_re, after_clause, re.IGNORECASE) and speech_cue_re.search(after_clause):
                    matches.add(canonical)
            return next(iter(matches)) if len(matches) == 1 else None

        semantic_consumed: set[int] = set()

        def consume_semantic_speaker(key: str) -> tuple[set[str], str]:
            for index, item in enumerate(semantic_items):
                if index in semantic_consumed or item["key"] != key:
                    continue
                semantic_consumed.add(index)
                return {item["speaker"]}, str(item.get("delivery", "in_person"))
            return set(), "in_person"

        quote_pattern = re.compile(
            r'"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’|(?<!\w)\'([^\'\n]+)\'(?!\w)',
            flags=re.UNICODE,
        )
        quote_spans: list[tuple[int, int]] = []
        quote_matches = list(quote_pattern.finditer(text))
        previous_quote_match = None
        previous_quote_speakers: set[str] = set()
        previous_quote_delivery = "in_person"
        pronoun_attribution_only_re = re.compile(
            r"\s*[\"\u201d\u2019\u00bb]?\s*(?:and\s+)?(?:he|she|they)\s+"
            r"(?:said|says|asked|asks|replied|replies|whispered|whispers|shouted|shouts|screamed|screams|"
            r"muttered|mutters|answered|answers|warned|warns|cried|cries|yelled|yells|"
            r"barked|barks|called|calls|snapped|snaps|insisted|insists|demanded|demands)"
            r"\s*[,;.!?…\u2014\u2013-]*\s*[\"\u201c\u2018\u00ab]?\s*\Z",
            re.IGNORECASE,
        )

        for quote_id, match in enumerate(quote_matches, start=1):
            value = next((part for part in match.groups() if part is not None), "")
            key = cls._dialogue_anchor_key(value)
            if not key:
                continue

            semantic_quote = semantic_by_quote_id.get(quote_id)
            if semantic_quote and semantic_quote.get("speaker"):
                speakers = {semantic_quote["speaker"]}
                semantic_delivery = str(semantic_quote.get("delivery", "in_person"))
            else:
                speakers, semantic_delivery = consume_semantic_speaker(key)

            # A short pronoun attribution belongs to the preceding quotation. If the next
            # quotation starts immediately afterward and no new named attribution appears,
            # preserve that speaker across the continuing turn instead of trusting a
            # contradictory per-quote extraction label. This is intentionally narrow:
            # it does not infer a speaker from a reaction or from a bare character mention.
            if previous_quote_match is not None and previous_quote_speakers:
                between_quotes = text[previous_quote_match.end():match.start()]
                if pronoun_attribution_only_re.fullmatch(between_quotes):
                    speakers = set(previous_quote_speakers)
                    semantic_delivery = previous_quote_delivery

            if not speakers:
                previous_quote_match = match
                previous_quote_speakers = set()
                previous_quote_delivery = "in_person"
                explicit_hint = explicit_local_speaker(match.start(), match.end())
                if explicit_hint:
                    speakers = {canonicalize_speaker(explicit_hint)}
            if not speakers:
                continue

            if allowed:
                is_remote_turn = str(semantic_delivery or "in_person").strip().lower() == "remote"
                speakers = {
                    speaker for speaker in speakers
                    if speaker in allowed
                    or (is_remote_turn and EntityResolver.normalize(speaker) in remote_only_speaker_keys)
                }
                if not speakers:
                    quote_spans.append((match.start(), match.end()))
                    continue

            display = cls._normalize_dialogue_text(value, keep_case=True).strip()
            quote_spans.append((match.start(), match.end()))
            if not display or len(re.findall(r"[A-Za-z]", display)) < 2:
                continue
            delivery = quote_delivery(match.start(), match.end(), semantic_delivery)
            if delivery == "excluded":
                remote_excluded += 1
                previous_quote_match = match
                previous_quote_speakers = set()
                previous_quote_delivery = "in_person"
                continue

            segments.append({
                "text": key,
                "display": display,
                "source_speakers": speakers,
                "start": match.start(),
                "end": match.end(),
                "semantic": True,
                "delivery": delivery,
            })
            previous_quote_match = match
            previous_quote_speakers = set(speakers)
            previous_quote_delivery = delivery

        # Explicit screenplay/script labels can be recovered deterministically even when a
        # semantic payload is unavailable. This path uses only the speaker surface, not a
        # hand-maintained speech vocabulary.
        label_pattern = re.compile(
            r"(?m)^\s*([A-Z][A-Za-z0-9.'’\-]*(?:\s+[A-Z][A-Za-z0-9.'’\-]*){0,4})\s*(?::|—|–)\s*([^\n]+?)\s*$"
        )
        for match in label_pattern.finditer(text):
            if any(
                start <= match.start() < end
                or start < match.end() <= end
                for start, end in quote_spans
            ):
                continue
            speaker = canonicalize_speaker(match.group(1).strip())
            if allowed and speaker not in allowed:
                continue
            display = cls._normalize_dialogue_text(match.group(2), keep_case=True).rstrip(",;: ").strip()
            key = cls._dialogue_anchor_key(display)
            if not key or len(re.findall(r"[A-Za-z]", display)) < 2:
                continue
            semantic_speakers, semantic_delivery = consume_semantic_speaker(key)
            if semantic_speakers:
                # The explicit screenplay label and Qwen's semantic speaker must agree.
                # This prevents a malformed model response from reassigning a source line.
                if speaker not in semantic_speakers:
                    continue
                speaker_set = {speaker}
            elif semantic_items:
                # A semantic payload exists and did not bless this line, so do not override Qwen.
                continue
            else:
                speaker_set = {speaker}
                semantic_delivery = "in_person"
            delivery = quote_delivery(match.start(), match.end(), semantic_delivery)
            if delivery == "excluded":
                remote_excluded += 1
                continue
            segments.append({
                "text": key,
                "display": display,
                "source_speakers": speaker_set,
                "start": match.start(),
                "end": match.end(),
                "semantic": bool(semantic_speakers),
                "delivery": delivery,
            })

        segments.sort(key=lambda item: (item.get("start", 0), item.get("end", 0)))
        # Keep source offsets for exact source-to-scene recovery without another model call.
        if remote_excluded:
            print(
                f"[DIRECTOR] dialogue source filter excluded {remote_excluded} remembered/written/anonymous utterance(s); "
                "explicit live remote dialogue is retained as off-screen audio",
                flush=True,
            )
        return segments

    def _remote_only_dialogue_speakers(self, characters: list[dict]) -> list[str]:
        """Return explicit remote speakers not represented in the visual/canonical cast.

        This is a derived audio whitelist, not a character-discovery path: it never
        mutates or supplements ``characters``. Only the one semantic extraction's
        explicitly remote, source-anchored speaker labels can enter this list.
        """
        canonical = {
            EntityResolver.normalize(str(item.get("name", "")))
            for item in (characters or [])
            if isinstance(item, dict) and str(item.get("name", "")).strip()
        }
        canonical |= {
            EntityResolver.normalize(EntityResolver.strip_honorific(str(item.get("name", ""))))
            for item in (characters or [])
            if isinstance(item, dict) and str(item.get("name", "")).strip()
        }
        aliases = EntityResolver.build_character_alias_map(characters or [])
        known = canonical | set(aliases) | {
            EntityResolver.normalize(value) for value in aliases.values() if str(value).strip()
        }
        remote = {}
        for item in (getattr(self, "_semantic_spoken_dialogue", []) or []):
            if not isinstance(item, dict) or str(item.get("delivery", "in_person")).strip().lower() != "remote":
                continue
            speaker = str(item.get("speaker", "") or "").strip()
            if not speaker:
                continue
            key = EntityResolver.normalize(speaker)
            titleless = EntityResolver.normalize(EntityResolver.strip_honorific(speaker))
            if key not in known and titleless not in known:
                remote.setdefault(key, speaker)
        return list(remote.values())

    def _normalize_dialogue_speakers(
        self,
        story: str,
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Canonicalize speakers and remove dialogue not anchored in explicit speech."""
        allowed_names = [
            str(value.get("name", "")).strip()
            for value in characters
            if isinstance(value, dict)
            and str(value.get("name", "")).strip()
        ]
        if not allowed_names:
            return

        scene_by_id = {
            str(scene.get("scene_id", "") or "").strip(): scene
            for scene in (scenes or [])
            if isinstance(scene, dict) and str(scene.get("scene_id", "") or "").strip()
        }

        canonical_by_norm = {name.lower(): name for name in allowed_names}
        for remote_name in self._remote_only_dialogue_speakers(characters):
            canonical_by_norm.setdefault(remote_name.lower(), remote_name)
            canonical_by_norm.setdefault(EntityResolver.normalize(remote_name), remote_name)
        aliases = EntityResolver.build_character_alias_map(characters)
        spoken_segments = self._extract_story_spoken_segments(
            story,
            getattr(self, "_semantic_spoken_dialogue", None),
            allowed_speakers=allowed_names,
            speaker_aliases=aliases,
        )
        # Progress is measured in normalized word tokens, not characters, so curly
        # quotes, ellipses, and punctuation changes cannot corrupt the source cursor.
        story_paragraphs = [part for part in re.split(r"\n\s*\n+", str(story or "")) if part.strip()]
        # Scene units may join source paragraphs with spaces during deterministic rebalancing.
        # Map original source offsets into a whitespace-collapsed coordinate space so long
        # Preserve Story inputs still bind each quote to the exact source-derived scene.
        collapsed_chars = []
        original_to_collapsed = [0] * (len(str(story or "")) + 1)
        in_whitespace = False
        for original_index, character in enumerate(str(story or "")):
            if character.isspace():
                if collapsed_chars and not in_whitespace:
                    collapsed_chars.append(" ")
                original_to_collapsed[original_index] = max(0, len(collapsed_chars) - 1)
                in_whitespace = True
            else:
                collapsed_chars.append(character)
                original_to_collapsed[original_index] = len(collapsed_chars) - 1
                in_whitespace = False
        collapsed_story = "".join(collapsed_chars).strip()
        scene_ranges = []
        cursor = 0
        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "") or "").strip()
            description = str(scene.get("description", "") or scene.get("story_summary", "") or "").strip()
            normalized_description = re.sub(r"\s+", " ", description).strip()
            start_at = collapsed_story.find(normalized_description, cursor) if normalized_description else -1
            if start_at < 0 and normalized_description:
                start_at = collapsed_story.find(normalized_description)
            if start_at >= 0:
                scene_ranges.append((start_at, start_at + len(normalized_description), scene_id))
                cursor = max(cursor, start_at + len(normalized_description))
        segment_scene_ids = []
        for segment in spoken_segments:
            source_position = int(segment.get("start", -1))
            collapsed_position = original_to_collapsed[source_position] if 0 <= source_position < len(original_to_collapsed) else -1
            scene_id = next((sid for lo, hi, sid in scene_ranges if lo <= collapsed_position < hi), None)
            if not scene_id and len(story_paragraphs) == len(scenes) and source_position >= 0:
                paragraph_index = len(re.findall(r"\n\s*\n+", story[:source_position]))
                if 0 <= paragraph_index < len(scenes):
                    scene_id = str(scenes[paragraph_index].get("scene_id", "") or "").strip()
            segment_scene_ids.append(scene_id)

        segment_progress = [0 for _ in spoken_segments]
        segment_first_shot: dict[int, str] = {}
        segment_last_shot: dict[int, str] = {}
        last_source_index: list[int | None] = [None]
        last_display: list[str] = [""]
        dialogue_counts = {
            "input": 0,
            "kept": 0,
            "empty": 0,
            "no_source_anchor": 0,
            "unmatched_text": 0,
        }

        def _consume_source_dialogue(normalized_text: str, shot_scene_id: str):
            last_display[0] = ""
            last_source_index[0] = None
            candidate_key = self._dialogue_anchor_key(normalized_text)
            candidate_tokens = candidate_key.split()
            if not candidate_tokens:
                return None

            for index, segment in enumerate(spoken_segments):
                if segment_scene_ids[index] and segment_scene_ids[index] != shot_scene_id:
                    continue
                if not segment_scene_ids[index]:
                    # Do not permit an unassigned utterance to drift into an arbitrary scene.
                    continue
                source_tokens = str(segment.get("text", "") or "").split()
                progress = segment_progress[index]
                remaining_tokens = source_tokens[progress:]
                if not remaining_tokens or len(candidate_tokens) > len(remaining_tokens):
                    continue
                if remaining_tokens[:len(candidate_tokens)] != candidate_tokens:
                    continue

                new_progress = progress + len(candidate_tokens)
                segment_progress[index] = new_progress
                display_text = str(segment.get("display", "") or "")
                display_spans = list(re.finditer(r"[\w]+(?:['’][\w]+)*", display_text, flags=re.UNICODE))
                if display_spans and len(display_spans) >= new_progress:
                    start_char = display_spans[progress].start() if progress < len(display_spans) else 0
                    end_char = len(display_text) if new_progress == len(source_tokens) else display_spans[new_progress - 1].end()
                    last_display[0] = display_text[start_char:end_char].strip()
                elif new_progress == len(source_tokens):
                    last_display[0] = display_text
                last_source_index[0] = index
                return set(segment.get("source_speakers", set()) or set())
            return None

        def _resolve(value: str) -> str | None:
            normalized = EntityResolver.normalize(value)
            if normalized in canonical_by_norm:
                return canonical_by_norm[normalized]
            resolved = aliases.get(normalized)
            if resolved and resolved in canonical_by_norm:
                return canonical_by_norm[resolved]
            stripped = EntityResolver.strip_honorific(normalized)
            resolved = aliases.get(stripped)
            if resolved and resolved in canonical_by_norm:
                return canonical_by_norm[resolved]
            contextual = EntityResolver.contextual_generic_alias(
                value,
                characters,
                bound_names=None,
                story=story,
            )
            if contextual and contextual.lower() in canonical_by_norm:
                return canonical_by_norm[contextual.lower()]
            return None

        for shot in shots:
            if not isinstance(shot, dict):
                continue

            shot_id = str(shot.get("shot_id", "")).strip()
            bound = {
                canonical.lower()
                for canonical in (
                    _resolve(str(name))
                    for name in (shot.get("characters", []) or [])
                )
                if canonical
            }

            raw_events = shot.get("dialogue_events", [])
            events = raw_events if isinstance(raw_events, list) else []
            repaired_events = []

            for event in events:
                if not isinstance(event, dict):
                    dialogue_counts["empty"] += 1
                    continue
                dialogue_counts["input"] += 1
                speaker = str(event.get("speaker", "") or "").strip()
                text = str(event.get("text", "") or "").strip()
                if not speaker or not text:
                    dialogue_counts["empty"] += 1
                    continue

                # When the source story contains explicit speech anchors, only
                # anchored speech can become audio. Substring matching supports
                # a quoted line split into multiple valid events while still
                # rejecting whole narrative/action sentences.
                normalized_text = self._normalize_dialogue_text(text)
                if not spoken_segments:
                    dialogue_counts["no_source_anchor"] += 1
                    continue

                matched_source_speakers = _consume_source_dialogue(
                    normalized_text, str(shot.get("scene_id", "") or "").strip()
                )
                if matched_source_speakers is not None and last_source_index[0] is not None:
                    segment_first_shot.setdefault(last_source_index[0], shot_id)
                    segment_last_shot[last_source_index[0]] = shot_id
                if matched_source_speakers is None:
                    # Qwen sometimes emits a narrative sentence or repeats a source
                    # line in multiple shots. Neither is valid audio. Drop it before
                    # any timing/compilation stage can treat it as speech, and count
                    # the reason so dialogue loss is no longer silent.
                    dialogue_counts["unmatched_text"] += 1
                    continue

                explicit_source_canonicals = {
                    resolved.lower()
                    for source_speaker in matched_source_speakers
                    if (resolved := _resolve(source_speaker)) is not None
                }
                canonical = _resolve(speaker)
                if canonical is None:
                    contextual = EntityResolver.contextual_generic_alias(
                        speaker,
                        characters,
                        bound_names=bound,
                        story=story,
                    )
                    if contextual and contextual.lower() in canonical_by_norm:
                        canonical = canonical_by_norm[contextual.lower()]
                if canonical is None and len(explicit_source_canonicals) == 1:
                    # The exact source utterance and its canonical speaker outrank an
                    # unresolvable generic/alias label emitted by the shot model.
                    source_canonical = next(iter(explicit_source_canonicals))
                    canonical = canonical_by_norm.get(source_canonical, source_canonical)
                    self._record_recovery(
                        "dialogue_speaker_restored_from_source",
                        f"shot={shot_id} speaker={speaker!r} -> {canonical!r}",
                    )
                if canonical is None:
                    self._record_recovery(
                        "dialogue_speaker_unresolved",
                        f"shot={shot_id} speaker={speaker!r}",
                    )
                    raise RuntimeError(
                        "Explicit dialogue speaker could not be canonically resolved from the source: "
                        f"shot={shot_id} speaker={speaker!r}"
                    )

                if matched_source_speakers and not explicit_source_canonicals:
                    # Explicit source attribution is authoritative enough to reject
                    # an unsafe remap, but not to justify deleting the spoken line.
                    # Stop production so the caller can surface the exact semantic
                    # conflict instead of silently losing dialogue.
                    self._record_recovery(
                        "dialogue_source_speaker_unresolved",
                        f"shot={shot_id} speaker={speaker!r} source={sorted(matched_source_speakers)!r}",
                    )
                    raise RuntimeError(
                        "Explicit dialogue source speaker could not be resolved: "
                        f"shot={shot_id} speaker={speaker!r} source={sorted(matched_source_speakers)!r}"
                    )

                normalized_speaker = canonical.lower()
                if explicit_source_canonicals and normalized_speaker not in explicit_source_canonicals:
                    # The source gives explicit speaker provenance that conflicts
                    # with Qwen's attribution. Never silently delete or remap the
                    # line; fail closed so the semantic conflict is visible.
                    # The shot director sees one scene; the source attribution comes from the whole
                    # story. The line and its text are kept; only the speaker label is corrected to
                    # the attributed speaker (preferring one already bound to this shot).
                    corrected = sorted(
                        explicit_source_canonicals,
                        key=lambda name: (name not in bound, name),
                    )[0]
                    self._record_recovery(
                        "dialogue_speaker_source_mismatch",
                        f"shot={shot_id} speaker={speaker!r} -> {canonical_by_norm.get(corrected, corrected)!r} "
                        f"(source={sorted(explicit_source_canonicals)!r})",
                    )
                    canonical = canonical_by_norm.get(corrected, canonical)
                    normalized_speaker = canonical.lower()

                source_delivery = (
                    str(spoken_segments[last_source_index[0]].get("delivery", "in_person"))
                    if last_source_index[0] is not None else str(event.get("delivery", "in_person"))
                ).strip().lower()
                is_remote = source_delivery == "remote"
                if normalized_speaker not in bound and not is_remote:
                    # Only in-person source speech may justify restoring a visible
                    # shot/scene binding. Remote speakers remain canonical audio sources.
                    shot_characters = shot.get("characters")
                    if not isinstance(shot_characters, list):
                        shot_characters = list(shot_characters or [])
                        shot["characters"] = shot_characters
                    existing_norm = {
                        EntityResolver.normalize(str(value or ""))
                        for value in shot_characters
                        if str(value or "").strip()
                    }
                    if EntityResolver.normalize(canonical) not in existing_norm:
                        shot_characters.append(canonical)
                    bound.add(normalized_speaker)

                    scene_id = str(shot.get("scene_id", "") or "").strip()
                    scene = scene_by_id.get(scene_id)
                    if scene is not None:
                        scene_characters = scene.get("characters", [])
                        if not isinstance(scene_characters, list):
                            scene_characters = list(scene_characters or [])
                            scene["characters"] = scene_characters
                        scene_norms = {
                            EntityResolver.normalize(str(value or ""))
                            for value in scene_characters
                            if str(value or "").strip()
                        }
                        if EntityResolver.normalize(canonical) not in scene_norms:
                            scene_characters.append(canonical)

                repaired = dict(event)
                repaired["speaker"] = canonical
                if is_remote:
                    repaired["delivery"] = "remote"
                else:
                    repaired.pop("delivery", None)
                if last_source_index[0] is not None:
                    repaired["_source_segment_index"] = last_source_index[0]
                # Dialogue text must be the exact source span (original casing and
                # punctuation), never a lower-cased matching key.
                if last_display[0]:
                    repaired["text"] = last_display[0]
                repaired_events.append(repaired)
                dialogue_counts["kept"] += 1

            shot["dialogue_events"] = repaired_events
            shot["speaking_characters"] = list(dict.fromkeys(
                str(event["speaker"]).strip()
                for event in repaired_events
                if str(event.get("speaker", "")).strip()
            ))
            shot["speech_text"] = " ".join(
                str(event.get("text", "")).strip()
                for event in repaired_events
                if str(event.get("text", "")).strip()
            )

        # Conservation pass: any source utterance that Qwen's shot output omitted (or
        # only partially emitted) is restored from the exact source span. This is a
        # deterministic assignment, not a model retry, and never invents dialogue.
        shot_by_id = {str(shot.get("shot_id", "") or "").strip(): shot for shot in shots if isinstance(shot, dict)}
        shots_by_scene: dict[str, list[dict]] = {}
        for shot in shots:
            if isinstance(shot, dict):
                shots_by_scene.setdefault(str(shot.get("scene_id", "") or "").strip(), []).append(shot)
        restored_count = 0
        restored_partial_count = 0
        for index, segment in enumerate(spoken_segments):
            source_tokens = str(segment.get("text", "") or "").split()
            progress = segment_progress[index]
            if not source_tokens or progress >= len(source_tokens):
                continue
            display = str(segment.get("display", "") or "").strip()
            spans = list(re.finditer(r"[\w]+(?:['’][\w]+)*", display, flags=re.UNICODE))
            if progress <= 0:
                missing_text = display
            elif spans and progress < len(spans):
                missing_text = display[spans[progress].start():].strip()
                restored_partial_count += 1
            else:
                # A punctuation-only tail is not a separate spoken event.
                continue
            source_speakers = list(segment.get("source_speakers", set()) or set())
            resolved_speakers = [_resolve(value) for value in source_speakers]
            canonical_speaker = next((value for value in resolved_speakers if value), None)
            if not canonical_speaker:
                raise RuntimeError(
                    "Source dialogue conservation failed: cannot resolve source speaker "
                    + repr(source_speakers)
                )

            source_position = int(segment.get("start", -1))
            scene_id = segment_scene_ids[index]
            if not scene_id:
                # Exact source quote in a scene description is a safe fallback. If the
                # same line occurs multiple times, source offsets/ranges above take precedence.
                key = self._dialogue_anchor_key(display)
                candidates = []
                for scene in scenes:
                    if not isinstance(scene, dict):
                        continue
                    text_value = str(scene.get("description", "") or scene.get("story_summary", "") or "")
                    if key and key in self._dialogue_anchor_key(text_value):
                        candidates.append(str(scene.get("scene_id", "") or "").strip())
                if len(candidates) == 1:
                    scene_id = candidates[0]
                elif len(story_paragraphs) == len(scenes) and source_position >= 0:
                    paragraph_index = len(re.findall(r"\n\s*\n+", story[:source_position]))
                    if 0 <= paragraph_index < len(scenes):
                        scene_id = str(scenes[paragraph_index].get("scene_id", "") or "").strip()
            scene_shots = shots_by_scene.get(scene_id or "", [])
            if not scene_shots:
                raise RuntimeError(
                    "Source dialogue conservation failed: no production shot could be mapped to "
                    f"utterance {display!r} (scene={scene_id!r}). No retry was attempted."
                )

            previous_shot_id = segment_last_shot.get(index)
            target = None
            scene_shot_index = {str(item.get("shot_id", "") or "").strip(): pos for pos, item in enumerate(scene_shots)}
            if progress > 0 and previous_shot_id:
                previous_pos = scene_shot_index.get(previous_shot_id, -1)
                target = scene_shots[previous_pos + 1] if 0 <= previous_pos + 1 < len(scene_shots) else scene_shots[max(0, previous_pos)]
            else:
                next_index = next((j for j in range(index + 1, len(spoken_segments))
                                   if segment_scene_ids[j] == scene_id and j in segment_first_shot), None)
                previous_index = next((j for j in range(index - 1, -1, -1)
                                       if segment_scene_ids[j] == scene_id and j in segment_last_shot), None)
                if next_index is not None:
                    next_pos = scene_shot_index.get(segment_first_shot[next_index], 0)
                    target = scene_shots[max(0, next_pos - 1)]
                elif previous_index is not None:
                    previous_pos = scene_shot_index.get(segment_last_shot[previous_index], len(scene_shots) - 1)
                    target = scene_shots[min(len(scene_shots) - 1, previous_pos + 1)]
            is_remote = str(segment.get("delivery", "in_person")).strip().lower() == "remote"
            if target is None:
                # Remote audio belongs to a shot grounded in the established receiver,
                # channel, or listener reaction—not a fabricated visible speaker.
                speech_action_re = re.compile(r"\b(?:say|says|said|speak|speaks|speaking|ask|asks|asked|reply|replies|replied|shout|shouts|shouted|whisper|whispers|whispered|call|calls|called|tell|tells|told|listen|listens|turned|startled|reacted|flinched|heard|crackled|intercom|radio|terminal|speaker)\b", re.IGNORECASE)
                target = min(
                    scene_shots,
                    key=lambda item: (
                        not bool(speech_action_re.search(str(item.get("action", "") or "") + " " + str(item.get("visual_prompt", "") or ""))),
                        len(item.get("dialogue_events", []) or []),
                    ) if is_remote else (
                        EntityResolver.normalize(canonical_speaker) not in {
                            EntityResolver.normalize(str(name)) for name in (item.get("characters", []) or [])
                        },
                        not bool(speech_action_re.search(str(item.get("action", "") or ""))),
                        len(item.get("dialogue_events", []) or []),
                    ),
                )

            target_events = target.get("dialogue_events", [])
            if not isinstance(target_events, list):
                target_events = []
            event = {"speaker": canonical_speaker, "text": missing_text, "_source_segment_index": index}
            if is_remote:
                event["delivery"] = "remote"
            if progress > 0 and previous_shot_id:
                event["continues_from_previous_shot"] = True
                previous_events = shot_by_id[previous_shot_id].get("dialogue_events", [])
                if previous_events and isinstance(previous_events[-1], dict):
                    previous_events[-1]["continues_to_next_shot"] = True
            target_events.append(event)
            target["dialogue_events"] = target_events

            speech_action_re = re.compile(r"\b(?:say|says|said|speak|speaks|speaking|ask|asks|asked|reply|replies|replied|shout|shouts|shouted|whisper|whispers|whispered|call|calls|called|tell|tells|told|listen|listens|heard|hears|crackled|transmitted)\b", re.IGNORECASE)
            action_text = str(target.get("action", "") or "").strip()
            if is_remote:
                remote_clause = f"The established in-world channel carries {canonical_speaker}'s voice; keep the source off-screen."
                channel_re = r"\b(?:radio|intercom|terminal|speaker|receiver|transmission|communicator|phone|channel|voice|heard|listening)\b"
                visual_text = str(target.get("visual_prompt", "") or "").strip()
                if not re.search(channel_re, action_text + " " + visual_text, re.IGNORECASE):
                    target["action"] = ((action_text.rstrip(" .;,:—–-") + "; ") if action_text else "") + remote_clause
                if not re.search(channel_re, visual_text, re.IGNORECASE):
                    target["visual_prompt"] = " ".join((visual_text + " A receiver or established channel carries the off-screen voice; the source is not visible.").split())
            else:
                speaker_surface_present = any(
                    re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", action_text, re.IGNORECASE)
                    for surface in self._name_surfaces(canonical_speaker)
                )
                if not speech_action_re.search(action_text) or not speaker_surface_present:
                    speaking_clause = f"{canonical_speaker} visibly speaks the source line to the listener."
                    if action_text:
                        action_base = " ".join(action_text.split()[:22]).rstrip(" .;,:—–-")
                        target["action"] = f"{action_base}; {speaking_clause}" if action_base else speaking_clause
                    else:
                        target["action"] = f"{canonical_speaker} speaks the source line, with their face and mouth clearly visible to the listener."
                visual_text = str(target.get("visual_prompt", "") or "").strip()
                visual_speaker_present = any(
                    re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", visual_text, re.IGNORECASE)
                    for surface in self._name_surfaces(canonical_speaker)
                )
                if not speech_action_re.search(visual_text) or not visual_speaker_present:
                    visual_base = " ".join(visual_text.split()[:30])
                    target["visual_prompt"] = (visual_base + " " if visual_base else "") + f"{canonical_speaker} visibly speaking, mouth and expression clear in frame."
                    target["visual_prompt"] = " ".join(target["visual_prompt"].split())

                target_chars = target.get("characters", [])
                if not isinstance(target_chars, list):
                    target_chars = list(target_chars or [])
                    target["characters"] = target_chars
                if not any(EntityResolver.normalize(str(name)) == EntityResolver.normalize(canonical_speaker) for name in target_chars):
                    target_chars.append(canonical_speaker)
            target["speaking_characters"] = list(dict.fromkeys(
                str(item.get("speaker", "") or "").strip()
                for item in target_events if isinstance(item, dict) and str(item.get("speaker", "") or "").strip()
            ))
            target["speech_text"] = " ".join(str(item.get("text", "") or "").strip() for item in target_events if isinstance(item, dict) and str(item.get("text", "") or "").strip())
            scene = scene_by_id.get(scene_id or "")
            if scene is not None and not is_remote:
                scene_chars = scene.get("characters", [])
                if not isinstance(scene_chars, list):
                    scene_chars = list(scene_chars or [])
                    scene["characters"] = scene_chars
                if not any(EntityResolver.normalize(str(name)) == EntityResolver.normalize(canonical_speaker) for name in scene_chars):
                    scene_chars.append(canonical_speaker)
            segment_progress[index] = len(source_tokens)
            restored_count += 1

        for shot in shots:
            if not isinstance(shot, dict):
                continue
            events = shot.get("dialogue_events", [])
            if not isinstance(events, list):
                continue
            if any(isinstance(event, dict) and "_source_segment_index" in event for event in events):
                events.sort(key=lambda event: int(event.get("_source_segment_index", 10**9)) if isinstance(event, dict) else 10**9)
            for event in events:
                if isinstance(event, dict):
                    event.pop("_source_segment_index", None)
            shot["dialogue_events"] = events
            shot["speaking_characters"] = list(dict.fromkeys(
                str(event.get("speaker", "") or "").strip()
                for event in events if isinstance(event, dict) and str(event.get("speaker", "") or "").strip()
            ))
            shot["speech_text"] = " ".join(
                str(event.get("text", "") or "").strip()
                for event in events if isinstance(event, dict) and str(event.get("text", "") or "").strip()
            )

        if restored_count:
            print(
                f"[DIRECTOR] dialogue source conservation restored={restored_count} "
                f"(partial_tails={restored_partial_count}); no extra Qwen call",
                flush=True,
            )

        dropped = dialogue_counts["input"] - dialogue_counts["kept"]
        if dialogue_counts["input"] and dropped:
            reasons = ", ".join(
                f"{key}={value}"
                for key, value in dialogue_counts.items()
                if key not in {"input", "kept"} and value
            )
            print(
                f"[DIRECTOR] dialogue reconciliation kept={dialogue_counts['kept']}/{dialogue_counts['input']} "
                f"dropped={dropped} ({reasons or 'unclassified'})",
                flush=True,
            )

    def _validate_dialogue_speaker_contract(
        self,
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Pure post-normalization dialogue contract validation."""
        allowed_names = {
            str(value.get("name", "")).strip().lower()
            for value in characters
            if isinstance(value, dict)
            and str(value.get("name", "")).strip()
        }
        remote_only_names = {
            str(value).strip().lower()
            for value in self._remote_only_dialogue_speakers(characters)
            if str(value).strip()
        }
        allowed_names |= remote_only_names
        if not allowed_names:
            return

        for shot in shots:
            if not isinstance(shot, dict):
                continue
            shot_id = str(shot.get("shot_id", "")).strip()
            bound = {
                str(name).strip().lower()
                for name in (shot.get("characters", []) or [])
                if str(name).strip()
            }
            events = shot.get("dialogue_events", [])
            if not isinstance(events, list):
                raise RuntimeError(
                    f"Shot {shot_id} dialogue_events must be a list."
                )
            expected_speakers = []
            for event in events:
                if not isinstance(event, dict):
                    raise RuntimeError(
                        f"Shot {shot_id} contains a non-object dialogue event."
                    )
                speaker = str(event.get("speaker", "") or "").strip().lower()
                text = str(event.get("text", "") or "").strip()
                if not speaker or not text:
                    raise RuntimeError(
                        f"Shot {shot_id} contains an empty dialogue speaker/text."
                    )
                remote_delivery = str(event.get("delivery", "in_person")).strip().lower() == "remote"
                if speaker not in allowed_names:
                    raise RuntimeError(
                        f"Shot {shot_id} contains unknown dialogue speaker '{event.get('speaker', '')}'."
                    )
                if speaker in remote_only_names and not remote_delivery:
                    raise RuntimeError(
                        f"Shot {shot_id} uses audio-only remote speaker '{event.get('speaker', '')}' for in-person dialogue."
                    )
                if speaker not in bound and not remote_delivery:
                    raise RuntimeError(
                        f"Shot {shot_id} has in-person dialogue speaker '{event.get('speaker', '')}' not present in its character bindings."
                    )
                expected_speakers.append(event["speaker"])

            actual_speakers = [
                str(name).strip()
                for name in (shot.get("speaking_characters", []) or [])
                if str(name).strip()
            ]
            if actual_speakers != list(dict.fromkeys(expected_speakers)):
                raise RuntimeError(
                    f"Shot {shot_id} speaking_characters is inconsistent with dialogue_events."
                )

            expected_speech_text = " ".join(
                str(event.get("text", "")).strip()
                for event in events
                if str(event.get("text", "")).strip()
            )
            if str(shot.get("speech_text", "") or "").strip() != expected_speech_text:
                raise RuntimeError(
                    f"Shot {shot_id} speech_text is inconsistent with dialogue_events."
                )

    @staticmethod
    def _shot_batch_dialogue_index(
        user_payload: str,
    ) -> tuple[dict[str, dict[str, dict]], list[str]]:
        """Index the exact, scene-local dialogue whitelist used by a shot batch."""
        try:
            payload = json.loads(str(user_payload or ""))
        except (TypeError, json.JSONDecodeError):
            return {}, []
        scenes = payload.get("scenes", []) if isinstance(payload, dict) else []
        if not isinstance(scenes, list):
            return {}, []
        result: dict[str, dict[str, dict]] = {}
        all_ids: list[str] = []
        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "") or "").strip()
            if not scene_id:
                continue
            local: dict[str, dict] = {}
            entries = scene.get("source_dialogue", [])
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    dialogue_id = str(entry.get("dialogue_id", "") or "").strip()
                    speaker = str(entry.get("speaker", "") or "").strip()
                    text = str(entry.get("text", "") or "").strip()
                    if not dialogue_id or not speaker or not text:
                        continue
                    if dialogue_id in local:
                        # IDs are compiler-owned and must be unique within their scene.
                        raise ValueError(
                            f"Duplicate source dialogue ID {dialogue_id!r} in scene {scene_id!r}."
                        )
                    delivery = str(entry.get("delivery", "in_person") or "in_person").strip().lower()
                    if delivery not in {"in_person", "remote"}:
                        delivery = "in_person"
                    local[dialogue_id] = {"speaker": speaker, "text": text, "delivery": delivery}
                    all_ids.append(dialogue_id)
            result[scene_id] = local
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Source dialogue IDs must be unique across a shot batch.")
        return result, sorted(all_ids)

    def _h3_balance_scene_dialogue(self, shots, source_dialogue_index):
        """Assign every whitelisted source utterance exactly once, repairing duplicate/omitted IDs locally.

        In-person lines are assigned only to shots showing their speaker (the speaker is bound
        visibly when necessary because source delivery establishes physical presence). Remote
        lines remain audio-only and prefer a shot with a visible listener. No text is rewritten.
        """
        out = [dict(s) if isinstance(s, dict) else s for s in (shots or [])]
        if not isinstance(source_dialogue_index, dict) or not source_dialogue_index:
            return out
        groups: dict[str, list[int]] = {}
        for idx, shot in enumerate(out):
            if not isinstance(shot, dict):
                continue
            scene = str(shot.get("scene_id", "") or "").strip()
            if not scene:
                shot_id = str(shot.get("shot_id", "") or "").strip()
                match = re.match(r"(scene_\d+)_shot_", shot_id)
                scene = match.group(1) if match else ""
            if scene:
                groups.setdefault(scene, []).append(idx)

        def _record(kind: str, detail: str) -> None:
            callback = getattr(self, "_record_recovery", None)
            if callable(callback):
                callback(kind, detail)

        def _ordered_ids(index: dict[str, dict]) -> list[str]:
            def key(value: str):
                match = re.search(r"_d(\d+)$", value)
                return (int(match.group(1)), value) if match else (10**9, value)
            return sorted(index, key=key)

        for scene, indexes in groups.items():
            if not indexes:
                continue
            local_index = {
                str(key): value for key, value in source_dialogue_index.items()
                if str(key).startswith(scene + "_d") and isinstance(value, dict)
                and str(value.get("speaker", "") or "").strip()
                and str(value.get("text", "") or "").strip()
            }
            if not local_index:
                continue
            scene_shots = [out[i] for i in indexes]
            ids = _ordered_ids(local_index)
            in_person_speakers = {
                str(item.get("speaker", "") or "").strip().casefold()
                for item in local_index.values()
                if str(item.get("delivery", "in_person") or "in_person").strip().lower() != "remote"
            }
            remote_only_speakers = {
                str(item.get("speaker", "") or "").strip().casefold()
                for item in local_index.values()
                if str(item.get("delivery", "in_person") or "in_person").strip().lower() == "remote"
            } - in_person_speakers
            # Remote-only sources are audio, never physical shot bindings. Strip model
            # hallucinations before distributing the authoritative source dialogue IDs.
            for shot in scene_shots:
                if remote_only_speakers:
                    shot["characters"] = [
                        str(value).strip() for value in (shot.get("characters") or [])
                        if str(value).strip().casefold() not in remote_only_speakers
                    ]
                    if isinstance(shot.get("speaking_characters"), list):
                        shot["speaking_characters"] = [
                            str(value).strip() for value in shot["speaking_characters"]
                            if str(value).strip().casefold() not in remote_only_speakers
                        ]
            current_assignments: dict[str, int] = {}
            seen: set[str] = set()
            duplicate_ids: set[str] = set()
            foreign_ids: set[str] = set()
            for local_pos, shot in enumerate(scene_shots):
                events = shot.get("dialogue_events") or []
                if not isinstance(events, list):
                    continue
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    did = str(event.get("source_dialogue_id", "") or "").strip()
                    if not did:
                        continue
                    if did not in local_index:
                        foreign_ids.add(did)
                        continue
                    if did in seen:
                        duplicate_ids.add(did)
                        continue
                    seen.add(did)
                    current_assignments[did] = local_pos

            loads = [0.0 for _ in scene_shots]
            assigned: list[list[str]] = [[] for _ in scene_shots]
            used_slots: set[int] = set()
            for did in ids:
                item = local_index[did]
                speaker = str(item.get("speaker", "") or "").strip()
                delivery = str(item.get("delivery", "in_person") or "in_person").strip().lower()
                remote = delivery == "remote"
                text = str(item.get("text", "") or "")
                duration = max(0.5, len(re.findall(r"\b[\w'’-]+\b", text)) / 2.35)
                candidates = []
                for slot, shot in enumerate(scene_shots):
                    visible = [str(v).strip() for v in (shot.get("characters") or []) if str(v).strip()]
                    visible_norm = {v.casefold() for v in visible}
                    is_visible = speaker.casefold() in visible_norm
                    # A remote source is never made visible; an in-person speaker must be.
                    if not remote and visible and not is_visible:
                        # It is safe to add the physically present speaker to the shot because
                        # the source dialogue classifier has already marked this utterance in-person.
                        pass
                    same_model_slot = current_assignments.get(did) == slot
                    # For normal one/two-line scenes, prefer distinct shots. When source scenes
                    # contain more lines than shots, share the least-loaded shot deterministically.
                    distinct_penalty = 1 if (len(ids) <= len(scene_shots) and slot in used_slots) else 0
                    listener_bonus = 0 if (remote and visible) else 1 if remote else 0
                    visibility_penalty = 0 if (remote or is_visible) else 1
                    score = (
                        distinct_penalty,
                        visibility_penalty,
                        loads[slot],
                        0 if same_model_slot else 1,
                        listener_bonus,
                        slot,
                    )
                    candidates.append((score, slot, is_visible))
                _, chosen, is_visible = min(candidates, key=lambda x: x[0])
                shot = scene_shots[chosen]
                visible = [str(v).strip() for v in (shot.get("characters") or []) if str(v).strip()]
                if not remote and not any(v.casefold() == speaker.casefold() for v in visible):
                    visible.append(speaker)
                    shot["characters"] = list(dict.fromkeys(visible))
                assigned[chosen].append(did)
                loads[chosen] += duration
                used_slots.add(chosen)

            for shot, assigned_ids in zip(scene_shots, assigned):
                shot["dialogue_events"] = [{"source_dialogue_id": did} for did in assigned_ids]
            final_ids = [
                str(event.get("source_dialogue_id", "") or "").strip()
                for shot in scene_shots for event in (shot.get("dialogue_events") or [])
                if isinstance(event, dict)
            ]
            if len(final_ids) != len(set(final_ids)) or set(final_ids) != set(ids):
                raise RuntimeError(
                    f"Dialogue assignment contract failed for {scene}: every source ID must appear exactly once."
                )
            # A remote-only speaker must not remain in any visible shot binding.
            for shot in scene_shots:
                visible = {str(v).strip().casefold() for v in (shot.get("characters") or [])}
                leak = visible & remote_only_speakers
                if leak:
                    raise RuntimeError(
                        f"Remote-only dialogue speaker leaked into visible bindings for {scene}: {sorted(leak)}"
                    )
            if duplicate_ids:
                _record("duplicate_shot_dialogue_reference_rebalanced", f"scene={scene} ids={','.join(sorted(duplicate_ids))}")
            if foreign_ids:
                _record("foreign_shot_dialogue_reference_dropped", f"scene={scene} ids={','.join(sorted(foreign_ids))}")
            missing_ids = set(ids) - seen
            if missing_ids:
                _record("omitted_source_dialogue_restored", f"scene={scene} ids={','.join(sorted(missing_ids))}")
            final_assignments = {
                did: slot for slot, slot_ids in enumerate(assigned) for did in slot_ids
            }
            if len(ids) > 1 and final_assignments != current_assignments:
                _record("source_dialogue_rebalanced", f"scene={scene} lines={len(ids)} shots={len(scene_shots)} exactly_once=true")
        return out

    def _expand_shot_batch_dialogue_references(
        self,
        shots: list[dict],
        source_dialogue_index: dict[str, dict],
    ) -> list[dict]:
        """Restore compact dialogue-ID references to exact source text and speakers.

        One source ID may be assigned to at most one shot in its scene. Legacy
        speaker/text events are retained only for backwards compatibility and are
        still subjected to the normal source-anchor reconciliation pipeline.
        """
        # Rebalance eligible in-person lines before expanding IDs to source text.
        # This is deterministic, scene-local, preserves source order and never calls a model.
        shots = self._h3_balance_scene_dialogue(shots, source_dialogue_index)
        expanded_shots: list[dict] = []
        used_ids: set[str] = set()
        for raw_shot in shots or []:
            if not isinstance(raw_shot, dict):
                continue
            shot = dict(raw_shot)
            raw_events = shot.get("dialogue_events", [])
            if not isinstance(raw_events, list):
                raw_events = []
            expanded_events = []
            for raw_event in raw_events:
                if not isinstance(raw_event, dict):
                    continue
                dialogue_id = str(raw_event.get("source_dialogue_id", "") or "").strip()
                if not dialogue_id:
                    # Backwards compatibility with older cached/nonconforming responses;
                    # the later source-anchor reconciler remains authoritative.
                    if str(raw_event.get("speaker", "") or "").strip() and str(raw_event.get("text", "") or "").strip():
                        expanded_events.append(dict(raw_event))
                    continue
                source = source_dialogue_index.get(dialogue_id)
                if source is None:
                    self._record_recovery(
                        "unknown_shot_dialogue_reference",
                        f"shot={shot.get('shot_id', '')!r} id={dialogue_id!r}; source-scene whitelist enforced",
                    )
                    continue
                if dialogue_id in used_ids:
                    self._record_recovery(
                        "duplicate_shot_dialogue_reference",
                        f"shot={shot.get('shot_id', '')!r} id={dialogue_id!r}; repeated reference dropped",
                    )
                    continue
                used_ids.add(dialogue_id)
                expanded_events.append({
                    "speaker": str(source["speaker"]),
                    "text": str(source["text"]),
                    "delivery": str(source.get("delivery", "in_person") or "in_person"),
                    "continues_from_previous_shot": False,
                    "continues_to_next_shot": False,
                })
            shot["dialogue_events"] = expanded_events
            expanded_shots.append(shot)
        return expanded_shots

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

    @_with_faulthandler_watchdog
    def _reconcile_critique(self, critique: dict, plan: dict) -> dict:
        """Make the critic's verdict self-consistent and add deterministic checks the 14B critic misses.

        Trace evidence: the critic returned score 10 for a plan with a sign spoken as dialogue and
        contradictory lighting, and score 1 / status "review" with ZERO findings elsewhere. An
        unexplained score is not actionable, so the verdict is derived from findings that can be pointed to.
        """
        if not isinstance(critique, dict):
            return critique
        findings = [str(f).strip() for f in (critique.get("findings") or []) if str(f).strip()]
        model_findings = list(findings)
        shot_findings = [
            f for f in (critique.get("shot_findings") or [])
            if isinstance(f, dict) and str(f.get("finding", "")).strip()
        ]
        model_shot_findings = list(shot_findings)

        shots = [s for s in (plan.get("shots") or []) if isinstance(s, dict)]
        by_scene: dict[str, list[dict]] = {}
        for shot in shots:
            by_scene.setdefault(str(shot.get("scene_id", "") or ""), []).append(shot)
        seen_dialogue: dict[str, str] = {}
        for shot in shots:
            sid = str(shot.get("shot_id", "") or "")
            for event in shot.get("dialogue_events") or []:
                if not isinstance(event, dict):
                    continue
                key = self._normalize_dialogue_text(event.get("text", ""))
                if key and key in seen_dialogue and not event.get("continues_from_previous_shot"):
                    shot_findings.append({"shot_id": sid, "severity": "warning",
                                          "finding": f"Dialogue line repeats {seen_dialogue[key]}."})
                elif key:
                    seen_dialogue[key] = sid
        for scene_id, group in by_scene.items():
            lights = {str(s.get("lighting", "") or "").strip().lower() for s in group}
            lights.discard("")
            if len(lights) > 1:
                shot_findings.append({"shot_id": str(group[0].get("shot_id", "") or scene_id), "severity": "warning",
                                      "finding": f"Scene {scene_id} changes lighting between shots."})
            places = {str(s.get("location", "") or "").strip().lower() for s in group}
            places.discard("")
            if len(places) > 1:
                shot_findings.append({"shot_id": str(group[0].get("shot_id", "") or scene_id), "severity": "warning",
                                      "finding": f"Scene {scene_id} changes location between shots."})
            pairs = [(str(s.get("camera_shot", "")).strip().lower(), str(s.get("camera_movement", "")).strip().lower()) for s in group]
            if len(pairs) > 1 and len(set(pairs)) == 1:
                shot_findings.append({"shot_id": str(group[0].get("shot_id", "") or scene_id), "severity": "warning",
                                      "finding": f"Scene {scene_id} repeats the same framing and movement."})

        def _is_case_only_roster_false_positive(finding: str) -> bool:
            lowered = str(finding or "").casefold()
            if "roster" not in lowered or not re.search(r"\b(mismatch|different|missing|not in)\b", lowered):
                return False
            quoted = re.findall(r"['\"]([^'\"]{1,80})['\"]", str(finding or ""))
            if len(quoted) < 2:
                return False
            return EntityResolver.normalize(quoted[0]) == EntityResolver.normalize(quoted[1])

        def _is_cross_scene_coverage_false_positive(finding: str) -> bool:
            lowered = str(finding or "").casefold()
            if not re.search(r"\b(framing|action|distinct|similar|repeat|repeated|coverage)\b", lowered):
                return False
            scene_ids = re.findall(r"\b(scene_\d+)_shot_\d+\b", lowered)
            return len(scene_ids) >= 2 and len(set(scene_ids)) > 1

        def _is_unsupported_finding(finding: str) -> bool:
            return _is_case_only_roster_false_positive(finding) or _is_cross_scene_coverage_false_positive(finding)

        story_evidence = str(plan.get("story", "") or "")
        story_paragraphs = [
            part.strip() for part in re.split(r"\n\s*\n+", story_evidence) if part.strip()
        ]
        scene_by_id = {
            str(scene.get("scene_id", "") or "").strip(): scene
            for scene in (plan.get("scenes", []) or []) if isinstance(scene, dict)
        }

        def _scene_number(scene_id: str) -> int | None:
            match = re.search(r"(\d+)$", str(scene_id or "").strip())
            return int(match.group(1)) if match else None

        def _story_for_scene_numbers(numbers: set[int]) -> str:
            if not numbers:
                return story_evidence
            selected = [
                story_paragraphs[number - 1]
                for number in sorted(numbers)
                if 1 <= number <= len(story_paragraphs)
            ]
            # If the source is not paragraph-aligned with scene IDs, do not silently
            # discard the evidence; retain the full text and let the quote/target checks decide.
            return "\n\n".join(selected) if selected else story_evidence

        def _normalized_evidence(value: str) -> str:
            return re.sub(r"\s+", " ", str(value or "")).strip().casefold()

        def _quoted_spans(finding: str) -> list[tuple[str, str]]:
            spans = []
            pattern = r"""[“"]([^”"]{8,})[”"]|[‘']([^’']{8,})[’']"""
            for match in re.finditer(pattern, str(finding or "")):
                span = str(match.group(1) or match.group(2) or "").strip()
                if len(span.split()) < 2:
                    continue
                clause_start = max(
                    str(finding or "").rfind(";", 0, match.start()),
                    str(finding or "").rfind(".", 0, match.start()),
                    str(finding or "").rfind("\n", 0, match.start()),
                ) + 1
                prefix = str(finding or "")[clause_start:match.start()]
                role = "target" if re.search(
                    r"\b(?:current|plan/current|plan-side|existing)\b",
                    prefix, re.I,
                ) else "story"
                spans.append((span, role))
            return spans

        def _finding_has_source_quote(finding: str, *, shot_id: str = "") -> bool:
            spans = _quoted_spans(finding)
            if not spans:
                return False
            shot = next((item for item in shots if str(item.get("shot_id", "") or "").strip() == shot_id), None)
            target_parts = []
            relevant_story = story_evidence
            if shot is not None:
                shot_scene_id = str(shot.get("scene_id", "") or "").strip()
                shot_scene_number = _scene_number(shot_scene_id)
                relevant_story = _story_for_scene_numbers({shot_scene_number} if shot_scene_number else set())
                target_parts.extend(str(shot.get(field, "") or "") for field in (
                    "action", "visual_prompt", "location", "lighting", "color_temperature", "mood",
                ))
                target_parts.extend(
                    str(event.get("text", "") or "") for event in (shot.get("dialogue_events", []) or [])
                    if isinstance(event, dict)
                )
                scene = scene_by_id.get(str(shot.get("scene_id", "") or "").strip())
                if scene:
                    target_parts.extend(str(scene.get(field, "") or "") for field in (
                        "description", "scene_objective", "location",
                    ))
            else:
                # Scope a scene-level finding to the named scene; a quote copied from a
                # different scene must not validate a false omission/mismatch claim.
                scene_numbers = {
                    int(value) for value in re.findall(r"\bscene[_\s-]*0*(\d+)\b", str(finding or ""), re.I)
                }
                if scene_numbers:
                    relevant_story = _story_for_scene_numbers(scene_numbers)
                all_scenes = [
                    scene for scene in (plan.get("scenes", []) or []) if isinstance(scene, dict)
                ]
                if scene_numbers:
                    target_scenes = []
                    for scene in all_scenes:
                        scene_match = re.search(r"(\d+)$", str(scene.get("scene_id", "")))
                        if scene_match and int(scene_match.group(1)) in scene_numbers:
                            target_scenes.append(scene)
                else:
                    target_scenes = all_scenes
                target_scene_ids = {str(scene.get("scene_id", "") or "").strip() for scene in target_scenes}
                target_parts.extend(
                    str(scene.get(field, "") or "")
                    for scene in target_scenes
                    for field in ("description", "scene_objective", "location")
                )
                target_parts.extend(
                    str(shot_item.get(field, "") or "")
                    for shot_item in shots
                    if (
                        str(shot_item.get("scene_id", "") or "").strip() in target_scene_ids
                        if scene_numbers else True
                    )
                    for field in ("action", "visual_prompt", "location")
                )
            normalized_story = _normalized_evidence(relevant_story)
            normalized_targets = [_normalized_evidence(part) for part in target_parts if part]
            story_hit = any(
                _normalized_evidence(span) in normalized_story
                for span, role in spans if role == "story"
            )
            target_hit = any(
                _normalized_evidence(span) in target
                for span, role in spans if role == "target"
                for target in normalized_targets
            )
            needs_both_sides = bool(re.search(
                r"\b(?:omits?|omitted|missing|absent|not present|not in|does not|doesn't|never|"
                r"contradicts?|inconsistent|inconsistency|mismatch(?:ed)?|differs?|conflict(?:s|ing)?|"
                r"invented|unsupported|not grounded|not supported|unfaithful)\b",
                str(finding or ""), re.I,
            ))
            # The critic's own contract says a mismatch needs evidence from both sides.
            # A story quote alone must not be used to support a false claim that the story omits it.
            if needs_both_sides:
                return story_hit and target_hit
            return story_hit or target_hit

        verified_findings = [
            item for item in model_findings
            if not _is_unsupported_finding(item) and _finding_has_source_quote(item)
        ]
        valid_shot_ids = {
            str(item.get("shot_id", "") or "").strip() for item in shots
            if str(item.get("shot_id", "") or "").strip()
        }
        verified_model_shot_findings = [
            item for item in model_shot_findings
            if str(item.get("shot_id", "") or "").strip() in valid_shot_ids
            and not _is_unsupported_finding(str(item.get("finding", "") or ""))
            and _finding_has_source_quote(
                str(item.get("finding", "") or ""),
                shot_id=str(item.get("shot_id", "") or "").strip(),
            )
        ]
        filtered_finding_count = (
            len(model_findings) + len(model_shot_findings)
            - len(verified_findings) - len(verified_model_shot_findings)
        )
        # Keep only exact-source-backed model findings. Deterministic checks added above remain
        # because they are generated from plan fields directly, not unsupported model claims.
        deterministic_shot_findings = shot_findings[len(model_shot_findings):]
        findings = verified_findings
        shot_findings = verified_model_shot_findings + deterministic_shot_findings
        if filtered_finding_count:
            print(
                f"[DIRECTOR] critic post-filter removed {filtered_finding_count} finding(s) without a valid exact source quote or target id",
                flush=True,
            )

        # Reject no-op and out-of-vocabulary camera patches before the orchestrator
        # sees them. Valid aliases are canonicalized; unknown labels are not applied.
        from planner.qwen_director_prompts import (
            CAMERA_MOVEMENT_OPTIONS, CAMERA_SHOT_OPTIONS,
            normalize_camera_movement, normalize_camera_shot,
        )
        shot_by_id = {str(item.get("shot_id", "") or "").strip(): item for item in shots
                       if str(item.get("shot_id", "") or "").strip()}
        patchable_fields = {
            "action", "camera_shot", "camera_movement", "lens_and_depth_of_field",
            "composition_notes", "mood", "visual_prompt", "overall_soundscape", "non_diegetic_music",
        }
        patchable_shot_ids = {
            str(item.get("shot_id", "") or "").strip() for item in verified_model_shot_findings
            if str(item.get("shot_id", "") or "").strip()
        }
        filtered_patches = []
        for patch_item in critique.get("shot_patches", []) or []:
            if not isinstance(patch_item, dict):
                continue
            shot_id = str(patch_item.get("shot_id", "") or "").strip()
            current_shot = shot_by_id.get(shot_id)
            patch = patch_item.get("patch", {})
            if current_shot is None or shot_id not in patchable_shot_ids or not isinstance(patch, dict):
                continue
            changed = {}
            for field, raw_value in patch.items():
                if field not in patchable_fields or not isinstance(raw_value, str) or not raw_value.strip():
                    continue
                value = raw_value.strip()
                if field == "camera_shot":
                    value, status = normalize_camera_shot(value)
                    if status == "fallback" or value not in CAMERA_SHOT_OPTIONS:
                        continue
                elif field == "camera_movement":
                    value, status = normalize_camera_movement(value)
                    if status == "fallback" or value not in CAMERA_MOVEMENT_OPTIONS:
                        continue
                if value != str(current_shot.get(field, "") or "").strip():
                    changed[field] = value
            if changed:
                filtered_patches.append({"shot_id": shot_id, "patch": changed})
        critique["shot_patches"] = filtered_patches

        critique["shot_findings"] = shot_findings
        has_findings = bool(findings or shot_findings)
        try:
            score = float(critique.get("overall_score", 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        if not has_findings:
            # Never manufacture a score. An unexplained low critic score is itself an actionable
            # defect in the critic output, so surface that inconsistency without rewriting the score.
            if 0.0 < score < 8.0:
                findings.append(
                    f"Critic returned a low overall score ({score:g}) without an actionable finding."
                )
                critique["findings"] = findings
                critique["status"] = "review"
            else:
                critique["status"] = "pass"
        else:
            critique["status"] = "review"
            ceiling = max(1.0, 10.0 - 1.5 * len(shot_findings) - len(findings))
            critique["overall_score"] = round(min(score or ceiling, ceiling), 1)
        critique["findings"] = findings
        return critique

    def critique_plan(self, *, mode: str, user_input: str, plan: dict) -> dict | None:
        """Run the read-only cinematic critique when the shared feature setting enables it.

        H3_DIRECTOR_CRITIQUE is the preferred explicit override; H3_DIRECTOR_CRITIC
        remains a legacy override, followed by the runtime manifest default.
        """
        if not director_critic_enabled():
            print(
                "[QWEN] director_critique skipped (set H3_DIRECTOR_CRITIQUE=1 to enable)",
                flush=True,
            )
            self._print_qwen_summary("FINAL")
            # None is intentional: ProductionOrchestrator will not attach an empty
            # critique or needlessly recompile the same shots after a skipped review.
            return None
        system_prompt = """
    You audit a film production plan against its story. Check each item and report only defects you
    can point to.

    EVIDENCE RULES
    - Every finding must include a short verbatim quote from the story or the affected shot field.
      For a mismatch, label two separate quotes as `story/source` and `plan/current` so each side can be checked
      against its own evidence. If exact support is unavailable, omit the finding.
    - Compare character names case-insensitively for identity after trimming whitespace. Capitalization alone
      is not a roster defect; preserve canonical roster spelling in any patch.
    - A person mentioned only as a radio/intercom/recording voice is not necessarily visible in the shot.
      Do not report the remote speaker as missing from the visible-character list unless the story places them there.
    - Do not claim an event or object transition is absent when the story states it explicitly. Read the whole
      relevant sentence before reporting a continuity defect.

    CHECKS
    1. ROSTER: enforce the roster in both directions. Every name in a scene or shot `characters` list
       must appear in `roster`, and every roster entry must correspond to an actual active person/character
       established by the story (not merely a remembered, missing, recorded, document-only, machine, or object entity).
    2. FIDELITY: each shot `action` and `visual_prompt` must depict events that happen in the story
       for that scene. Report invented events, objects, or people.
    3. MATCH: `visual_prompt` must describe the same moment as `action`. Report contradictions.
    4. CONTINUITY: check lighting, location, and who is present between consecutive shots, AND track
       story-established key objects across the full story. Once a character pockets, hands over, drops,
       breaks, seals, or destroys an object, later shots must respect that state unless an intervening
       event explains the change. Do not show an object back at an earlier location after it was moved.
    5. FRAMING: shots of one scene must not repeat the same camera_shot and camera_movement.
    6. ACTION DISTINCTNESS: paired shots in one scene must use complementary actions, not two
       paraphrases of the same observable action. If they repeat the same beat, identify both shot_ids
       and quote both action fields. A patch may refine the later shot only by selecting another
       reaction, evidence detail, or state change already supported by the story/scene; never invent an event.

    OUTPUT RULES
    - overall_score is 1 (unusable) to 10 (no defects).
    - status is "review" if there is at least one finding, otherwise "pass".
    - Report at most 3 findings, 3 shot_findings, and 1 shot_patch. Merge repeats of the same
      defect into ONE finding. Keep each finding concise. Never return a patch identical to the current field.
    - Every finding names a shot_id or scene_id and states one actionable defect concisely; include only the short evidence quote needed to prove it.
    - Add a shot_patch only for a defect in checks 2, 3, 5, or 6. Patch only `action`, `camera_shot`,
      `camera_movement`, `lens_and_depth_of_field`, `composition_notes`, `mood`, `visual_prompt`,
      `overall_soundscape`, or `non_diegetic_music`, using the same style and length. Never patch
      ids, characters, timing, lighting, color_temperature, or continuity. If no concrete defect exists,
      return empty arrays.
    """.strip()
        def _slim_shot(shot: dict) -> dict:
            return {
                "shot_id": str(shot.get("shot_id", "") or ""),
                "scene_id": str(shot.get("scene_id", "") or ""),
                "camera_shot": str(shot.get("camera_shot", "") or ""),
                "camera_movement": str(shot.get("camera_movement", "") or ""),
                "lighting": str(shot.get("lighting", "") or ""),
                "color_temperature": str(shot.get("color_temperature", "") or ""),
                "location": str(shot.get("location", "") or ""),
                "mood": str(shot.get("mood", "") or ""),
                "characters": shot.get("characters", []) or [],
                "visual_prompt": str(shot.get("visual_prompt", "") or "")[:180],
                "action": str(shot.get("action", "") or "")[:180],
                "dialogue_events": [
                    {"speaker": str(event.get("speaker", "") or ""),
                     "text": str(event.get("text", "") or "")[:100]}
                    for event in (shot.get("dialogue_events", []) or [])
                    if isinstance(event, dict)
                ][:1],
            }

        def _slim_scene(scene: dict) -> dict:
            return {
                "scene_id": str(scene.get("scene_id", "") or ""),
                "title": str(scene.get("title", "") or ""),
                "description": str(scene.get("description", "") or "")[:160],
                "scene_objective": str(scene.get("scene_objective", "") or "")[:100],
                "location": str(scene.get("location", "") or ""),
                "characters": scene.get("characters", []) or [],
            }

        # The entire source story is mandatory evidence. Only derived shot metadata is compacted.
        compact = {
            "mode": mode,
            "story": str(plan.get("story", user_input) or ""),
            "roster": [
                str(c.get("name", "") or "").strip()
                for c in (plan.get("characters", []) or [])
                if isinstance(c, dict) and str(c.get("name", "") or "").strip()
            ],
            "scenes": [
                _slim_scene(scene)
                for scene in (plan.get("scenes", []) or [])
                if isinstance(scene, dict)
            ],
            "shots": [
                _slim_shot(shot)
                for shot in (plan.get("shots", []) or [])
                if isinstance(shot, dict)
            ],
        }
        user_payload = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        # Use the same rendered chat-template token counter as generation. If needed, compact
        # only derived metadata; never truncate, summarize, or drop the source story.
        prompt_tokens, available_completion = self._available_output_tokens(
            system_prompt, user_payload, minimum_completion=700, enable_thinking=False,
        )
        critic_completion = min(1400, int(available_completion))
        if critic_completion < 700:
            raise RuntimeError(
                "Director critic cannot fit the full unabridged story plus the minimum safe completion "
                f"in the {int(DIRECTOR_N_CTX)}-token context (prompt={prompt_tokens}, available={available_completion})."
            )
        print(
            f"[DIRECTOR] critic_context full_story_chars={len(compact['story'])} "
            f"prompt_tokens={prompt_tokens}/{int(DIRECTOR_N_CTX)} completion={critic_completion}; "
            "shot metadata compacted, story preserved",
            flush=True,
        )
        from planner.qwen_director_prompts import CAMERA_MOVEMENT_OPTIONS, CAMERA_SHOT_OPTIONS
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "overall_score": {"type": "number"},
                "status": {"type": "string", "enum": ["pass", "review"]},
                "findings": {"type": "array", "maxItems": 3, "items": {"type": "string", "maxLength": 280}},
                "shot_findings": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "shot_id": {"type": "string"},
                            "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                            "finding": {"type": "string", "maxLength": 280},
                        },
                        "required": ["shot_id", "severity", "finding"],
                    },
                },
                "recommended_focus": {"type": "array", "maxItems": 3, "items": {"type": "string", "maxLength": 120}},
                "shot_patches": {
                    "type": "array",
                    "maxItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "shot_id": {"type": "string"},
                            "patch": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "action": {"type": "string"},
                                    "camera_shot": {"type": "string", "enum": list(CAMERA_SHOT_OPTIONS), "maxLength": 24},
                                    "camera_movement": {"type": "string", "enum": list(CAMERA_MOVEMENT_OPTIONS), "maxLength": 12},
                                    "lens_and_depth_of_field": {"type": "string"},
                                    "composition_notes": {"type": "string"},
                                    "mood": {"type": "string"},
                                    "visual_prompt": {"type": "string"},
                                    "overall_soundscape": {"type": "string"},
                                    "non_diegetic_music": {"type": "string"},
                                },
                            },
                        },
                        "required": ["shot_id", "patch"],
                    },
                },
            },
            "required": ["overall_score", "status", "findings", "shot_findings", "recommended_focus", "shot_patches"],
        }
        try:
            result = self._chat_json(
                system_prompt,
                json.dumps(compact, ensure_ascii=False, separators=(",", ":")),
                minimum_completion=300,
                temperature=0.10,
                top_p=0.75,
                call_name="director_critique",
                max_completion=critic_completion,
                json_mode=True,
                disable_thinking=True,
                response_schema=schema,
            )
            result = self._reconcile_critique(result, plan)
            return result
        finally:
            self._print_qwen_summary("FINAL")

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
