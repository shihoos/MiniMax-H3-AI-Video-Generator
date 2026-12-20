from __future__ import annotations

import json
import threading
from datetime import datetime
from copy import deepcopy
from pathlib import Path
import uuid

from pipeline.identity_continuity import (
    IdentityContinuity,
)
from pipeline.production_checkpoint import (
    ProductionCheckpoint,
)
from pipeline.reference_manager import (
    ReferenceManager,
)
from planner.config import (
    DELIVERY_FPS,
    DELIVERY_HEIGHT,
    DELIVERY_WIDTH,
    director_critic_enabled,
    H3_VLM_REFERENCE_ANALYSIS,
    H3_FPS,
    H3_FRAMES_PER_SHOT,
    H3_HEIGHT,
    H3_MAX_REFERENCE_AUDIO,
    H3_MAX_REFERENCE_IMAGES,
    H3_MAX_REFERENCE_VIDEOS,
    H3_STEPS,
    H3_WIDTH,
    PROFILE_TURBO,
    TURBO_STEPS,
    WORKFLOW_AUTO,
    WORKFLOW_REF2VA,
    WORKFLOW_TURBO_REF2VA,
    ensure_directories,
    PRESERVE_USER_STORY_MODE,
    UPSCALE_HEIGHT,
    UPSCALE_WIDTH,
)
from planner.entity_resolver import EntityResolver

from planner.legacy.production_planner import (
    ProductionPlanner,
)
from planner.legacy.qwen_director import (
    QwenDirector,
)
from pipeline.dialogue_timeline import DialogueTimeline
from pipeline.continuity_ledger import ContinuityLedger, ContinuityViolation
from pipeline.storyboard_reference_builder import StoryboardReferenceBuilder
from pipeline.seed_lineage import ensure_plan_lineage
from pipeline.timeline import ProductionTimeline
from pipeline.vlm_analyzer import VLMAnalyzer
from pipeline.runtime_diagnostics import RuntimeDiagnostics
from pipeline.production_manifest import ProductionManifest
from schemas.character import (
    Character,
)
from schemas.shot import (
    Shot,
)


DIRECTOR_CRITIQUE_MAX_ATTEMPTS = 2


class ProductionOrchestrator:

    @staticmethod
    def _apply_director_critic_patches(plan: dict, critique: dict) -> dict:
        """Apply only verified Qwen critic patches, preserving stable-ID contracts."""
        if not isinstance(plan, dict) or not isinstance(critique, dict):
            return plan
        allowed = {
            "action",
            "camera_shot",
            "camera_movement",
            "lens_and_depth_of_field",
            "composition_notes",
            "mood",
            "visual_prompt",
            "overall_soundscape",
            "non_diegetic_music",
            "continuity_notes",
        }
        allowed_lists = {
            "action_character_ids", "character_ids",
            "continuity_character_ids", "continuity_environment_refs",
        }
        allowed_states = {"continuity_start_state", "continuity_end_state"}
        shots = {str(s.get("shot_id", "")).strip(): s for s in plan.get("shots", []) or [] if isinstance(s, dict)}
        original_framing = {sid: str(s.get("camera_shot", "") or "") for sid, s in shots.items()}
        roster_by_id = {
            str(item.get("character_id", "") or "").strip(): str(item.get("name", "") or "").strip()
            for item in (plan.get("characters", []) or [])
            if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
        }
        roster_ids = set(roster_by_id)
        scene_by_id = {
            str(item.get("scene_id", "") or "").strip(): item
            for item in (plan.get("scenes", []) or [])
            if isinstance(item, dict) and str(item.get("scene_id", "") or "").strip()
        }
        changes = critique.get("shot_patches", []) or []
        applied = []
        if isinstance(changes, list):
            for item in changes:
                if not isinstance(item, dict):
                    continue
                shot = shots.get(str(item.get("shot_id", "")).strip())
                patch = item.get("patch", {})
                if shot is None or not isinstance(patch, dict):
                    continue
                scene_id = str(shot.get("scene_id", "") or "").strip()
                scene = scene_by_id.get(scene_id, {})
                scene_presence_ids = None
                if isinstance(scene, dict) and "character_ids" in scene:
                    scene_presence_ids = {
                        str(v).strip() for v in (scene.get("character_ids", []) or []) if str(v or "").strip()
                    }
                updates = {}
                valid = True
                for key, value in patch.items():
                    if key in allowed and isinstance(value, str):
                        updates[key] = value.strip()
                    elif key in allowed_lists and isinstance(value, list):
                        if not all(isinstance(v, str) and v.strip() for v in value):
                            valid = False
                            break
                        normalized = [v.strip() for v in value]
                        if len(set(normalized)) != len(normalized):
                            valid = False
                            break
                        if key in {"character_ids", "action_character_ids"}:
                            if roster_ids and any(cid not in roster_ids for cid in normalized):
                                valid = False
                                break
                            if scene_presence_ids is not None and any(cid not in scene_presence_ids for cid in normalized):
                                valid = False
                                break
                        if key == "continuity_character_ids" and roster_ids and any(cid not in roster_ids for cid in normalized):
                            valid = False
                            break
                        updates[key] = normalized
                    elif key in allowed_states and isinstance(value, dict):
                        allowed_state_keys = {
                            "location", "lighting", "environment", "props", "camera_side",
                            "state_description", "environment_state_description", "character_ids",
                        }
                        if not set(value).issubset(allowed_state_keys):
                            valid = False
                            break
                        state_norm = {}
                        for state_key, state_value in value.items():
                            if state_key in {"props", "character_ids"}:
                                if not isinstance(state_value, list) or not all(isinstance(v, str) and v.strip() for v in state_value):
                                    valid = False
                                    break
                                state_norm[state_key] = [v.strip() for v in state_value]
                            else:
                                if not isinstance(state_value, str):
                                    valid = False
                                    break
                                state_norm[state_key] = state_value.strip()
                        if not valid:
                            break
                        updates[key] = state_norm
                if not valid or not updates:
                    continue
                trial_character_ids = list(updates.get("character_ids", shot.get("character_ids", []) or []))
                current_action_ids = shot.get("action_character_ids")
                if current_action_ids is None and trial_character_ids and "action_character_ids" not in updates:
                    current_action_ids = list(trial_character_ids)
                trial_action_ids = list(updates.get("action_character_ids", current_action_ids or []))
                if set(trial_character_ids) != set(trial_action_ids):
                    continue
                final_character_set = set(trial_character_ids)
                final_notes = str(updates.get("continuity_notes", shot.get("continuity_notes", "") or "")).strip()
                final_cont_chars = list(updates.get(
                    "continuity_character_ids", shot.get("continuity_character_ids", []) or [],
                ))
                final_env_refs = list(updates.get(
                    "continuity_environment_refs", shot.get("continuity_environment_refs", []) or [],
                ))
                if final_notes:
                    chars_ok = bool(final_cont_chars) and set(final_cont_chars).issubset(final_character_set)
                    env_typed = not final_cont_chars and bool(final_env_refs)
                    if not (chars_ok or env_typed):
                        continue
                invalid_continuity = False
                for state_key in allowed_states:
                    if state_key not in updates:
                        continue
                    state_value = updates[state_key]
                    state_ids = state_value.get("character_ids", []) or []
                    if state_ids and not set(state_ids).issubset(final_character_set):
                        invalid_continuity = True
                        break
                    state_description = str(state_value.get("state_description", "") or "").strip()
                    if state_description and not (state_ids and set(state_ids).issubset(final_character_set)):
                        invalid_continuity = True
                        break
                if invalid_continuity:
                    continue
                for key, value in updates.items():
                    current = shot.get(key, {} if key in allowed_states else ([] if key in allowed_lists else ""))
                    if current == value:
                        continue
                    shot[key] = deepcopy(value)
                    applied.append({"shot_id": shot["shot_id"], "field": key})
                if "character_ids" in updates:
                    derived_names = [
                        roster_by_id.get(cid, cid) for cid in updates["character_ids"]
                    ]
                    if shot.get("characters", []) != derived_names:
                        shot["characters"] = derived_names
                        applied.append({"shot_id": shot["shot_id"], "field": "characters"})
        applied = ProductionOrchestrator._revert_critic_framing_regressions(plan, applied, original_framing)
        plan["director_critique_applied"] = applied
        return plan

    @staticmethod
    def _enforce_production_not_degraded(plan: dict) -> None:
        """Fail closed when emergency Python fallback shots make production degraded."""
        if not isinstance(plan, dict):
            return
        coverage = plan.get("_creative_shot_coverage", {})
        coverage_degraded = isinstance(coverage, dict) and (
            coverage.get("degraded") is True
            or coverage.get("complete") is False
            or str(coverage.get("status", "") or "").strip().lower() == "degraded"
        )
        if plan.get("_production_degraded") is True or coverage_degraded:
            failed_scenes = (
                coverage.get("missing_recovery_failed_scenes", [])
                if isinstance(coverage, dict) else []
            )
            fallback_count = (
                coverage.get("fallback_environment_shots", 0)
                if isinstance(coverage, dict) else "unknown"
            )
            raise RuntimeError(
                "Production plan is degraded and cannot proceed as fully Qwen-authored output: "
                f"fallback_environment_shots={fallback_count}; "
                f"missing_recovery_failed_scenes={failed_scenes!r}"
            )

    @staticmethod
    def _check_subject_visibility_conflicts_corrected(critique: dict, plan: dict) -> None:
        """A subject/presence contradiction must carry a Qwen-authored correction patch."""
        if not isinstance(critique, dict):
            return
        conflict_shots = set()
        for finding in [*(critique.get("findings", []) or []), *(critique.get("shot_findings", []) or [])]:
            if not isinstance(finding, dict):
                continue
            if str(finding.get("finding_code", "") or "").strip() != "SUBJECT_VISIBILITY_CONFLICT":
                continue
            sid = str(finding.get("shot_id", "") or "").strip()
            if sid:
                conflict_shots.add(sid)
            for shot_id in finding.get("shot_ids", []) or []:
                shot_id = str(shot_id or "").strip()
                if shot_id:
                    conflict_shots.add(shot_id)
        if not conflict_shots:
            return
        patched_shots = {
            str(item.get("shot_id", "") or "").strip()
            for item in (critique.get("shot_patches", []) or [])
            if isinstance(item, dict)
            and isinstance(item.get("patch"), dict)
            and any(
                key in item["patch"]
                for key in (
                    "action", "visual_prompt", "action_character_ids", "character_ids",
                    "continuity_notes", "continuity_character_ids", "continuity_environment_refs",
                    "continuity_start_state", "continuity_end_state",
                )
            )
        }
        uncorrected = sorted(conflict_shots - patched_shots)
        if uncorrected:
            raise RuntimeError(
                "Director critic reported SUBJECT_VISIBILITY_CONFLICT without a bounded Qwen correction "
                f"shot_patch for shot(s): {uncorrected}"
            )

    SUBJECT_PATCH_FIELDS = frozenset({
        "action", "visual_prompt", "action_character_ids", "character_ids",
        "continuity_notes", "continuity_character_ids", "continuity_environment_refs",
        "continuity_start_state", "continuity_end_state",
    })

    def _verify_corrected_critic_shots(
        self,
        *,
        mode: str,
        user_input: str,
        plan: dict,
        critique: dict,
    ) -> dict | None:
        """One bounded Qwen verification pass after subject/continuity corrections."""
        subject_codes = {"SUBJECT_VISIBILITY_CONFLICT"}
        conflict_shot_ids = set()
        for finding in [
            *(critique.get("findings", []) or []),
            *(critique.get("shot_findings", []) or []),
        ]:
            if isinstance(finding, dict) and str(finding.get("finding_code", "") or "").strip() in subject_codes:
                sid = str(finding.get("shot_id", "") or "").strip()
                if sid:
                    conflict_shot_ids.add(sid)
                for value in finding.get("shot_ids", []) or []:
                    if str(value or "").strip():
                        conflict_shot_ids.add(str(value).strip())
        corrected_shot_ids = {
            str(item.get("shot_id", "") or "").strip()
            for item in (plan.get("director_critique_applied", []) or [])
            if isinstance(item, dict)
            and str(item.get("field", "") or "").strip() in self.SUBJECT_PATCH_FIELDS
        }
        corrected_shot_ids |= conflict_shot_ids
        if not corrected_shot_ids:
            return None
        verify_method = getattr(self.director, "verify_corrected_shots", None)
        if callable(verify_method):
            verification = verify_method(
                mode=mode,
                user_input=user_input,
                plan=plan,
                shot_ids=sorted(corrected_shot_ids),
            )
        else:
            verification = self._mandatory_director_critique(
                mode=mode,
                user_input=user_input,
                plan=plan,
            )
        if not isinstance(verification, dict):
            raise RuntimeError("Post-patch semantic verification returned no critique.")
        plan["director_critique_verification"] = verification
        remaining_conflicts = [
            finding
            for finding in [
                *(verification.get("findings", []) or []),
                *(verification.get("shot_findings", []) or []),
            ]
            if isinstance(finding, dict)
            and str(finding.get("finding_code", "") or "").strip() in subject_codes
        ]
        if remaining_conflicts:
            raise RuntimeError(
                "Post-patch semantic verification found remaining SUBJECT_VISIBILITY_CONFLICT "
                f"for shot(s): {sorted(corrected_shot_ids)}"
            )
        return verification

    @staticmethod
    def _framing_errors(plan: dict) -> list[str]:
        """Framing-diversity errors per scene, using the Director's own contract."""
        from planner.legacy.story_contracts import validate_cinematic_coverage
        scenes: dict[str, list[dict]] = {}
        for shot in plan.get("shots", []) or []:
            if isinstance(shot, dict):
                scenes.setdefault(str(shot.get("scene_id", "") or ""), []).append(shot)
        errors: list[str] = []
        for scene_id, group in scenes.items():
            errors.extend(
                e for e in validate_cinematic_coverage(group, scene_id) if "distinct framings" in e
            )
        return errors

    @staticmethod
    def _revert_critic_framing_regressions(plan: dict, applied: list, original_framing: dict) -> list:
        """The Director guarantees three distinct framings per scene; a critic camera_shot patch may not undo that."""
        if not any(item.get("field") == "camera_shot" for item in applied):
            return applied
        by_id = {str(s.get("shot_id", "")).strip(): s for s in plan.get("shots", []) or [] if isinstance(s, dict)}
        patched_scenes = {
            str(by_id[item["shot_id"]].get("scene_id", "") or "")
            for item in applied
            if item.get("field") == "camera_shot" and item.get("shot_id") in by_id
        }
        broken = {e.split(":", 1)[0] for e in ProductionOrchestrator._framing_errors(plan)}
        reverted: set[str] = set()
        for item in applied:
            if item.get("field") != "camera_shot" or item.get("shot_id") not in by_id:
                continue
            shot = by_id[item["shot_id"]]
            scene_id = str(shot.get("scene_id", "") or "")
            if scene_id in patched_scenes and scene_id in broken:
                shot["camera_shot"] = original_framing[item["shot_id"]]
                reverted.add(item["shot_id"])
        return [i for i in applied if not (i.get("field") == "camera_shot" and i.get("shot_id") in reverted)]

    def __init__(
        self,
    ):

        ensure_directories()

        self.project_root = (
            Path(__file__)
            .resolve()
            .parents[1]
        )

        self.planner = ProductionPlanner(
            self.project_root
        )

        self.references = (
            ReferenceManager(
                self.project_root
            )
        )

        self.director = QwenDirector(
            self.project_root
        )
        self.vlm = VLMAnalyzer()
        self.runtime_diagnostics = RuntimeDiagnostics(self.project_root)
        self.manifest = ProductionManifest(self.project_root)

        # Protect shared reference-role manifest updates performed by this
        # orchestrator instance. ProductionRunner has its own lock for render
        # time updates; this lock covers planning-time updates.
        self._manifest_lock = threading.RLock()

    # ========================================================
    # CHARACTER REBINDING
    # ========================================================

    def _character_objects(
        self,
        values: list[dict],
    ) -> list[Character]:

        characters = []

        for value in values:

            character = Character(
                character_id=str(
                    value.get(
                        "character_id",
                        "",
                    )
                ),
                name=str(
                    value.get(
                        "name",
                        "",
                    )
                ),
                role=str(
                    value.get(
                        "role",
                        "story character",
                    )
                ),
                description=str(
                    value.get(
                        "description",
                        "",
                    )
                ),
                personality=str(
                    value.get(
                        "personality",
                        "",
                    )
                ),
                appearance=dict(
                    value.get(
                        "appearance",
                        {},
                    )
                    or {}
                ),
                clothing=dict(
                    value.get(
                        "clothing",
                        {},
                    )
                    or {}
                ),
                distinctive_features=list(
                    value.get(
                        "distinctive_features",
                        [],
                    )
                    or []
                ),
                character_state=dict(
                    value.get(
                        "character_state",
                        {},
                    )
                    or {}
                ),
                continuity_rules=list(
                    value.get(
                        "continuity_rules",
                        [],
                    )
                    or []
                ),
                semantic_aliases=list(
                    value.get(
                        "semantic_aliases",
                        (value.get("identity_profile", {}) or {}).get("semantic_aliases", []),
                    )
                    or []
                ),
                identity_type=str(
                    value.get(
                        "identity_type",
                        (value.get("identity_profile", {}) or {}).get("identity_type", "named_character"),
                    )
                    or "named_character"
                ),
                relationship_to=(
                    str(
                        value.get(
                            "relationship_to",
                            (value.get("identity_profile", {}) or {}).get("relationship_to", ""),
                        )
                        or ""
                    ).strip() or None
                ),
                relationship=(
                    str(
                        value.get(
                            "relationship",
                            (value.get("identity_profile", {}) or {}).get("relationship", ""),
                        )
                        or ""
                    ).strip() or None
                ),
            )

            source = (
                self.references.resolve_character(
                    character.name
                )
            )

            character.reference_paths = (
                source[
                    "reference_paths"
                ]
            )

            character.reference_video_paths = (
                source[
                    "reference_video_paths"
                ]
            )

            character.reference_audio_paths = (
                source[
                    "reference_audio_paths"
                ]
            )

            character.reference_path = (
                character.reference_paths[0]
                if character.reference_paths
                else None
            )

            character.reference_video_path = (
                character.reference_video_paths[0]
                if character.reference_video_paths
                else None
            )

            character.reference_audio_path = (
                character.reference_audio_paths[0]
                if character.reference_audio_paths
                else None
            )

            character.reference_mode = (
                "provided"
                if (
                    character.reference_paths
                    or character.reference_video_paths
                    or character.reference_audio_paths
                )
                else "story_generated"
            )

            character.build_identity_profile()
            character.build_story_state_profile()

            characters.append(
                character
            )

        self.references.validate(
            characters,
            require_images=False,
        )

        return characters

    # ========================================================
    # SHOT REBINDING
    # ========================================================

    @staticmethod
    def _native_audio_policy(
        soundscape: str,
    ) -> str:

        return (
            f"{soundscape.strip()} "
            "Native H3 audio policy: when no supplied "
            "reference audio exists, generate suitable "
            "scene ambience, dialogue and music natively "
            "from the production context."
        )

    def _rebind_shots(
        self,
        plan: dict,
        characters: list[Character],
    ) -> None:

        by_name = {
            EntityResolver.normalize(character.name): character
            for character in characters
        }
        by_id = {
            str(character.character_id).strip(): character
            for character in characters
            if str(character.character_id or "").strip()
        }
        character_payloads = [character.to_dict() for character in characters]
        aliases = EntityResolver.build_character_alias_map(characters)

        def _bind_dialogue_events(events):
            bound = []
            for event in (events or []):
                if not isinstance(event, dict):
                    continue
                item = dict(event)
                raw_id = str(item.get("speaker_id", "") or "").strip()
                if not raw_id:
                    raise RuntimeError(
                        "Production dialogue event is missing its mandatory stable Qwen speaker_id."
                    )
                matched = by_id.get(raw_id)
                if matched is not None:
                    item["speaker_id"] = str(matched.character_id).strip()
                    if not str(item.get("speaker", "") or "").strip():
                        item["speaker"] = str(matched.name or "").strip()
                else:
                    # Non-CAST/remote/system identities keep their exact Qwen-authored
                    # stable ID; Python never converts display names into IDs.
                    item["speaker_id"] = raw_id
                bound.append(item)
            return bound

        scenes_by_id = {
            str(
                scene.get(
                    "scene_id",
                    "",
                )
                or ""
            ).strip(): scene
            for scene in plan.get(
                "scenes",
                [],
            )
            if isinstance(
                scene,
                dict,
            )
            and str(
                scene.get(
                    "scene_id",
                    "",
                )
                or ""
            ).strip()
        }

        for scene in plan.get(
            "scenes",
            [],
        ):
            scene["shot_ids"] = []

        for index, raw in enumerate(
            plan.get(
                "shots",
                [],
            ),
            start=1,
        ):

            scene_id = str(
                raw.get(
                    "scene_id",
                    "",
                )
                or ""
            ).strip()

            scene = scenes_by_id.get(scene_id, {}) or {}
            raw_character_ids = raw.get("character_ids")
            if not isinstance(raw_character_ids, (list, tuple, set)):
                raw_character_ids = []
            raw_characters = raw.get("characters")
            # character_ids are authoritative; legacy display-name bindings remain supported.
            if not raw_character_ids:
                if not raw_characters:
                    raw_character_ids = scene.get("character_ids", []) or []
                if not raw_character_ids:
                    raw_characters = scene.get("characters", [])
            names: list[str] = []
            selected_ids: list[str] = []
            if raw_character_ids:
                for value in raw_character_ids:
                    raw_id = str(value or "").strip()
                    if not raw_id:
                        continue
                    item = EntityResolver.resolve_character_item(raw_id, character_payloads)
                    character = by_id.get(str((item or {}).get("character_id", "") or "").strip())
                    if item is None or character is None:
                        raise RuntimeError(
                            f"Shot {raw.get('shot_id', '')} references unknown character_id {raw_id!r}; "
                            "cannot bind production identity."
                        )
                    if character.character_id not in selected_ids:
                        selected_ids.append(character.character_id)
                        names.append(character.name)
            else:
                for value in (
                    raw_characters
                    if isinstance(raw_characters, (list, tuple, set))
                    else [raw_characters]
                ):
                    name = str(value or "").strip()
                    if not name:
                        continue
                    resolved_name = EntityResolver.resolve_character_name(
                        name, character_payloads, alias_map=aliases
                    )
                    resolved = EntityResolver.normalize(resolved_name) if resolved_name else None
                    if (
                        resolved
                        and resolved in by_name
                        and resolved not in {EntityResolver.normalize(item) for item in names}
                    ):
                        character = by_name[resolved]
                        names.append(character.name)
                        selected_ids.append(character.character_id)

            if "character_ids" in scene and selected_ids:
                scene_allowed_ids = {
                    str(value or "").strip()
                    for value in (scene.get("character_ids", []) or [])
                    if str(value or "").strip()
                }
                outside_scene = [cid for cid in selected_ids if cid not in scene_allowed_ids]
                if outside_scene:
                    raise RuntimeError(
                        f"Shot {raw.get('shot_id', index)} references character_id(s) "
                        f"{outside_scene} absent from scene {scene_id} Qwen presence."
                    )
            selected = [by_id[cid] for cid in selected_ids if cid in by_id]

            images = []
            videos = []
            audio = []
            reference_roles = []
            bindings = {}

            for character in selected:

                character_images = (
                    character.normalized_reference_paths()
                )

                character_videos = (
                    character.normalized_video_paths()
                )

                character_audio = (
                    character.normalized_audio_paths()
                )

                bindings[
                    character.name
                ] = character_images

                # Reserve capacity for runtime storyboard and (when this is not
                # the first shot in a scene) the previous-shot final-frame relay.
                # First shots need one reserved slot (storyboard); continuation
                # shots need two (storyboard + previous frame).
                has_same_scene_previous = any(
                    isinstance(previous, dict)
                    and str(previous.get("scene_id", "") or "").strip() == scene_id
                    for previous in plan.get("shots", [])[: max(0, index - 1)]
                )
                reserved_runtime_slots = 1 + int(has_same_scene_previous)
                identity_capacity = max(1, H3_MAX_REFERENCE_IMAGES - reserved_runtime_slots)
                for path in character_images:
                    if (
                        path not in images
                        and len(images) < identity_capacity
                    ):
                        images.append(
                            path
                        )
                        reference_roles.append({
                            "path": path,
                            "role": "character_identity",
                            "character_name": character.name,
                            "character_id": character.character_id,
                            "label": (
                                f"Canonical visual identity reference for {character.name}; "
                                "use for face, hair, body structure and stable identity only."
                            ),
                            "priority": 80,
                        })

                for path in character_videos:
                    if (
                        path not in videos
                        and len(videos)
                        < H3_MAX_REFERENCE_VIDEOS
                    ):
                        videos.append(
                            path
                        )

                for path in character_audio:
                    if (
                        path not in audio
                        and len(audio)
                        < H3_MAX_REFERENCE_AUDIO
                    ):
                        audio.append(
                            path
                        )

            locks = (
                IdentityContinuity.build_locks(
                    selected,
                    names,
                )
            )

            reference_bindings = (
                IdentityContinuity
                .build_reference_bindings(
                    images,
                    bindings,
                )
            )

            workflow_mode = str(
                plan.get(
                    "workflow_mode",
                    WORKFLOW_AUTO,
                )
            )

            if (
                workflow_mode
                == WORKFLOW_AUTO
            ):

                if plan.get(
                    "profile"
                ) == PROFILE_TURBO:

                    workflow_mode = (
                        WORKFLOW_TURBO_REF2VA
                    )

                else:

                    workflow_mode = (
                        WORKFLOW_REF2VA
                    )

            if (
                workflow_mode
                == WORKFLOW_TURBO_REF2VA
                or plan.get(
                    "profile"
                ) == PROFILE_TURBO
            ):

                steps = TURBO_STEPS

                workflow_mode = (
                    WORKFLOW_TURBO_REF2VA
                )

            else:

                steps = H3_STEPS

                if workflow_mode not in {
                    WORKFLOW_REF2VA,
                }:

                    workflow_mode = (
                        WORKFLOW_REF2VA
                    )

            soundscape = str(
                raw.get(
                    "overall_soundscape",
                    "",
                )
                or ""
            )

            negative = str(
                raw.get(
                    "negative_prompt",
                    "",
                )
                or ""
            )

            description = str(
                raw.get(
                    "detailed_description",
                    "",
                )
                or raw.get(
                    "visual_prompt",
                    "",
                )
            )

            h3_object = Shot(
                shot_id=str(
                    raw.get(
                        "shot_id",
                        f"shot_{index:03d}",
                    )
                ),

                scene_id=str(
                    raw.get(
                        "scene_id",
                        "",
                    )
                ),

                order=int(
                    raw.get(
                        "order",
                        index,
                    )
                ),

                duration_seconds=float(
                    raw.get(
                        "duration_seconds",
                        5.2,
                    )
                ),

                characters=names,
                character_ids=selected_ids,

                location=str(
                    raw.get(
                        "location",
                        "",
                    )
                ),

                action=str(
                    raw.get(
                        "action",
                        "",
                    )
                ),

                camera_shot=str(
                    raw.get(
                        "camera_shot",
                        "",
                    )
                ),

                camera_movement=str(
                    raw.get(
                        "camera_movement",
                        "",
                    )
                ),

                lens_and_depth_of_field=str(
                    raw.get(
                        "lens_and_depth_of_field",
                        "",
                    )
                    or ""
                ),

                composition_notes=str(
                    raw.get(
                        "composition_notes",
                        "",
                    )
                    or ""
                ),

                lighting=str(
                    raw.get(
                        "lighting",
                        "",
                    )
                ),

                color_temperature=str(
                    raw.get(
                        "color_temperature",
                        "",
                    )
                    or ""
                ),

                mood=str(
                    raw.get(
                        "mood",
                        "",
                    )
                ),

                visual_prompt=str(
                    raw.get(
                        "visual_prompt",
                        "",
                    )
                ),

                retention_analysis=str(
                    raw.get(
                        "retention_analysis",
                        "",
                    )
                ),

                detailed_description=description,

                overall_soundscape=(
                    self._native_audio_policy(
                        soundscape
                    )
                ),

                non_diegetic_music=str(
                    raw.get(
                        "non_diegetic_music",
                        "",
                    )
                ),

                negative_prompt=negative,

                continuity_notes=str(
                    raw.get(
                        "continuity_notes",
                        "",
                    )
                ),

                seed=(
                    int(
                        raw["seed"]
                    )
                    if raw.get(
                        "seed"
                    ) is not None
                    else (
                        100000
                        + index
                    )
                ),

                reference_images=images,
                reference_videos=videos,
                reference_roles=reference_roles,

                reference_audio=(
                    audio[0]
                    if audio
                    else None
                ),

                reference_audio_paths=audio,

                reference_audio_by_character={
                    name: (
                        by_name[
                            EntityResolver.normalize(name)
                        ]
                        .normalized_audio_paths()
                    )
                    for name in names
                    if EntityResolver.normalize(name)
                    in by_name
                },

                reference_video_by_character={
                    name: (
                        by_name[
                            EntityResolver.normalize(name)
                        ]
                        .normalized_video_paths()
                    )
                    for name in names
                    if EntityResolver.normalize(name)
                    in by_name
                },

                speaking_characters=list(dict.fromkeys(
                    canonical
                    for value in (
                        raw.get(
                            "speaking_characters",
                            names,
                        )
                        or []
                    )
                    for canonical in [
                        EntityResolver.resolve_character_name(value, character_payloads, alias_map=aliases)
                        or (str(value).strip() if EntityResolver.normalize(value) in {
                            EntityResolver.normalize(item) for item in names
                        } else "")
                    ]
                    if canonical and EntityResolver.normalize(canonical) in {
                        EntityResolver.normalize(item) for item in names
                    }
                )),

                speech_text=str(
                    raw.get(
                        "speech_text",
                        "",
                    )
                ),

                dialogue_events=_bind_dialogue_events(raw.get("dialogue_events", [])),

                is_scene_boundary=bool(
                    raw.get(
                        "is_scene_boundary",
                        False,
                    )
                ),

                character_spatial_bboxes=dict(
                    raw.get(
                        "character_spatial_bboxes",
                        {},
                    )
                    or {}
                ),

                character_spatial_regions=dict(
                    raw.get(
                        "character_spatial_regions",
                        {},
                    )
                    or {}
                ),

                character_spatial_bboxes_start=dict(
                    raw.get(
                        "character_spatial_bboxes_start",
                        {},
                    )
                    or {}
                ),

                character_spatial_bboxes_end=dict(
                    raw.get(
                        "character_spatial_bboxes_end",
                        {},
                    )
                    or {}
                ),

                character_spatial_regions_start=dict(
                    raw.get(
                        "character_spatial_regions_start",
                        {},
                    )
                    or {}
                ),

                character_spatial_regions_end=dict(
                    raw.get(
                        "character_spatial_regions_end",
                        {},
                    )
                    or {}
                ),

                continuity_start_state=dict(
                    raw.get(
                        "continuity_start_state",
                        {},
                    )
                    or {}
                ),

                continuity_end_state=dict(
                    raw.get(
                        "continuity_end_state",
                        {},
                    )
                    or {}
                ),

                continuity_repair_applied=bool(
                    raw.get(
                        "continuity_repair_applied",
                        False,
                    )
                ),

                identity_fingerprints=dict(
                    raw.get(
                        "identity_fingerprints",
                        {},
                    )
                    or {}
                ),

                storyboard_reference=raw.get(
                    "storyboard_reference"
                ),

                reference_role_manifest=raw.get(
                    "reference_role_manifest"
                ),

                reference_bindings=(
                    reference_bindings
                ),

                identity_locks=locks,

                workflow_mode=workflow_mode,

                keyframe_images=[],
                keyframe_positions=[],
                extend_take_source_video=None,

                width=H3_WIDTH,
                height=H3_HEIGHT,
                fps=H3_FPS,
                frames_per_shot=(
                    H3_FRAMES_PER_SHOT
                ),
                steps=steps,
            )

            updated = (
                h3_object.to_dict()
            )

            raw.clear()
            raw.update(
                updated
            )

            for scene in plan.get(
                "scenes",
                [],
            ):

                if scene.get(
                    "scene_id"
                ) == raw.get(
                    "scene_id"
                ):

                    scene.setdefault(
                        "shot_ids",
                        [],
                    ).append(
                        raw["shot_id"]
                    )

        plan[
            "characters"
        ] = [
            character.to_dict()
            for character
            in characters
        ]


    # ========================================================
    # CHECKPOINT / RESUME
    # ========================================================

    def _new_session_id(self) -> str:
        return (
            "production_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:12]
        )

    def _checkpoint_store(self) -> ProductionCheckpoint:
        return ProductionCheckpoint(
            self.project_root
        )

    @staticmethod
    def _director_fingerprint(project_root: Path, checkpoint: ProductionCheckpoint) -> str:
        """Single shared fingerprint (also used by the Director's own in-progress checkpoints)."""
        return checkpoint.director_fingerprint(project_root)

    def _save_checkpoint(
        self,
        session_id: str,
        *,
        mode: str,
        user_input: str,
        workflow_mode: str,
        profile: str,
        status: str,
        stage: str,
        base_plan: dict,
        director_plan: dict,
        completed_scene_ids: list[str] | None = None,
        current_scene_id: str = "",
        error: str = "",
    ) -> None:
        store = self._checkpoint_store()
        state = {
            "mode": mode,
            "user_input": str(user_input or ""),
            "user_input_sha256": store.digest_text(user_input),
            "plan_sha256": (
                store.plan_digest(director_plan)
                if isinstance(director_plan, dict) and director_plan
                else ""
            ),
            "director_sha256": self._director_fingerprint(
                self.project_root,
                store,
            ),
            "workflow_mode": workflow_mode,
            "profile": profile,
            "status": status,
            "stage": stage,
            "base_plan": base_plan,
            "director_plan": director_plan,
            "completed_scene_ids": list(
                completed_scene_ids or []
            ),
            "current_scene_id": current_scene_id,
            "error": error,
            "updated_at": datetime.now().isoformat(),
        }
        store.save(
            session_id,
            state,
        )

    def _load_resume_state(
        self,
        session_id: str,
        mode: str,
        user_input: str,
        workflow_mode: str,
        profile: str,
    ) -> dict:
        store = self._checkpoint_store()
        state = store.load(
            session_id
        )

        if state.get("mode") != mode:
            raise RuntimeError(
                "Checkpoint mode does not match the requested mode."
            )

        if state.get("user_input_sha256") != store.digest_text(user_input):
            raise RuntimeError(
                "Checkpoint story/input does not match the requested story."
            )

        if state.get("workflow_mode", workflow_mode) != workflow_mode:
            raise RuntimeError(
                "Checkpoint workflow mode does not match the requested workflow."
            )

        if state.get("profile", profile) != profile:
            raise RuntimeError(
                "Checkpoint profile does not match the requested profile."
            )

        expected_director = self._director_fingerprint(
            self.project_root,
            store,
        )
        if state.get("director_sha256") != expected_director:
            raise RuntimeError(
                "Checkpoint was created by a different qwen_director.py. "
                "Start a new production instead of mixing director versions."
            )

        status = str(
            state.get("status", "") or ""
        )
        if status == "completed":
            raise RuntimeError(
                "Production checkpoint is already completed."
            )

        if not isinstance(
            state.get("base_plan"),
            dict,
        ):
            raise RuntimeError(
                "Checkpoint is missing base_plan."
            )

        if not isinstance(state.get("director_plan"), dict):
            raise RuntimeError("Checkpoint is missing director_plan.")

        checkpoint_plan_hash = str(state.get("plan_sha256", "") or "").strip()
        if not checkpoint_plan_hash:
            raise RuntimeError(
                "Checkpoint has no plan fingerprint; refusing unsafe resume."
            )
        actual_plan_hash = store.plan_digest(state["director_plan"])
        if checkpoint_plan_hash != actual_plan_hash:
            raise RuntimeError(
                "Checkpoint plan fingerprint is invalid; the persisted production plan may have been modified."
            )

        return state

    # ========================================================
    # PLAN
    # ========================================================

    @staticmethod
    def _write_storyboard(
        path: Path,
        plan: dict,
    ) -> None:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = path.with_name(
            f".{path.name}.{uuid.uuid4().hex}.tmp"
        )

        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(plan, handle, indent=2, ensure_ascii=False)
                handle.flush()
                import os
                os.fsync(handle.fileno())
            temporary.replace(path)
            try:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        finally:
            if temporary.exists():
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _refresh_shot_prompt(shot: dict) -> None:
        from dataclasses import fields
        field_names = {field.name for field in fields(Shot)}
        payload = {key: value for key, value in shot.items() if key in field_names}
        shot_obj = Shot(**payload)
        shot["h3_prompt"] = shot_obj.h3_prompt()

    @staticmethod
    def _synchronize_scene_characters(
        plan: dict,
        characters: list[Character],
    ) -> None:
        """Keep each scene roster a superset of the final shot-level roster.

        Shot-level entity binding is authoritative after Director enrichment.
        Scene metadata must therefore be synchronized from those final bindings
        before persistence so a scene cannot claim no characters while its shots
        reference canonical identities. Existing canonical scene members are
        preserved even when they do not appear in a particular shot.
        """
        canonical_by_name = {
            EntityResolver.normalize(character.name): character.name
            for character in characters
            if str(character.name or "").strip()
        }
        payloads = []
        for character in characters:
            payload = character.to_dict() if hasattr(character, "to_dict") else {}
            payloads.append(payload)
        alias_map = EntityResolver.character_display_alias_map(payloads)
        def resolve_character_name(value) -> str | None:
            resolved = EntityResolver.resolve_character_name(value, payloads, alias_map=alias_map)
            if resolved:
                return resolved
            return canonical_by_name.get(EntityResolver.normalize(value))
        desired_by_scene: dict[str, set[str]] = {}

        def collect(scene_id: str, values, ids=None) -> None:
            desired = desired_by_scene.setdefault(scene_id, set())
            for value in (ids or []) if isinstance(ids, (list, tuple, set)) else []:
                resolved_id = str(value or "").strip()
                if resolved_id:
                    desired.add("id:" + resolved_id)
            for value in (values or []) if isinstance(values, (list, tuple, set)) else ([] if values is None else [values]):
                canonical = resolve_character_name(value)
                if canonical:
                    desired.add("name:" + EntityResolver.normalize(canonical))

        for scene in plan.get("scenes", []) or []:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "") or "").strip()
            if scene_id:
                collect(scene_id, scene.get("characters", []) or [], scene.get("character_ids", []) or [])

        for shot in plan.get("shots", []) or []:
            if not isinstance(shot, dict):
                continue
            scene_id = str(shot.get("scene_id", "") or "").strip()
            if scene_id:
                collect(scene_id, shot.get("characters", []) or [], shot.get("character_ids", []) or [])

        for scene in plan.get("scenes", []) or []:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "") or "").strip()
            desired = desired_by_scene.get(scene_id, set())
            scene["characters"] = [
                character.name
                for character in characters
                if EntityResolver.normalize(character.name) in desired
                or "id:" + str(character.character_id) in desired
            ]
            scene["character_ids"] = [
                character.character_id
                for character in characters
                if EntityResolver.normalize(character.name) in desired
                or "id:" + str(character.character_id) in desired
            ]

    @staticmethod
    def _finalize_plan_metadata(
        plan: dict,
        characters: list[Character],
    ) -> None:
        """Refresh durable plan metadata after all Director enrichment passes."""
        ProductionOrchestrator._synchronize_scene_characters(plan, characters)
        plan["characters"] = [character.to_dict() for character in characters]
        plan["character_count"] = len(plan.get("characters", []) or [])
        plan["scene_count"] = len(plan.get("scenes", []) or [])
        plan["shot_count"] = len(plan.get("shots", []) or [])
        plan["director_pending"] = False
        plan["preview_ready"] = True

    @staticmethod
    def _snapshot_dialogue_contract(plan: dict) -> dict[tuple[str, str], int]:
        """Snapshot normalized dialogue before deterministic production passes.

        The Director has already performed semantic speaker normalization at this
        point. Downstream timing/continuity code is allowed to change timing fields
        but must not silently add, remove, or rewrite explicit dialogue text.
        """
        from collections import Counter

        snapshot: Counter[tuple[str, str]] = Counter()
        for shot in plan.get("shots", []) or []:
            if not isinstance(shot, dict):
                continue
            shot_id = str(shot.get("shot_id", "") or "").strip()
            events = shot.get("dialogue_events", [])
            if not isinstance(events, list):
                raise RuntimeError(
                    f"Shot {shot_id} dialogue_events must be a list before production enforcement."
                )
            for event in events:
                if not isinstance(event, dict):
                    raise RuntimeError(
                        f"Shot {shot_id} contains a non-object dialogue event before production enforcement."
                    )
                text = str(event.get("text", "") or "").strip()
                speaker = str(
                    event.get("speaker", "")
                    or event.get("speaker_name", "")
                    or event.get("speaker_id", "")
                    or ""
                ).strip()
                if text:
                    snapshot[(shot_id, text)] += 1
                elif speaker:
                    raise RuntimeError(
                        f"Shot {shot_id} contains dialogue speaker {speaker!r} with empty text."
                    )
        return dict(snapshot)

    @staticmethod
    def _assert_dialogue_contract_preserved(
        before: dict[tuple[str, str], int],
        plan: dict,
    ) -> None:
        """Ensure deterministic downstream passes never lose or rewrite dialogue."""
        from collections import Counter

        after: Counter[tuple[str, str]] = Counter()
        for shot in plan.get("shots", []) or []:
            if not isinstance(shot, dict):
                continue
            shot_id = str(shot.get("shot_id", "") or "").strip()
            events = shot.get("dialogue_events", [])
            if not isinstance(events, list):
                raise RuntimeError(
                    f"Shot {shot_id} dialogue_events is not a list after production enforcement."
                )
            for event in events:
                if not isinstance(event, dict):
                    raise RuntimeError(
                        f"Shot {shot_id} contains a non-object dialogue event after production enforcement."
                    )
                text = str(event.get("text", "") or "").strip()
                if text:
                    after[(shot_id, text)] += 1

        before_counter = Counter(before)
        if before_counter != after:
            missing = before_counter - after
            extra = after - before_counter
            raise RuntimeError(
                "Deterministic production passes changed explicit dialogue content: "
                f"missing={dict(missing)!r} extra={dict(extra)!r}"
            )

    def _enforce_production_contracts(
        self,
        plan: dict,
        characters: list[Character],
    ) -> dict:
        """Run deterministic production contracts after the Qwen pass.

        The director is intentionally unloaded before this method is called.
        Continuity repair therefore MUST remain deterministic here: never call
        the Qwen director from this stage.
        """
        character_dicts = [
            character.to_dict()
            for character in characters
        ]

        self._rebind_shots(
            plan,
            characters,
        )

        source_dialogue = DialogueTimeline.snapshot_source_dialogue(plan)
        DialogueTimeline(
            character_dicts
        ).apply_to_plan(plan)
        DialogueTimeline.assert_source_dialogue_preserved(plan, source_dialogue)

        ledger = ContinuityLedger(
            self.project_root,
            str(
                plan.get(
                    "production_id",
                    "",
                )
            ),
        )

        try:
            ledger.apply(
                plan,
                character_dicts,
            )
            return plan
        except ContinuityViolation:
            # Deterministic field-level fallback only. The creative shot is
            # never regenerated here, and the unloaded Qwen director is never
            # called from this post-director phase.
            return ledger.apply_field_level_fallback(
                plan,
                character_dicts,
            )

    @staticmethod
    def _validate_director_critique(critique):
        if not isinstance(critique, dict):
            raise RuntimeError("Director critique returned no result.")
        if not isinstance(critique.get("critique_coverage"), dict) or not critique["critique_coverage"].get("coverage_verified"):
            raise RuntimeError("Director critique is missing its verified coverage manifest.")
        from planner.legacy.qwen_director_critic import CRITIC_QUALITY_DIMENSIONS
        covered_dimensions = set(critique["critique_coverage"].get("quality_dimensions", []) or [])
        missing_dimensions = sorted(set(CRITIC_QUALITY_DIMENSIONS) - covered_dimensions)
        if missing_dimensions:
            raise RuntimeError(
                "Director critique coverage manifest is missing required quality dimensions: "
                + ", ".join(missing_dimensions)
            )
        return critique

    def _mandatory_director_critique(self, *, mode: str, user_input: str, plan: dict) -> dict:
        """Run mandatory critique with one bounded retry before failing closed."""
        if not director_critic_enabled():
            raise RuntimeError("Director critique is mandatory but disabled in the runtime manifest.")
        max_attempts = max(1, int(DIRECTOR_CRITIQUE_MAX_ATTEMPTS))
        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                try:
                    setattr(self.director, "_critique_retry_attempt", attempt - 1)
                except Exception:
                    pass
                critique = self.director.critique_plan(
                    mode=mode,
                    user_input=user_input,
                    plan=plan,
                )
                critique = self._validate_director_critique(critique)
                self._check_subject_visibility_conflicts_corrected(critique, plan)
                plan["_director_critique_attempts"] = attempt
                return critique
            except Exception as exc:
                last_error = exc
                if attempt >= max_attempts:
                    break
                print(
                    f"[DIRECTOR] critic attempt {attempt}/{max_attempts} failed: "
                    f"{type(exc).__name__}: {str(exc)[:240]}; retrying once",
                    flush=True,
                )
            finally:
                try:
                    setattr(self.director, "_critique_retry_attempt", 0)
                except Exception:
                    pass
        raise RuntimeError(
            f"Director critique failed closed after {max_attempts} bounded attempt(s): {last_error}"
        ) from last_error

    def create_production_plan_from_json(
        self,
        production,
        *,
        production_id: str = "",
        progress_callback=None,
    ) -> dict:
        """Accept a prepared production JSON plan without Qwen enrichment or critic."""
        from planner.production_compiler import compile_production_plan
        if callable(progress_callback):
            progress_callback("Preparing production", "compiling canonical JSON")
        plan = compile_production_plan(production)
        resolved_id = str(production_id or plan.get("title") or "production_json").strip()
        plan["production_id"] = self._resolve_production_id({"production_id": resolved_id})
        plan["approval"] = dict(plan.get("approval", {}) or {})
        plan["approval"].setdefault("status", "draft")
        return plan

    def create_production_plan(
        self,
        mode: str,
        user_input: str,
        workflow_mode: str = WORKFLOW_AUTO,
        profile: str = "base",
        resume_session_id: str | None = None,
        progress_callback=None,
    ) -> dict:

        checkpoint_store = self._checkpoint_store()

        if resume_session_id:

            state = self._load_resume_state(
                resume_session_id,
                mode,
                user_input,
                workflow_mode,
                profile,
            )

            production_id = str(
                resume_session_id
            )

            base_plan = deepcopy(
                state[
                    "base_plan"
                ]
            )

            # Resumed sessions must preserve the checkpointed canonical roster
            # just like fresh sessions do.
            canonical_characters = deepcopy(
                base_plan.get("characters", [])
                or []
            )

            director_resume_state = deepcopy(
                state
            )

        else:

            production_id = self._new_session_id()

            base_plan = (
                self.planner.build(
                    mode=mode,
                    user_input=user_input,
                    workflow_mode=workflow_mode,
                    profile=profile,
                )
            )

            # The planner owns the canonical character roster. Keep an
            # immutable boundary copy so a director/enrichment pass can never
            # replace or erase deterministic character identities downstream.
            canonical_characters = deepcopy(base_plan.get("characters", []) or [])

            director_resume_state = None

            try:
                self._save_checkpoint(
                    production_id,
                    mode=mode,
                    user_input=user_input,
                    workflow_mode=workflow_mode,
                    profile=profile,
                    status="running",
                    stage="initialized",
                    base_plan=deepcopy(base_plan),
                    director_plan={},
                )
            except Exception as checkpoint_error:
                raise RuntimeError(
                    "Initial production checkpoint could not be persisted: "
                    + str(checkpoint_error)
                ) from checkpoint_error

        # Optional VLM context enrichment. The VLM describes visible references
        # only; it never changes canonical characters or production topology.
        try:
            reference_paths: list[str] = []
            for character in base_plan.get("characters", []) or []:
                if not isinstance(character, dict):
                    continue
                for path in character.get("reference_paths", []) or []:
                    if str(path).strip() and str(path) not in reference_paths:
                        reference_paths.append(str(path))
            if H3_VLM_REFERENCE_ANALYSIS and self.vlm.available and reference_paths:
                raw_visual_context = self.vlm.describe_references(reference_paths[:H3_MAX_REFERENCE_IMAGES])
                visual_context: dict[str, dict] = {}
                for character in base_plan.get("characters", []) or []:
                    if not isinstance(character, dict):
                        continue
                    character_name = str(character.get("name", "") or "").strip()
                    for path in character.get("reference_paths", []) or []:
                        path_text = str(path or "").strip()
                        if not path_text or path_text not in raw_visual_context:
                            continue
                        analysis = dict(raw_visual_context[path_text])
                        analysis["character_name"] = character_name
                        analysis["reference_path"] = path_text
                        visual_context[f"{character_name}::{path_text}"] = analysis
                if visual_context:
                    base_plan["reference_visual_analysis"] = visual_context
                    self.director.set_reference_visual_context(visual_context)
        except Exception as exc:
            base_plan["reference_visual_analysis_warning"] = str(exc)

        try:

            try:
                if callable(progress_callback):
                    self.director.set_progress_callback(progress_callback)
                plan = self.director.enrich_plan(
                    mode=mode,
                    user_input=user_input,
                    base_plan=base_plan,
                    checkpoint_session_id=production_id,
                    resume_state=director_resume_state,
                )

                print(f"[DIRECTOR] roster={len(plan.get('characters', []) or [])} scenes={len(plan.get('scenes', []) or [])}", flush=True)

                # Canonical entity boundary: raw creative output may never
                # replace the canonical roster. A roster is accepted from the
                # Director only when generate() explicitly marked it as verified
                # after deterministic + semantic reconciliation.
                if (
                    isinstance(plan, dict)
                    and plan.get("_canonical_character_roster_verified") is True
                    and isinstance(plan.get("characters"), list)
                ):
                    canonical_characters = deepcopy(plan.get("characters", []) or [])
                else:
                    plan["characters"] = deepcopy(canonical_characters or base_plan.get("characters", []) or [])

                # Degraded production gate: emergency Python fallback shots must never
                # be accepted as a fully Qwen-authored successful production.
                self._enforce_production_not_degraded(plan)

                # Director critique is mandatory and fail-closed. One bounded retry
                # runs before the run is aborted; incomplete coverage can never pass.
                critique = self._mandatory_director_critique(
                    mode=mode,
                    user_input=user_input,
                    plan=plan,
                )
                if isinstance(plan, dict):
                    plan["_director_run_seed"] = int(
                        getattr(self.director, "_run_seed", 0)
                        or plan.get("_director_run_seed", 0)
                        or 0
                    )
                    plan["_director_stage_seeds"] = dict(
                        getattr(self.director, "_stage_seeds", {})
                        or plan.get("_director_stage_seeds", {})
                        or {}
                    )
                plan["director_critique"] = critique
                pre_critic_shots = deepcopy(plan.get("shots", []) or [])
                plan = self._apply_director_critic_patches(plan, critique)

                # Critique is read-only with respect to canonical entities.
                # Preserve the already verified roster (or fall back to the
                # planner roster if verification is absent).
                if plan.get("_canonical_character_roster_verified") is not True:
                    plan["characters"] = deepcopy(canonical_characters)

                # Recompile only if the critic produced a real, changed, whitelisted
                # shot-field patch. A findings-only/empty critique must not rebuild an
                # identical plan or mutate compiler-derived fields needlessly.
                if plan.get("director_critique_applied"):
                    from planner.legacy.cinematic_compiler import CinematicCompiler
                    try:
                        plan["shots"] = CinematicCompiler(
                            character_names={
                                str(c.get("name", "")).strip()
                                for c in plan.get("characters", []) or []
                                if isinstance(c, dict) and str(c.get("name", "")).strip()
                            },
                            characters=[c for c in (plan.get("characters", []) or []) if isinstance(c, dict)],
                        ).compile_all(plan.get("scenes", []) or [], plan.get("shots", []) or [])
                    except Exception:
                        plan["shots"] = pre_critic_shots
                        plan["director_critique_applied"] = []
                        raise
                    framing_errors = self._framing_errors(plan)
                    if framing_errors:
                        plan["shots"] = pre_critic_shots
                        plan["director_critique_applied"] = []
                        plan["director_critique_warning"] = (
                            "critic patches reverted; they broke the cinematic coverage contract: "
                            + "; ".join(framing_errors[:3])
                        )

                # One bounded Qwen verification pass for corrected subject/continuity
                # shots. If a visual-presence contradiction remains, fail closed before
                # any downstream production/H3 acceptance.
                self._verify_corrected_critic_shots(
                    mode=mode,
                    user_input=user_input,
                    plan=plan,
                    critique=critique,
                )

                # This finalizer is independent of the optional critic. It runs after the full
                # Director pass and captures the actual run, including every model-call trace.
                try:
                    self.director._print_qwen_summary("FINAL")
                    story_words = len(str(plan.get("story", "") or "").split()) if isinstance(plan, dict) else None
                    self.director._save_story_run_diagnostics(
                        status="passed", stage="director_run_completed", word_count=story_words,
                    )
                    if isinstance(plan, dict):
                        plan["_qwen_story_metrics"] = self.director._story_run_ui_payload()
                except Exception as telemetry_error:
                    print(f"[QWEN] final_diagnostics_warning={telemetry_error}", flush=True)

            except Exception as exc:
                try:
                    self.director._print_qwen_summary("FINAL")
                    self.director._save_story_run_diagnostics(
                        status="failed", stage="director_run_failed", reason=f"{type(exc).__name__}: {exc}",
                    )
                except Exception:
                    pass

                try:
                    state = checkpoint_store.load(
                        production_id
                    )
                    state["status"] = "failed"
                    state["stage"] = "director"
                    state["error"] = str(exc)
                    state["updated_at"] = datetime.now().isoformat()
                    checkpoint_store.save(
                        production_id,
                        state,
                    )
                except Exception:
                    pass

                raise

        finally:

            self.director.unload()

        if mode == PRESERVE_USER_STORY_MODE:

            plan["story"] = base_plan["story"]

        # Final invariant: downstream production may use a Director roster only
        # when the Director marked it verified after deterministic + semantic
        # reconciliation. Otherwise retain the planner/checkpoint roster.
        if plan.get("_canonical_character_roster_verified") is not True:
            plan["characters"] = deepcopy(canonical_characters)

        characters = self._character_objects(
            plan.get(
                "characters",
                [],
            )
        )

        # Snapshot the already-verified Director dialogue before any deterministic
        # timing/continuity pass. Those downstream passes may change timestamps but
        # must never silently remove or rewrite explicit spoken text.
        dialogue_contract = self._snapshot_dialogue_contract(plan)

        # Deterministic production-enforcement passes. Qwen remains the
        # creative source, while timing and continuity are finalized here.
        plan["production_id"] = production_id
        plan = self._enforce_production_contracts(plan, characters)
        self._assert_dialogue_contract_preserved(dialogue_contract, plan)
        ensure_plan_lineage(plan, production_id)
        character_dicts = [character.to_dict() for character in characters]

        # Finalize scene-boundary flags before building the storyboard manifest.
        # The manifest and all downstream reference contracts must see the same
        # final scene-boundary semantics.
        previous_by_scene = {}
        for shot in plan.get("shots", []):
            scene_id = str(shot.get("scene_id", "")).strip()
            previous = previous_by_scene.get(scene_id)
            explicit_boundary = bool(shot.get("is_scene_boundary", False))
            shot["is_scene_boundary"] = previous is None or explicit_boundary
            if previous is not None:
                shot["previous_shot"] = previous.get("shot_id")
                previous["next_shot"] = shot.get("shot_id")
            previous_by_scene[scene_id] = shot

        storyboard = StoryboardReferenceBuilder(
            self.project_root,
            production_id,
        ).build(
            plan,
            character_dicts,
        )
        plan["storyboard_reference"] = storyboard["path"]
        plan["storyboard_reference_manifest"] = storyboard["manifest_path"]

        def _bindings_from_roles(reference_roles: list[dict]) -> list[str]:
            bindings = []
            for index, role in enumerate(reference_roles, start=1):
                kind = str(role.get("role", "")).strip().lower()
                if kind == "storyboard":
                    label = "Unified storyboard for sequencing, composition and blocking; not the canonical character identity source."
                elif kind == "previous_shot_last_frame":
                    label = "Previous shot final-frame continuity reference."
                else:
                    character = str(role.get("character_name", "")).strip()
                    label = (
                        f"Canonical visual identity reference for {character}; use for face, hair, body structure and stable identity only."
                        if character else "Production visual reference."
                    )
                bindings.append(f"<Picture {index}> = {label}")
            return bindings

        for shot in plan.get("shots", []):
            shot["storyboard_reference"] = storyboard["path"]
            shot["reference_role_manifest"] = storyboard["manifest_path"]
            shot["reference_bindings"] = _bindings_from_roles(
                list(shot.get("reference_roles", []) or [])
            )
            with self._manifest_lock:
                entry = StoryboardReferenceBuilder.update_manifest(
                    storyboard["manifest_path"],
                    str(shot.get("shot_id", "")),
                    list(shot.get("reference_images", []) or []),
                    list(shot.get("reference_roles", []) or []),
                    list(shot.get("reference_bindings", []) or []),
                    actual_runtime_order=False,
                )
                StoryboardReferenceBuilder.assert_manifest_invariant(
                    entry,
                    list(shot.get("reference_images", []) or []),
                    list(shot.get("reference_bindings", []) or []),
                )
            self._refresh_shot_prompt(shot)

        ProductionTimeline(plan).build()
        ProductionTimeline.validate(plan)

        # Persist only metadata that reflects the fully enriched, rebound and
        # timeline-canonicalized production plan. The planner's initial counts
        # describe the pre-Director skeleton and are therefore stale here.
        self._finalize_plan_metadata(
            plan,
            characters,
        )

        plan["delivery_width"] = DELIVERY_WIDTH
        plan["delivery_height"] = DELIVERY_HEIGHT
        plan["delivery_fps"] = DELIVERY_FPS
        plan["upscale_width"] = int(
            plan.get(
                "upscale_width",
                UPSCALE_WIDTH,
            )
        )
        plan["upscale_height"] = int(
            plan.get(
                "upscale_height",
                UPSCALE_HEIGHT,
            )
        )

        try:
            diagnostics_path = (
                self.project_root
                / "data" / "production" / production_id
                / "runtime_diagnostics.json"
            )
            plan["runtime_diagnostics"] = self.runtime_diagnostics.write(diagnostics_path)
        except Exception as diagnostics_error:
            plan["runtime_diagnostics_warning"] = str(diagnostics_error)

        model_manifest = plan.get("model_manifest")
        if not isinstance(model_manifest, dict):
            model_manifest = self.manifest.default_model_manifest()
        if not model_manifest.get("production") or not model_manifest.get("director"):
            fallback_model_manifest = self.manifest.default_model_manifest()
            if fallback_model_manifest.get("production") and fallback_model_manifest.get("director"):
                model_manifest = fallback_model_manifest
            else:
                raise RuntimeError(
                    "Production model provenance is incomplete before manifest creation."
                )
        plan["model_manifest"] = deepcopy(model_manifest)
        plan["production_manifest"] = self.manifest.build(plan)
        plan["preview_ready"] = True
        plan["created_at"] = datetime.now().isoformat()
        plan["production_id"] = production_id

        plan.setdefault(
            "profile",
            profile,
        )
        plan.setdefault(
            "workflow_mode",
            workflow_mode,
        )

        # This is the durable final storyboard used by the UI/render boundary.
        session_dir = checkpoint_store.session_dir(
            production_id
        )
        plan_path = (
            session_dir
            / "story_preview.json"
        )
        self._write_storyboard(
            plan_path,
            plan,
        )
        self.manifest.write(
            plan,
            session_dir / "production_manifest.json",
            require_context_ir_results=False,
        )

        # Mark the planning stage READY. Rendering is a separate persisted
        # stage owned by ProductionRunner; do not claim production completed
        # until the final H3 video has actually been assembled.
        try:
            self._save_checkpoint(
                production_id,
                mode=mode,
                user_input=user_input,
                workflow_mode=workflow_mode,
                profile=profile,
                status="ready",
                stage="production_plan",
                base_plan=deepcopy(base_plan),
                director_plan=deepcopy(plan),
                completed_scene_ids=[],
            )
        except Exception as exc:
            raise RuntimeError(
                "Production plan checkpoint could not be persisted: "
                + str(exc)
            ) from exc

        return plan

    def unload_models(
        self,
    ):

        self.director.unload()
