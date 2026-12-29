from __future__ import annotations

import json
import re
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
from planner.production_schema import ProductionShot, PropRegistry
from planner.config import (
    DELIVERY_FPS,
    DELIVERY_HEIGHT,
    DELIVERY_WIDTH,
    H3_FPS,
    H3_FRAMES_PER_SHOT,
    H3_HEIGHT,
    H3_MAX_REFERENCE_AUDIO,
    H3_MAX_REFERENCE_IMAGES,
    H3_MAX_REFERENCE_VIDEOS,
    H3_STEPS,
    H3_WIDTH,
    GROQ_MODE,
    IMPORTED_JSON_MODE,
    LOCAL_QWEN_MODE,
    PROFILE_TURBO,
    TURBO_STEPS,
    WORKFLOW_AUTO,
    WORKFLOW_REF2VA,
    WORKFLOW_TURBO_REF2VA,
    ensure_directories,
    UPSCALE_HEIGHT,
    UPSCALE_WIDTH,
)
from planner.entity_resolver import EntityResolver

from pipeline.dialogue_timeline import DialogueTimeline
from pipeline.continuity_ledger import ContinuityLedger
from pipeline.storyboard_reference_builder import StoryboardReferenceBuilder
from pipeline.seed_lineage import ensure_plan_lineage
from pipeline.timeline import ProductionTimeline
from pipeline.runtime_diagnostics import RuntimeDiagnostics
from pipeline.production_manifest import ProductionManifest
from schemas.character import (
    Character,
)
from schemas.shot import (
    Shot,
)


class ProductionOrchestrator:

    def __init__(
        self,
    ):

        ensure_directories()

        self.project_root = (
            Path(__file__)
            .resolve()
            .parents[1]
        )

        self.references = (
            ReferenceManager(
                self.project_root
            )
        )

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
                voice_profile=dict(value.get("voice_profile", {}) or {}),
                embodiment=str(value.get("embodiment", "") or "uncertain"),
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
                semantic_aliases=list(dict.fromkeys([
                    *([str(x).strip() for x in (value.get("aliases", []) or []) if str(x).strip()]),
                    *([str(x).strip() for x in (value.get("semantic_aliases", []) or []) if str(x).strip()]),
                    *([str(x).strip() for x in ((value.get("identity_profile", {}) or {}).get("semantic_aliases", []) or []) if str(x).strip()]),
                ])),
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
                        "Production dialogue event is missing its mandatory stable provider speaker_id."
                    )
                matched = by_id.get(raw_id)
                if matched is not None:
                    item["speaker_id"] = str(matched.character_id).strip()
                    if not str(item.get("speaker", "") or "").strip():
                        item["speaker"] = str(matched.name or "").strip()
                else:
                    # Non-CAST/remote/system identities keep their exact provider-authored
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
            explicit_character_ids = "character_ids" in raw
            raw_character_ids = raw.get("character_ids")
            if not isinstance(raw_character_ids, (list, tuple, set)):
                raw_character_ids = []
            raw_characters = raw.get("characters")
            # An explicit empty canonical character_ids list is authoritative:
            # environment-only shots must not inherit scene characters.
            if not raw_character_ids and not explicit_character_ids:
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

                continuity_mode=str(raw.get("continuity_mode", "") or "chained"),

                characters=names,
                character_ids=selected_ids,
                action_character_ids=[
                    str(value).strip()
                    for value in (raw.get("action_character_ids", []) or [])
                    if str(value).strip()
                ],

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

                time_of_day=str(raw.get("time_of_day", "") or ""),
                weather=str(raw.get("weather", "") or ""),

                camera_shot=str(
                    raw.get(
                        "camera_shot",
                        "",
                    )
                ),

                camera_angle=str(
                    raw.get(
                        "camera_angle",
                        "",
                    )
                    or ""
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

                background_description=str(raw.get("background_description", "") or ""),

                retention_analysis=str(
                    raw.get(
                        "retention_analysis",
                        "",
                    )
                ),

                detailed_description=description,

                overall_soundscape=soundscape,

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

                continuity_character_ids=list(raw.get("continuity_character_ids", []) or []),
                continuity_environment_refs=list(raw.get("continuity_environment_refs", []) or []),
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

            # Shot has no fields for these; keep them for review, export and re-import.
            authored = {
                key: raw[key]
                for key in ProductionShot.model_fields
                if key in raw and key not in updated
            }

            raw.clear()
            raw.update(
                updated
            )
            raw.update(authored)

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
    def _production_fingerprint(project_root: Path, checkpoint: ProductionCheckpoint) -> str:
        """Single shared production fingerprint used by checkpoint persistence."""
        return checkpoint.production_fingerprint(project_root)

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
        production_plan: dict,
        completed_scene_ids: list[str] | None = None,
        current_scene_id: str = "",
        error: str = "",
    ) -> None:
        store = self._checkpoint_store()
        state = {
            "mode": mode,
            "input_mode": str((production_plan or {}).get("input_mode") or mode),
            "production_source": str((production_plan or {}).get("production_source") or (production_plan or {}).get("input_mode") or mode),
            "production_schema_version": str((production_plan or {}).get("production_schema_version") or ""),
            "user_input": str(user_input or ""),
            "user_input_sha256": store.digest_text(user_input),
            "plan_sha256": (
                store.plan_digest(production_plan)
                if isinstance(production_plan, dict) and production_plan
                else ""
            ),
            "production_fingerprint": self._production_fingerprint(
                self.project_root,
                store,
            ),
            "render_fingerprint_version": ProductionCheckpoint.RENDER_FINGERPRINT_VERSION,
            "provider_fingerprint": store.provider_fingerprint(
                self.project_root,
                str((production_plan or {}).get("input_mode") or mode),
            ),
            "workflow_mode": workflow_mode,
            "profile": profile,
            "status": status,
            "stage": stage,
            "base_plan": base_plan,
            "production_plan": production_plan,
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
    def _finalize_plan_metadata(
        plan: dict,
        characters: list[Character],
    ) -> None:
        """Refresh durable plan metadata after deterministic production passes."""
        # The saved plan keeps what rendering reads: no empty fields or derived copies.
        plan["characters"] = [
            {key: value for key, value in character.to_dict().items()
             if key not in {"identity_profile", "story_state_profile"} and value not in (None, "", [], {})}
            for character in characters
        ]
        for shot in plan.get("shots", []) or []:
            for key in ("retention_analysis", "detailed_description", "negative_prompt", "color_temperature",
                        "composition_notes", "continuity_character_ids", "continuity_environment_refs",
                        "keyframe_images", "keyframe_positions", "extend_take_source_video", "reference_videos",
                        "reference_audio", "reference_audio_paths"):
                if shot.get(key) in (None, "", [], {}):
                    shot.pop(key, None)
        if not plan.get("props"):
            plan.pop("props", None)
        plan["character_count"] = len(plan.get("characters", []) or [])
        plan["scene_count"] = len(plan.get("scenes", []) or [])
        plan["shot_count"] = len(plan.get("shots", []) or [])
        plan["preview_ready"] = True

    @staticmethod
    def _semantic_review(plan: dict) -> dict:
        """Read-only storyboard review; findings block approval but never rewrite content."""
        findings: list[dict] = []
        characters = {
            str(item.get("character_id", "")): item
            for item in (plan.get("characters", []) or [])
            if isinstance(item, dict)
        }
        scenes = [item for item in (plan.get("scenes", []) or []) if isinstance(item, dict)]
        scene_by_id = {str(item.get("scene_id", "")): item for item in scenes}
        shots = sorted(
            [item for item in (plan.get("shots", []) or []) if isinstance(item, dict)],
            key=lambda shot: int(shot.get("order", 0) or 0),
        )
        mode = str(
            plan.get("input_mode") or plan.get("production_source") or ""
        ).strip().lower()
        provider_mode = mode in {"groq", "local_qwen"}

        try:
            from planner.story_director import split_story_paragraphs
            story_paragraphs = split_story_paragraphs(str(plan.get("story", "") or ""))
        except Exception:
            story_paragraphs = []
        paragraph_text = {pid: text for pid, text in story_paragraphs}
        total_paragraphs = len(story_paragraphs)

        def _paragraph_number(value: str) -> int | None:
            if value.startswith("P") and value[1:].isdigit():
                return int(value[1:])
            return None

        scene_paragraph_ids: dict[str, list[str]] = {}
        any_paragraphs = False
        for scene in scenes:
            scene_id = str(scene.get("scene_id", "") or "")
            ids = [
                str(pid).strip()
                for pid in (scene.get("source_paragraphs", []) or [])
                if str(pid).strip()
            ]
            scene_paragraph_ids[scene_id] = ids
            if ids:
                any_paragraphs = True

        require_mapping = provider_mode or any_paragraphs
        covered_paragraphs: set[str] = set()
        if require_mapping:
            if not any_paragraphs:
                findings.append({
                    "code": "missing_source_paragraph_mapping",
                    "severity": "high",
                    "message": "No scene has a source paragraph mapping.",
                })
            seen_paragraphs: dict[str, str] = {}
            previous_max = 0
            for scene in sorted(
                scenes,
                key=lambda item: int(item.get("scene_number", 0) or 0),
            ):
                scene_id = str(scene.get("scene_id", "") or "")
                ids = scene_paragraph_ids.get(scene_id, [])
                if not ids:
                    findings.append({
                        "code": "scene_missing_source",
                        "severity": "medium",
                        "message": f"Scene {scene_id} has no source paragraph mapping.",
                    })
                    continue
                if len(ids) != len(set(ids)):
                    findings.append({
                        "code": "duplicate_source_paragraph",
                        "severity": "medium",
                        "message": f"Scene {scene_id} repeats a source paragraph id.",
                    })
                numbers: list[int] = []
                for pid in ids:
                    number = _paragraph_number(pid)
                    if number is None:
                        findings.append({
                            "code": "invalid_source_paragraph",
                            "severity": "medium",
                            "message": f"Scene {scene_id} has invalid paragraph id {pid!r}.",
                        })
                    else:
                        if number < 1 or (total_paragraphs and number > total_paragraphs):
                            findings.append({
                                "code": "source_paragraph_out_of_range",
                                "severity": "high",
                                "message": (
                                    f"Scene {scene_id} references paragraph {pid}, "
                                    f"but the story has {total_paragraphs} passages."
                                ),
                            })
                        numbers.append(number)
                    covered_paragraphs.add(pid)
                    # Adjacent scenes may share a paragraph when the story has
                    # fewer paragraphs than scenes; coverage still requires it.
                    seen_paragraphs.setdefault(pid, scene_id)
                if numbers and numbers != sorted(numbers):
                    findings.append({
                        "code": "unordered_source_paragraphs",
                        "severity": "medium",
                        "message": f"Scene {scene_id} source paragraphs are not in story order.",
                    })
                if numbers:
                    first = numbers[0]
                    last = max(numbers)
                    if previous_max and first < previous_max:
                        findings.append({
                            "code": "chronology_conflict",
                            "severity": "high",
                            "message": (
                                f"Scene {scene_id} is assigned earlier source paragraphs than "
                                "the preceding scene."
                            ),
                        })
                    previous_max = max(previous_max, last)
            if total_paragraphs:
                missing = [
                    f"P{index}"
                    for index in range(1, total_paragraphs + 1)
                    if f"P{index}" not in covered_paragraphs
                ]
                if missing:
                    findings.append({
                        "code": "unmapped_source_paragraphs",
                        "severity": "high",
                        "message": (
                            "Source paragraphs not mapped to any scene: "
                            + ", ".join(missing[:12])
                        ),
                    })

        if require_mapping:
            shots_by_scene: dict[str, list[dict]] = {}
            for shot in shots:
                shots_by_scene.setdefault(
                    str(shot.get("scene_id", "") or ""), []
                ).append(shot)
            for scene in scenes:
                scene_id = str(scene.get("scene_id", "") or "")
                required = set(scene_paragraph_ids.get(scene_id, []))
                if not required:
                    continue
                shot_coverage: set[str] = set()
                for shot in shots_by_scene.get(scene_id, []):
                    for pid in (shot.get("source_paragraphs", []) or []):
                        pid = str(pid).strip()
                        if not pid:
                            continue
                        shot_coverage.add(pid)
                        if pid not in required:
                            findings.append({
                                "code": "shot_paragraph_outside_scene",
                                "severity": "medium",
                                "message": (
                                    f"Shot {shot.get('shot_id', '')} references paragraph {pid} "
                                    f"not assigned to scene {scene_id}."
                                ),
                            })
                missing = sorted(required - shot_coverage)
                if missing:
                    findings.append({
                        "code": "missing_source_paragraph",
                        "severity": "high",
                        "message": (
                            f"Scene {scene_id} shots do not cover source paragraphs: "
                            + ", ".join(missing)
                        ),
                    })

        voice_only_ids = {
            cid
            for cid, item in characters.items()
            if str(item.get("embodiment", "") or "").strip().lower() == "voice_only"
        }
        for shot in shots:
            scene = scene_by_id.get(str(shot.get("scene_id", "") or ""))
            visible = [str(cid) for cid in (shot.get("character_ids", []) or [])]
            if scene is not None:
                scene_cast = {str(cid) for cid in (scene.get("character_ids", []) or [])}
                missing = [cid for cid in visible if cid not in scene_cast]
                if missing:
                    findings.append({
                        "code": "scene_cast_mismatch",
                        "severity": "medium",
                        "message": (
                            f"Shot {shot.get('shot_id', '')} visible characters are missing from "
                            f"scene {shot.get('scene_id', '')} cast: {missing}"
                        ),
                    })
            wrong_voice = [cid for cid in visible if cid in voice_only_ids]
            if wrong_voice:
                findings.append({
                    "code": "voice_only_visible",
                    "severity": "medium",
                    "message": (
                        f"Shot {shot.get('shot_id', '')} lists voice-only characters as visible: "
                        f"{wrong_voice}"
                    ),
                })

        registry = PropRegistry(plan.get("props", []))

        def _scene_source_text(scene_id: str) -> str:
            return " ".join(
                paragraph_text.get(pid, "")
                for pid in scene_paragraph_ids.get(scene_id, [])
            ).casefold()

        scene_key_props = {
            str(scene.get("scene_id", "") or ""): {
                registry.key(prop)
                for prop in (scene.get("key_props", []) or [])
                if registry.key(prop)
            }
            for scene in scenes
        }
        known_prop_states: dict[str, str] = {}
        for shot in shots:
            scene_id = str(shot.get("scene_id", "") or "")
            start = registry.states(shot.get("continuity_props_start"))
            end = registry.states(shot.get("continuity_props_end"))
            source_text = _scene_source_text(scene_id)
            key_props = scene_key_props.get(scene_id, set())
            for name in set(start) | set(end):
                if (
                    name not in known_prop_states
                    and name not in key_props
                    and not registry.mentioned(name, source_text)
                ):
                    findings.append({
                        "code": "prop_not_in_source",
                        "severity": "medium",
                        "message": (
                            f"Prop {name!r} appears at shot {shot.get('shot_id', '')} "
                            "but is not in its source paragraphs or scene key props."
                        ),
                    })
            for name, state in start.items():
                if name in known_prop_states and known_prop_states[name] != state:
                    findings.append({
                        "code": "prop_continuity_conflict",
                        "severity": "medium",
                        "message": (
                            f"Prop {name!r} starts at {state!r} but the previous known state "
                            f"was {known_prop_states[name]!r} at shot {shot.get('shot_id', '')}."
                        ),
                    })
            for name, state in end.items():
                if name in start:
                    continue
                if name in known_prop_states and known_prop_states[name] != state:
                    findings.append({
                        "code": "prop_transition_missing_start_state",
                        "severity": "medium",
                        "message": (
                            f"Prop {name!r} changes from {known_prop_states[name]!r} to {state!r} "
                            f"at shot {shot.get('shot_id', '')} without a matching start state."
                        ),
                    })
            for name in key_props:
                if name in known_prop_states and name not in start and name not in end:
                    findings.append({
                        "code": "prop_disappeared",
                        "severity": "medium",
                        "message": (
                            f"Prop {name!r} is required by this scene but missing from "
                            f"shot {shot.get('shot_id', '')} tracked state."
                        ),
                    })
            known_prop_states.update(start)
            known_prop_states.update(end)

        # Entity states: a change must cite a passage the shot covers, and once a plan
        # records changes, a prop that changes during a shot should be among them.
        entity_of = {}
        for cid, item in characters.items():
            for value in (cid, item.get("name"), *(item.get("aliases", []) or [])):
                entity_of[str(value or "").strip().casefold()] = cid
        records_changes = any(shot.get("state_changes") for shot in shots)
        for shot in shots:
            shot_id = shot.get("shot_id", "")
            covered = set(shot.get("source_paragraphs", []) or [])
            changed_props = set()
            for change in shot.get("state_changes", []) or []:
                entity = str(change.get("entity", "")).strip()
                if entity.casefold() not in entity_of:
                    changed_props.add(registry.key(entity))
                passage = str(change.get("source_paragraph", "")).strip()
                if covered and passage not in covered:
                    findings.append({
                        "code": "state_change_unsupported",
                        "message": (
                            f"Shot {shot_id} changes {entity!r} to {change.get('state', '')!r} "
                            "without citing one of its own source paragraphs."
                        ),
                    })
            if records_changes:
                start = registry.states(shot.get("continuity_props_start"))
                for name, state in registry.states(shot.get("continuity_props_end")).items():
                    if name in start and start[name] != state and name not in changed_props:
                        findings.append({
                            "code": "unexplained_state_change",
                            "message": (
                                f"Shot {shot_id} moves prop {name!r} from {start[name]!r} to {state!r} "
                                "with no recorded state change."
                            ),
                        })

        optional_fields = (
            "camera_shot", "camera_angle", "camera_movement", "lens_and_depth_of_field", "lighting",
            "mood", "background_description", "overall_soundscape", "non_diegetic_music",
            "continuity_start_state", "continuity_end_state",
        )
        blanks = {
            name: sum(1 for shot in shots if not shot.get(name)) for name in optional_fields
        }
        if any(blanks.values()):
            findings.append({
                "code": "blank_creative_field",
                "message": "Left blank (nothing is filled in for you): " + ", ".join(
                    f"{name} in {count} shot(s)" for name, count in blanks.items() if count
                ) + ".",
            })

        def _words(value: str) -> str:
            return " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))

        story_text = str(plan.get("story", "") or "")
        if provider_mode and story_text:
            spoken_story = _words(story_text)
            for shot in shots:
                for event in shot.get("dialogue_events", []) or []:
                    line = _words(event.get("text", "")) if isinstance(event, dict) else ""
                    if line and f" {line} " not in f" {spoken_story} ":
                        findings.append({
                            "code": "dialogue_not_in_story",
                            "message": (
                                f"Shot {shot.get('shot_id', '')} says words that are not in the story: "
                                f"{str(event.get('text', ''))[:80]!r}"
                            ),
                        })
            said = _words(" ".join(
                str(event.get("text", ""))
                for shot in shots
                for event in shot.get("dialogue_events", []) or []
                if isinstance(event, dict)
            ))
            quotes = [
                line for line in re.findall(r'[\u201c"]([^\u201c\u201d"]+)[\u201d"]', story_text)
                if len(line.split()) >= 4
            ]
            missing_lines = [line for line in quotes if f" {_words(line)} " not in f" {said} "]
            if missing_lines:
                findings.append({
                    "code": "story_lines_missing",
                    "message": (
                        f"{len(missing_lines)} of {len(quotes)} quoted story lines are not spoken word for word, "
                        f"for example: {missing_lines[0][:80]!r}"
                    ),
                })

        # Only objective ordering and casting errors block approval. Everything else
        # is a heuristic on model-written text and is shown as a warning.
        blocking = {
            "chronology_conflict", "invalid_source_paragraph", "source_paragraph_out_of_range",
            "missing_source_paragraph_mapping", "voice_only_visible",
        }
        for finding in findings:
            finding["severity"] = "high" if finding["code"] in blocking else "warning"
        findings.sort(key=lambda item: item["severity"] != "high")

        return {
            "status": "fail" if any(item["severity"] == "high" for item in findings) else "pass",
            "findings": findings,
            "paragraph_count": len(covered_paragraphs),
        }

    def _enforce_production_contracts(
        self,
        plan: dict,
        characters: list[Character],
    ) -> dict:
        """Run deterministic production contracts after the provider pass.

        The director is intentionally unloaded before this method is called.
        Never call the local-Qwen converter from this stage.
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

        ledger.apply(plan, character_dicts)
        return plan

    def create_production_plan_from_json(
        self,
        production,
        *,
        production_id: str = "",
        input_mode: str = IMPORTED_JSON_MODE,
        workflow_mode: str = WORKFLOW_AUTO,
        profile: str = "turbo",
        upscale_enabled: bool | None = None,
        progress_callback=None,
        _compiled_plan: bool = False,
    ) -> dict:
        """Run every input mode through the one shared H3 production finalizer.

        ``_compiled_plan`` is reserved for retrying a failed finalization from the
        durable, already-compiled checkpoint base plan. It deliberately skips
        the provider/compiler stage and preserves the original provider provenance.
        """
        from planner.production_compiler import compile_production_plan

        def progress(stage: str, detail: str = "") -> None:
            if callable(progress_callback):
                progress_callback(stage, detail)

        if _compiled_plan:
            if not isinstance(production, dict) or not isinstance(production.get("shots"), list) or not production.get("shots"):
                raise RuntimeError("Failed finalization checkpoint has no reusable compiled base plan.")
            plan = deepcopy(production)
            input_mode = str(plan.get("input_mode") or input_mode or IMPORTED_JSON_MODE)
            progress("Retrying production finalization", "reusing the saved compiled production plan")
        else:
            progress("Preparing production", "compiling canonical JSON")
            plan = compile_production_plan(production, input_mode=input_mode)

        production_id = str(production_id or plan.get("production_id") or "").strip() or self._new_session_id()
        plan["production_id"] = production_id
        plan["input_mode"] = str(input_mode or IMPORTED_JSON_MODE)
        if not _compiled_plan:
            plan["provider"] = {LOCAL_QWEN_MODE: LOCAL_QWEN_MODE, GROQ_MODE: GROQ_MODE, IMPORTED_JSON_MODE: "external"}.get(plan["input_mode"], "external")
            plan["provider_model_revision"] = ""
            plan["provider_model_fingerprint"] = ""
            plan["provider_runtime_version"] = ""
            plan["provider_model_fingerprint_source"] = ""
            if plan["provider"] == GROQ_MODE:
                from planner.config import GROQ_MODEL
                plan["provider_model"] = GROQ_MODEL
                plan["provider_runtime_version"] = "groq-chat-completions"
                plan["provider_model_fingerprint_source"] = "provider_model_id"
            elif plan["provider"] == LOCAL_QWEN_MODE:
                from planner.config import DIRECTOR_MODEL_PATH
                configured_path = str(DIRECTOR_MODEL_PATH)
                try:
                    from planner.qwen_director_runtime import last_qwen_model_identity
                    identity = last_qwen_model_identity()
                except Exception:
                    identity = {}
                if not identity.get("model_fingerprint"):
                    raise RuntimeError(
                        "Local-Qwen conversion completed without verified model provenance. "
                        "Refusing to save a production plan with an unidentified model revision."
                    )
                plan["provider_model"] = str(identity.get("model_name") or Path(configured_path).name or configured_path)
                plan["provider_model_path"] = configured_path
                plan["provider_model_revision"] = str(identity.get("model_revision", ""))
                plan["provider_model_fingerprint"] = str(identity.get("model_fingerprint", ""))
                plan["provider_runtime_version"] = str(identity.get("vllm_version", ""))
                plan["provider_model_fingerprint_source"] = "checkpoint_content_sha256"
            else:
                plan["provider_model"] = ""
                plan["provider_model_fingerprint_source"] = "external_input"
        elif not plan.get("provider"):
            raise RuntimeError("Saved compiled plan is missing its original provider provenance.")
        plan["approval"] = dict(plan.get("approval", {}) or {})
        plan["approval"].setdefault("status", "draft")
        plan.setdefault("profile", profile)
        plan.setdefault("workflow_mode", workflow_mode)
        plan.setdefault("story", str(getattr(production, "story", "") or ""))
        # Render options are part of the plan digest, so they must be final before the first checkpoint.
        if upscale_enabled is not None:
            plan["upscale_enabled"] = bool(upscale_enabled)
        else:
            plan.setdefault("upscale_enabled", profile == "upscale")
        base_plan = deepcopy(plan)

        checkpoint_store = self._checkpoint_store()
        self._save_checkpoint(
            production_id,
            mode=str(input_mode or IMPORTED_JSON_MODE),
            user_input=str(plan.get("story", "") or ""),
            workflow_mode=workflow_mode,
            profile=profile,
            status="running",
            stage="production_plan",
            base_plan=deepcopy(base_plan),
            production_plan={},
        )

        failure_stage = "character_binding"
        try:
            failure_stage = "character_binding"
            characters = self._character_objects(plan.get("characters", []) or [])
            failure_stage = "production_contracts"
            # _enforce_production_contracts snapshots and asserts the strict
            # DialogueTimeline invariant internally; no second weaker
            # contract implementation is run here.
            plan = self._enforce_production_contracts(plan, characters)
            failure_stage = "plan_lineage"
            ensure_plan_lineage(plan, production_id)
            character_dicts = [character.to_dict() for character in characters]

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

            failure_stage = "storyboard_references"
            storyboard = StoryboardReferenceBuilder(
                self.project_root,
                production_id,
            ).build(plan, character_dicts)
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

            failure_stage = "reference_manifest"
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

            failure_stage = "production_timeline"
            ProductionTimeline(plan).build()
            ProductionTimeline.validate(plan)
            failure_stage = "semantic_review"
            plan["semantic_review"] = self._semantic_review(plan)
            failure_stage = "plan_metadata"
            self._finalize_plan_metadata(plan, characters)
            plan["delivery_width"] = DELIVERY_WIDTH
            plan["delivery_height"] = DELIVERY_HEIGHT
            plan["delivery_fps"] = DELIVERY_FPS
            plan["upscale_width"] = int(plan.get("upscale_width", UPSCALE_WIDTH))
            plan["upscale_height"] = int(plan.get("upscale_height", UPSCALE_HEIGHT))

            failure_stage = "runtime_diagnostics"
            try:
                diagnostics_path = (
                    self.project_root / "data" / "production" / production_id / "runtime_diagnostics.json"
                )
                plan["runtime_diagnostics"] = self.runtime_diagnostics.write(diagnostics_path)
            except Exception as diagnostics_error:
                plan["runtime_diagnostics_warning"] = str(diagnostics_error)

            # Audit data lives in runtime_diagnostics.json and production_manifest.json, not in the preview.
            plan.pop("production_manifest", None)
            plan.pop("model_manifest", None)
            plan["preview_ready"] = True
            plan["created_at"] = datetime.now().isoformat()
            plan["production_id"] = production_id

            session_dir = checkpoint_store.session_dir(production_id)
            plan_path = session_dir / "story_preview.json"
            failure_stage = "storyboard_write"
            self.manifest.write(plan, session_dir / "production_manifest.json", require_context_ir_results=False)
            plan.pop("runtime_diagnostics", None)
            self._write_storyboard(plan_path, plan)

            failure_stage = "ready_checkpoint"
            try:
                self._save_checkpoint(
                    production_id,
                    mode=str(input_mode or IMPORTED_JSON_MODE),
                    user_input=str(plan.get("story", "") or ""),
                    workflow_mode=workflow_mode,
                    profile=profile,
                    status="ready",
                    stage="production_plan",
                    base_plan=deepcopy(base_plan),
                    production_plan=deepcopy(plan),
                    completed_scene_ids=[],
                )
            except Exception as exc:
                raise RuntimeError("Production plan checkpoint could not be persisted: " + str(exc)) from exc

        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            try:
                failed_session_dir = checkpoint_store.session_dir(production_id)
                # Remove only user-facing completion artifacts from a plan that never
                # reached READY. Keep generated references/diagnostics for debugging.
                for artifact_name in ("story_preview.json", "production_manifest.json"):
                    (failed_session_dir / artifact_name).unlink(missing_ok=True)
                self._save_checkpoint(
                    production_id,
                    mode=str(input_mode or IMPORTED_JSON_MODE),
                    user_input=str(base_plan.get("story", "") or ""),
                    workflow_mode=workflow_mode,
                    profile=profile,
                    status="failed",
                    stage=f"finalization_failed:{failure_stage}",
                    base_plan=deepcopy(base_plan),
                    production_plan={},
                    completed_scene_ids=[],
                    error=error_text,
                )
            except Exception as checkpoint_error:
                try:
                    exc.add_note(
                        "Additionally, persisting the failed-finalization checkpoint failed: "
                        f"{type(checkpoint_error).__name__}: {checkpoint_error}"
                    )
                except Exception:
                    pass
            raise

        progress("Production ready", f"{len(plan.get('scenes', []))} scenes, {len(plan.get('shots', []))} shots")
        return plan

    def retry_failed_finalization(self, production_id: str, progress_callback=None) -> dict:
        """Retry only the shared finalizer from a durable failed-finalization checkpoint."""
        session_id = str(production_id or "").strip()
        if not session_id:
            raise ValueError("A production ID is required to retry finalization.")
        store = self._checkpoint_store()
        state = store.load(session_id)
        status = str(state.get("status", "")).strip().lower()
        stage = str(state.get("stage", "")).strip()
        if status != "failed" or not stage.startswith("finalization_failed:"):
            raise RuntimeError(
                f"Production {session_id!r} is not a failed-finalization checkpoint "
                f"(status={status!r}, stage={stage!r})."
            )
        base_plan = state.get("base_plan")
        if not isinstance(base_plan, dict) or not isinstance(base_plan.get("shots"), list) or not base_plan.get("shots"):
            raise RuntimeError(
                f"Production {session_id!r} has no durable compiled base plan; regenerate the storyboard instead."
            )
        return self.create_production_plan_from_json(
            deepcopy(base_plan),
            production_id=session_id,
            input_mode=str(state.get("input_mode") or state.get("mode") or base_plan.get("input_mode") or IMPORTED_JSON_MODE),
            workflow_mode=str(state.get("workflow_mode") or base_plan.get("workflow_mode") or WORKFLOW_AUTO),
            profile=str(state.get("profile") or base_plan.get("profile") or "turbo"),
            progress_callback=progress_callback,
            _compiled_plan=True,
        )

    def unload_models(
        self,
    ) -> None:
        # No creative model is held by the provider-independent orchestrator.
        return None
