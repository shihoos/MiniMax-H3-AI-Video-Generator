from __future__ import annotations
from copy import deepcopy
import json

from planner.cinematic_compiler import CinematicCompiler
from planner.config import (
    AI_STORY_MODE,
    DIRECTOR_N_CTX,
    DIRECTOR_SHOT_STORY_CONTEXT_CHARS,
    EXPAND_USER_STORY_MODE,
    H3_FPS,
    H3_FRAMES_PER_SHOT,
    PRESERVE_USER_STORY_MODE,
)
from planner.story_contracts import ensure_cinematic_coverage, validate_cinematic_coverage
from planner.qwen_director_sanitize import ShotCharacterBindingError
from planner.qwen_director_dialogue import ShotDialogueAssignmentError
from planner.entity_resolver import EntityResolver


class QwenDirectorShotMixin:
    @staticmethod
    def _safe_environment_fallback_text() -> tuple[str, str]:
        """Return a strictly non-character environment/detail shot description.

        Fallback shots have no Qwen-authored shot composition or visibility binding.
        They therefore cannot reuse story prose that describes named character actions:
        empty character_ids cannot override a visual prompt that names a character.
        """
        return (
            "Unoccupied environment detail of the established set; no characters are present or visible.",
            "Unoccupied environment detail of the established set; no visible characters, no character action, "
            "and stable motivated production lighting.",
        )

    @staticmethod
    def _build_grounded_fallback_shot(
        *,
        scene: dict,
        sid: str,
        scene_text: str,
        action: str,
        fallback_index: int,
        assigned_dialogue: list[dict],
        reference_shot: dict | None = None,
        character_ids: list[str] | None = None,
        characters: list[str] | None = None,
    ) -> dict:
        """Build a deterministic fallback shot with an explicit empty binding.

        A synthesized replacement shot has no Qwen-authored character framing of
        its own. Python must never copy another shot's binding or the scene roster;
        the replacement is an environment/detail shot until Qwen authors a binding.
        """
        _ = (scene_text, reference_shot, character_ids, characters)
        fallback_action, fallback_visual_prompt = QwenDirectorShotMixin._safe_environment_fallback_text()
        fallback_character_ids: list[str] = []
        fallback_characters: list[str] = []
        dialogue_events = []
        for item in assigned_dialogue:
            if not isinstance(item, dict):
                continue
            dialogue_id = str(
                item.get("source_dialogue_id") or item.get("dialogue_id") or ""
            ).strip()
            speaker = str(item.get("speaker", "")).strip()
            text = str(item.get("text", "")).strip()
            if not dialogue_id or not speaker or not text:
                continue
            event = {
                "source_dialogue_id": dialogue_id,
                "speaker": speaker,
                "text": text,
                "delivery": str(item.get("delivery", "in_person") or "in_person").strip().lower(),
                "continues_from_previous_shot": False,
                "continues_to_next_shot": False,
            }
            speaker_id = str(item.get("speaker_id", "") or "").strip()
            if speaker_id:
                event["speaker_id"] = speaker_id
            dialogue_events.append(event)
        return {
            "scene_id": sid,
            "shot_id": f"{sid}_shot_fallback_{fallback_index + 1}",
            "duration_seconds": float(H3_FRAMES_PER_SHOT) / float(H3_FPS),
            "characters": fallback_characters,
            "character_ids": fallback_character_ids,
            "action_character_ids": [],
            "action": fallback_action,
            "camera_shot": ("wide", "medium", "close-up")[fallback_index % 3],
            "camera_movement": "static",
            "lens_and_depth_of_field": "normal lens, moderate depth of field",
            "composition_notes": "Clear subject separation and readable spatial depth.",
            "mood": str(scene.get("mood", "") or "grounded").strip(),
            "visual_prompt": fallback_visual_prompt,
            "continuity_notes": (
                "Maintain unoccupied location, props, lighting direction and environment continuity; "
                "do not introduce visible characters."
            ),
            "dialogue_events": dialogue_events,
        }

    def _repair_shot_character_bindings(
        self,
        *,
        mode: str,
        scene: dict,
        shots: list[dict],
        characters: list[dict],
        binding_error: ShotCharacterBindingError,
    ) -> list[dict]:
        """One bounded Qwen request to repair unresolved/out-of-scene shot character IDs."""
        scene_id = str(scene.get("scene_id", "") or "").strip()
        payloads = [item for item in (characters or []) if isinstance(item, dict)]
        payload_by_id = {
            EntityResolver.normalize(item.get("character_id")): item
            for item in payloads
            if str(item.get("character_id", "") or "").strip()
        }
        if "character_ids" not in scene:
            raise RuntimeError(
                f"Scene {scene_id or 'unknown'} has no Qwen-authored scene presence map ('character_ids' is missing); shot binding repair cannot proceed."
            )
        allowed_scene_ids: list[str] = []
        for raw_id in (scene.get("character_ids", []) or []):
            item = payload_by_id.get(EntityResolver.normalize(raw_id))
            if isinstance(item, dict):
                cid = str(item.get("character_id", "") or "").strip()
                if cid and cid not in allowed_scene_ids:
                    allowed_scene_ids.append(cid)
        issue_shot_ids = [
            str(issue.get("shot_id", "") or "").strip()
            for issue in (binding_error.issues or [])
            if str(issue.get("shot_id", "") or "").strip()
        ]
        shot_by_id = {
            str(item.get("shot_id", "") or "").strip(): item
            for item in (shots or []) if isinstance(item, dict)
        }
        affected_ids = [sid for sid in issue_shot_ids if sid in shot_by_id] or list(shot_by_id)
        if not affected_ids:
            raise RuntimeError(f"No editable shot IDs available for character-binding repair in scene {scene_id}.")
        current_plan = []
        for shot_id in affected_ids:
            shot = shot_by_id[shot_id]
            current_plan.append({
                "shot_id": shot_id,
                "character_ids": list(shot.get("character_ids", []) or []),
                "action_character_ids": list(shot.get("action_character_ids", []) or []),
                "characters": list(shot.get("characters", []) or []),
                "action": str(shot.get("action", "") or "")[:220],
                "visual_prompt": str(shot.get("visual_prompt", "") or "")[:220],
                "dialogue_speakers": [
                    str(event.get("speaker", "") or "").strip()
                    for event in (shot.get("dialogue_events", []) or [])
                    if isinstance(event, dict) and str(event.get("speaker", "") or "").strip()
                ][:4],
            })
        character_array = {"type": "array", "items": {"type": "string"}}
        if allowed_scene_ids:
            character_array["items"] = {"type": "string", "enum": list(allowed_scene_ids)}
            character_array["maxItems"] = len(allowed_scene_ids)
        else:
            character_array["maxItems"] = 0
        action_character_array = deepcopy(character_array)
        schema = {
            "type": "object",
            "properties": {
                "shots": {
                    "type": "array",
                    "minItems": len(affected_ids),
                    "maxItems": len(affected_ids),
                    "items": {
                        "type": "object",
                        "properties": {
                            "shot_id": {"type": "string", "enum": list(affected_ids)},
                            "character_ids": character_array,
                            "action_character_ids": action_character_array,
                            "action": {"type": "string"},
                            "visual_prompt": {"type": "string"},
                        },
                        "required": ["shot_id", "character_ids", "action_character_ids"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["shots"],
            "additionalProperties": False,
        }
        payload = {
            "scene_id": scene_id,
            "repair_issue": str(binding_error),
            "allowed_scene_character_ids": list(allowed_scene_ids),
            "roster": [
                {"character_id": str(item.get("character_id", "") or "").strip(),
                 "name": str(item.get("name", "") or "").strip()}
                for item in payloads if str(item.get("character_id", "") or "").strip()
            ],
            "current_shots": current_plan,
            "rules": [
                "Return corrected character_ids and action_character_ids for every listed shot_id.",
                "action_character_ids MUST equal character_ids exactly and declare which stable IDs are visually depicted by the shot action.",
                "Use only allowed_scene_character_ids. An empty array is valid only for strictly environment/object detail or remote-audio shots; when empty, action and visual_prompt must contain no character action or presence.",
                "When action is character-bearing, list that character in BOTH character_ids and action_character_ids and keep scene presence.",
                "An audible dialogue speaker is not automatically visible; never infer visible presence from dialogue.",
            ],
        }
        result = self._chat_json(
            "You repair shot-level visible character bindings for MiniMax H3. Return JSON only. "
            "Use only the supplied stable character_id values for the scene. Never invent identities or "
            "infer visual presence from dialogue speakers.",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            minimum_completion=160,
            temperature=0.10,
            top_p=0.70,
            call_name=f"shot_binding_repair:{scene_id}",
            max_completion=900,
            json_mode=True,
            disable_thinking=True,
            response_schema={"type": "json_schema", "json_schema": {"name": "shot_binding_repair", "strict": True, "schema": schema}},
            seed=self._stage_seed(mode, "shot_binding_repair"),
        )
        returned = result.get("shots") if isinstance(result, dict) else None
        if not isinstance(returned, list):
            raise RuntimeError(f"Shot character binding repair returned no shots for scene {scene_id}.")
        patched_by_id: dict[str, dict] = {}
        for entry in returned:
            if not isinstance(entry, dict):
                raise RuntimeError("Shot character binding repair entry is not an object.")
            shot_id = str(entry.get("shot_id", "") or "").strip()
            if shot_id not in affected_ids or shot_id in patched_by_id:
                raise RuntimeError(f"Shot character binding repair returned unknown/duplicate shot_id {shot_id!r}.")
            raw_ids = entry.get("character_ids")
            if not isinstance(raw_ids, list):
                raise RuntimeError(f"Shot character binding repair omitted character_ids for shot {shot_id!r}.")
            cid_list = []
            for cid in raw_ids:
                value = str(cid or "").strip()
                if value not in allowed_scene_ids:
                    raise RuntimeError(
                        f"Shot character binding repair returned character_id {value!r} outside scene {scene_id} presence."
                    )
                if value not in cid_list:
                    cid_list.append(value)
            raw_action_ids = entry.get("action_character_ids")
            if not isinstance(raw_action_ids, list):
                raise RuntimeError(
                    f"Shot character binding repair omitted action_character_ids for shot {shot_id!r}."
                )
            action_id_list = []
            for cid in raw_action_ids:
                value = str(cid or "").strip()
                if value not in allowed_scene_ids:
                    raise RuntimeError(
                        f"Shot character binding repair returned action_character_id {value!r} outside scene {scene_id} presence."
                    )
                if value not in action_id_list:
                    action_id_list.append(value)
            patch = {"character_ids": cid_list, "action_character_ids": action_id_list}
            if "action" in entry:
                patch["action"] = str(entry.get("action", "") or "")
            if "visual_prompt" in entry:
                patch["visual_prompt"] = str(entry.get("visual_prompt", "") or "")
            patched_by_id[shot_id] = patch
        missing = [sid for sid in affected_ids if sid not in patched_by_id]
        if missing:
            raise RuntimeError(f"Shot character binding repair omitted shot_id(s) {missing}.")
        repaired: list[dict] = []
        for shot in shots or []:
            if not isinstance(shot, dict):
                continue
            revised = deepcopy(shot)
            sid = str(revised.get("shot_id", "") or "").strip()
            if sid in patched_by_id:
                patch = patched_by_id[sid]
                revised["character_ids"] = list(patch["character_ids"])
                revised["action_character_ids"] = list(patch["action_character_ids"])
                if "action" in patch:
                    revised["action"] = patch["action"]
                if "visual_prompt" in patch:
                    revised["visual_prompt"] = patch["visual_prompt"]
                revised["characters"] = []
            repaired.append(revised)
        return repaired

    def _repair_scene_camera_composition(
        self,
        *,
        mode: str,
        scene: dict,
        shots: list[dict],
        reason: str,
    ) -> list[dict]:
        """One bounded Qwen request to correct repeated/unsupported shot composition."""
        scene_id = str(scene.get("scene_id", "") or "").strip()
        payload_shots = [item for item in (shots or []) if isinstance(item, dict)]
        shot_ids = [str(item.get("shot_id", "") or "").strip() for item in payload_shots]
        if not payload_shots or any(not shot_id for shot_id in shot_ids) or len(shot_ids) != len(set(shot_ids)):
            raise RuntimeError(f"Camera composition repair requires canonical unique shot IDs for scene {scene_id}.")
        from planner.qwen_director_prompts import CAMERA_MOVEMENT_OPTIONS, CAMERA_SHOT_OPTIONS
        camera_shots = list(CAMERA_SHOT_OPTIONS)
        camera_movements = list(CAMERA_MOVEMENT_OPTIONS)
        payload = {
            "scene_id": scene_id,
            "reason": str(reason or ""),
            "allowed_camera_shots": camera_shots,
            "allowed_camera_movements": camera_movements,
            "rules": [
                "Return corrected camera_shot for every shot_id whose framing is repeated or unsupported.",
                "Use only allowed_camera_shots and allowed_camera_movements.",
                "Preserve shot identities, actions, characters, dialogue and continuity; only change camera composition fields.",
                "Do not append composition instructions; invent no new shots.",
            ],
            "shots": [
                {
                    "shot_id": str(item.get("shot_id", "") or "").strip(),
                    "action": str(item.get("action", "") or "")[:220],
                    "visual_prompt": str(item.get("visual_prompt", "") or "")[:220],
                    "character_ids": list(item.get("character_ids", []) or []),
                    "camera_shot": str(item.get("camera_shot", "") or "").strip(),
                    "camera_movement": str(item.get("camera_movement", "") or "").strip(),
                    "lens_and_depth_of_field": str(item.get("lens_and_depth_of_field", "") or "").strip(),
                }
                for item in payload_shots
            ],
        }
        schema = {
            "type": "object",
            "properties": {
                "shots": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": len(shot_ids),
                    "items": {
                        "type": "object",
                        "properties": {
                            "shot_id": {"type": "string", "enum": shot_ids},
                            "camera_shot": {"type": "string", "enum": camera_shots},
                            "camera_movement": {"type": "string", "enum": camera_movements},
                        },
                        "required": ["shot_id", "camera_shot"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["shots"],
            "additionalProperties": False,
        }
        result = self._chat_json(
            "You correct shot camera composition for MiniMax H3. Return JSON only. "
            "Change only camera_shot/camera_movement for the listed shots; never alter story action, "
            "character bindings, dialogue or continuity.",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            minimum_completion=128,
            temperature=0.10,
            top_p=0.70,
            call_name=f"shot_camera_composition_repair:{scene_id}",
            max_completion=max(420, 180 + 120 * len(payload_shots)),
            json_mode=True,
            disable_thinking=True,
            response_schema={"type": "json_schema", "json_schema": {"name": "shot_camera_composition_repair", "strict": True, "schema": schema}},
            seed=self._stage_seed(mode, "shot_camera_composition_repair"),
        )
        returned = result.get("shots") if isinstance(result, dict) else None
        if not isinstance(returned, list) or not returned:
            raise RuntimeError(f"Shot camera composition repair returned no shots for scene {scene_id}.")
        patches: dict[str, dict] = {}
        for item in returned:
            if not isinstance(item, dict):
                raise RuntimeError("Shot camera composition repair entry is not an object.")
            shot_id = str(item.get("shot_id", "") or "").strip()
            if shot_id not in shot_ids or shot_id in patches:
                raise RuntimeError(f"Shot camera composition repair returned unknown/duplicate shot_id {shot_id!r}.")
            camera_shot = str(item.get("camera_shot", "") or "").strip().lower()
            if camera_shot not in camera_shots:
                raise RuntimeError(
                    f"Shot camera composition repair returned unsupported camera_shot {camera_shot!r} for {shot_id!r}."
                )
            patch = {"camera_shot": camera_shot}
            if "camera_movement" in item:
                movement = str(item.get("camera_movement", "") or "").strip().lower()
                if movement not in camera_movements:
                    raise RuntimeError(
                        f"Shot camera composition repair returned unsupported camera_movement {movement!r} for {shot_id!r}."
                    )
                patch["camera_movement"] = movement
            patches[shot_id] = patch
        if not patches:
            raise RuntimeError(f"Shot camera composition repair returned no camera changes for scene {scene_id}.")
        repaired: list[dict] = []
        for shot in payload_shots:
            revised = deepcopy(shot)
            shot_id = str(revised.get("shot_id", "") or "").strip()
            if shot_id in patches:
                revised.update(patches[shot_id])
            repaired.append(revised)
        return repaired

    def _recover_missing_scene_shots(
        self,
        *,
        mode: str,
        scene: dict,
        existing_shots: list[dict],
        missing_count: int,
        story: str,
        characters: list[dict],
        visual_language: dict,
    ) -> list[dict]:
        """One bounded Qwen request to recover exactly the missing shot slots.

        Completed checkpointed shots are preserved exactly once and are never
        copied to satisfy the scene shot count. Recovery asks Qwen for the
        missing creative shots only and fails closed when valid replacements
        are not returned.
        """
        scene_id = str(scene.get("scene_id", "") or "").strip()
        missing = int(missing_count)
        if not scene_id or missing <= 0:
            raise RuntimeError("Missing-shot recovery requires a scene_id and positive missing_count.")
        existing = [deepcopy(item) for item in (existing_shots or []) if isinstance(item, dict)]
        existing_ids = {str(item.get("shot_id", "") or "").strip() for item in existing}
        base_user = self._shot_director_batch_user(story, characters, [scene], visual_language)
        try:
            payload = json.loads(base_user)
        except (TypeError, json.JSONDecodeError):
            payload = {"scenes": [{"scene_id": scene_id, "description": str(scene.get("description", "") or "")}]}
        payload["missing_shot_recovery"] = {
            "missing_shot_count": missing,
            "existing_completed_shots": [
                {
                    "shot_id": str(item.get("shot_id", "") or "").strip(),
                    "action": str(item.get("action", "") or "")[:220],
                    "visual_prompt": str(item.get("visual_prompt", "") or "")[:220],
                    "character_ids": list(item.get("character_ids", []) or []),
                    "action_character_ids": list(item.get("action_character_ids", []) or []),
                    "camera_shot": str(item.get("camera_shot", "") or "").strip(),
                }
                for item in existing
            ],
        }
        batch_schema = self._shot_batch_json_schema_base(
            scene_count=1,
            dialogue_ids_by_scene={scene_id: []},
        )
        scene_variant = batch_schema["properties"]["scene_shots"]["items"]
        if isinstance(scene_variant, dict) and "oneOf" in scene_variant:
            shot_schema = deepcopy(scene_variant["oneOf"][0]["properties"]["shots"]["items"])
        else:
            shot_schema = deepcopy(scene_variant["properties"]["shots"]["items"])
        recovery_schema = {
            "type": "object",
            "properties": {
                "shots": {
                    "type": "array",
                    "minItems": missing,
                    "maxItems": missing,
                    "items": shot_schema,
                },
            },
            "required": ["shots"],
            "additionalProperties": False,
        }
        system_prompt = (
            "You are recovering missing creative shots for one MiniMax H3 scene. "
            f"Exactly {missing} shot(s) are missing from a {self.SHOTS_PER_SCENE}-shot scene. "
            "Do not duplicate or rewrite any existing completed shot. Preserve their shot IDs and action coverage. "
            "Return exactly the missing shots in the supplied JSON schema. Use only stable character_ids from the scene presence, "
            "set action_character_ids equal to character_ids, and use [] only for strictly character-free environment/object actions. "
            "Keep actions and visual_prompt subjects identical; never depict a character absent from character_ids. "
            "Return compact JSON only."
        )
        result = self._chat_json(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            minimum_completion=320,
            temperature=0.10,
            top_p=0.70,
            call_name=f"shot_batch:{scene_id}",
            max_completion=max(900, 360 + 260 * missing),
            json_mode=True,
            disable_thinking=True,
            response_schema=recovery_schema,
            seed=self._stage_seed(mode, "shot_missing_recovery"),
        )
        raw_shots = None
        if isinstance(result, dict):
            if isinstance(result.get("shots"), list):
                raw_shots = list(result["shots"])
            elif isinstance(result.get("scene_shots"), list):
                for entry in result["scene_shots"]:
                    if isinstance(entry, dict) and str(entry.get("scene_id", "") or "").strip() == scene_id:
                        if isinstance(entry.get("shots"), list):
                            raw_shots = list(entry["shots"])
                        break
        if not isinstance(raw_shots, list) or not raw_shots:
            raise RuntimeError(f"Missing-shot recovery returned no shots for scene {scene_id}.")

        def _signature(shot: dict) -> tuple:
            return (
                str(shot.get("action", "") or "").strip().casefold(),
                str(shot.get("visual_prompt", "") or "").strip().casefold(),
                tuple(str(v) for v in (shot.get("character_ids", []) or [])),
            )
        existing_signatures = {_signature(item) for item in existing}
        recovered: list[dict] = []
        used_ids = set(existing_ids)
        for raw in raw_shots:
            if not isinstance(raw, dict):
                continue
            if len(recovered) >= missing:
                break
            candidate = deepcopy(raw)
            signature = _signature(candidate)
            action_text = str(candidate.get("action", "") or "").strip()
            visual_text = str(candidate.get("visual_prompt", "") or "").strip()
            if action_text and visual_text and signature in existing_signatures:
                # Exact duplicate of a completed shot is never used to fill a slot.
                continue
            candidate["scene_id"] = scene_id
            candidate_id = str(candidate.get("shot_id", "") or "").strip()
            if not candidate_id or candidate_id in used_ids:
                next_index = len(existing) + len(recovered) + 1
                while f"{scene_id}_shot_{next_index:03d}" in used_ids:
                    next_index += 1
                candidate_id = f"{scene_id}_shot_{next_index:03d}"
            candidate["shot_id"] = candidate_id
            used_ids.add(candidate_id)
            candidate.setdefault("dialogue_events", [])
            recovered.append(candidate)
        if len(recovered) != missing:
            raise RuntimeError(
                f"Missing-shot recovery for scene {scene_id} needed {missing} unique shots; "
                f"got {len(recovered)} valid replacement(s)."
            )
        return recovered

    def _run_shot_pipeline(
        self,
        *,
        mode: str,
        user_input: str,
        base_plan: dict,
        story: str,
        characters: list[dict],
        character_names: set[str],
        scenes: list[dict],
        visual_language: dict,
        director_plan: dict,
        prior_shots: list[dict],
        checkpoint_store,
        checkpoint_session_id: str | None,
    ) -> list[dict]:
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
        repaired_binding_scenes: set[str] = set()
        repaired_dialogue_scenes: set[str] = set()
        repaired_camera_scenes: set[str] = set()
        resumed_scene_ids: set[str] = set()
        degraded_missing_scene_errors: dict[str, str] = {}
        python_fallback_shot_count = 0
        source_dialogue_by_scene: dict[str, list[dict]] = {}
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

                if existing_scene_shots:
                    resumed_scene_ids.add(scene_id)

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
                        batch_dialogue_index = self._shot_batch_dialogue_index(
                            batch_user
                        )
                        for source_scene_id, source_entries in batch_dialogue_index.items():
                            source_dialogue_by_scene[source_scene_id] = [
                                {"dialogue_id": dialogue_id, **dict(entry)}
                                for dialogue_id, entry in source_entries.items()
                                if isinstance(entry, dict)
                            ]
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

                            try:
                                referenced_shots = self._expand_shot_batch_dialogue_references(
                                    batch_map.get(target_id, []),
                                    batch_dialogue_index.get(target_id, {}),
                                )
                            except ShotDialogueAssignmentError as dialogue_error:
                                if target_id in repaired_dialogue_scenes:
                                    raise RuntimeError(
                                        f"Dialogue assignment repair failed closed for scene {target_id}: {dialogue_error}"
                                    ) from dialogue_error
                                repaired_dialogue_scenes.add(target_id)
                                self._record_recovery(
                                    "dialogue_assignment_repair_requested",
                                    f"scene={target_id} issue={dialogue_error}",
                                )
                                repaired_dialogue_shots = self._repair_scene_dialogue_assignments(
                                    mode=mode,
                                    scene=target_scene,
                                    shots=batch_map.get(target_id, []),
                                    source_entries=source_dialogue_by_scene.get(target_id, []),
                                    reason=str(dialogue_error),
                                )
                                try:
                                    referenced_shots = self._expand_shot_batch_dialogue_references(
                                        repaired_dialogue_shots,
                                        batch_dialogue_index.get(target_id, {}),
                                    )
                                except ShotDialogueAssignmentError as second_error:
                                    raise RuntimeError(
                                        f"Dialogue assignment repair remained invalid for scene {target_id}: {second_error}"
                                    ) from second_error
                            try:
                                candidate = self._sanitize_shots(
                                    referenced_shots,
                                    target_scene,
                                    character_names,
                                    character_payloads=characters,
                                )
                            except ShotCharacterBindingError as binding_error:
                                if target_id in repaired_binding_scenes:
                                    raise RuntimeError(
                                        f"Shot character binding repair failed closed for scene {target_id}: {binding_error}"
                                    ) from binding_error
                                repaired_binding_scenes.add(target_id)
                                self._record_recovery(
                                    "shot_character_binding_repair_requested",
                                    f"scene={target_id} issue={binding_error}",
                                )
                                repaired_shots = self._repair_shot_character_bindings(
                                    mode=mode,
                                    scene=target_scene,
                                    shots=referenced_shots,
                                    characters=characters,
                                    binding_error=binding_error,
                                )
                                try:
                                    candidate = self._sanitize_shots(
                                        repaired_shots,
                                        target_scene,
                                        character_names,
                                        character_payloads=characters,
                                    )
                                except ShotCharacterBindingError as second_error:
                                    raise RuntimeError(
                                        f"Shot character binding repair remained invalid for scene {target_id}: {second_error}"
                                    ) from second_error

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

                    # Completed checkpointed shots are already present exactly once
                    # in generated_by_scene. Never duplicate one to satisfy the count;
                    # missing slots are requested from Qwen in the recovery pass below.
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

        # Bounded Qwen recovery for any scene that still has fewer than the
        # required creative shots (including partial checkpoint resumes).
        # Completed checkpointed shots are preserved exactly once; Python never
        # duplicates or invents creative camera coverage here.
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
                missing_count = self.SHOTS_PER_SCENE - len(current)
                try:
                    recovered = self._recover_missing_scene_shots(
                        mode=mode,
                        scene=scene,
                        existing_shots=current,
                        missing_count=missing_count,
                        story=story,
                        characters=characters,
                        visual_language=visual_language,
                    )
                    current.extend(recovered)
                    self._record_recovery(
                        "scene_missing_shots_recovered_by_qwen",
                        f"scene={sid} missing={missing_count} recovered={len(recovered)}",
                    )
                except Exception as recovery_error:
                    if sid in resumed_scene_ids:
                        raise RuntimeError(
                            f"Partial-shot checkpoint recovery failed closed for scene {sid}: {recovery_error}"
                        ) from recovery_error
                    degraded_missing_scene_errors[sid] = (
                        f"{type(recovery_error).__name__}: {recovery_error}"
                    )
                    self._record_recovery(
                        "scene_missing_shot_recovery_failed",
                        f"scene={sid} missing={missing_count} error={recovery_error}",
                    )

            # Final safety gate: deterministic fallback shots must traverse
            # the same sanitizer as Qwen-generated shots before compilation.
            # This prevents missing cinematography fields from reaching the
            # strict CinematicCompiler validator.
            try:
                current = self._sanitize_shots(
                    current,
                    scene,
                    character_names,
                    character_payloads=characters,
                )[: self.SHOTS_PER_SCENE]
            except ShotCharacterBindingError as binding_error:
                if sid in repaired_binding_scenes:
                    raise RuntimeError(
                        f"Shot character binding repair failed closed for scene {sid}: {binding_error}"
                    ) from binding_error
                repaired_binding_scenes.add(sid)
                self._record_recovery(
                    "shot_character_binding_repair_requested",
                    f"scene={sid} issue={binding_error}",
                )
                repaired_current = self._repair_shot_character_bindings(
                    mode=mode,
                    scene=scene,
                    shots=current,
                    characters=characters,
                    binding_error=binding_error,
                )
                try:
                    current = self._sanitize_shots(
                        repaired_current,
                        scene,
                        character_names,
                        character_payloads=characters,
                    )[: self.SHOTS_PER_SCENE]
                except ShotCharacterBindingError as second_error:
                    raise RuntimeError(
                        f"Shot character binding repair remained invalid for scene {sid}: {second_error}"
                    ) from second_error

            if len(current) < self.SHOTS_PER_SCENE:
                # Emergency environment-only fallback when bounded Qwen recovery
                # was unavailable. This is explicitly degraded coverage, never
                # reported as fully Qwen-authored production.
                while len(current) < self.SHOTS_PER_SCENE:
                    fallback_index = len(current)
                    candidate = self._build_grounded_fallback_shot(
                        scene=scene,
                        sid=sid,
                        scene_text="",
                        action="",
                        fallback_index=fallback_index,
                        assigned_dialogue=[],
                    )
                    sanitized = self._sanitize_shots([candidate], scene, character_names, character_payloads=characters)
                    if not sanitized:
                        break
                    current.append(sanitized[0])
                    python_fallback_shot_count += 1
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

            # Qwen owns creative camera composition. Python validates the framing
            # contract and reports affected shot IDs; it never silently chooses new
            # framings or appends composition notes. A duplicate framing triggers one
            # bounded Qwen correction and then fails closed if still invalid.
            if len(current) != self.SHOTS_PER_SCENE:
                raise RuntimeError(
                    f"Cinematic coverage contract failed for {sid}: expected {self.SHOTS_PER_SCENE} shots, got {len(current)}."
                )
            current, camera_adjustments = ensure_cinematic_coverage(current, sid)
            framing_errors = [
                issue for issue in validate_cinematic_coverage(current, sid)
                if "distinct framing" in issue
            ]
            if framing_errors or any("Qwen correction required" in issue for issue in camera_adjustments):
                if sid in repaired_camera_scenes:
                    raise RuntimeError(
                        "Cinematic coverage contract failed after one bounded Qwen camera repair for "
                        f"scene {sid}: " + "; ".join(framing_errors or camera_adjustments)
                    )
                repaired_camera_scenes.add(sid)
                self._record_recovery(
                    "shot_camera_composition_repair_requested",
                    f"scene={sid} issues={'; '.join(camera_adjustments or framing_errors)[:400]}",
                )
                current = self._repair_scene_camera_composition(
                    mode=mode,
                    scene=scene,
                    shots=current,
                    reason="; ".join(camera_adjustments or framing_errors),
                )
                current, remaining_adjustments = ensure_cinematic_coverage(current, sid)
                framing_errors = [
                    issue for issue in validate_cinematic_coverage(current, sid)
                    if "distinct framing" in issue
                ]
                if framing_errors or any("Qwen correction required" in issue for issue in remaining_adjustments):
                    raise RuntimeError(
                        "Cinematic coverage contract failed after bounded Qwen camera repair for "
                        f"scene {sid}: " + "; ".join(framing_errors or remaining_adjustments)
                    )
            for issue in camera_adjustments:
                self._record_recovery("cinematic_coverage_warning", issue)
            for issue in validate_cinematic_coverage(current, sid):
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
        # The pass is exact-identity aware (stable character_id, canonical name or
        # explicit Qwen alias only); no partial-name alias is ever inferred.
        # Speaker changes are never allowed to inherit continuation.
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

        # Validate that every Qwen-assigned source dialogue ID is present exactly once
        # per scene; a structurally incomplete assignment is corrected only by one
        # bounded Qwen assignment repair, never by Python redistribution.
        shots_by_scene_for_dialogue: dict[str, list[dict]] = {}
        for shot in all_shots:
            if isinstance(shot, dict):
                shots_by_scene_for_dialogue.setdefault(
                    str(shot.get("scene_id", "") or "").strip(), []
                ).append(shot)
        for scene in scenes:
            sid = str(scene.get("scene_id", "") or "").strip()
            source_entries = source_dialogue_by_scene.get(sid) or []
            if not source_entries:
                continue
            scene_shots = shots_by_scene_for_dialogue.get(sid, [])
            source_ids = [
                str(entry.get("dialogue_id", "") or "").strip()
                for entry in source_entries if isinstance(entry, dict)
            ]
            observed_ids = [
                str(event.get("source_dialogue_id", "") or "").strip()
                for shot in scene_shots if isinstance(shot, dict)
                for event in (shot.get("dialogue_events", []) or [])
                if isinstance(event, dict) and str(event.get("source_dialogue_id", "") or "").strip()
            ]
            if sorted(observed_ids) != sorted(source_ids):
                if sid in repaired_dialogue_scenes:
                    raise RuntimeError(
                        f"Dialogue assignment remains incomplete for scene {sid} after bounded repair."
                    )
                repaired_dialogue_scenes.add(sid)
                self._record_recovery(
                    "dialogue_assignment_repair_requested",
                    f"scene={sid} issue=missing_or_duplicate_source_dialogue_ids",
                )
                repaired_raw = self._repair_scene_dialogue_assignments(
                    mode=mode,
                    scene=scene,
                    shots=scene_shots,
                    source_entries=source_entries,
                    reason="Every Qwen source dialogue_id must be assigned exactly once to a shot.",
                )
                local_index = {
                    str(entry.get("dialogue_id", "") or "").strip(): {
                        "speaker": str(entry.get("speaker", "") or "").strip(),
                        "speaker_id": str(entry.get("speaker_id", "") or "").strip(),
                        "text": str(entry.get("text", "") or "").strip(),
                        "delivery": str(entry.get("delivery", "in_person") or "in_person").strip(),
                    }
                    for entry in source_entries
                    if isinstance(entry, dict)
                }
                expanded = self._expand_shot_batch_dialogue_references(repaired_raw, local_index)
                by_id = {str(item.get("shot_id", "") or "").strip(): item for item in expanded if isinstance(item, dict)}
                for item in scene_shots:
                    replacement = by_id.get(str(item.get("shot_id", "") or "").strip())
                    if replacement is not None:
                        item["dialogue_events"] = list(replacement.get("dialogue_events", []) or [])
                        self._refresh_dialogue_summary(item)

        # Enforce the same H3 dialogue feasibility contract used downstream by
        # DialogueTimeline before the creative plan leaves the Director. Python never
        # repartitions or splits Qwen-assigned dialogue; a timing failure requests one
        # bounded Qwen assignment repair and then fails closed if still infeasible.
        self._normalize_dialogue_h3_feasibility(
            scenes,
            all_shots,
            characters,
            source_dialogue_by_scene=source_dialogue_by_scene,
        )

        self._validate_dialogue_speaker_contract(
            all_shots,
            characters,
        )

        all_shots = CinematicCompiler(
            character_names=character_names,
            characters=characters,
        ).compile_all(
            scenes,
            all_shots,
        )

        fallback_shot_count = int(python_fallback_shot_count)
        degraded = bool(fallback_shot_count or degraded_missing_scene_errors)
        coverage_info = {
            "total_shots": len(all_shots),
            "qwen_generated_shots": max(0, len(all_shots) - fallback_shot_count),
            "fallback_environment_shots": fallback_shot_count,
            "missing_recovery_failed_scenes": sorted(degraded_missing_scene_errors),
            "complete": not degraded,
            "degraded": degraded,
            "status": "degraded" if degraded else "complete",
        }
        director_plan["_creative_shot_coverage"] = dict(coverage_info)
        director_plan["_production_degraded"] = degraded
        print(
            "[DIRECTOR] creative shot coverage: "
            f"{coverage_info['qwen_generated_shots']}/{len(all_shots)} Qwen-generated "
            f"status={coverage_info['status']}",
            flush=True,
        )
        if fallback_shot_count:
            self._record_recovery(
                "shot_fallback_templates_used",
                f"count={fallback_shot_count} degraded={degraded}",
            )
        if degraded_missing_scene_errors:
            self._record_recovery(
                "creative_shot_coverage_degraded",
                f"scenes={sorted(degraded_missing_scene_errors)}",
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
            scenes,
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

        return all_shots
