from __future__ import annotations
from planner.text_ops import (
    collapse_ws, ends_cleanly, find_scene_markers, split_char_runs, strip_markdown_emphasis,
    split_paragraph_parts, split_paragraphs, split_sentence_terminators, strip_emoji_pictographs,
    strip_orphan_space_before_period, word_count,
)

import json
from copy import deepcopy

from pipeline.production_checkpoint import ProductionCheckpoint

from planner.entity_resolver import EntityResolver

from planner.config import (
    AI_STORY_MODE,
    EXPAND_USER_STORY_MODE,
    PRESERVE_USER_STORY_MODE,
    DIRECTOR_STORY_SCENES,
    STORY_ACCEPT_MIN_WORDS,
    STORY_SCENE_HARD_FLOOR_WORDS,
)
from planner.legacy.qwen_director_prompts import (
    DEFAULT_CAMERA_MOVEMENT,
    DEFAULT_CAMERA_SHOT,
    normalize_camera_movement,
    normalize_camera_shot,
)


# ---------------------------------------------------------------------------
# Spoken-dialogue contract
# ---------------------------------------------------------------------------
# Dialogue semantics come from the existing single Qwen character/entity pass.
# This module contains no speech-verb, machine-word, UI-word, or story-domain
# vocabulary list. Deterministic code only reconciles Qwen's semantic spans to
# the final canonical character roster.

class ShotCharacterBindingError(RuntimeError):
    """Unresolved or out-of-scene shot character bindings that require bounded Qwen repair."""

    def __init__(self, message: str, *, scene_id: str = "", issues: list[dict] | None = None):
        super().__init__(message)
        self.scene_id = str(scene_id or "")
        self.issues = list(issues or [])


class QwenDirectorSanitizeMixin:
    def _valid_character_name(
        self,
        name: str,
        *,
        identity_type: str = "named_character",
    ) -> bool:
        """Validate only that a Qwen-authored identity name is structurally usable."""
        value = str(name or "").strip()
        if not value:
            return False
        if not any(ch.isalnum() for ch in value):
            return False
        if any(ch in value for ch in (":", ";", "|", "{", "}", "[", "]")):
            return False
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            return False
        return True

    @staticmethod
    def _coerce_mapping(
        value,
    ) -> dict:
        """Safely normalize a model field that should be a JSON object."""
        if isinstance(value, dict):
            return dict(value)

        if isinstance(value, str):
            text = value.strip()
            if text.startswith("{") and text.endswith("}"):
                try:
                    parsed = json.loads(text)
                except (TypeError, ValueError, json.JSONDecodeError):
                    return {}
                if isinstance(parsed, dict):
                    return parsed

        return {}

    @staticmethod
    def _coerce_list(
        value,
    ) -> list:
        """Safely normalize a model field that should be a JSON array."""
        if value is None:
            return []

        if isinstance(value, list):
            return list(value)

        if isinstance(value, tuple):
            return list(value)

        if isinstance(value, set):
            return list(value)

        if isinstance(value, str):
            text = value.strip()
            if text.startswith("[") and text.endswith("]"):
                try:
                    parsed = json.loads(text)
                except (TypeError, ValueError, json.JSONDecodeError):
                    return []
                return list(parsed) if isinstance(parsed, list) else []
            return [text] if text else []

        return []

    def _sanitize_characters(
        self,
        characters,
    ) -> list[dict]:

        result: list[dict] = []
        seen: set[str] = set()
        seen_ids: set[str] = set()

        for value in (
            characters or []
        ):

            if not isinstance(
                value,
                dict,
            ):
                continue

            name = str(
                value.get(
                    "name",
                    "",
                )
                or ""
            ).strip()

            profile = self._coerce_mapping(value.get("identity_profile", {}))
            identity_type = str(
                value.get("identity_type", profile.get("identity_type", "named_character"))
                or "named_character"
            ).strip().lower()

            if not self._valid_character_name(
                name,
                identity_type=identity_type,
            ):
                raise RuntimeError(f"Qwen character name {name!r} is structurally invalid.")

            key = EntityResolver.normalize(name)

            if key in seen:
                raise RuntimeError(f"Duplicate Qwen canonical character name {name!r} in character roster.")
            seen.add(key)

            character_id = str(
                value.get(
                    "character_id",
                    "",
                )
                or ""
            ).strip()
            if not character_id:
                raise RuntimeError(
                    f"Qwen character {name!r} is missing its required stable character_id."
                )
            if character_id in seen_ids:
                raise RuntimeError(f"Duplicate Qwen character_id {character_id!r} in character roster.")
            seen_ids.add(character_id)

            relationship_to = str(
                value.get("relationship_to", profile.get("relationship_to", "")) or ""
            ).strip() or None
            relationship = str(
                value.get("relationship", profile.get("relationship", "")) or ""
            ).strip() or None
            aliases_raw = value.get(
                "semantic_aliases",
                value.get("aliases", profile.get("semantic_aliases", [])),
            )
            aliases: list[str] = []
            seen_aliases: set[str] = set()
            for alias in self._coerce_list(aliases_raw):
                text = str(alias).strip()
                alias_key = text.casefold()
                if not text or alias_key in seen_aliases:
                    continue
                seen_aliases.add(alias_key)
                aliases.append(text)

            normalized_profile = dict(profile)
            normalized_profile.update({
                "name": name,
                "semantic_aliases": aliases,
                "identity_type": identity_type,
                "relationship_to": relationship_to,
                "relationship": relationship,
            })

            payload = dict(value)
            payload.update(
                {
                    "character_id":
                        character_id,

                    "name":
                        name,

                    "role":
                        str(
                            value.get(
                                "role",
                                "story character",
                            )
                            or "story character"
                        ),

                    "description":
                        str(
                            value.get(
                                "description",
                                "",
                            )
                            or ""
                        ),

                    "personality":
                        str(
                            value.get(
                                "personality",
                                "",
                            )
                            or ""
                        ),

                    "appearance":
                        self._coerce_mapping(
                            value.get(
                                "appearance",
                                {},
                            )
                        ),

                    "clothing":
                        self._coerce_mapping(
                            value.get(
                                "clothing",
                                {},
                            )
                        ),

                    "distinctive_features":
                        self._coerce_list(
                            value.get(
                                "distinctive_features",
                                [],
                            )
                        ),

                    "character_state":
                        self._coerce_mapping(
                            value.get(
                                "character_state",
                                {},
                            )
                        ),

                    "continuity_rules":
                        self._coerce_list(
                            value.get(
                                "continuity_rules",
                                [],
                            )
                        ),
                    "semantic_aliases": list(aliases),
                    "aliases": list(aliases),
                    "identity_type": identity_type,
                    "relationship_to": relationship_to,
                    "relationship": relationship,
                    "kind": str(value.get("kind", "") or "").strip(),
                    "embodiment": str(value.get("embodiment", "uncertain") or "uncertain"),
                    "fate_status": str(value.get("fate_status", "unknown") or "unknown"),
                    "death_scene": value.get("death_scene"),
                    "on_screen_scenes": self._coerce_list(value.get("on_screen_scenes", [])),
                    "appearances": self._coerce_list(value.get("appearances", [])),
                    "identity_profile": normalized_profile,
                }
            )
            result.append(payload)

        return result

    @staticmethod
    def _clean_list(
        value,
        limit: int | None = None,
    ) -> list[str]:
        if value is None:
            return []

        if isinstance(
            value,
            str,
        ):
            items = [
                item.strip()
                for item in split_char_runs(value, "\n,;")
                if item.strip()
            ]
        elif isinstance(
            value,
            (list, tuple, set),
        ):
            items = [
                str(item).strip()
                for item in value
                if str(item).strip()
            ]
        else:
            items = [
                str(value).strip()
            ] if str(value).strip() else []

        result: list[str] = []
        seen: set[str] = set()

        for item in items:
            key = item.lower()

            if key in seen:
                continue

            seen.add(key)
            result.append(item)

            if (
                limit is not None
                and len(result) >= limit
            ):
                break

        return result

    @staticmethod
    def _character_alias_map(
        characters,
    ) -> dict[str, str]:
        """Resolve safe, unambiguous aliases to canonical roster display names.

        Accepts either Qwen character payloads (preferred; semantic aliases and
        display spelling are authoritative) or a legacy set/list of names.
        """
        items = list(characters or [])
        if any(isinstance(item, dict) or hasattr(item, "to_dict") for item in items):
            return EntityResolver.character_display_alias_map(items)

        names = sorted({
            str(name or "").strip()
            for name in items
            if str(name or "").strip()
        })
        display_by_norm = {
            EntityResolver.normalize(name): name
            for name in names
        }
        return dict(display_by_norm)

    def _sanitize_scenes(
        self,
        scenes,
        character_names,
    ) -> list[dict]:

        result: list[dict] = []
        alias_map = self._character_alias_map(character_names)
        roster = character_names if not isinstance(character_names, (set, frozenset)) else character_names

        for index, value in enumerate(
            scenes or [],
            start=1,
        ):

            if not isinstance(
                value,
                dict,
            ):
                continue

            description = str(
                value.get(
                    "description",
                    "",
                )
                or ""
            ).strip()

            if not description:

                description = str(
                    value.get(
                        "scene_objective",
                        "",
                    )
                    or ""
                ).strip()

            if not description:
                continue

            selected: list[str] = []
            selected_ids: list[str] = []
            seen_selected: set[str] = set()
            unresolved_scene_characters = []
            payload_roster = [item for item in (roster or []) if isinstance(item, dict)]
            payload_by_id = {
                EntityResolver.normalize(item.get("character_id")): item
                for item in payload_roster
                if str(item.get("character_id", "") or "").strip()
            }
            if payload_roster and "character_ids" not in value and not value.get("characters"):
                raise RuntimeError(
                    f"Scene {index} is missing its Qwen-authored character_ids presence field; "
                    "missing presence metadata is not the same as an explicitly empty scene."
                )
            raw_ids = self._coerce_list(value.get("character_ids", []))
            if payload_roster:
                # Live Qwen path: stable character_id is the only identity source.
                for cid in raw_ids:
                    resolved_item = payload_by_id.get(EntityResolver.normalize(cid))
                    if not isinstance(resolved_item, dict):
                        unresolved_scene_characters.append(str(cid))
                        continue
                    resolved = str(resolved_item.get("name", "") or "").strip()
                    resolved_id = str(resolved_item.get("character_id", "") or "").strip()
                    if not resolved or not resolved_id:
                        unresolved_scene_characters.append(str(cid))
                        continue
                    key = EntityResolver.normalize(resolved_id)
                    if key in seen_selected:
                        continue
                    seen_selected.add(key)
                    selected.append(resolved)
                    selected_ids.append(resolved_id)
                selected_names = {EntityResolver.normalize(name) for name in selected}
                for name in self._coerce_list(value.get("characters", [])):
                    key = EntityResolver.normalize(name)
                    if key and key in selected_names:
                        continue
                    unresolved_scene_characters.append(str(name))
            else:
                # Legacy non-Qwen roster path: display names only, never synthesized IDs.
                for name in self._coerce_list(value.get("characters", [])):
                    resolved = EntityResolver.resolve_character_name(
                        name,
                        roster,
                        alias_map=alias_map,
                    )
                    if not resolved:
                        unresolved_scene_characters.append(str(name))
                        continue
                    key = EntityResolver.normalize(resolved)
                    if key in seen_selected:
                        continue
                    seen_selected.add(key)
                    selected.append(resolved)
                for cid in raw_ids:
                    if not str(cid).strip():
                        continue
                    unresolved_scene_characters.append(str(cid))
            if unresolved_scene_characters:
                raise RuntimeError(
                    f"Scene {index} contains unresolved character reference(s): {', '.join(unresolved_scene_characters)}."
                )

            scene_id = str(
                value.get(
                    "scene_id",
                    f"scene_{index:03d}",
                )
                or f"scene_{index:03d}"
            ).strip()

            title = str(
                value.get(
                    "title",
                    "",
                )
                or ""
            ).strip()

            if not title:

                title = (
                    str(
                        value.get(
                            "location",
                            "",
                        )
                        or ""
                    ).strip()
                    or f"Scene {index}"
                )

            payload = dict(value)
            payload.update(
                {
                    "scene_id": scene_id,
                    "title": title,
                    "order": len(result) + 1,
                    "location": str(value.get("location", "") or ""),
                    "time_of_day": str(value.get("time_of_day", "") or ""),
                    "weather": str(value.get("weather", "") or ""),
                    "atmosphere": str(value.get("atmosphere", "") or ""),
                    "description": description,
                    "mood": str(value.get("mood", "") or ""),
                    "lighting": str(value.get("lighting", "") or ""),
                    "color_temperature": str(value.get("color_temperature", "") or ""),
                    "environment_details": self._clean_list(value.get("environment_details", [])),
                    "key_props": self._clean_list(value.get("key_props", [])),
                    "scene_objective": str(value.get("scene_objective", "") or ""),
                    "characters": selected,
                    "character_ids": selected_ids,
                    "dramatic_purpose": str(value.get("dramatic_purpose", "") or "").strip(),
                    "story_summary": str(value.get("story_summary", description) or description),
                    "continuity_notes": str(value.get("continuity_notes", "") or ""),
                    "shot_ids": self._clean_list(value.get("shot_ids", [])),
                }
            )
            result.append(payload)

        # Normalize duplicate scene IDs deterministically. Never silently allow
        # two scenes to share a checkpoint address. Fresh plans may be repaired;
        # resume plans are returned before this path so their stored IDs remain stable.
        used_ids: set[str] = set()
        for scene in result:
            base_id = str(scene.get("scene_id", "") or "").strip() or "scene"
            candidate = base_id
            suffix = 2
            while candidate.lower() in used_ids:
                candidate = f"{base_id}_{suffix}"
                suffix += 1
            scene["scene_id"] = candidate
            used_ids.add(candidate.lower())

        # Budget enforcement intentionally happens after sanitization.
        return result

    @staticmethod
    def _normalize_batch_shot_response(
        response: dict,
    ) -> dict[str, list[dict]]:
        if not isinstance(response, dict):
            return {}

        if (
            str(response.get("scene_id", "") or "").strip()
            and isinstance(response.get("shots"), list)
        ):
            entries = [response]
        else:
            entries = (
                response.get("scene_shots")
                or response.get("shots")
                or response.get("items")
                or response.get("scene_shot")
            )

        if entries is None:
            return {}

        if isinstance(entries, dict):
            entries = [
                {"scene_id": str(key), "shots": value}
                for key, value in entries.items()
                if isinstance(value, list)
            ]

        if not isinstance(entries, list):
            return {}

        result: dict[str, list[dict]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            scene_id = str(entry.get("scene_id", "") or "").strip()
            shots = entry.get("shots")
            if scene_id and isinstance(shots, list):
                normalized_shots = []
                for shot_index, item in enumerate(shots, start=1):
                    if not isinstance(item, dict):
                        continue
                    candidate = dict(item)
                    # These identifiers are fully determined by the parent scene
                    # and array order. Do not spend generated tokens on them.
                    if not str(candidate.get("scene_id", "") or "").strip():
                        candidate["scene_id"] = scene_id
                    if not str(candidate.get("shot_id", "") or "").strip():
                        candidate["shot_id"] = f"{scene_id}_shot_{shot_index:03d}"
                    normalized_shots.append(candidate)

                # In the current compact contract, each scene owns one keyed assignment
                # per source utterance. JSON object keys cannot duplicate, so a line cannot
                # accidentally be assigned to three shots. Expand the 1-based shot number
                # into the legacy compact-ID event shape consumed by the existing validator.
                assignments = entry.get("dialogue_assignments", {})
                if isinstance(assignments, dict):
                    for raw_dialogue_id, raw_shot_number in assignments.items():
                        dialogue_id = str(raw_dialogue_id or "").strip()
                        if not dialogue_id or raw_shot_number is None:
                            continue
                        if isinstance(raw_shot_number, bool):
                            continue
                        try:
                            shot_number = int(raw_shot_number)
                        except (TypeError, ValueError):
                            continue
                        if str(raw_shot_number).strip() != str(shot_number):
                            continue
                        if not 1 <= shot_number <= len(normalized_shots):
                            continue
                        target = normalized_shots[shot_number - 1]
                        events = target.get("dialogue_events", [])
                        if not isinstance(events, list):
                            events = []
                        events.append({"source_dialogue_id": dialogue_id})
                        target["dialogue_events"] = events

                result[scene_id] = normalized_shots
                continue
            if isinstance(shots, list):
                for shot_index, item in enumerate(shots, start=1):
                    if not isinstance(item, dict):
                        continue
                    candidate = dict(item)
                    sid = str(candidate.get("scene_id", "") or "").strip()
                    if sid and not str(candidate.get("shot_id", "") or "").strip():
                        candidate["shot_id"] = f"{sid}_shot_{shot_index:03d}"
                    if sid:
                        result.setdefault(sid, []).append(candidate)
        return result

    @staticmethod
    def _normalize_batch_scene_metadata_response(response: dict) -> dict[str, dict]:
        """Return Qwen's per-scene semantic metadata without mixing it into shots."""
        if not isinstance(response, dict):
            return {}
        entries = response.get("scene_shots", [])
        if isinstance(entries, dict):
            entries = [dict(value, scene_id=key) for key, value in entries.items() if isinstance(value, dict)]
        if not isinstance(entries, list):
            return {}
        result: dict[str, dict] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            scene_id = str(entry.get("scene_id", "") or "").strip()
            metadata = entry.get("scene_metadata")
            if scene_id and isinstance(metadata, dict):
                result[scene_id] = dict(metadata)
        return result

    def _sanitize_shots(
        self,
        shots,
        scene: dict,
        character_names,
        character_payloads=None,
    ) -> list[dict]:

        scene_id = str(
            scene.get(
                "scene_id",
                "",
            )
            or ""
        ).strip()
        alias_map = (
            EntityResolver.character_display_alias_map(character_payloads)
            if character_payloads
            else self._character_alias_map(character_names)
        )

        result: list[dict] = []
        binding_error_records: list[dict] = []
        binding_error_messages: list[str] = []

        for value in (
            shots
            or []
        ):

            if not isinstance(
                value,
                dict,
            ):
                continue

            candidate = dict(
                value
            )

            candidate_scene_id = str(
                candidate.get(
                    "scene_id",
                    scene_id,
                )
                or scene_id
            ).strip()

            if candidate_scene_id != scene_id:
                continue

            candidate[
                "scene_id"
            ] = scene_id

            # Restore compact-response fields from their authoritative source
            # only when Qwen did not provide an explicit value. Never overwrite a
            # Qwen-authored creative field.
            scene_lighting = (
                str(scene.get("lighting", "") or "").strip()
                or "soft natural light"
            )
            scene_color = (
                str(scene.get("color_temperature", "") or "").strip()
                or "neutral"
            )
            scene_mood = str(scene.get("mood", "") or "").strip() or "cinematic"
            scene_location = str(scene.get("location", "") or "").strip()

            raw_location = str(candidate.get("location", "") or "").strip()
            if not raw_location:
                candidate["location"] = scene_location or "unspecified location"

            defaults = {
                "camera_shot": DEFAULT_CAMERA_SHOT,
                "camera_movement": DEFAULT_CAMERA_MOVEMENT,
                "lens_and_depth_of_field": "normal lens, moderate depth of field",
                "composition_notes": "Clear subject separation with readable spatial depth.",
                "lighting": scene_lighting,
                "color_temperature": scene_color,
                "mood": scene_mood,
            }

            for field, fallback in defaults.items():
                if not str(candidate.get(field, "") or "").strip():
                    candidate[field] = fallback

            # Camera framing/movement are closed production vocabularies consumed by the
            # downstream H3 compiler. Normalize clear aliases and fail closed on unknown
            # labels; this is a mechanical production contract, not story semantics.
            for _field, _normalizer in (
                ("camera_shot", normalize_camera_shot),
                ("camera_movement", normalize_camera_movement),
            ):
                _value, _status = _normalizer(str(candidate.get(_field, "") or "").strip())
                candidate[_field] = _value

            # Character binding requires Qwen-authored stable character_ids in the live
            # payload path. Python never converts display names or aliases into IDs.
            selected_characters: list[str] = []
            selected_character_ids: list[str] = []
            seen_characters: set[str] = set()
            payload_roster = [item for item in (character_payloads or []) if isinstance(item, dict)]
            payload_by_id = {
                EntityResolver.normalize(item.get("character_id")): item
                for item in payload_roster
                if str(item.get("character_id", "") or "").strip()
            }
            unresolved_characters = []
            raw_ids = candidate.get("character_ids", [])
            if isinstance(raw_ids, str):
                raw_ids = [raw_ids]
            if not isinstance(raw_ids, (list, tuple, set)):
                raw_ids = []
            raw_characters = candidate.get("characters", [])
            if isinstance(raw_characters, str):
                raw_characters = [raw_characters]
            if not isinstance(raw_characters, (list, tuple, set)):
                raw_characters = []
            if payload_roster:
                for cid in raw_ids:
                    resolved_item = payload_by_id.get(EntityResolver.normalize(cid))
                    if not isinstance(resolved_item, dict):
                        unresolved_characters.append(str(cid))
                        continue
                    resolved = str(resolved_item.get("name", "") or "").strip()
                    resolved_id = str(resolved_item.get("character_id", "") or "").strip()
                    if not resolved or not resolved_id:
                        unresolved_characters.append(str(cid))
                        continue
                    key = EntityResolver.normalize(resolved_id)
                    if key in seen_characters:
                        continue
                    seen_characters.add(key)
                    selected_characters.append(resolved)
                    selected_character_ids.append(resolved_id)
                selected_name_keys = {EntityResolver.normalize(name) for name in selected_characters}
                for name in raw_characters:
                    key = EntityResolver.normalize(name)
                    if key and key in selected_name_keys:
                        continue
                    unresolved_characters.append(str(name))
            else:
                # Legacy base-planner payload path: display names only; no IDs can be
                # fabricated from names and no scene-wide cast inheritance occurs.
                for name in raw_characters:
                    resolved = EntityResolver.resolve_character_name(
                        name,
                        character_names,
                        alias_map=alias_map,
                    )
                    if not resolved:
                        unresolved_characters.append(str(name))
                        continue
                    key = EntityResolver.normalize(resolved)
                    if key in seen_characters:
                        continue
                    seen_characters.add(key)
                    selected_characters.append(resolved)
                for cid in raw_ids:
                    if str(cid).strip():
                        unresolved_characters.append(str(cid))
            # Scene-specific presence contract: a shot may contain only IDs that Qwen
            # authored as physically present in that scene. Empty scene presence means
            # an environment/detail/remote-audio shot (empty shot binding required).
            if payload_roster:
                # Live Qwen path: the scene must explicitly author its stable-ID
                # presence list. A missing field is not the same as an intentional [].
                scene_presence_declared = "character_ids" in scene
            else:
                scene_presence_declared = ("character_ids" in scene) or ("characters" in scene)
            allowed_scene_ids: set[str] = set()
            allowed_scene_names: set[str] = set()
            if payload_roster:
                for scene_cid in self._coerce_list(scene.get("character_ids", [])):
                    scene_item = payload_by_id.get(EntityResolver.normalize(scene_cid))
                    if isinstance(scene_item, dict):
                        scene_id_value = str(scene_item.get("character_id", "") or "").strip()
                        scene_name = str(scene_item.get("name", "") or "").strip()
                        if scene_id_value:
                            allowed_scene_ids.add(scene_id_value)
                        if scene_name:
                            allowed_scene_names.add(EntityResolver.normalize(scene_name))
            else:
                for scene_name in self._coerce_list(scene.get("characters", [])):
                    resolved_scene_name = EntityResolver.resolve_character_name(
                        scene_name, character_names, alias_map=alias_map,
                    )
                    if resolved_scene_name:
                        allowed_scene_names.add(EntityResolver.normalize(resolved_scene_name))
            missing_scene_presence = not scene_presence_declared
            out_of_scene = [
                cid for cid in selected_character_ids
                if scene_presence_declared and cid not in allowed_scene_ids
            ]
            # Qwen's explicit action-subject contract: action_character_ids declares
            # which stable character IDs are visually depicted by this shot's action
            # and visual_prompt. It must exist and equal the shot's visible character_ids.
            action_contract_present = "action_character_ids" in candidate
            if not action_contract_present and selected_character_ids:
                # Backward-compatible non-empty binding: a shot that already
                # binds visible stable IDs has unambiguous subjects; the live
                # Qwen schema still requires action_character_ids explicitly.
                candidate["action_character_ids"] = list(selected_character_ids)
                action_contract_present = True
            elif not action_contract_present and not payload_roster and selected_characters:
                # Legacy non-Qwen display-name path has no stable IDs; preserve
                # compatibility without fabricating a stable subject contract.
                candidate["action_character_ids"] = []
                action_contract_present = True
            raw_action_ids = candidate.get("action_character_ids", [])
            if isinstance(raw_action_ids, str):
                raw_action_ids = [raw_action_ids]
            if not isinstance(raw_action_ids, (list, tuple, set)):
                raw_action_ids = []
            selected_action_ids: list[str] = []
            unresolved_action_ids: list[str] = []
            for action_id in raw_action_ids:
                value = str(action_id or "").strip()
                if not value:
                    continue
                if payload_roster:
                    action_item = payload_by_id.get(EntityResolver.normalize(value))
                    if not isinstance(action_item, dict):
                        unresolved_action_ids.append(value)
                        continue
                    resolved_action_id = str(action_item.get("character_id", "") or "").strip()
                    if not resolved_action_id:
                        unresolved_action_ids.append(value)
                        continue
                    if resolved_action_id not in selected_action_ids:
                        selected_action_ids.append(resolved_action_id)
                else:
                    # Legacy non-Qwen path has no stable character IDs; only an
                    # explicitly empty action-subject list can be valid there.
                    unresolved_action_ids.append(value)
            action_subject_conflict = bool(
                action_contract_present
                and not unresolved_action_ids
                and set(selected_action_ids) != set(selected_character_ids)
            )
            binding_issues: list[dict] = []
            shot_id = str(candidate.get("shot_id", "") or "").strip()
            if unresolved_characters:
                binding_issues.append({
                    "shot_id": shot_id,
                    "reason": "unresolved_character_binding",
                    "invalid_values": list(unresolved_characters),
                })
            if missing_scene_presence:
                binding_issues.append({
                    "shot_id": shot_id,
                    "reason": "missing_scene_presence",
                    "invalid_values": list(selected_character_ids),
                })
            if out_of_scene:
                binding_issues.append({
                    "shot_id": shot_id,
                    "reason": "not_present_in_scene",
                    "invalid_values": list(out_of_scene),
                })
            if not action_contract_present and not (
                unresolved_characters or missing_scene_presence or out_of_scene
            ):
                binding_issues.append({
                    "shot_id": shot_id,
                    "reason": "action_subject_contract_missing",
                    "invalid_values": list(selected_character_ids),
                })
            if unresolved_action_ids and not (unresolved_characters or missing_scene_presence or out_of_scene):
                binding_issues.append({
                    "shot_id": shot_id,
                    "reason": "action_subject_unresolved",
                    "invalid_values": list(unresolved_action_ids),
                })
            if action_subject_conflict and not (unresolved_characters or missing_scene_presence or out_of_scene):
                binding_issues.append({
                    "shot_id": shot_id,
                    "reason": "action_subject_conflict",
                    "invalid_values": sorted(set(selected_action_ids) ^ set(selected_character_ids)),
                })
            if binding_issues:
                issue = binding_issues[0]
                if issue["reason"] == "missing_scene_presence":
                    detail = (
                        f"Scene {scene_id or 'unknown'} has no Qwen-authored scene presence map "
                        f"('character_ids' is missing); shot {shot_id or 'unknown'} bindings cannot be validated and fail closed."
                    )
                elif issue["reason"] == "unresolved_character_binding":
                    detail = (
                        f"Shot character binding(s) in scene {scene_id or 'unknown'} could not be resolved against the "
                        f"approved Qwen roster: {', '.join(issue['invalid_values'])}; original bindings were preserved, not dropped."
                    )
                elif issue["reason"] == "action_subject_contract_missing":
                    detail = (
                        f"Shot {shot_id or 'unknown'} is missing its explicit Qwen-authored action_character_ids "
                        "visual-subject contract; Python will not infer depicted characters from action text."
                    )
                elif issue["reason"] in {"action_subject_unresolved", "action_subject_conflict"}:
                    detail = (
                        f"Shot {shot_id or 'unknown'} action_character_ids {list(selected_action_ids)!r} "
                        f"conflicts with visible character_ids {list(selected_character_ids)!r}; "
                        f"invalid/inconsistent values={issue['invalid_values']!r}. Qwen must align action, "
                        "visual_prompt, character_ids and action_character_ids."
                    )
                else:
                    detail = (
                        f"Shot {shot_id or 'unknown'} references character_id(s) not present in scene "
                        f"{scene_id or 'unknown'} Qwen presence list: {', '.join(issue['invalid_values'])}."
                    )
                binding_error_messages.append(detail)
                binding_error_records.extend(binding_issues)
                # Keep the partially resolved candidate so all affected shots can be
                # collected for one bounded Qwen repair; fail closed before return.
            candidate["characters"] = selected_characters
            candidate["character_ids"] = selected_character_ids
            candidate["action_character_ids"] = selected_action_ids
            if not str(candidate.get("visual_prompt", "") or "").strip():
                # Never fill an empty shot prompt from Architect scene prose: that prose
                # may describe a named character even when this shot has no visibility
                # binding. With a Qwen-authored character binding the shot action is
                # safe; an unbound shot falls back to a strictly character-free
                # environment/detail prompt.
                action_text = str(candidate.get("action", "") or "").strip()
                if selected_character_ids and action_text:
                    candidate["visual_prompt"] = action_text
                else:
                    candidate["visual_prompt"] = (
                        "Unoccupied environment detail of the established set; no visible characters, "
                        "no character action, and stable motivated production lighting."
                    )

            dialogue = candidate.get("dialogue_events", [])
            if not isinstance(dialogue, list):
                dialogue = []
            normalized_dialogue = []
            for event in dialogue:
                if not isinstance(event, dict):
                    continue
                speaker = str(event.get("speaker", "") or "").strip()
                text = str(event.get("text", "") or "")
                if not speaker or not text.strip():
                    continue
                speaker_id = str(event.get("speaker_id", "") or "").strip()
                if not speaker_id:
                    raise RuntimeError(
                        f"Shot {candidate.get('shot_id', '')} dialogue event {speaker!r} is missing its mandatory stable Qwen speaker_id."
                    )
                normalized_event = dict(event)
                normalized_event["speaker"] = speaker
                normalized_event["speaker_id"] = speaker_id
                normalized_event["text"] = text
                normalized_event.setdefault("continues_from_previous_shot", False)
                normalized_event.setdefault("continues_to_next_shot", False)
                if "delivery" in event:
                    delivery = str(event.get("delivery", "") or "").strip()
                    if delivery:
                        normalized_event["delivery"] = delivery
                    else:
                        normalized_event.pop("delivery", None)
                normalized_dialogue.append(normalized_event)
            if not normalized_dialogue and (candidate.get("speaking_characters") or str(candidate.get("speech_text", "") or "").strip()):
                legacy_speakers = candidate.get("speaking_characters", []) or []
                legacy_text = str(candidate.get("speech_text", "") or "").strip()
                if legacy_speakers or legacy_text:
                    recorder = getattr(self, "_record_recovery", None)
                    if callable(recorder):
                        recorder(
                            "unanchored_legacy_dialogue_rejected",
                            f"shot={candidate.get('shot_id', '')!r}; legacy speaking_characters/speech_text without source_dialogue_id rejected",
                        )
            candidate["dialogue_events"] = normalized_dialogue
            candidate["speaking_characters"] = list(dict.fromkeys(
                str(event.get("speaker", "") or "").strip()
                for event in normalized_dialogue
                if str(event.get("speaker", "") or "").strip()
            ))
            candidate["speech_text"] = " ".join(
                str(event.get("text", "") or "").strip()
                for event in normalized_dialogue
                if str(event.get("text", "") or "").strip()
            )

            def _normalize_continuity(value) -> dict:
                if isinstance(value, dict):
                    return dict(value)
                text = str(value or "").strip()
                if not text:
                    return {}
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    return {"state_description": text}
                return parsed if isinstance(parsed, dict) else {"state_description": str(parsed)}

            candidate["continuity_start_state"] = _normalize_continuity(
                candidate.get("continuity_start_state", candidate.get("continuity_state_start"))
            )
            candidate["continuity_end_state"] = _normalize_continuity(
                candidate.get("continuity_end_state", candidate.get("continuity_state_end"))
            )
            candidate.pop("continuity_state_start", None)
            candidate.pop("continuity_state_end", None)
            candidate["is_scene_boundary"] = bool(candidate.get("is_scene_boundary", False))
            raw_bboxes = candidate.get("character_spatial_bboxes", {}) or {}
            normalized_bboxes = {}
            if isinstance(raw_bboxes, dict):
                for name, bbox in raw_bboxes.items():
                    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                        try:
                            values = [float(v) for v in bbox]
                        except (TypeError, ValueError):
                            continue
                        if all(0.0 <= v <= 1.0 for v in values) and values[2] >= values[0] and values[3] >= values[1]:
                            normalized_bboxes[str(name).strip()] = values
            candidate["character_spatial_bboxes"] = normalized_bboxes
            raw_regions = candidate.get("character_spatial_regions", {}) or {}
            candidate["character_spatial_regions"] = (
                {str(k).strip(): str(v).strip() for k, v in raw_regions.items() if str(k).strip() and str(v).strip()}
                if isinstance(raw_regions, dict) else {}
            )
            for spatial_key in ("character_spatial_bboxes_start", "character_spatial_bboxes_end"):
                raw = candidate.get(spatial_key, {}) or {}
                normalized = {}
                if isinstance(raw, dict):
                    for name, bbox in raw.items():
                        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                            try:
                                values = [float(v) for v in bbox]
                            except (TypeError, ValueError):
                                continue
                            if all(0.0 <= v <= 1.0 for v in values) and values[2] >= values[0] and values[3] >= values[1]:
                                normalized[str(name).strip()] = values
                candidate[spatial_key] = normalized
            for spatial_key in ("character_spatial_regions_start", "character_spatial_regions_end"):
                raw = candidate.get(spatial_key, {}) or {}
                candidate[spatial_key] = (
                    {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip() and str(v).strip()}
                    if isinstance(raw, dict) else {}
                )

            result.append(
                candidate
            )

        if binding_error_records:
            raise ShotCharacterBindingError(
                "; ".join(binding_error_messages),
                scene_id=scene_id,
                issues=binding_error_records,
            )

        # Canonicalize dialogue continuation across adjacent shots in the same
        # scene. Qwen may independently set the two boundary flags; the plan
        # must expose one consistent boundary state to DialogueTimeline.
        for index, candidate in enumerate(result):
            events = candidate.get("dialogue_events", [])
            if not isinstance(events, list) or not events:
                if index > 0:
                    previous_events = result[index - 1].get("dialogue_events", [])
                    if isinstance(previous_events, list) and previous_events:
                        previous_events[-1]["continues_to_next_shot"] = False
                continue

            if index == 0 or bool(candidate.get("is_scene_boundary", False)):
                events[0]["continues_from_previous_shot"] = False
                if index > 0:
                    previous_events = result[index - 1].get("dialogue_events", [])
                    if isinstance(previous_events, list) and previous_events:
                        previous_events[-1]["continues_to_next_shot"] = False
                continue

            previous_events = result[index - 1].get("dialogue_events", [])
            if not isinstance(previous_events, list) or not previous_events:
                events[0]["continues_from_previous_shot"] = False
                continue

            previous_flag = bool(previous_events[-1].get("continues_to_next_shot", False))
            current_flag = bool(events[0].get("continues_from_previous_shot", False))
            continuation = previous_flag or current_flag
            previous_events[-1]["continues_to_next_shot"] = continuation
            events[0]["continues_from_previous_shot"] = continuation

        return result

    @staticmethod
    def _normalize_ids(
        scenes: list[dict],
        shots: list[dict],
    ) -> None:

        old_to_new: dict[str, str] = {}

        for index, scene in enumerate(
            scenes,
            start=1,
        ):
            old_id = str(
                scene.get(
                    "scene_id",
                    "",
                )
                or ""
            ).strip()
            canonical = f"scene_{index:03d}"
            if old_id:
                old_to_new.setdefault(
                    old_id.lower(),
                    canonical,
                )
            scene["scene_id"] = canonical
            scene["order"] = index

        scene_shot_counts: dict[str, int] = {}
        for shot in shots:
            old_scene_id = str(
                shot.get(
                    "scene_id",
                    "",
                )
                or ""
            ).strip()

            scene_id = old_to_new.get(
                old_scene_id.lower(),
                old_scene_id,
            )

            shot["scene_id"] = scene_id
            scene_shot_counts[scene_id] = (
                scene_shot_counts.get(
                    scene_id,
                    0,
                )
                + 1
            )
            shot_number = scene_shot_counts[scene_id]
            shot["shot_id"] = (
                f"{scene_id}_shot_{shot_number:03d}"
            )

    @staticmethod
    def _normalize_story(
        text: str,
    ) -> str:

        value = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not value:
            return ""

        # Story text is plain prose. Qwen sometimes wraps sign/label text in markdown
        # emphasis (*"..."*) or adds bold headings; those markers would otherwise leak
        # into scene descriptions, prompts, and the dialogue extractor.
        value = strip_markdown_emphasis(value)
        # Emoji / pictographs are never part of the story prose; strip them and any
        # orphaned " ." they leave behind.
        value = strip_emoji_pictographs(value)
        value = strip_orphan_space_before_period(value)

        paragraphs = []
        for paragraph in split_paragraph_parts(value):
            normalized = collapse_ws(paragraph)
            if normalized:
                paragraphs.append(normalized)

        return "\n\n".join(paragraphs)

    @staticmethod
    def _ends_cleanly(text: str) -> bool:
        value = str(text or "").strip()
        if not value:
            return False
        # Accept normal English terminal punctuation followed by any standard
        # straight/curly closing quote, apostrophe, bracket, or guillemet.
        # This is syntax normalization only; it does not forgive an actually
        # unfinished final clause.
        return ends_cleanly(value)

    @staticmethod
    def _story_scene_blocks_for_validation(result: str) -> tuple[list[str], str]:
        """Return structural scene blocks and an error message.

        Numbered ``[[SCENE_XX]]`` markers are authoritative when present and may
        contain multiple prose paragraphs per scene. Without markers, blank-line
        paragraphs are the scene blocks. Scene count is structural; paragraph count
        is never used as a substitute when markers exist.
        """
        value = str(result or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not value:
            return [], "Generated story is empty."
        markers = find_scene_markers(value)
        if markers:
            actual = [marker["number"] for marker in markers]
            expected = list(range(1, DIRECTOR_STORY_SCENES + 1))
            if actual != expected:
                return [], (
                    "Story scene markers must appear exactly once and in order as "
                    f"[[SCENE_01]] through [[SCENE_{DIRECTOR_STORY_SCENES:02d}]]; found {actual}."
                )
            blocks: list[str] = []
            for index, marker in enumerate(markers):
                end = markers[index + 1]["start"] if index + 1 < len(markers) else len(value)
                block = value[marker["end"]:end].strip()
                if not block:
                    return [], f"Story scene marker [[SCENE_{index + 1:02d}]] has no prose."
                blocks.append(block)
            return blocks, ""
        paragraphs = split_paragraphs(value)
        if len(paragraphs) != DIRECTOR_STORY_SCENES:
            return [], (
                f"Generated story must contain {DIRECTOR_STORY_SCENES} scene blocks "
                f"(found {len(paragraphs)} paragraphs and no [[SCENE_NN]] markers)."
            )
        return paragraphs, ""

    def _validate_story_completion_contract(self, mode: str, result: str) -> None:
        """Reject incomplete or structurally invalid stories from the single creative pass."""
        if mode not in {AI_STORY_MODE, EXPAND_USER_STORY_MODE}:
            return

        errors: list[str] = []
        blocks, block_error = self._story_scene_blocks_for_validation(result)
        if block_error:
            errors.append(block_error)

        # A minimum length is a hard lower acceptance boundary, not an exact target.
        # It must not cause trimming or padding; a short draft fails this attempt and may receive
        # the configured Author prose-revision policy (disabled: author_revision_retries=0).
        total_word_count = word_count(result)
        minimum_words = int(getattr(self, "_story_min_words", STORY_ACCEPT_MIN_WORDS))
        if total_word_count < minimum_words:
            errors.append(
                f"Generated story has {total_word_count} words, below the minimum accepted length of {minimum_words}."
            )

        scene_words = {
            f"scene_{index:02d}": word_count(block)
            for index, block in enumerate(blocks, 1)
        }
        self._last_story_scene_word_counts = dict(scene_words)
        if len(blocks) == DIRECTOR_STORY_SCENES:
            starved = [f"{key[6:]}={count}" for key, count in scene_words.items() if count < STORY_SCENE_HARD_FLOOR_WORDS]
            if starved:
                errors.append(
                    f"{len(starved)} scenes below the {STORY_SCENE_HARD_FLOOR_WORDS}-word hard floor ({', '.join(starved)})."
                )

        # Ending quality (resolved consequence versus sequel hook) is a semantic decision
        # owned by the Architect RESOLUTION contract and the mandatory Qwen semantic audit.
        # Python does not keyword-guess endings from prose.

        if errors:
            raise RuntimeError(" | ".join(errors))

    def _validate_mode_output(
        self,
        mode: str,
        user_input: str,
        story: str,
    ) -> None:

        source = self._normalize_story(user_input)
        result = self._normalize_story(story)

        if not result:
            raise RuntimeError("Qwen director returned an empty story.")

        if mode == PRESERVE_USER_STORY_MODE:
            if source != result:
                raise RuntimeError(
                    "Preserve Story mode changed "
                    "the supplied story."
                )
            return

        if mode == AI_STORY_MODE:
            if source == result:
                raise RuntimeError(
                    "AI Story mode returned "
                    "the premise unchanged."
                )
            # Qwen owns semantic fidelity to the premise. Python keeps only structural
            # and mechanical completeness checks; no lexical/token overlap gate replaces
            # the semantic judgement.
            if not self._ends_cleanly(result):
                raise RuntimeError(
                    "Story text does not end in a complete sentence "
                    "(the model stopped generating before finishing)."
                )
            self._validate_story_completion_contract(mode, result)
            return

        if mode == EXPAND_USER_STORY_MODE:
            if source == result:
                raise RuntimeError(
                    "Expand Story mode returned "
                    "the supplied story unchanged."
                )
            # Source-event preservation is a semantic question owned by the Qwen
            # semantic audit. Python keeps only structural completeness checks.
            sentences = [value for value in split_sentence_terminators(result) if value.strip()]
            if len(sentences) < 3:
                raise RuntimeError(
                    "Expand Story mode did not "
                    "provide enough narrative development."
                )
            if not self._ends_cleanly(result):
                raise RuntimeError(
                    "Story text does not end in a complete sentence "
                    "(the model stopped generating before finishing)."
                )
            self._validate_story_completion_contract(mode, result)
            return

        raise ValueError(f"Unsupported story mode: {mode}")

    def _validate_shot_character_contract(
        self,
        shots: list[dict],
        characters: list[dict],
        scenes: list[dict] | None = None,
    ) -> None:
        """Check rostered identity AND scene-specific Qwen presence for every shot.

        Every shot character_id must exist in the canonical roster and in the
        Qwen-authored presence list of the scene that owns the shot. Dialogue
        speakers and delivery never authorize visibility. Missing roster/scene
        prerequisites fail closed whenever bindings require validation.
        """
        payloads = [value for value in (characters or []) if isinstance(value, dict)]
        id_by_key = {
            EntityResolver.normalize(value.get("character_id")): value
            for value in payloads
            if str(value.get("character_id", "") or "").strip()
        }
        allowed = {
            str(value.get("name", "")).strip().casefold()
            for value in payloads
            if str(value.get("name", "")).strip()
        }
        allowed_ids = {
            str(value.get("character_id", "")).strip()
            for value in payloads
            if str(value.get("character_id", "") or "").strip()
        }
        if not payloads:
            for shot in shots or []:
                if not isinstance(shot, dict):
                    continue
                if (shot.get("character_ids") or []) or (shot.get("characters") or []):
                    raise RuntimeError(
                        "Shot character validation requires a non-empty canonical character roster."
                    )
        if scenes is None or not isinstance(scenes, list):
            if shots:
                raise RuntimeError("Shot character validation requires the canonical scene map.")
            return
        scene_map: dict[str, dict] = {}
        for scene in scenes:
            if isinstance(scene, dict):
                sid = str(scene.get("scene_id", "") or "").strip()
                if sid:
                    scene_map[sid] = scene
        for shot in shots or []:
            if not isinstance(shot, dict):
                continue
            shot_scene_id = str(shot.get("scene_id", "") or "").strip()
            if not shot_scene_id or shot_scene_id not in scene_map:
                raise RuntimeError(
                    f"Shot {shot.get('shot_id', '')} references scene {shot_scene_id or 'unknown'!r} "
                    "missing from the canonical scene map."
                )
            scene = scene_map[shot_scene_id]
            if "character_ids" not in scene:
                raise RuntimeError(
                    f"Scene {shot_scene_id} is missing its Qwen-authored character_ids presence metadata."
                )
            scene_allowed_ids = set()
            scene_allowed_names = set()
            for cid in self._coerce_list(scene.get("character_ids", [])):
                item = id_by_key.get(EntityResolver.normalize(cid))
                if isinstance(item, dict):
                    resolved_cid = str(item.get("character_id", "") or "").strip()
                    resolved_name = str(item.get("name", "") or "").strip()
                    if resolved_cid:
                        scene_allowed_ids.add(resolved_cid)
                    if resolved_name:
                        scene_allowed_names.add(resolved_name.casefold())
            shot_ids = [str(cid).strip() for cid in (shot.get("character_ids", []) or []) if str(cid).strip()]
            shot_names = [str(name).strip() for name in (shot.get("characters", []) or []) if str(name).strip()]
            if shot_names and not shot_ids:
                raise RuntimeError(
                    f"Shot {shot.get('shot_id', '')} lists character names without Qwen-authored character_ids."
                )
            shot_id_names = {
                EntityResolver.normalize(str(id_by_key.get(EntityResolver.normalize(cid), {}).get("name", "")))
                for cid in shot_ids
            }
            for name in shot_names:
                if EntityResolver.normalize(name) not in shot_id_names and shot_ids:
                    raise RuntimeError(
                        f"Shot {shot.get('shot_id', '')} character '{name}' does not match its character_ids."
                    )
                if str(name).strip().casefold() not in allowed:
                    raise RuntimeError(
                        f"Shot {shot.get('shot_id', '')} contains unknown character '{name}'."
                    )
                if str(name).strip().casefold() not in scene_allowed_names:
                    raise RuntimeError(
                        f"Shot {shot.get('shot_id', '')} contains character '{name}' not present in scene {shot_scene_id} presence."
                    )
            for cid in shot_ids:
                if str(cid).strip() not in allowed_ids:
                    raise RuntimeError(
                        f"Shot {shot.get('shot_id', '')} contains unknown character_id '{cid}'."
                    )
                if str(cid).strip() not in scene_allowed_ids:
                    raise RuntimeError(
                        f"Shot {shot.get('shot_id', '')} contains character_id '{cid}' not present in scene {shot_scene_id} presence."
                    )

    @staticmethod
    def _baseline_visual_language() -> dict:
        return {
            "genre_tone": "cinematic, story-led, naturalistic with controlled contrast",
            "color_palette": "coherent palette derived from scene mood and environment",
            "lighting_philosophy": "motivated cinematic lighting consistent within each scene",
            "camera_philosophy": "deliberate composition with motivated movement and continuity-first coverage",
            "pacing": "clear escalation with varied cinematic rhythm",
        }

    @staticmethod
    def _sanitize_visual_language(
        value,
    ) -> dict:

        if not isinstance(value, dict):
            return {}

        fields = (
            "genre_tone",
            "color_palette",
            "lighting_philosophy",
            "camera_philosophy",
            "pacing",
        )

        return {
            field: str(
                value.get(
                    field,
                    "",
                )
                or ""
            ).strip()
            for field in fields
        }

    def _validate_production_quality(
        self,
        *,
        mode: str,
        story: str,
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Deterministically reject structurally valid but production-poor plans."""
        if not story.strip():
            raise RuntimeError("Production plan has no story.")

        # Qwen may author an empty cast (for example an environment-only
        # story). Python never invents a character to satisfy a roster quota.

        minimum_scenes = 1 if mode == PRESERVE_USER_STORY_MODE else 4
        if not minimum_scenes <= len(scenes) <= self.MAX_SCENES:
            raise RuntimeError(
                f"Production plan for {mode} must contain {minimum_scenes}–{self.MAX_SCENES} scenes; got {len(scenes)}."
            )

        scene_ids = [str(scene.get("scene_id", "")).strip() for scene in scenes]
        if any(not scene_id for scene_id in scene_ids):
            raise RuntimeError("Production plan contains an empty scene ID.")
        if len(scene_ids) != len(set(scene_ids)):
            raise RuntimeError("Production plan contains duplicate scene IDs.")

        allowed = {
            str(item.get("name", "")).strip().lower()
            for item in characters
            if isinstance(item, dict) and str(item.get("name", "")).strip()
        }

        expected_shot_count = len(scenes) * self.SHOTS_PER_SCENE
        if len(shots) != expected_shot_count:
            raise RuntimeError(
                f"Production plan must contain exactly {expected_shot_count} shots; got {len(shots)}."
            )

        seen_shot_ids: set[str] = set()
        scene_counts = {scene_id: 0 for scene_id in scene_ids}
        for shot in shots:
            shot_id = str(shot.get("shot_id", "")).strip()
            scene_id = str(shot.get("scene_id", "")).strip()
            if not shot_id or shot_id in seen_shot_ids:
                raise RuntimeError("Production plan contains duplicate or empty shot IDs.")
            seen_shot_ids.add(shot_id)
            if scene_id not in scene_counts:
                raise RuntimeError(f"Shot {shot_id} references unknown scene {scene_id}.")
            scene_counts[scene_id] += 1
            if not str(shot.get("visual_prompt", "") or "").strip():
                raise RuntimeError(f"Shot {shot_id} has no visual prompt.")
            for field in ("camera_shot", "camera_movement", "lens_and_depth_of_field", "composition_notes"):
                if not str(shot.get(field, "") or "").strip():
                    raise RuntimeError(f"Shot {shot_id} is missing {field}.")
            shot_characters = shot.get("characters", []) or []
            speakers = shot.get("speaking_characters", []) or []
            # Empty visible-character bindings are valid for environment/detail shots
            # and for shots that carry only remote audio. In-person visibility is enforced
            # against dialogue_events by _validate_shot_character_contract.
            # Audio-only remote sources may speak without being visible roster members.
            remote_speakers = {
                str(event.get("speaker", "") or "").strip().lower()
                for event in (shot.get("dialogue_events", []) or [])
                if isinstance(event, dict)
                and str(event.get("delivery", "in_person")).strip().lower() == "remote"
                and str(event.get("speaker", "") or "").strip()
            }
            for name in shot_characters:
                if allowed and str(name).strip().lower() not in allowed:
                    raise RuntimeError(f"Shot {shot_id} contains unknown character '{name}'.")
            allowed_ids = {
                str(item.get("character_id", "")).strip()
                for item in characters
                if isinstance(item, dict) and str(item.get("character_id", "")).strip()
            }
            for cid in (shot.get("character_ids", []) or []):
                if allowed_ids and str(cid).strip() not in allowed_ids:
                    raise RuntimeError(f"Shot {shot_id} contains unknown character_id '{cid}'.")

        if any(count != self.SHOTS_PER_SCENE for count in scene_counts.values()):
            raise RuntimeError(
                f"Every scene must contain exactly {self.SHOTS_PER_SCENE} production shots."
            )

    def _checkpoint_state(
        self,
        session_id: str,
        mode: str,
        user_input: str,
        base_plan: dict,
        director_plan: dict,
        status: str,
        stage: str,
        completed_scene_ids: list[str],
        current_scene_id: str = "",
        error: str = "",
        checkpoint_store: ProductionCheckpoint | None = None,
    ) -> dict:

        checkpoint = checkpoint_store or ProductionCheckpoint(
            self.project_root
        )

        return {
            "mode": mode,
            "user_input": str(user_input or ""),
            "user_input_sha256": checkpoint.digest_text(
                user_input
            ),
            "director_sha256": checkpoint.director_fingerprint(self.project_root),
            "plan_sha256": checkpoint.plan_digest(director_plan if isinstance(director_plan, dict) else {}),
            "status": status,
            "stage": stage,
            "completed_scene_ids": list(
                completed_scene_ids
            ),
            "current_scene_id": current_scene_id,
            "error": error,
            "base_plan": deepcopy(
                base_plan
            ),
            "director_plan": deepcopy(
                director_plan
            ),
        }

    def _save_checkpoint(
        self,
        checkpoint_store: ProductionCheckpoint | None,
        session_id: str | None,
        state: dict,
    ) -> None:

        if checkpoint_store is None or not session_id:
            return

        checkpoint_store.save(
            session_id,
            state,
        )
