from __future__ import annotations

from pathlib import Path
import os
from typing import Any
import hashlib
import json
import re

from planner.entity_resolver import EntityResolver
from schemas.dialogue import is_remote_delivery


class H3ContextIRCompiler:
    """Compile canonical production state into MiniMax H3 Ref2VA Context-IR.

    This compiler is intentionally deterministic. The repository's creative
    planner remains responsible for story/camera choices; this layer is the
    semantic adapter that makes entities, references, speakers, timing, and
    sound relationships explicit before the local H3 Ref2VA runtime consumes
    the compiled prompt.

    Public compatibility surface is intentionally unchanged:
      H3ContextIRCompiler().compile(plan, shot)
      H3ContextIRCompiler.validate(context_ir)
      H3ContextIRCompiler.prompt(context_ir)
    """

    VERSION = 2

    @classmethod
    def configured_version(cls) -> int:
        """Single source of truth for the active Context-IR schema version."""
        try:
            from planner.config import H3_CONTEXT_IR_VERSION
            return int(H3_CONTEXT_IR_VERSION)
        except Exception:
            return int(cls.VERSION)

    REQUIRED_SECTIONS = (
        "subject_definitions",
        "summary",
        "retention_analysis",
        "detailed_description",
        "overall_soundscape",
        "non_diegetic_music",
    )

    VISUAL_RELATIONSHIPS = {
        "fully_preserved",
        "partially_preserved",
        "attribute_transfer",
        "weak_reference",
    }
    AUDIO_RELATIONSHIPS = {
        "fully_copy",
        "partially_copy",
        "reference",
        "weak_reference",
    }
    REF_PATTERN = re.compile(r"^<(Picture|Video|Audio)\s+(\d+)>$")
    REF_TOKEN_PATTERN = re.compile(r"<(?:Picture|Video|Audio)\s+\d+>")
    SPEAKER_TOKEN_PATTERN = re.compile(r"\(S\d+\)")

    @staticmethod
    def _clean(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "").strip())

    @classmethod
    def _list_text(cls, value: Any, limit: int = 8) -> str:
        values: list[str] = []
        if isinstance(value, dict):
            iterable = value.values()
        elif isinstance(value, (list, tuple, set)):
            iterable = value
        else:
            iterable = []
        for item in iterable:
            text = cls._clean(item)
            if text and text not in values:
                values.append(text)
            if len(values) >= limit:
                break
        return "; ".join(values)

    @classmethod
    def _path_key(cls, value: Any) -> str:
        text = cls._clean(value)
        if not text:
            return ""
        try:
            return str(Path(text).resolve())
        except (OSError, RuntimeError, ValueError):
            return text

    @classmethod
    def _iter_mapping_paths(cls, mapping: Any) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        if not isinstance(mapping, dict):
            return rows
        for owner, paths in mapping.items():
            owner_name = cls._clean(owner)
            if isinstance(paths, str):
                paths = [paths]
            if not isinstance(paths, (list, tuple, set)):
                continue
            for path in paths:
                p = cls._clean(path)
                if p:
                    rows.append((owner_name, p))
        return rows

    @classmethod
    def _find_character(cls, plan: dict[str, Any], name: str) -> dict[str, Any]:
        characters = [c for c in (plan.get("characters", []) or []) if isinstance(c, dict)]
        item = EntityResolver.resolve_character_item(cls._clean(name), characters)
        if isinstance(item, dict):
            return item
        target = cls._clean(name).casefold()
        for character in characters:
            if cls._clean(character.get("name")).casefold() == target:
                return character
        return {}

    @classmethod
    def _character_identity_keys(cls, plan: dict[str, Any], value: Any) -> set[str]:
        """Resolve one character reference (name, alias or ID) to all its identity keys."""
        text = cls._clean(value)
        if not text:
            return set()
        characters = [c for c in (plan.get("characters", []) or []) if isinstance(c, dict)]
        item = EntityResolver.resolve_character_item(text, characters)
        keys = {EntityResolver.normalize(text)}
        if isinstance(item, dict):
            for field in (
                item.get("name"),
                item.get("character_id"),
                item.get("id"),
                *(item.get("aliases", []) or []),
                *(item.get("semantic_aliases", []) or []),
                *(((item.get("identity_profile") or {}).get("semantic_aliases") or [])),
            ):
                normalized = EntityResolver.normalize(str(field or ""))
                if normalized:
                    keys.add(normalized)
        keys.discard("")
        return keys

    @classmethod
    def _reference_kind(cls, role: dict[str, Any], path: str) -> str:
        raw = cls._clean(
            role.get("media_type") or role.get("type") or role.get("kind")
        ).lower()
        if raw in {"video", "movie", "mp4", "mov", "webm", "mkv", "avi"}:
            return "Video"
        if raw in {"audio", "sound", "wav", "mp3", "m4a", "aac", "flac", "ogg"}:
            return "Audio"
        suffix = Path(path).suffix.lower()
        if suffix in {".mp4", ".mov", ".webm", ".mkv", ".avi"}:
            return "Video"
        if suffix in {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}:
            return "Audio"
        return "Picture"

    @classmethod
    def _relationship_for(cls, media_type: str, role: str, explicit: Any = None) -> str:
        chosen = cls._clean(explicit).lower()
        if media_type == "audio":
            if chosen in cls.AUDIO_RELATIONSHIPS:
                return chosen
            if "copy" in role or "reuse" in role or "source audio" in role:
                return "fully_copy"
            return "reference"

        if chosen in cls.VISUAL_RELATIONSHIPS:
            return chosen
        role_lower = role.lower()
        if "storyboard" in role_lower or "scene layout" in role_lower:
            return "partially_preserved"
        if "identity" in role_lower or "continuity" in role_lower:
            return "fully_preserved"
        if "motion" in role_lower or "camera" in role_lower or "style" in role_lower:
            return "weak_reference"
        if "attribute" in role_lower:
            return "attribute_transfer"
        if "retake_start" in role_lower or "retake_end" in role_lower:
            return "fully_preserved"
        return "weak_reference"

    @classmethod
    def _canonical_references(cls, shot: dict[str, Any]) -> list[dict[str, Any]]:
        """Build one deterministic semantic registry in runtime input order.

        The existing runtime schema already owns the ordered media lists and the
        per-character video/audio mappings.  We derive semantic metadata from
        those fields rather than introducing another competing reference store.
        """
        raw_roles = [
            dict(role)
            for role in (shot.get("reference_roles", []) or [])
            if isinstance(role, dict)
        ]
        role_by_path: dict[str, dict[str, Any]] = {}
        for role in raw_roles:
            key = cls._path_key(role.get("path") or role.get("source"))
            if key and key not in role_by_path:
                role_by_path[key] = role

        video_owner: dict[str, str] = {}
        for owner, path in cls._iter_mapping_paths(shot.get("reference_video_by_character")):
            video_owner.setdefault(cls._path_key(path), owner)

        audio_owner: dict[str, str] = {}
        for owner, path in cls._iter_mapping_paths(shot.get("reference_audio_by_character")):
            audio_owner.setdefault(cls._path_key(path), owner)

        refs: list[dict[str, Any]] = []
        counters = {"Picture": 0, "Video": 0, "Audio": 0}
        seen: set[str] = set()

        def append_ref(path: str, media_kind: str, extra: dict[str, Any] | None = None) -> None:
            clean_path = cls._clean(path)
            if not clean_path:
                return
            key = f"{media_kind}:{cls._path_key(clean_path)}"
            if key in seen:
                return
            seen.add(key)
            counters[media_kind] += 1
            path_key = cls._path_key(clean_path)
            role = dict(role_by_path.get(path_key, {}))
            if extra:
                role.update(extra)
            role_name = cls._clean(role.get("role"))
            mapped_owner = (video_owner if media_kind == "Video" else audio_owner).get(path_key, "")
            owner = cls._clean(
                mapped_owner
                or role.get("character_name")
                or role.get("entity_name")
            )
            description = cls._clean(
                role.get("description")
                or role.get("label")
                or role_name
            )
            if not role_name:
                if media_kind == "Video" and owner:
                    role_name = "motion reference"
                    description = description or f"Motion and temporal reference for {owner}."
                elif media_kind == "Audio" and owner:
                    role_name = "voice timbre reference"
                    description = description or f"Voice timbre reference for {owner}."
                else:
                    role_name = "visual reference" if media_kind == "Picture" else "reference"
            relationship = cls._relationship_for(
                media_kind.lower(),
                role_name,
                role.get("relationship") or role.get("retention"),
            )
            refs.append({
                "index": len(refs) + 1,
                "label": f"<{media_kind} {counters[media_kind]}>",
                "media_type": media_kind.lower(),
                "path": clean_path,
                "role": role_name,
                "description": description or role_name,
                "relationship": relationship,
                "character_name": owner,
                "character_id": cls._clean(role.get("character_id") or role.get("entity_id")),
                "priority": int(role.get("priority", 0) or 0),
            })

        for path in shot.get("reference_images", []) or []:
            append_ref(path, "Picture")
        for path in shot.get("reference_videos", []) or []:
            append_ref(path, "Video")
        for path in shot.get("reference_audio_paths", []) or []:
            append_ref(path, "Audio")

        # Legacy fallback only when the runtime media lists are absent.
        if not refs:
            for role in raw_roles:
                path = cls._clean(role.get("path") or role.get("source"))
                if path:
                    append_ref(path, cls._reference_kind(role, path), role)

        if not refs:
            bindings = [
                cls._clean(raw)
                for raw in (shot.get("reference_bindings", []) or [])
                if cls._clean(raw)
            ]
            for binding in bindings:
                match = re.search(
                    r"<(Picture|Video|Audio)\s+(\d+)>\s*=\s*(.+)$",
                    binding,
                    flags=re.IGNORECASE,
                )
                if match:
                    kind = match.group(1).capitalize()
                    label_no = int(match.group(2))
                    counters[kind] = max(counters[kind], label_no)
                    refs.append({
                        "index": len(refs) + 1,
                        "label": f"<{kind} {label_no}>",
                        "media_type": kind.lower(),
                        "path": "",
                        "role": cls._clean(match.group(3)) or "reference",
                        "description": cls._clean(match.group(3)) or "reference",
                        "relationship": cls._relationship_for(kind.lower(), cls._clean(match.group(3))),
                        "character_name": "",
                        "character_id": "",
                        "priority": 0,
                    })

        return refs

    @classmethod
    def _speaker_map(cls, shot: dict[str, Any]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        reserved = sorted(
            {
                cls._clean(event.get("speaker_id"))
                for event in (shot.get("dialogue_events", []) or [])
                if isinstance(event, dict) and re.fullmatch(r"S\d+", cls._clean(event.get("speaker_id")))
            },
            key=lambda value: int(value[1:]),
        )
        used_ids = {sid for sid in reserved}
        next_id = max([int(sid[1:]) for sid in reserved], default=0) + 1
        for event in shot.get("dialogue_events", []) or []:
            if not isinstance(event, dict):
                continue
            raw_id = cls._clean(event.get("speaker_id") or event.get("speaker") or event.get("speaker_name"))
            if not raw_id:
                continue
            if re.fullmatch(r"S\d+", raw_id):
                mapping.setdefault(raw_id, raw_id)
                continue
            if raw_id not in mapping:
                while f"S{next_id}" in used_ids:
                    next_id += 1
                mapping[raw_id] = f"S{next_id}"
                used_ids.add(f"S{next_id}")
                next_id += 1
        return mapping

    @classmethod
    def _speaker_name(cls, event: dict[str, Any]) -> str:
        return cls._clean(event.get("speaker_name") or event.get("speaker") or event.get("character_name"))

    @classmethod
    def _language(cls, plan: dict[str, Any], shot: dict[str, Any], event: dict[str, Any] | None = None) -> str:
        event = event or {}
        for candidate in (
            event.get("language"),
            shot.get("language"),
            shot.get("dialogue_language"),
            plan.get("language"),
            plan.get("dialogue_language"),
        ):
            value = cls._clean(candidate)
            if value:
                return value
        return "English"

    @classmethod
    def _subject_definitions(
        cls,
        plan: dict[str, Any],
        shot: dict[str, Any],
        refs: list[dict[str, Any]],
    ) -> str:
        characters = [c for c in (plan.get("characters", []) or []) if isinstance(c, dict)]
        names = [cls._clean(v) for v in (shot.get("character_ids", []) or []) if cls._clean(v)]
        if not names:
            names = [cls._clean(v) for v in (shot.get("characters", []) or []) if cls._clean(v)]
        refs_by_owner: dict[str, list[dict[str, Any]]] = {}
        for ref in refs:
            owner = cls._clean(ref.get("character_name") or ref.get("character_id"))
            if owner:
                resolved = EntityResolver.resolve_character_name(owner, characters) or owner
                refs_by_owner.setdefault(EntityResolver.normalize(resolved), []).append(ref)

        speaker_keys: set[str] = set()
        for event in shot.get("dialogue_events", []) or []:
            if isinstance(event, dict):
                speaker_keys |= cls._character_identity_keys(plan, cls._speaker_name(event))
                speaker_keys |= cls._character_identity_keys(plan, event.get("speaker_id"))

        speaker_map = cls._speaker_map(shot)
        lines: list[str] = []
        subject_index = 0
        defined_reference_labels: set[str] = set()

        for name in names:
            character = cls._find_character(plan, name)
            display_name = cls._clean(character.get("name")) or name
            appearance = character.get("appearance", {}) if isinstance(character.get("appearance"), dict) else {}
            clothing = character.get("clothing", {}) if isinstance(character.get("clothing"), dict) else {}
            details = [
                cls._clean(character.get("role")),
                cls._clean(character.get("description")),
                cls._clean(character.get("personality")),
                cls._list_text(appearance.values() if appearance else []),
                cls._list_text(clothing.values() if clothing else []),
                cls._list_text(character.get("distinctive_features", [])),
                cls._list_text(character.get("continuity_rules", [])),
            ]
            details = [x for x in details if x]
            identity_keys = cls._character_identity_keys(plan, name)
            owner_refs = []
            for key in identity_keys:
                for ref in refs_by_owner.get(key, []):
                    if ref not in owner_refs:
                        owner_refs.append(ref)
            visual_refs = [r for r in owner_refs if r["media_type"] in {"picture", "video"}]
            audio_refs = [r for r in owner_refs if r["media_type"] == "audio"]

            # A <Subject N> is reserved for reusable referenced visible content.
            if visual_refs:
                subject_index += 1
                subject_label = f"<Subject {subject_index}>"
                sentence = f"{subject_label} is {display_name}"
                if details:
                    sentence += ", " + ", ".join(details)
                sentence += "."
                lines.append(sentence)
                for ref in visual_refs:
                    defined_reference_labels.add(ref["label"])
                    if ref["media_type"] == "picture":
                        lines.append(
                            f"{ref['label']} is the visual identity or appearance reference for {display_name}; "
                            f"its role is {ref['role']}, with a {ref['relationship']} relationship."
                        )
                    else:
                        lines.append(
                            f"{ref['label']} is the temporal or motion reference for {display_name}; "
                            f"its role is {ref['role']}, with a {ref['relationship']} relationship."
                        )
            elif details:
                # Unreferenced subjects remain ordinary textual subjects rather than
                # inventing a reference-backed <Subject N> label.
                sentence = f"{display_name} is " + ", ".join(details) + "."
                lines.append(sentence)

            if identity_keys & speaker_keys:
                raw_candidates = []
                for event in (shot.get("dialogue_events", []) or []):
                    if not isinstance(event, dict):
                        continue
                    event_keys = cls._character_identity_keys(plan, cls._speaker_name(event))
                    event_keys |= cls._character_identity_keys(plan, event.get("speaker_id"))
                    if not (identity_keys & event_keys):
                        continue
                    raw = cls._clean(
                        event.get("speaker_id") or event.get("speaker") or event.get("speaker_name") or cls._speaker_name(event)
                    )
                    if raw:
                        raw_candidates.append(raw)
                speaker_id = next((speaker_map.get(raw, "") for raw in raw_candidates if speaker_map.get(raw)), "")
                if speaker_id:
                    lines.append(f"{display_name} is the speaker identified as ({speaker_id}) for dialogue in this shot.")

            for ref in audio_refs:
                defined_reference_labels.add(ref["label"])
                lines.append(
                    f"{ref['label']} is an audio reference for {display_name}; its role is {ref['role']}, "
                    f"with a {ref['relationship']} relationship."
                )

        # References with no character owner still need a stable definition.
        for ref in refs:
            if ref["label"] in defined_reference_labels:
                continue
            role = ref["role"]
            description = ref["description"] or role
            if ref["media_type"] == "picture":
                lines.append(
                    f"{ref['label']} is a concrete visual reference for the shot; "
                    f"role: {role}; {description}; relationship: {ref['relationship']}."
                )
            elif ref["media_type"] == "video":
                lines.append(
                    f"{ref['label']} is a source video or temporal reference for the shot; "
                    f"role: {role}; {description}; relationship: {ref['relationship']}."
                )
            else:
                lines.append(
                    f"{ref['label']} is an audio reference for the shot; "
                    f"role: {role}; {description}; relationship: {ref['relationship']}."
                )

        if not lines:
            lines.append("No explicit external reference is required for this shot.")
        return "\n".join(lines)

    @classmethod
    def _task_types(cls, refs: list[dict[str, Any]], shot: dict[str, Any]) -> list[str]:
        types: list[str] = []
        if any("edit" in cls._clean(r.get("role")).lower() or "source video" in cls._clean(r.get("role")).lower() for r in refs if r["media_type"] == "video"):
            types.append("video editing")
        elif any(r["media_type"] == "video" for r in refs) and any("motion" in cls._clean(r.get("role")).lower() or "camera" in cls._clean(r.get("role")).lower() for r in refs):
            types.append("reference generation")
        elif any(r["media_type"] == "picture" for r in refs):
            types.append("reference generation")
        elif refs:
            types.append("reference generation")
        if any(r["media_type"] == "audio" and r["relationship"] in {"fully_copy", "partially_copy"} for r in refs):
            types.append("audio reuse")
        if any(r["media_type"] == "audio" and r["relationship"] in {"reference", "weak_reference"} for r in refs):
            types.append("audio reference")
        if cls._clean(shot.get("continuity_mode")).lower() in {"continuation", "chained"} and any(r["role"] in {"retake_start_frame", "retake_end_frame"} for r in refs):
            types.append("video continuation")
        if not types:
            types.append("cinematic shot generation")
        # stable de-duplication
        return list(dict.fromkeys(types))

    @classmethod
    def _summary(cls, plan: dict[str, Any], shot: dict[str, Any], refs: list[dict[str, Any]]) -> str:
        time_of_day = cls._clean(shot.get("time_of_day"))
        weather = cls._clean(shot.get("weather"))
        if time_of_day.casefold() == "unspecified":
            time_of_day = ""
        if weather.casefold() == "unspecified":
            weather = ""
        parts = [
            "[" + " + ".join(cls._task_types(refs, shot)) + "]",
            f"Scene: {cls._clean(shot.get('scene_id'))}",
            f"Shot: {cls._clean(shot.get('shot_id'))}",
            f"Location: {cls._clean(shot.get('location'))}",
            f"Time: {time_of_day}" if time_of_day else "",
            f"Weather: {weather}" if weather else "",
            f"Duration: {float(shot.get('duration_seconds', 0.0) or 0.0):.3f} seconds",
            f"Continuity mode: {cls._clean(shot.get('continuity_mode') or 'chained')}",
        ]
        production = cls._clean(plan.get("production_id"))
        if production:
            parts.insert(1, f"Production: {production}")
        if refs:
            relationships = "; ".join(
                f"{ref['label']} {ref['role']} ({ref['relationship']})"
                for ref in refs
            )
            parts.append(f"Reference relationships: {relationships}")
        return "; ".join(x for x in parts if x and not x.endswith(": ")) + "."

    @classmethod
    def _visible_identity_keys(cls, plan: dict[str, Any], shot: dict[str, Any]) -> set[str]:
        keys: set[str] = set()
        for value in (shot.get("character_ids", []) or []) + (shot.get("characters", []) or []):
            keys |= cls._character_identity_keys(plan, value)
        return keys

    @classmethod
    def _continuity_entries(
        cls,
        plan: dict[str, Any],
        shot: dict[str, Any],
        continuity: Any,
    ) -> list[tuple[str, str]]:
        """Return typed, visibility-validated continuity entries for this shot.

        Character-specific state_description requires a non-empty typed
        character_ids list whose identities are all authorized visible IDs for
        this shot. An empty/missing character_ids never authorizes character
        prose. Environment/object continuity uses typed environment fields and
        environment_state_description.
        """
        if not isinstance(continuity, dict):
            return []
        visible_keys = cls._visible_identity_keys(plan, shot)
        entries: list[tuple[str, Any]] = []
        for key, label in (
            ("location", "location"),
            ("lighting", "lighting"),
            ("environment", "environment"),
            ("camera_side", "camera side"),
        ):
            value = cls._clean(continuity.get(key))
            if value:
                entries.append((label, value))
        environment_state = cls._clean(continuity.get("environment_state_description"))
        if environment_state:
            entries.append(("environment state", environment_state))
        state_description = cls._clean(continuity.get("state_description"))
        if state_description:
            state_refs = continuity.get("character_ids")
            if isinstance(state_refs, list) and len(state_refs) > 0 and visible_keys:
                state_keys: set[str] = set()
                for ref in state_refs:
                    state_keys |= cls._character_identity_keys(plan, ref)
                if state_keys and state_keys.issubset(visible_keys):
                    entries.append(("state", state_description))
        return entries

    @classmethod
    def _typed_continuity_notes(cls, plan: dict[str, Any], shot: dict[str, Any]) -> str:
        notes = cls._clean(shot.get("continuity_notes"))
        if not notes:
            return ""
        visible_keys = cls._visible_identity_keys(plan, shot)
        char_ids = shot.get("continuity_character_ids")
        env_refs = shot.get("continuity_environment_refs")
        if isinstance(char_ids, list) and char_ids:
            char_keys: set[str] = set()
            for ref in char_ids:
                char_keys |= cls._character_identity_keys(plan, ref)
            if visible_keys and char_keys and char_keys.issubset(visible_keys):
                return notes
            return ""
        if isinstance(char_ids, list) and not char_ids:
            if isinstance(env_refs, list) and any(cls._clean(v) for v in env_refs):
                return notes
            return ""
        if isinstance(env_refs, list) and any(cls._clean(v) for v in env_refs):
            return notes
        return ""

    @classmethod
    def _retention_analysis(
        cls,
        shot: dict[str, Any],
        refs: list[dict[str, Any]],
        plan: dict[str, Any] | None = None,
    ) -> str:
        continuity = shot.get("continuity_start_state", {})
        required: list[str] = []
        for ref in refs:
            required.append(
                f"{ref['label']}: {ref['relationship']} - {ref['description'] or ref['role']}."
            )
        for label, value in cls._continuity_entries(plan or {}, shot, continuity):
            required.append(f"Preserve {label}: {value}.")
        props = cls._list_text(continuity.get("props", [])) if isinstance(continuity, dict) else ""
        if props:
            required.append(f"Preserve required props: {props}.")
        typed_notes = cls._typed_continuity_notes(plan or {}, shot)
        if typed_notes:
            required.append(f"Continuity notes: {typed_notes}.")
        if not required:
            required.append("Preserve established identity, wardrobe, setting, lighting, chronology, and scene-state continuity.")
        return " ".join(required)

    @classmethod
    def _dialogue_lines(cls, plan: dict[str, Any], shot: dict[str, Any]) -> list[str]:
        lines: list[str] = []
        speaker_map = cls._speaker_map(shot)
        for event in shot.get("dialogue_events", []) or []:
            if not isinstance(event, dict):
                continue
            text = str(event.get("text", "") or "").strip()
            speaker_name = cls._speaker_name(event)
            raw_speaker = cls._clean(
                event.get("speaker_id") or event.get("speaker") or event.get("speaker_name") or speaker_name
            )
            speaker_id = speaker_map.get(raw_speaker, raw_speaker if re.fullmatch(r"S\d+", raw_speaker) else "")
            if not speaker_id:
                resolved_name = EntityResolver.resolve_character_name(
                    speaker_name, [c for c in (plan.get("characters", []) or []) if isinstance(c, dict)]
                ) or speaker_name
                for raw_key, mapped in speaker_map.items():
                    if EntityResolver.normalize(raw_key) == EntityResolver.normalize(resolved_name):
                        speaker_id = mapped
                        break
            if not text or not speaker_id:
                continue
            language = cls._language(plan, shot, event)
            start = float(event.get("start_seconds", 0.0) or 0.0)
            end = float(event.get("end_seconds", 0.0) or 0.0)
            timing = f" at {start:.2f} seconds" if end <= start else f" from {start:.2f} to {end:.2f} seconds"
            speaker_phrase = f"{speaker_name} ({speaker_id})" if speaker_name else f"({speaker_id})"
            continuation = " Continue this dialogue into the next shot." if bool(event.get("continues_to_next_shot", False)) else ""
            visible_keys = cls._visible_identity_keys(plan, shot)
            speaker_keys = set()
            for ref in (event.get("speaker_id"), speaker_name):
                if cls._clean(ref):
                    speaker_keys |= cls._character_identity_keys(plan, ref)
            speaker_is_visible = bool(speaker_keys & visible_keys) if visible_keys else False
            if is_remote_delivery(event.get("delivery", "in_person")):
                line = f"At{timing}, {speaker_phrase} is heard over an established in-world remote channel; do not show a physical source body. Show a projection or hologram only if the story explicitly establishes one. The audible line is <d>[{language}] {text}</d>.{continuation}"
            elif not speaker_is_visible:
                line = (
                    f"At{timing}, {speaker_phrase} is heard as an OFF-CAMERA in-person voice; this speaker is absent from the shot's "
                    "authorized visible character_ids, so render only the voice and do not depict the speaker's face, body, or physical "
                    f"source. The audible line is <d>[{language}] {text}</d>.{continuation}"
                )
            else:
                line = f"At{timing}, {speaker_phrase} says <d>[{language}] {text}</d>.{continuation}"
            lines.append(line)
        if not lines:
            speech = cls._clean(shot.get("speech_text"))
            if speech:
                lines.append(f"Spoken dialogue: <d>[{cls._language(plan, shot)}] {speech}</d>.")
        return lines

    @classmethod
    def _detailed_description(cls, plan: dict[str, Any], shot: dict[str, Any], refs: list[dict[str, Any]]) -> str:
        scene: dict[str, Any] = {}
        target_scene = cls._clean(shot.get("scene_id"))
        for candidate in plan.get("scenes", []) or []:
            if isinstance(candidate, dict) and cls._clean(candidate.get("scene_id")) == target_scene:
                scene = candidate
                break

        description = (
            cls._clean(shot.get("detailed_description"))
            or cls._clean(shot.get("visual_prompt"))
            or cls._clean(shot.get("action"))
        )
        if not description:
            description = "Depict the required story action continuously in playback order."

        visual_analysis = plan.get("reference_visual_analysis", {}) or {}
        if isinstance(visual_analysis, dict):
            cues: list[str] = []
            for item in visual_analysis.values():
                if isinstance(item, dict):
                    cue = cls._clean(item.get("description"))
                    if cue:
                        cues.append(cue)
            if cues:
                description += " Reference-derived visible cues: " + "; ".join(cues[:4]) + "."

        paragraphs = [f"[Shot 1] {description}"]
        camera = ", ".join(
            x for x in (
                cls._clean(shot.get("camera_shot")),
                cls._clean(shot.get("camera_movement")),
                cls._clean(shot.get("lens_and_depth_of_field")),
                cls._clean(shot.get("composition_notes")),
            ) if x
        )
        if camera:
            paragraphs.append(f"Camera and composition: {camera}.")

        environment = ", ".join(
            x for x in (
                cls._clean(shot.get("location")),
                cls._clean(scene.get("atmosphere")),
                cls._list_text(scene.get("environment_details", []), 8),
                cls._list_text(scene.get("key_props", []), 8),
            ) if x
        )
        if environment:
            paragraphs.append(f"Environment: {environment}.")

        lighting = ", ".join(
            x for x in (
                cls._clean(shot.get("lighting") or scene.get("lighting")),
                cls._clean(shot.get("color_temperature") or scene.get("color_temperature")),
                cls._clean(shot.get("mood") or scene.get("mood")),
            ) if x
        )
        if lighting:
            paragraphs.append(f"Lighting and visual tone: {lighting}.")

        continuity = shot.get("continuity_start_state", {})
        if isinstance(continuity, dict):
            continuity_items = [
                f"{label.replace(' ', '_')}={value}"
                for label, value in cls._continuity_entries(plan, shot, continuity)
            ]
            props = cls._list_text(continuity.get("props", []), 8)
            if props:
                continuity_items.append(f"props={props}")
            if continuity_items:
                paragraphs.append("Continuity state: " + "; ".join(continuity_items) + ".")

        if refs:
            effect_lines = []
            for ref in refs:
                owner = f" for {ref['character_name']}" if ref.get("character_name") else ""
                effect_lines.append(
                    f"{ref['label']} affects the shot{owner} as {ref['role']} with {ref['relationship']} semantics."
                )
            paragraphs.append("Reference application: " + " ".join(effect_lines))

        dialogue = cls._dialogue_lines(plan, shot)
        if dialogue:
            paragraphs.extend(dialogue)

        action = cls._clean(shot.get("action"))
        if action and action.lower() not in description.lower():
            paragraphs.append(f"Action and state change: {action}.")

        return " ".join(p.strip() for p in paragraphs if p.strip())

    @classmethod
    def _soundscape(cls, shot: dict[str, Any], refs: list[dict[str, Any]]) -> str:
        value = cls._clean(shot.get("overall_soundscape"))
        audio_refs = [r for r in refs if r["media_type"] == "audio"]
        if value:
            if audio_refs:
                return value.rstrip(".") + ". Audio references in effect: " + "; ".join(
                    f"{r['label']} ({r['role']}, {r['relationship']})" for r in audio_refs
                ) + "."
            return value
        if audio_refs:
            return "Natural location ambience and physical sounds appropriate to the described action, with " + "; ".join(
                f"{r['label']} used as {r['role']} ({r['relationship']})" for r in audio_refs
            ) + "."
        return "Natural location ambience and physical sounds appropriate to the described action."

    @classmethod
    def _music(cls, shot: dict[str, Any], refs: list[dict[str, Any]]) -> str:
        value = cls._clean(shot.get("non_diegetic_music"))
        music_refs = [
            r for r in refs
            if r["media_type"] == "audio" and any(token in r["role"].lower() for token in ("music", "score", "soundtrack"))
        ]
        if value:
            if music_refs:
                return value.rstrip(".") + ". Related references: " + "; ".join(
                    f"{r['label']} ({r['relationship']})" for r in music_refs
                ) + "."
            return value
        if music_refs:
            return "Non-diegetic music uses " + "; ".join(
                f"{r['label']} as {r['role']} ({r['relationship']})" for r in music_refs
            ) + "."
        return "No non-diegetic music unless required by the production plan."

    @classmethod
    def _validate_visible_subject_contract(cls, shot: dict[str, Any]) -> None:
        visible_ids = [cls._clean(v) for v in (shot.get("character_ids", []) or []) if cls._clean(v)]
        if "action_character_ids" in shot:
            action_ids = [cls._clean(v) for v in (shot.get("action_character_ids", []) or []) if cls._clean(v)]
            if not set(action_ids).issubset(set(visible_ids)):
                raise ValueError(
                    f"Context-IR shot action_character_ids {action_ids!r} must be a subset "
                    f"of visible character_ids {visible_ids!r}."
                )
        elif "character_ids" in shot and not visible_ids and (
            cls._clean(shot.get("action"))
            or cls._clean(shot.get("visual_prompt"))
            or cls._clean(shot.get("detailed_description"))
        ):
            raise ValueError(
                "Context-IR cannot compile an unbound empty-character shot without an explicit action_character_ids contract."
            )

    @classmethod
    def _canonical_input_prompt(cls, plan: dict[str, Any], shot: dict[str, Any], refs: list[dict[str, Any]]) -> str:
        """Build the one canonical multimodal intent consumed by the local H3 Context-IR compiler."""
        lines: list[str] = []
        story = cls._clean(plan.get("story") or shot.get("story"))
        if story:
            lines.append(f"Production story context: {story}")
        ids = []
        scene_id = cls._clean(shot.get("scene_id"))
        shot_id = cls._clean(shot.get("shot_id"))
        if scene_id: ids.append(f"scene={scene_id}")
        if shot_id: ids.append(f"shot={shot_id}")
        if ids: lines.append("Target shot: " + "; ".join(ids) + ".")
        visible_ids = [cls._clean(x) for x in (shot.get("character_ids", []) or []) if cls._clean(x)]
        visible_refs = visible_ids or [cls._clean(x) for x in (shot.get("characters", []) or []) if cls._clean(x)]
        if visible_refs:
            visible_labels = []
            for value in visible_refs:
                matched = cls._find_character(plan, value)
                display = cls._clean(matched.get("name")) or value
                visible_labels.append(f"{display} ({value})")
            lines.append(
                "Target shot visibility constraint: only these production-plan characters may appear or be visible in this shot: "
                + ", ".join(dict.fromkeys(visible_labels))
                + ". Do not depict any other CAST member."
            )
            action_ids = [cls._clean(x) for x in (shot.get("action_character_ids", []) or []) if cls._clean(x)]
            if action_ids:
                action_labels = []
                for value in action_ids:
                    matched = cls._find_character(plan, value)
                    display = cls._clean(matched.get("name")) or value
                    action_labels.append(f"{display} ({value})")
                lines.append(
                    "Action-performing characters: only these characters may perform the shot action: "
                    + ", ".join(dict.fromkeys(action_labels))
                    + ". Other visible characters may appear only as passive background/context and must not perform the action."
                )
            else:
                lines.append(
                    "Action-performing characters: none. No visible character may perform the shot action; "
                    "the action belongs to the environment/object or is non-character action."
                )
        else:
            lines.append(
                "Target shot visibility constraint: NO CAST characters are permitted to appear, act, or be visible in this shot; "
                "depict only the established environment/object detail, with no faces, bodies, or character actions, "
                "even when characters are mentioned elsewhere in the story context."
            )
        setting_values = (
            cls._clean(shot.get("location")),
            cls._clean(shot.get("time_of_day")),
            cls._clean(shot.get("weather")),
            cls._clean(shot.get("mood")),
        )
        setting = ", ".join(x for x in setting_values if x and x.casefold() != "unspecified")
        if setting: lines.append(f"Setting and tone: {setting}.")
        character_refs = [cls._clean(x) for x in (shot.get("character_ids", []) or []) if cls._clean(x)]
        if not character_refs:
            character_refs = [cls._clean(x) for x in (shot.get("characters", []) or []) if cls._clean(x)]
        character_labels = []
        for value in character_refs:
            matched = cls._find_character(plan, value)
            character_labels.append(cls._clean(matched.get("name")) or value)
        if character_labels:
            lines.append("Characters present: " + ", ".join(dict.fromkeys(character_labels)) + ".")
        action = cls._clean(shot.get("detailed_description") or shot.get("visual_prompt") or shot.get("action"))
        instruction = cls._clean(shot.get("context_ir_instruction"))
        if action: lines.append(f"Desired visual action: {action}")
        if instruction and instruction not in action: lines.append(f"Special generation instruction: {instruction}")
        camera = ", ".join(x for x in (cls._clean(shot.get("camera_shot")), cls._clean(shot.get("camera_angle")), cls._clean(shot.get("camera_movement")), cls._clean(shot.get("lens_and_depth_of_field")), cls._clean(shot.get("composition_notes"))) if x)
        if camera: lines.append(f"Camera and composition: {camera}.")
        lighting = ", ".join(x for x in (cls._clean(shot.get("lighting")), cls._clean(shot.get("color_temperature")), cls._clean(shot.get("style")), cls._clean(shot.get("visual_style"))) if x)
        if lighting: lines.append(f"Lighting and visual style: {lighting}.")
        continuity = shot.get("continuity_start_state", {})
        if isinstance(continuity, dict):
            ci = [
                f"{label.replace(' ', '_')}={value}"
                for label, value in cls._continuity_entries(plan, shot, continuity)
            ]
            props=cls._list_text(continuity.get("props",[]),8)
            if props: ci.append(f"props={props}")
            if ci: lines.append("Continuity to preserve: " + "; ".join(ci) + ".")
        if refs:
            lines.append("Reference inputs and their intended semantic roles, in the exact order supplied to H3:")
            for ref in refs:
                owner=f" for {ref['character_name']}" if cls._clean(ref.get("character_name")) else ""
                lines.append(f"{ref['label']} ({ref['media_type']}){owner}: role={ref['role']}; relationship={ref['relationship']}; purpose={ref['description']}.")
        subject_definitions=cls._subject_definitions(plan,shot,refs)
        summary=cls._summary(plan,shot,refs)
        retention=cls._retention_analysis(shot,refs,plan)
        detailed=cls._detailed_description(plan,shot,refs)
        soundscape=cls._soundscape(shot,refs)
        music=cls._music(shot,refs)
        lines.append(f"Subject definitions: {subject_definitions}")
        lines.append(f"Shot summary: {summary}")
        lines.append(f"Retention requirements: {retention}")
        lines.append(f"Detailed description: {detailed}")
        dialogue=cls._dialogue_lines(plan,shot)
        if dialogue:
            lines.append("Dialogue and speech timing:")
            lines.extend(dialogue)
        lines.append(f"Overall soundscape: {soundscape}")
        lines.append(f"Non-diegetic music: {music}")
        duration=float(shot.get("duration_seconds",0.0) or 0.0)
        if duration>0: lines.append(f"Target duration: {duration:.3f} seconds.")
        lines.append("Use the supplied references for their stated roles, preserve identity and temporal continuity, and generate the intended shot without inventing a different scene.")
        return "\n".join(line.strip() for line in lines if line.strip()).strip()

    @classmethod
    def validate(cls, context_ir: dict[str, Any]) -> None:
        if not isinstance(context_ir, dict):
            raise TypeError("H3 Context-IR must be a mapping.")
        version=int(context_ir.get("version",0) or 0)
        expected_version = cls.configured_version()
        if version != expected_version:
            raise ValueError(f"Unsupported H3 Context-IR version: {version}; expected {expected_version}.")
        if cls._clean(context_ir.get("mode")).lower() != "ref2va":
            raise ValueError("H3 Context-IR mode must be ref2va for this repository.")
        prompt=cls._clean(context_ir.get("context_ir_input"))
        if not prompt:
            raise ValueError("H3 Context-IR contains an empty context_ir_input.")
        for section in cls.REQUIRED_SECTIONS:
            if not cls._clean(context_ir.get(section)):
                raise ValueError(f"H3 Context-IR is missing required section: {section}")
        refs=context_ir.get("references",[]) or []
        if not isinstance(refs,list):
            raise ValueError("H3 Context-IR references must be a list.")
        declared={}; counts={"picture":0,"video":0,"audio":0}
        for item in refs:
            if not isinstance(item, dict):
                raise ValueError("H3 Context-IR reference entries must be objects.")
            label = cls._clean(item.get("label"))
            match = cls.REF_PATTERN.fullmatch(label)
            if not match:
                raise ValueError(f"Invalid canonical reference label: {label!r}")
            if label in declared:
                raise ValueError(f"Duplicate Context-IR reference label: {label}")
            kind = match.group(1).lower()
            counts[kind] += 1
            if cls._clean(item.get("media_type")) not in {"", kind}:
                raise ValueError(f"Context-IR reference type mismatch for {label}.")
            rel = cls._clean(item.get("relationship")).lower()
            allowed = cls.AUDIO_RELATIONSHIPS if kind == "audio" else cls.VISUAL_RELATIONSHIPS
            if rel not in allowed:
                raise ValueError(f"Invalid {kind} relationship for {label}: {rel!r}")
            declared[label] = item
        if counts["picture"] > 9 or counts["video"] > 3 or counts["audio"] > 3:
            raise ValueError("Context-IR exceeds Ref2VA per-media reference limits.")
        if sum(counts.values())>12: raise ValueError("Context-IR exceeds the Ref2VA mixed reference limit of 12 files.")
        if counts["audio"] and not (counts["picture"] or counts["video"]): raise ValueError("Ref2VA audio references cannot be the only reference modality.")
        used=set(cls.REF_TOKEN_PATTERN.findall(prompt))
        unknown=sorted(used-set(declared)); missing=sorted(set(declared)-used)
        if unknown: raise ValueError("H3 Context-IR contains undeclared reference labels: "+", ".join(unknown))
        if missing: raise ValueError("H3 Context-IR declares references never described: "+", ".join(missing))
        for item in refs:
            path=cls._clean(item.get("path"))
            if path and path in prompt: raise ValueError(f"Internal reference path leaked into Context-IR input: {path}")
        dialogue_events=context_ir.get("dialogue",[]) or []
        for event in dialogue_events:
            if not isinstance(event,dict): raise ValueError("H3 Context-IR dialogue entries must be objects.")
            sid=cls._clean(event.get("speaker_id"))
            if sid and not re.fullmatch(r"S\d+",sid): raise ValueError(f"Non-canonical speaker ID in Context-IR: {sid}")
        if dialogue_events and "<d>[" not in prompt: raise ValueError("Dialogue-bearing Context-IR input must contain <d>[Language] ...</d> markers.")

    @classmethod
    def input_prompt(cls, context_ir: dict[str, Any]) -> str:
        cls.validate(context_ir)
        return str(context_ir["context_ir_input"]).strip()

    @classmethod
    def prompt(cls, context_ir: dict[str, Any]) -> str:
        return cls.input_prompt(context_ir)

    @classmethod
    def persist_capture(cls, context_ir: dict[str, Any]) -> Path:
        """Persist the compiled local Context-IR for reproducibility."""
        cls.validate(context_ir)
        provenance = dict(context_ir.get("context_ir_provenance", {}) or {})
        capture_path = cls._clean(provenance.get("capture_path"))
        if not capture_path:
            raise ValueError("Local Context-IR has no capture path.")
        target = Path(capture_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(context_ir)
        payload["context_ir_provenance"] = provenance
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(target)
        return target

    def compile(self, plan: dict[str, Any], shot: dict[str, Any]) -> dict[str, Any]:
        self._validate_visible_subject_contract(shot)
        refs=self._canonical_references(shot)
        subject_definitions=self._subject_definitions(plan,shot,refs)
        summary=self._summary(plan,shot,refs)
        retention_analysis=self._retention_analysis(shot,refs,plan)
        detailed_description=self._detailed_description(plan,shot,refs)
        overall_soundscape=self._soundscape(shot,refs)
        non_diegetic_music=self._music(shot,refs)
        speaker_map=self._speaker_map(shot)
        reference_rows=[]
        for ref in refs:
            reference_rows.append({"index":int(ref["index"]),"label":ref["label"],"media_type":ref["media_type"],"binding":f"{ref['label']} {ref['role']}; relationship={ref['relationship']}","role":ref["role"],"relationship":ref["relationship"],"path":ref["path"],"description":ref["description"],"character_name":ref.get("character_name",""),"character_id":ref.get("character_id",""),"priority":int(ref["priority"])})
        dialogue_rows=[]
        for event in shot.get("dialogue_events",[]) or []:
            if not isinstance(event,dict): continue
            raw=self._clean(event.get("speaker_id") or event.get("speaker_name") or event.get("speaker"))
            if not raw: continue
            dialogue_rows.append({"speaker_id":speaker_map.get(raw,raw if re.fullmatch(r"S\d+",raw) else ""),"speaker_name":self._speaker_name(event),"language":self._language(plan,shot,event),"text":str(event.get("text","") or ""),"start_seconds":float(event.get("start_seconds",0.0) or 0.0),"end_seconds":float(event.get("end_seconds",0.0) or 0.0),"delivery":"remote" if is_remote_delivery(event.get("delivery","in_person")) else "in_person"})
        production_id = self._clean(plan.get("production_id"))
        capture_root = str(plan.get("context_ir_capture_root", "") or "").strip()
        if not capture_root and production_id:
            capture_root = str((Path(__file__).resolve().parents[1] / "data" / "production" / production_id / "context_ir").resolve())
        capture_path = ""
        if capture_root:
            safe_shot_id = re.sub(r"[^A-Za-z0-9._-]+", "_", self._clean(shot.get("shot_id"))) or "shot"
            capture_path = str((Path(capture_root).resolve() / f"{safe_shot_id}.json").resolve())
        active_version = self.configured_version()
        result={
            "version":active_version,"mode":"ref2va","story":str(plan.get("story","") or ""),
            "subject_definitions":subject_definitions,
            "summary":summary,
            "retention_analysis":retention_analysis,
            "detailed_description":detailed_description,
            "overall_soundscape":overall_soundscape,
            "non_diegetic_music":non_diegetic_music,
            "scene":{"scene_id":self._clean(shot.get("scene_id")),"location":self._clean(shot.get("location")),"time_of_day":self._clean(shot.get("time_of_day")),"weather":self._clean(shot.get("weather")),"mood":self._clean(shot.get("mood"))},
            "context_ir_input":self._canonical_input_prompt(plan,shot,refs),
            "shot":{"shot_id":self._clean(shot.get("shot_id")),"duration_seconds":float(shot.get("duration_seconds",0.0) or 0.0),"camera":{"shot":self._clean(shot.get("camera_shot")),"angle":self._clean(shot.get("camera_angle")),"movement":self._clean(shot.get("camera_movement")),"lens":self._clean(shot.get("lens_and_depth_of_field"))},"composition":self._clean(shot.get("composition_notes")),"lighting":self._clean(shot.get("lighting")),"action":self._clean(shot.get("action"))},
            "continuity":shot.get("continuity_start_state",{}) or {},"references":reference_rows,"speakers":speaker_map,"dialogue":dialogue_rows,"audio":{"soundscape":self._soundscape(shot,refs),"music":self._music(shot,refs)},
            "context_ir_provenance": {
                "backend": "local_compiler",
                "status": "compiled",
                "compiler": "H3ContextIRCompiler",
                "compiler_version": active_version,
                "base_prompt_sha256": hashlib.sha256(
                    self._canonical_input_prompt(plan, shot, refs).encode("utf-8")
                ).hexdigest(),
                "effective_prompt_sha256": hashlib.sha256(
                    self._canonical_input_prompt(plan, shot, refs).encode("utf-8")
                ).hexdigest(),
                "capture_path": capture_path,
            },
        }
        self.validate(result); return result

