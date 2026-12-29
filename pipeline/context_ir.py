from __future__ import annotations

from pathlib import Path
import os
from typing import Any
import hashlib
import json
import re

from pipeline.reference_manager import music_for_shot
from planner.entity_resolver import EntityResolver
from planner.production_schema import (
    CAMERA_AMPLITUDES,
    CAMERA_ANGLES,
    CAMERA_MOVES,
    CAMERA_SHOTS,
    CAMERA_SPEEDS,
    normalize_choice,
)
from schemas.dialogue import is_remote_delivery


# How each listed pick reads inside the H3 prompt.
_ANGLE_PHRASES = {
    "eye level": "at eye level", "low angle": "from a low angle", "high angle": "from a high angle",
    "overhead": "from directly overhead", "ground level": "from ground level", "dutch angle": "with a dutch tilt",
}
_MOVE_ALIASES = {"static": "static shot", "locked off": "static shot", "dolly in": "push in", "dolly out": "pull out"}
_MOVE_PHRASES = {
    "push in": ("pushes in", "toward"), "pull out": ("pulls out", "away from"),
    "zoom in": ("zooms in", "toward"), "zoom out": ("zooms out", "away from"),
    "pan left": ("pans left", "toward"), "pan right": ("pans right", "toward"),
    "truck left": ("trucks left", "past"), "truck right": ("trucks right", "past"),
    "tilt up": ("tilts up", "toward"), "tilt down": ("tilts down", "toward"),
    "pedestal up": ("pedestals up", "toward"), "pedestal down": ("pedestals down", "toward"),
    "arc shot": ("moves in an arc", "around"), "tracking shot": ("tracks", "following"),
    "shake slightly": ("shakes slightly", "on"), "shake strongly": ("shakes strongly", "on"),
    "roll clockwise": ("rolls clockwise", "on"), "roll counterclockwise": ("rolls counterclockwise", "on"),
}
_POSITION_PHRASES = {
    "left": "at frame left", "center-left": "left of center", "center": "at the center of the frame",
    "center-right": "right of center", "right": "at frame right",
}
_DEPTH_PHRASES = {"foreground": "in the foreground", "midground": "in the midground", "background": "in the background"}
_FACING_PHRASES = {
    "toward camera": "facing the camera", "away from camera": "facing away from the camera",
    "screen left": "facing screen left", "screen right": "facing screen right",
}
_MOVEMENT_PHRASES = {
    "still": "holding that position", "moving screen left": "moving toward screen left",
    "moving screen right": "moving toward screen right", "toward camera": "moving toward the camera",
    "away from camera": "moving away from the camera", "entering from left": "entering from frame left",
    "entering from right": "entering from frame right", "exiting left": "exiting frame left",
    "exiting right": "exiting frame right",
}


def _phrase(table: dict[str, str], value: Any) -> str:
    """The sentence form of a pick; free text from imported JSON is kept as written."""
    text = " ".join(str(value or "").split()).rstrip(". ")
    return table.get(normalize_choice(text, tuple(table)), text)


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
    @staticmethod
    def _clean(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "").strip())

    @classmethod
    def _list_text(cls, value: Any) -> str:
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
        return "; ".join(values)

    @classmethod
    def _labelled(cls, label: str, value: Any) -> str:
        """'Label: a; b' from a list or mapping of authored details, or nothing."""
        text = cls._list_text(list(value.values()) if isinstance(value, dict) else value)
        return f"{label}: {text}" if text else ""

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
        labels: dict[str, str] | None = None,
    ) -> str:
        """Definition lines; ``labels`` is filled with character name -> <Subject N>."""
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
                cls._sentence(value) for value in (
                    character.get("description"),
                    character.get("personality"),
                    cls._labelled("Appearance", appearance),
                    cls._labelled("Wardrobe", clothing),
                    cls._labelled("Marks", character.get("distinctive_features", [])),
                    cls._labelled("Continuity rules", character.get("continuity_rules", [])),
                ) if cls._clean(value)
            ]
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
                sources = []
                for kind, trait in (("picture", "appearance"), ("video", "motion")):
                    found = [r["label"] for r in visual_refs if r["media_type"] == kind]
                    if found:
                        sources.append(f"whose {trait} comes from {' and '.join(found)}")
                opening = f"{subject_label} is {display_name}, {' and '.join(sources)}."
                lines.append(" ".join([opening, *details]))
                defined_reference_labels.update(r["label"] for r in visual_refs)
                if labels is not None:
                    labels[display_name] = subject_label
            elif details:
                # Unreferenced subjects remain ordinary textual subjects rather than
                # inventing a reference-backed <Subject N> label.
                sentence = " ".join([f"{display_name}:", *details])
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
                    who = subject_label if visual_refs else display_name
                    lines.append(f"{who} is the speaker identified as ({speaker_id}) for dialogue in this shot.")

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
                lines.append(f"{ref['label']} is the {role.replace('_', ' ')} image. {cls._sentence(description)}")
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
        """One short paragraph: task type, then what happens. No internal IDs or story dump."""
        action = cls._clean(shot.get("action") or shot.get("visual_prompt") or shot.get("detailed_description"))
        setting = ", ".join(
            value for key in ("location", "time_of_day", "weather")
            if (value := cls._clean(shot.get(key))) and value.casefold() != "unspecified"
        )
        types = cls._task_types(refs, shot)
        if cls._anchor_label(shot, refs):
            types = list(dict.fromkeys(["keyframe completion", *types]))
        parts = ["[" + " + ".join(types) + "]", cls._sentence(action), cls._sentence(setting)]
        return " ".join(part for part in parts if part)

    @classmethod
    def _sentence(cls, value: Any) -> str:
        text = cls._clean(value).rstrip(". ")
        if not text:
            return ""
        return text + ("" if text.endswith(("!", "?")) else ".")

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
        """Return the provider-authored continuity entries for this shot, unfiltered."""
        if not isinstance(continuity, dict):
            return []
        entries: list[tuple[str, str]] = []
        for key, label in (
            ("location", "location"),
            ("lighting", "lighting"),
            ("environment", "environment"),
            ("camera_side", "camera side"),
            ("environment_state_description", "environment state"),
            ("state_description", "state"),
        ):
            value = cls._clean(continuity.get(key))
            if value:
                entries.append((label, value))
        return entries

    @classmethod
    def _typed_continuity_notes(cls, plan: dict[str, Any], shot: dict[str, Any]) -> str:
        return cls._clean(shot.get("continuity_notes"))

    @classmethod
    def _voice_text(cls, plan: dict[str, Any], speaker_id: Any, speaker_name: Any) -> str:
        wanted = {cls._clean(speaker_id), cls._clean(speaker_name)} - {""}
        for character in plan.get("characters", []) or []:
            if not isinstance(character, dict):
                continue
            if wanted & {cls._clean(character.get("character_id")), cls._clean(character.get("name"))}:
                profile = character.get("voice_profile")
                if not isinstance(profile, dict):
                    return ""
                return "; ".join(text for item in profile.values() if (text := cls._clean(item))).rstrip(".")
        return ""

    @classmethod
    def _retention_analysis(
        cls,
        shot: dict[str, Any],
        refs: list[dict[str, Any]],
        plan: dict[str, Any] | None = None,
    ) -> str:
        """One line per reference label, then what must carry over."""
        continuity = shot.get("continuity_start_state", {})
        labels: dict[str, str] = {}
        cls._subject_definitions(plan or {}, shot, refs, labels)
        characters = [c for c in ((plan or {}).get("characters", []) or []) if isinstance(c, dict)]
        anchor = cls._anchor_label(shot, refs)
        required: list[str] = []
        listed: set[str] = set()
        for ref in refs:
            owner = cls._clean(ref.get("character_name") or ref.get("character_id"))
            owner = (EntityResolver.resolve_character_name(owner, characters) or owner) if owner else ""
            subject = next((
                label for name, label in labels.items()
                if owner and EntityResolver.normalize(name) == EntityResolver.normalize(owner)
            ), "")
            kept = cls._sentence(ref["description"] or ref["role"])
            if subject and ref["media_type"] != "audio":
                if subject not in listed:
                    listed.add(subject)
                    required.append(f"{subject} (appears in [Shot 1]): {ref['relationship']} - {kept}")
            elif ref["label"] == anchor:
                required.append(f"{anchor} ([Shot 1] first frame): fully_preserved - {kept}")
            else:
                required.append(f"{ref['label']}: {ref['relationship']} - {kept}")
        props = cls._list_text(continuity.get("props", [])) if isinstance(continuity, dict) else ""
        if props:
            required.append(f"Keep these props: {cls._sentence(props)}")
        notes = cls._typed_continuity_notes(plan or {}, shot)
        if notes:
            required.append(f"Continuity: {cls._sentence(notes)}")
        if not required:
            required.append("Preserve established identity, wardrobe, setting, lighting, chronology, and scene-state continuity.")
        return "\n".join(required)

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
            timing = f"At {start:.2f} seconds" if end <= start else f"From {start:.2f} to {end:.2f} seconds"
            speaker_phrase = f"{speaker_name} ({speaker_id})" if speaker_name else f"({speaker_id})"
            carries_on = bool(event.get("continues_to_next_shot", False))
            if not carries_on and text[-1] not in ".?!…":
                text = text.rstrip(",;:-— ") + "."
            continuation = " The line continues uninterrupted into the next shot." if carries_on else ""
            if event.get("continues_from_previous_shot", False):
                continuation = " The line carries over from the previous shot." + continuation
            voice = cls._voice_text(plan, event.get("speaker_id"), speaker_name)
            if voice:
                continuation = f" Voice: {voice}." + continuation
            visible_keys = cls._visible_identity_keys(plan, shot)
            speaker_keys = set()
            for ref in (event.get("speaker_id"), speaker_name):
                if cls._clean(ref):
                    speaker_keys |= cls._character_identity_keys(plan, ref)
            speaker_is_visible = bool(speaker_keys & visible_keys) if visible_keys else False
            spoken = f"<d>[{language}] {text}</d>"
            if is_remote_delivery(event.get("delivery", "in_person")):
                line = (
                    f"{timing}, {speaker_phrase} says in an off-screen voiceover, heard over an in-world remote channel: "
                    f"{spoken} No visible character's lips move for this line, and no physical source body is shown.{continuation}"
                )
            elif not speaker_is_visible:
                line = (
                    f"{timing}, {speaker_phrase} says in an off-screen voiceover: {spoken} The speaker stays out of frame "
                    f"and every visible character's lips remain closed.{continuation}"
                )
            else:
                line = f"{timing}, {speaker_phrase} says {spoken}{continuation}"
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

        def joined(*values: Any) -> str:
            return ", ".join(text for value in values if (text := cls._clean(value).rstrip(". ")))

        # Style is stated before [Shot 1], built only from authored fields.
        opening: list[str] = []
        style = cls._clean(shot.get("style") or shot.get("visual_style")).rstrip(". ")
        if style:
            opening.append(f"The target video is in this style: {style}.")
        light = joined(shot.get("lighting") or scene.get("lighting"),
                       shot.get("color_temperature") or scene.get("color_temperature"))
        if light:
            opening.append(f"The lighting is {light}.")
        mood = joined(shot.get("mood") or scene.get("mood"))
        if mood:
            opening.append(f"The mood is {mood}.")

        body: list[str] = []
        anchor = cls._anchor_label(shot, refs)
        if anchor:
            body.append(f"The shot begins from {anchor}.")
        body.append(cls._framing_sentence(shot))
        body.append(cls._sentence(description))
        body.extend(cls._blocking_sentences(plan, shot))
        for key, template in (("composition_notes", "The composition: {}."),
                              ("lens_and_depth_of_field", "Lens and focus: {}.")):
            value = cls._clean(shot.get(key)).rstrip(". ")
            if value:
                body.append(template.format(value))

        environment = joined(
            shot.get("location"),
            shot.get("time_of_day") if cls._clean(shot.get("time_of_day")).casefold() != "unspecified" else "",
            shot.get("weather") if cls._clean(shot.get("weather")).casefold() != "unspecified" else "",
            shot.get("background_description"),
            scene.get("atmosphere"),
            cls._list_text(scene.get("environment_details", [])),
            cls._list_text(scene.get("key_props", [])),
        )
        if environment:
            body.append(f"The setting is {environment}.")

        continuity = shot.get("continuity_start_state", {})
        if isinstance(continuity, dict):
            start = "; ".join(
                value.rstrip(". ") if label == "state" else f"{label}: {value.rstrip('. ')}"
                for label, value in cls._continuity_entries(plan, shot, continuity)
            )
            if start:
                body.append(f"At the start: {start}.")

        action = cls._clean(shot.get("action"))
        if action and action.lower().rstrip(". ") not in description.lower():
            body.append(cls._sentence(action))
        instruction = cls._clean(shot.get("context_ir_instruction"))
        if instruction and instruction not in description:
            body.append(cls._sentence(instruction))

        playback = cls._clean(shot.get("playback_speed")).lower()
        if playback in {"slow motion", "fast motion"}:
            body.append(f"The whole shot plays in {playback}.")
        body.append(cls._camera_sentence(shot))
        words = cls._clean(shot.get("on_screen_text")).strip('"').replace('"', "'")
        if words and f'"{words}"' not in description:
            body.append(f'The on-screen text "{words}" is clearly readable.')

        body.extend(cls._dialogue_lines(plan, shot))

        ending = shot.get("continuity_end_state")
        if isinstance(ending, dict):
            ending_text = cls._sentence(ending.get("state_description"))
            if ending_text:
                body.append(f"At the end: {ending_text}")

        body.append(cls._cast_rule(plan, shot))
        text = "\n".join(part for part in (
            " ".join(opening), "[Shot 1] " + " ".join(item.strip() for item in body if item.strip()),
        ) if part)
        labels: dict[str, str] = {}
        cls._subject_definitions(plan, shot, refs, labels)
        return cls._apply_labels(text, labels)

    @classmethod
    def _anchor_label(cls, shot: dict[str, Any], refs: list[dict[str, Any]]) -> str:
        """The picture the video must open on, when the renderer anchors this shot's first frame."""
        guide = str(shot.get("first_frame_guide", "") or "")
        return next((
            ref["label"] for ref in refs
            if guide and ref["media_type"] == "picture" and str(ref["path"]) == guide
        ), "")

    @classmethod
    def _apply_labels(cls, text: str, labels: dict[str, str]) -> str:
        """Call referenced characters <Subject N>, leaving spoken words and quoted text alone."""
        titles = {"the", "old", "young", "dr", "mr", "mrs", "ms", "captain", "professor", "little", "uncle", "aunt"}
        names = dict(labels)
        firsts = [name.split()[0] for name in labels if len(name.split()) > 1]
        for name, label in labels.items():
            first = name.split()[0]
            if (first != name and firsts.count(first) == 1 and first not in labels
                    and len(first) > 2 and first.rstrip(".").lower() not in titles):
                names[first] = label
        if not names:
            return text
        pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True)) + r")\b"
        )
        parts = re.split(r'(<d>.*?</d>|"[^"]*")', text)
        parts[::2] = [pattern.sub(lambda match: names[match.group(0)], part) for part in parts[::2]]
        return "".join(parts)

    @classmethod
    def _framing_sentence(cls, shot: dict[str, Any]) -> str:
        size = cls._clean(shot.get("camera_shot")).rstrip(". ")
        known = normalize_choice(size, CAMERA_SHOTS) or normalize_choice(f"{size} shot", CAMERA_SHOTS)
        if known:
            size = f"{'an' if known.startswith(('extreme', 'over')) else 'a'} {known}"
        angle = cls._clean(shot.get("camera_angle")).rstrip(". ")
        listed = normalize_choice(shot.get("camera_angle"), CAMERA_ANGLES)
        angle = _ANGLE_PHRASES.get(listed, cls._clean(shot.get("camera_angle")).rstrip(". "))
        if size and listed:
            return f"The framing is {size} {angle}."
        parts = [f"The framing is {size}."] if size else []
        if angle:
            parts.append(f"The shot is seen {angle}." if listed else f"The camera angle is {angle}.")
        return " ".join(parts)

    @classmethod
    def _camera_sentence(cls, shot: dict[str, Any]) -> str:
        """Camera motion as one sentence: type, then amplitude, speed and what it moves toward."""
        raw = cls._clean(shot.get("camera_movement")).rstrip(". ")
        move = _MOVE_ALIASES.get(raw.lower(), normalize_choice(raw, CAMERA_MOVES))
        target = cls._clean(shot.get("camera_target")).rstrip(". ")
        if move == "static shot":
            return f"The camera holds still in a static shot{' on ' + target if target else ''}."
        if move:
            phrase, preposition = _MOVE_PHRASES[move]
            sentence = f"The camera {phrase}"
        elif raw:
            preposition = "toward"
            sentence = f"The camera movement is {raw}"
        else:
            return ""
        amplitude = normalize_choice(shot.get("camera_amplitude"), CAMERA_AMPLITUDES, "normal")
        speed = normalize_choice(shot.get("camera_speed"), CAMERA_SPEEDS, "normal")
        if amplitude:
            sentence += f" with {amplitude} amplitude"
        if speed:
            sentence += f" at {speed} speed"
        if target:
            sentence += f" {preposition} {target}"
        return sentence + "."

    @classmethod
    def _blocking_sentences(cls, plan: dict[str, Any], shot: dict[str, Any]) -> list[str]:
        sentences = []
        for item in shot.get("blocking", []) or []:
            if not isinstance(item, dict):
                continue
            character = cls._find_character(plan, cls._clean(item.get("character_id")))
            name = cls._clean(character.get("name")) or cls._clean(item.get("character_id"))
            place = " ".join(part for part in (
                _phrase(_POSITION_PHRASES, item.get("position")),
                _phrase(_DEPTH_PHRASES, item.get("depth")),
            ) if part)
            details = ", ".join(part for part in (
                place,
                _phrase(_FACING_PHRASES, item.get("facing")),
                _phrase(_MOVEMENT_PHRASES, item.get("movement")),
            ) if part)
            if name and details:
                sentences.append(f"{name} is {details}.")
        return sentences

    @classmethod
    def _cast_rule(cls, plan: dict[str, Any], shot: dict[str, Any]) -> str:
        """Who may be seen and who may act, stated once."""
        def names(values: Any) -> str:
            found = [
                cls._clean(cls._find_character(plan, value).get("name")) or cls._clean(value)
                for value in values or [] if cls._clean(value)
            ]
            return ", ".join(dict.fromkeys(found))

        visible = names(shot.get("character_ids") or shot.get("characters"))
        if not visible:
            return "No person appears on screen; show only the environment or object."
        actors = names(shot.get("action_character_ids"))
        acting = f"Only {actors} performs the action." if actors else "No character performs the action."
        return f"Only these characters appear on screen: {visible}. {acting}"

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
            return "Audio references in effect: " + "; ".join(
                f"{r['label']} used as {r['role']} ({r['relationship']})" for r in audio_refs
            ) + "."
        return "N/A"

    @classmethod
    def _music(cls, shot: dict[str, Any], refs: list[dict[str, Any]], plan: dict[str, Any] | None = None) -> str:
        # An uploaded soundtrack is mixed over the finished film, so H3 must not compose a second one.
        if music_for_shot(plan or {}, shot):
            return "N/A"
        value = cls._clean(shot.get("non_diegetic_music"))
        if value.casefold().rstrip(". ") in {"none", "n/a", "no music"}:
            value = ""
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
        return "N/A"

    @classmethod
    def _canonical_input_prompt(cls, plan: dict[str, Any], shot: dict[str, Any], refs: list[dict[str, Any]]) -> str:
        """The text H3 receives: the six reference-mode sections of MiniMax's prompt guide, in order."""
        subjects = cls._subject_definitions(plan, shot, refs)
        detailed = cls._detailed_description(plan, shot, refs)
        sections = (
            ("subject_definitions", subjects),
            ("summary", cls._summary(plan, shot, refs)),
            ("retention_analysis", cls._retention_analysis(shot, refs, plan)),
            ("detailed_description", detailed),
            ("overall_soundscape", cls._soundscape(shot, refs)),
            ("non_diegetic_music", cls._music(shot, refs, plan)),
        )
        return "\n\n".join(f"{name}:\n{text.strip()}" for name, text in sections)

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

    @classmethod
    def _apply_look(cls, plan: dict[str, Any], shot: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Copies of plan and shot carrying the film's art style and this scene's outfits."""
        style = cls._clean(plan.get("visual_style"))
        if style and not cls._clean(shot.get("style") or shot.get("visual_style")):
            shot = {**shot, "visual_style": style.rstrip(".")}
        outfits: dict[str, str] = {}
        for scene in plan.get("scenes", []) or []:
            if isinstance(scene, dict) and str(scene.get("scene_id", "")) == str(shot.get("scene_id", "")):
                outfits = {str(key).casefold(): cls._clean(value)
                           for key, value in (scene.get("wardrobe") or {}).items() if cls._clean(value)}
        if outfits:
            characters = []
            for character in plan.get("characters", []) or []:
                outfit = (outfits.get(str(character.get("character_id", "")).casefold())
                          or outfits.get(str(character.get("name", "")).casefold()))
                characters.append({**character, "clothing": {"summary": outfit}} if outfit else character)
            plan = {**plan, "characters": characters}
        return plan, shot

    def compile(self, plan: dict[str, Any], shot: dict[str, Any]) -> dict[str, Any]:
        plan, shot = self._apply_look(plan, shot)
        refs=self._canonical_references(shot)
        subject_definitions=self._subject_definitions(plan,shot,refs)
        summary=self._summary(plan,shot,refs)
        retention_analysis=self._retention_analysis(shot,refs,plan)
        detailed_description=self._detailed_description(plan,shot,refs)
        overall_soundscape=self._soundscape(shot,refs)
        non_diegetic_music=self._music(shot,refs,plan)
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
            "continuity":shot.get("continuity_start_state",{}) or {},"references":reference_rows,"speakers":speaker_map,"dialogue":dialogue_rows,"audio":{"soundscape":self._soundscape(shot,refs),"music":self._music(shot,refs,plan)},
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
