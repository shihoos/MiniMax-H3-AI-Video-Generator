"""Compact structured Story Architect plan.

The JSON object is the authoritative plan representation.  Scene state is deliberately
limited to dramatic purpose, setting, visible cast and the event/cause.  There are no
entry/exit snapshots for knowledge, object custody, location or presence: those repeated
inventories were redundant, expensive to author and brittle to validate.

The production visual-continuity ledger is separate and is not represented here.
"""
from __future__ import annotations

import json
import re

PLOT_TEXT_FIELDS = (
    "logline", "protagonist_goal", "opposition", "pressure", "story_engine", "reversal",
    "climax_choice", "resolution", "relationships", "named_entities", "key_objects",
)
SCENE_TEXT_FIELDS = ("purpose", "setting", "event", "next_cause")
SCENE_LIST_FIELDS = ("on_screen_present",)
SCENE_ORDER = ("purpose", "setting", "on_screen_present", "event", "next_cause")
AUTHORED_SCENE_FIELDS = ("purpose", "setting", "on_screen_present", "event", "next_cause")
KINDS = ("person", "animal", "embodied agent")


def blueprint_json_schema(scene_count: int) -> dict:
    def text(max_length: int | None = None, min_length: int = 1) -> dict:
        value = {"type": "string", "minLength": int(min_length)}
        if max_length is not None:
            value["maxLength"] = int(max_length)
        return value

    names = {"type": "array", "items": text(80)}
    cast_item = {
        "type": "object",
        "properties": {
            "name": text(80),
            "kind": {"type": "string", "enum": list(KINDS)},
            "role": text(100),
            "wants": text(200),
            "pressure": text(200),
            "voice": text(100),
            "aliases": names,
            "fate": {"type": "string", "enum": ["survives", "dies"]},
            "death_scene": {"type": "integer", "minimum": 0, "maximum": scene_count},
        },
        "required": ["name", "kind", "role", "wants", "pressure", "voice", "aliases", "fate", "death_scene"],
        "additionalProperties": False,
    }
    scene_props = {
        "purpose": text(180, 56),
        "setting": text(160),
        "on_screen_present": names,
        "event": text(520),
        "next_cause": text(280),
    }
    scene_item = {
        "type": "object",
        "properties": scene_props,
        "required": list(AUTHORED_SCENE_FIELDS),
        "additionalProperties": False,
    }
    payoff_item = {
        "type": "object",
        "properties": {
            "plant_scene": {"type": "integer", "minimum": 1, "maximum": scene_count},
            "plant": text(260),
            "payoff_scene": {"type": "integer", "minimum": 1, "maximum": scene_count},
            "payoff": text(260),
        },
        "required": ["plant_scene", "plant", "payoff_scene", "payoff"],
        "additionalProperties": False,
    }
    properties = {
        "cast": {"type": "array", "minItems": 1, "items": cast_item},
    }
    plot_text_limits = {
        "logline": 320, "protagonist_goal": 240, "opposition": 420, "pressure": 360,
        "story_engine": 420, "reversal": 360, "climax_choice": 480, "resolution": 360,
        "relationships": 300, "named_entities": 300, "key_objects": 360,
    }
    for key in PLOT_TEXT_FIELDS:
        properties[key] = text(plot_text_limits.get(key, 420))
    properties["setup_payoff_map"] = {"type": "array", "minItems": 1, "items": payoff_item}
    properties["scenes"] = {
        "type": "array", "minItems": scene_count, "maxItems": scene_count, "items": scene_item,
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def blueprint_response_format(scene_count: int) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {"name": "story_blueprint", "strict": True, "schema": blueprint_json_schema(scene_count)},
    }


def parse_blueprint_json(raw: str) -> dict | None:
    """Return the decoded plan, or None when ``raw`` is not a JSON object."""
    value = str(raw or "").strip()
    value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE).strip()
    if not value.startswith("{"):
        return None
    try:
        data = json.loads(value)
    except ValueError as exc:
        raise RuntimeError(f"Story Architect returned malformed JSON ({exc}).") from exc
    return data if isinstance(data, dict) else None


def _clean(value: object) -> str:
    """Normalize a value for the legacy line-oriented prompt representation."""
    value_text = re.sub(r"\s+", " ", str(value if value is not None else "")).strip()
    return value_text.replace(";", ",").replace("|", "/").strip()


def _join(values: object) -> str:
    items = [_clean(v) for v in (values if isinstance(values, list) else [values]) if _clean(v)]
    return ", ".join(items) if items else "none"


def derive_on_screen_scenes(
    name: str, aliases: list[str], scenes: list[dict], shared_parts: set[str] | None = None,
) -> list[int]:
    """Return scenes whose visible-cast list names this character or a declared alias."""
    shared_parts = shared_parts or set()
    parts = [t for t in re.split(r"\s+", name) if len(t) > 2 and t.casefold() not in shared_parts]
    needles = [x.casefold() for x in [name] + [a for a in aliases if a] + parts]
    found: list[int] = []
    for number, scene in enumerate(scenes, 1):
        present = scene.get("on_screen_present") or []
        present = present if isinstance(present, list) else [present]
        haystack = [re.sub(r"\s+", " ", str(p)).strip().casefold() for p in present]
        if any(
            h == needle or re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", h)
            for h in haystack for needle in needles
        ):
            found.append(number)
    return found


def _as_list(value: object) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return [re.sub(r"\s+", " ", str(v)).strip() for v in values if str(v or "").strip()]


def resolve_scenes(data: dict) -> list[dict]:
    """Return independent scene dictionaries; no inferred entry/exit ledger is created."""
    raw_scenes = data.get("scenes") or []
    return [dict(scene) for scene in raw_scenes if isinstance(scene, dict)]


def render_blueprint_text(data: dict, scene_count: int, dropped: list[str] | None = None) -> str:
    """Render the compact canonical JSON plan for Author and Shot Director prompt context."""
    scenes = resolve_scenes(data)
    if len(scenes) != scene_count:
        raise RuntimeError(f"Story Architect returned {len(scenes)} scenes; exactly {scene_count} are required.")

    entries: list[str] = []
    gone: list[str] = []
    cast = [member for member in (data.get("cast") or []) if isinstance(member, dict)]
    part_owners: dict[str, int] = {}
    for member in cast:
        for token in {t.casefold() for t in re.split(r"\s+", _clean(member.get("name"))) if len(t) > 2}:
            part_owners[token] = part_owners.get(token, 0) + 1
    shared = {token for token, count in part_owners.items() if count > 1}

    for member in cast:
        name = re.sub(r"[()]", "", _clean(member.get("name")))
        aliases = [_clean(alias) for alias in (member.get("aliases") or []) if _clean(alias)]
        scene_numbers = derive_on_screen_scenes(name, aliases, scenes, shared)
        if not scene_numbers:
            gone.append(name)
            if dropped is not None:
                dropped.append(name)
            continue
        fate = "survives"
        if str(member.get("fate", "")).casefold() == "dies":
            try:
                death = int(member.get("death_scene") or 0)
            except (TypeError, ValueError):
                death = 0
            death = death if 1 <= death <= scene_count else max(scene_numbers)
            fate = f"dies in scene {death:02d}"
        kind = _clean(member.get("kind")).casefold()
        entries.append(
            f"{name} (kind: {kind}; role: {_clean(member.get('role'))}; wants: {_clean(member.get('wants'))}; "
            f"pressure: {_clean(member.get('pressure'))}; voice: {_clean(member.get('voice'))}; "
            f"aliases: {', '.join(aliases) if aliases else 'none'}; "
            f"on-screen scenes: {', '.join(f'{v:02d}' for v in scene_numbers)}; fate: {fate})"
        )

    if not entries:
        raise RuntimeError("Story Architect cast has no characters present in any scene.")
    lines = ["CAST: " + " | ".join(entries)]

    rendered_data = dict(data)
    if gone:
        relationships = _clean(data.get("relationships"))
        prefix = "" if not relationships or relationships.casefold() == "none" else relationships + ". "
        rendered_data["relationships"] = prefix + "Named but never on screen: " + ", ".join(gone)

    def field(label: str, key: str) -> str:
        return f"{label}: {_clean(rendered_data.get(key)) or 'none'}"

    for label, key in (
        ("LOGLINE", "logline"), ("PROTAGONIST_GOAL", "protagonist_goal"), ("OPPOSITION", "opposition"),
        ("PRESSURE", "pressure"), ("STORY_ENGINE", "story_engine"), ("REVERSAL", "reversal"),
        ("CLIMAX_CHOICE", "climax_choice"), ("RESOLUTION", "resolution"),
        ("RELATIONSHIPS", "relationships"), ("NAMED_ENTITIES", "named_entities"), ("KEY_OBJECTS", "key_objects"),
    ):
        lines.append(field(label, key))

    pairs = []
    for item in data.get("setup_payoff_map") or []:
        if not isinstance(item, dict):
            continue
        pairs.append(
            f"PLANT Scene {int(item.get('plant_scene', 0)):02d}: {_clean(item.get('plant'))}; "
            f"PAYOFF Scene {int(item.get('payoff_scene', 0)):02d}: {_clean(item.get('payoff'))}"
        )
    lines.append("SETUP_PAYOFF_MAP: " + " | ".join(pairs))

    for number, scene in enumerate(scenes, 1):
        parts = []
        for key in SCENE_ORDER:
            value = _join(scene.get(key)) if key in SCENE_LIST_FIELDS else (_clean(scene.get(key)) or "none")
            parts.append(f"{key.upper()}={value}")
        lines.append(f"SCENE {number:02d}: " + "; ".join(parts))
    return "\n".join(lines)
