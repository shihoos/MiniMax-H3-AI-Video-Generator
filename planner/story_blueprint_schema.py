"""Schema-constrained Architect output.

The Architect returns JSON that vLLM enforces with a JSON schema. That JSON is the only source of the plan:
``planner.story_contracts.build_plan`` turns it into an immutable ``StoryPlan`` and every validator, the repair, the
audit and the Author prompt read that structure directly. :func:`format_blueprint` is a one-way output adapter that
renders a plan as text for the Author prompt and diagnostics; no code reads that text back.

Nothing here judges story quality. Qwen authors both cast on-screen scene lists and scene presence
by stable character_id; Python preserves them and validates structural consistency.
"""
from __future__ import annotations

import json
import re
import hashlib
from collections import defaultdict
from typing import Any, Mapping

STORY_PLAN_SCHEMA_VERSION = "4.2"
_EVIDENCE_FIELD_SEPARATOR = "\u241e"

PLOT_TEXT_FIELDS = (
    "logline", "protagonist_goal", "opposition", "pressure", "story_engine", "reversal",
    "climax_choice", "resolution", "relationships", "named_entities", "key_objects",
)
FATE_STATUSES = frozenset({"alive", "dead", "unknown", "terminated", "destroyed"})
APPEARANCE_CONTEXTS = frozenset({
    "physical", "flashback", "recording", "hologram", "memory", "remote_voice",
})
CAST_EMBODIMENTS = frozenset({"embodied", "non_embodied", "uncertain"})
SCENE_ORDER = (
    "purpose", "entry_location", "entry_present", "on_screen_present",
    "event", "exit_location", "exit_present", "next_cause",
)
# Qwen authors character IDs in every presence field. Entry state is inherited mechanically
# from the previous scene's Qwen-authored exit_present_ids; Python never infers identity or
# presence from names, name parts, or prose.
AUTHORED_SCENE_FIELDS = (
    "purpose", "on_screen_character_ids", "event", "exit_location", "exit_present_ids", "next_cause",
)
OPENING_FIELDS = ("location", "present_character_ids")
_SCENE_STATE_SOURCES = {
    "purpose": "purpose", "entry_location": "entry_location",
    "entry_present": "entry_character_ids", "on_screen_present": "on_screen_character_ids",
    "event": "event", "exit_location": "exit_location",
    "exit_present": "exit_present_ids", "next_cause": "next_cause",
}
def entity_registry_schema(scene_count: int) -> dict:
    """Strict Qwen-authored entity registry schema shared by Architect and patch calls.

    Qwen owns semantic class, embodiment, status, aliases and evidence; the schema
    enforces only the record shape and one-based scene bounds.
    """
    entity_evidence = {
        "type": "object",
        "properties": {
            "scene": {"type": "integer", "minimum": 0, "maximum": int(scene_count)},
            "field": {"type": "string", "minLength": 1},
            "quote": {"type": "string", "minLength": 1},
        },
        "required": ["scene", "field", "quote"],
        "additionalProperties": False,
    }
    entity_record = {
        "type": "object",
        "properties": {
            "entity_id": {"type": "string", "minLength": 1},
            "canonical_name": {"type": "string", "minLength": 1},
            "semantic_type": {"type": "string", "minLength": 1},
            "aliases": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "entity_class": {"type": "string", "minLength": 1},
            "embodiment": {"type": "string", "minLength": 1},
            "classification_status": {"type": "string", "minLength": 1},
            "description": {"type": "string", "minLength": 1},
            "evidence": {"type": "array", "items": entity_evidence},
        },
        "required": [
            "entity_id", "canonical_name", "semantic_type", "aliases", "entity_class", "embodiment",
            "classification_status", "description", "evidence",
        ],
        "additionalProperties": False,
    }
    return {"type": "array", "items": entity_record}

def blueprint_json_schema(scene_count: int) -> dict:
    def text() -> dict:
        # Qwen owns field length/detail; the schema checks only presence and type.
        return {"type": "string", "minLength": 1}

    names = {"type": "array", "items": text()}
    ids = {"type": "array", "items": text()}
    appearance_item = {
        "type": "object",
        "properties": {
            "scene": {"type": "integer", "minimum": 1, "maximum": int(scene_count)},
            "context": {"type": "string", "enum": sorted(APPEARANCE_CONTEXTS)},
        },
        "required": ["scene", "context"],
        "additionalProperties": False,
    }
    cast_item = {
        "type": "object",
        "properties": {
            "character_id": text(),
            "name": text(),
            "kind": text(),
            "embodiment": {"type": "string", "enum": sorted(CAST_EMBODIMENTS)},
            "role": text(),
            "wants": text(),
            "pressure": text(),
            "voice": text(),
            "aliases": names,
            "fate_status": {"type": "string", "enum": sorted(FATE_STATUSES)},
            "death_scene": {
                "anyOf": [
                    {"type": "integer", "minimum": 1, "maximum": int(scene_count)},
                    {"type": "null"},
                ]
            },
            "on_screen_scenes": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1, "maximum": int(scene_count)},
            },
            "appearances": {"type": "array", "items": appearance_item},
        },
        "required": [
            "character_id", "name", "kind", "embodiment", "role", "wants", "pressure",
            "voice", "aliases", "fate_status", "death_scene", "on_screen_scenes", "appearances",
        ],
        "additionalProperties": False,
    }
    scene_props = {
        "purpose": text(),
        "on_screen_character_ids": ids,
        "event": text(),
        "exit_location": text(),
        "exit_present_ids": ids,
        "next_cause": text(),
    }
    scene_item = {
        "type": "object",
        "properties": scene_props,
        "required": list(AUTHORED_SCENE_FIELDS),
        "additionalProperties": False,
    }
    opening = {
        "type": "object",
        "properties": {"location": text(), "present_character_ids": ids},
        "required": list(OPENING_FIELDS),
        "additionalProperties": False,
    }
    payoff_item = {
        "type": "object",
        "properties": {
            "pair_id": text(),
            "plant_scene": {"type": "integer", "minimum": 1, "maximum": int(scene_count)},
            "plant": text(),
            "payoff_scene": {"type": "integer", "minimum": 1, "maximum": int(scene_count)},
            "payoff": text(),
        },
        "required": ["pair_id", "plant_scene", "plant", "payoff_scene", "payoff"],
        "additionalProperties": False,
    }
    properties = {"cast": {"type": "array", "items": cast_item}, "protagonist": text()}
    for key in PLOT_TEXT_FIELDS:
        properties[key] = text()
    properties["setup_payoff_map"] = {"type": "array", "items": payoff_item}
    properties["entity_registry"] = entity_registry_schema(scene_count)
    state_event = {
        "type": "object",
        "properties": {
            "state_event_id": text(),
            "scene": {"type": "integer", "minimum": 1, "maximum": int(scene_count)},
            "kind": {"type": "string", "minLength": 1},
            "entity": text(),
            "entity_id": text(),
            "actor": {"type": "string"},
            "actor_id": {"type": "string"},
            "from_state": {"type": "string"},
            "to_state": text(),
            "cause": text(),
            "declared_kind": {"type": "string"},
        },
        "required": [
            "state_event_id", "scene", "kind", "entity", "entity_id", "actor", "actor_id",
            "from_state", "to_state", "cause",
        ],
        "additionalProperties": False,
    }
    properties["state_events"] = {"type": "array", "items": state_event}
    properties["opening"] = opening
    properties["scenes"] = {"type": "array", "minItems": int(scene_count), "maxItems": int(scene_count), "items": scene_item}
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
    """Return the decoded plan, or None when ``raw`` is not a JSON object (e.g. a legacy text plan)."""
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise RuntimeError(f"Story Architect returned malformed JSON ({exc}).") from exc
    return data if isinstance(data, dict) else None


def _clean(value: object) -> str:
    # ';' separates scene state fields and '|' separates CAST entries in the text blueprint.
    text = re.sub(r"\s+", " ", str(value if value is not None else "")).strip()
    return text.replace(";", ",").replace("|", "/").strip()


def _join(values: object) -> str:
    items = [_clean(v) for v in (values if isinstance(values, list) else [values]) if _clean(v)]
    return ", ".join(items) if items else "none"


def _as_id_list(value: object) -> list[str]:
    values = value if isinstance(value, (list, tuple)) else [value]
    result: list[str] = []
    for item in values:
        text = re.sub(r"\s+", " ", str(item or "")).strip()
        if text and text.casefold() not in {"none", "nobody", "no one", "empty"} and text not in result:
            result.append(text)
    return result


def _scene_numbers(value: object) -> list[int]:
    values = value if isinstance(value, (list, tuple)) else [value]
    numbers: list[int] = []
    for item in values:
        if isinstance(item, bool):
            continue
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in numbers:
            numbers.append(number)
    return sorted(numbers)


def _as_list(value: object) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return [re.sub(r"\s+", " ", str(v)).strip() for v in values if str(v or "").strip()]


def resolve_scenes(data: dict) -> list[dict]:
    """Attach inherited boundary state without inventing character presence.

    Scene 1 entry state comes from ``opening``; later scene entry state is exactly the
    preceding scene's Qwen-authored exit state. ``on_screen_character_ids`` and
    ``exit_present_ids`` remain exactly as Qwen authored them.
    """
    opening = data.get("opening") if isinstance(data.get("opening"), dict) else {}
    resolved: list[dict] = []
    for index, authored in enumerate(data.get("scenes") or []):
        scene = dict(authored) if isinstance(authored, dict) else {}
        scene["on_screen_character_ids"] = _as_id_list(scene.get("on_screen_character_ids"))
        scene["exit_present_ids"] = _as_id_list(scene.get("exit_present_ids"))
        if index == 0:
            scene["entry_location"] = str(opening.get("location", "") or "")
            scene["entry_character_ids"] = _as_id_list(opening.get("present_character_ids"))
        else:
            previous = resolved[-1]
            scene["entry_location"] = str(previous.get("exit_location", "") or "")
            scene["entry_character_ids"] = _as_id_list(previous.get("exit_present_ids"))
        resolved.append(scene)
    return resolved


def _cast_by_id(data: dict) -> dict[str, dict]:
    return {
        str(member.get("character_id", "") or "").strip(): member
        for member in (data.get("cast") or [])
        if isinstance(member, dict) and str(member.get("character_id", "") or "").strip()
    }


def resolve_cast_member(data: dict, value: object) -> dict | None:
    """Resolve exact character_id, exact canonical name, or explicit Qwen alias only."""
    key = normalize_surface(value)
    if not key:
        return None
    matches = []
    for member in data.get("cast") or []:
        if not isinstance(member, dict):
            continue
        surfaces = {
            normalize_surface(member.get("character_id")),
            normalize_surface(member.get("name")),
            *[normalize_surface(alias) for alias in _as_list(member.get("aliases"))],
        }
        if key in surfaces:
            matches.append(member)
    return matches[0] if len(matches) == 1 else None


def derive_continuity_ledger(data: dict, scenes: list[dict] | None = None) -> str:
    """Derive the short global continuity summary mechanically from the typed plan."""
    opening = data.get("opening") if isinstance(data.get("opening"), dict) else {}
    resolved = scenes if scenes is not None else resolve_scenes(data)
    first = resolved[0] if resolved else {}
    last = resolved[-1] if resolved else {}
    cast_by_id = _cast_by_id(data)

    def clip_words(value: object, maximum: int, fallback: str) -> str:
        text = _clean(value)
        if not text or text.casefold() in {"none", "n/a", "-"}:
            return fallback
        matches = list(re.finditer(r"\b[\w'’-]+\b", text))
        if len(matches) <= maximum:
            return text
        return text[:matches[maximum - 1].end()].rstrip(" ,;:.") + "…"

    opening_ids = _as_id_list(opening.get("present_character_ids")) or _as_id_list(first.get("on_screen_character_ids"))
    lead_member = resolve_cast_member(data, data.get("protagonist")) if _clean(data.get("protagonist")) else None
    if lead_member is None and opening_ids:
        lead_member = cast_by_id.get(opening_ids[0])
    if lead_member is None and data.get("cast"):
        first_member = (data.get("cast") or [None])[0]
        lead_member = first_member if isinstance(first_member, dict) else None
    lead = clip_words(lead_member.get("name") if lead_member else "", 2, "The protagonist")
    start_location = clip_words(opening.get("location") or first.get("entry_location"), 4, "the opening location")
    end_location = clip_words(last.get("exit_location"), 4, "the final location")
    key_objects = clip_words(data.get("key_objects"), 18, "none declared")
    if lead_member:
        fate_status = _clean(lead_member.get("fate_status")) or "unknown"
        death_scene = lead_member.get("death_scene")
        lead_fate = fate_status if not isinstance(death_scene, int) or death_scene <= 0 else f"{fate_status} in scene {death_scene:02d}"
    else:
        lead_fate = "unspecified"
    summary = (
        f"{lead} begins at {start_location} and ends at {end_location}. Key objects: {key_objects}. "
        f"{lead} is {lead_fate}. Scene snapshots govern location and physical presence by character ID, "
        "CAST governs character fate, the setup and payoff map governs planted evidence, and numbered scenes preserve chronology."
    )
    words = list(re.finditer(r"\b[\w'’-]+\b", summary))
    if len(words) > 70:
        summary = summary[:words[69].end()].rstrip(" ,;:.") + "."
    return re.sub(r"\s+", " ", summary).strip()


def cast_records(data: dict, scenes: list[dict], scene_count: int) -> tuple[list[dict], list[str]]:
    """Read Qwen-authored CAST records verbatim; Python never derives scenes or fate."""
    records: list[dict] = []
    gone: list[str] = []
    for member in data.get("cast") or []:
        if not isinstance(member, dict):
            continue
        character_id = _clean(member.get("character_id"))
        name = _clean(member.get("name"))
        if not character_id or not name:
            continue
        aliases: list[str] = []
        seen_aliases: set[str] = set()
        for alias in _as_list(member.get("aliases")):
            text = _clean(alias)
            key = text.casefold()
            if text and key not in seen_aliases:
                aliases.append(text)
                seen_aliases.add(key)
        on_screen_scenes = _scene_numbers(member.get("on_screen_scenes"))
        appearances = []
        raw_appearances = member.get("appearances") if isinstance(member.get("appearances"), list) else []
        for entry in raw_appearances:
            if not isinstance(entry, dict):
                continue
            try:
                scene_no = int(entry.get("scene"))
            except (TypeError, ValueError):
                continue
            context = _clean(entry.get("context")).casefold()
            appearances.append({"scene": scene_no, "context": context})
        fate_status = _clean(member.get("fate_status")).casefold() or "unknown"
        raw_death = member.get("death_scene")
        if isinstance(raw_death, bool):
            death_scene = None
        elif isinstance(raw_death, int) and raw_death > 0:
            death_scene = raw_death
        else:
            death_scene = None
        death = death_scene or 0
        fate_display = fate_status if death_scene is None else f"{fate_status} in scene {death_scene:02d}"
        records.append({
            "character_id": character_id,
            "name": name,
            "aliases": aliases,
            "scenes": list(on_screen_scenes),
            "on_screen_scenes": list(on_screen_scenes),
            "appearances": appearances,
            "fate_status": fate_status,
            "death_scene": death_scene,
            "death": death,
            "fate": fate_display,
            "kind": _clean(member.get("kind")),
            "embodiment": _clean(member.get("embodiment")).casefold() or "uncertain",
            "role": _clean(member.get("role")),
            "wants": _clean(member.get("wants")),
            "pressure": _clean(member.get("pressure")),
            "voice": _clean(member.get("voice")),
        })
    return records, gone


def cast_metadata(record: dict) -> str:
    """The parenthesised CAST metadata rendered one-way for the Author prompt."""
    return (
        f"character_id: {record['character_id']}; kind: {record['kind']}; embodiment: {record.get('embodiment', 'uncertain')}; "
        f"role: {record['role']}; wants: {record['wants']}; pressure: {record['pressure']}; voice: {record['voice']}; "
        f"aliases: {', '.join(record['aliases']) if record['aliases'] else 'none'}; "
        f"on-screen scenes: {', '.join(f'{v:02d}' for v in record['scenes'])}; fate: {record['fate_status']}"
        + (f" in scene {record['death_scene']:02d}" if record.get("death_scene") else "")
    )


def setup_payoff_text(data: dict) -> str:
    return " | ".join(
        f"PLANT Scene {int(item.get('plant_scene', 0)):02d}: {_clean(item.get('plant'))}; "
        f"PAYOFF Scene {int(item.get('payoff_scene', 0)):02d}: {_clean(item.get('payoff'))}"
        for item in data.get("setup_payoff_map") or []
    )


PLOT_FIELD_LABELS = (
    ("LOGLINE", "logline"), ("PROTAGONIST_GOAL", "protagonist_goal"), ("OPPOSITION", "opposition"),
    ("PRESSURE", "pressure"), ("STORY_ENGINE", "story_engine"), ("REVERSAL", "reversal"),
    ("CLIMAX_CHOICE", "climax_choice"), ("RESOLUTION", "resolution"),
    ("RELATIONSHIPS", "relationships"), ("NAMED_ENTITIES", "named_entities"), ("KEY_OBJECTS", "key_objects"),
)


def scene_state(scene: dict) -> dict[str, str]:
    """One scene's authored-plus-inherited state with character IDs in presence fields."""
    result: dict[str, str] = {}
    for key in SCENE_ORDER:
        source = _SCENE_STATE_SOURCES.get(key, key)
        if key in {"entry_present", "on_screen_present", "exit_present"}:
            result[key.upper()] = _join(_as_id_list(scene.get(source)))
        else:
            result[key.upper()] = _clean(scene.get(source)) or "none"
    return result


def format_blueprint(
    cast: list[dict], fields: dict[str, str], states: dict[int, dict[str, str]],
    protagonist: str = "", state_events: list[dict] | tuple[dict, ...] = (),
    entity_registry: list[dict] | tuple[dict, ...] = (), entity_diagnostics: list[str] | tuple[str, ...] = (),
    *, include_entity_diagnostics: bool = True,
) -> str:
    """The text the Author prompt and diagnostics read. One-way: rendered from the structured plan, never re-parsed.

    Only what the plan holds is written, so a deliberately incomplete plan (a regression fixture) renders as such.
    """
    lines = ["CAST: " + " | ".join(f"{r['name']} ({r['metadata']})" for r in cast)]
    if protagonist:
        lines.append(f"PROTAGONIST: {protagonist}")
    if entity_registry:
        lines.append("CANONICAL ENTITY REGISTRY (Qwen semantic classification; preserve these identities and types):")
        for entity in entity_registry:
            aliases = ", ".join(str(alias) for alias in entity.get("aliases", ()) or ()) or "none"
            base = (
                f"- {entity.get('canonical_name', '')} | class={entity.get('entity_class', 'unresolved')} | "
                f"type={entity.get('semantic_type', 'unclassified')} | embodiment={entity.get('embodiment', 'uncertain')} | "
                f"aliases={aliases} | description={entity.get('description', '') or 'none'}"
            )
            classification = str(entity.get("classification_status", "uncertain"))
            base += f" | classification={classification}"
            if include_entity_diagnostics:
                evidence_status = str(entity.get("evidence_status", "verified" if entity.get("evidence_verified") else "unverified"))
                base += f" | evidence={evidence_status}"
            lines.append(base)
    if include_entity_diagnostics and entity_diagnostics:
        lines.append("ENTITY REVIEW NOTES (preserve these entities and facts; do not silently delete them):")
        lines.extend(f"- {str(item)}" for item in entity_diagnostics)
    for label, _key in PLOT_FIELD_LABELS:
        if label in fields:
            lines.append(f"{label}: {fields[label]}")
    for label in ("SETUP_PAYOFF_MAP", "CONTINUITY_LEDGER"):
        if label in fields:
            lines.append(f"{label}: {fields[label]}")
    cast_by_id = {
        str(entry.get("character_id", "") or "").strip(): str(entry.get("name", "") or "").strip()
        for entry in cast
        if isinstance(entry, dict) and str(entry.get("character_id", "") or "").strip()
    }
    def display_presence(raw: str) -> str:
        values = []
        for token in str(raw or "").split(","):
            value = token.strip()
            if not value or value.casefold() == "none":
                continue
            name = cast_by_id.get(value)
            values.append(name or value)
        return ", ".join(values) if values else "none"
    for number in sorted(states):
        rendered_fields = []
        for key in SCENE_ORDER:
            if key.upper() not in states[number]:
                continue
            value = states[number][key.upper()]
            if key in {"entry_present", "on_screen_present", "exit_present"}:
                value = display_presence(value)
            rendered_fields.append(f"{key.upper()}={value}")
        lines.append(f"SCENE {number:02d}: " + "; ".join(rendered_fields))
    if state_events:
        lines.append("CRITICAL STATE EVENTS (authoritative continuity memory):")
        for event in state_events:
            lines.append(
                "- Scene {scene:02d} | {kind} | {entity} | actor={actor} | "
                "from={from_state} | to={to_state} | cause={cause}{declared}".format(
                    scene=int(event["scene"]), kind=event["kind"], entity=event["entity"],
                    actor=event.get("actor") or "unspecified", from_state=event.get("from_state") or "unknown",
                    to_state=event["to_state"], cause=event["cause"],
                    declared=(f" | originally_declared={event.get('declared_kind')}" if event.get("declared_kind") else ""),
                )
            )
    return "\n".join(lines)


def render_blueprint_text(data: dict, scene_count: int, dropped: list[str] | None = None) -> str:
    """Render a JSON plan without deriving identity, presence scene lists, or fate."""
    scenes = resolve_scenes(data)
    if len(scenes) != scene_count:
        raise RuntimeError(f"Story Architect returned {len(scenes)} scenes; exactly {scene_count} are required.")
    entity_registry, entity_diagnostics = normalize_entity_registry(data, scene_count)
    records, gone = cast_records(data, scenes, scene_count)
    if dropped is not None:
        dropped.extend(gone)
    for record in records:
        record["metadata"] = cast_metadata(record)
    fields = {label: _clean(data.get(key)) or "none" for label, key in PLOT_FIELD_LABELS}
    fields["SETUP_PAYOFF_MAP"] = setup_payoff_text(data) or "none"
    fields["CONTINUITY_LEDGER"] = derive_continuity_ledger(data, scenes)
    states = {number: scene_state(scene) for number, scene in enumerate(scenes, 1)}
    declared_member = resolve_cast_member(data, data.get("protagonist")) if _clean(data.get("protagonist")) else None
    protagonist = declared_member["name"] if declared_member else ""
    cast_canonical = {
        normalize_surface(surface): record["name"]
        for record in records
        for surface in [record["character_id"], record["name"], *record["aliases"]]
    }
    cast_id_by_surface = {
        normalize_surface(surface): record["character_id"]
        for record in records
        for surface in [record["character_id"], record["name"], *record["aliases"]]
        if normalize_surface(surface)
    }
    normalized_events = []
    for raw in data.get("state_events") or []:
        if not isinstance(raw, dict):
            continue
        kind = _clean(raw.get("kind")).casefold()
        entity = _clean(raw.get("entity"))
        registry_record = resolve_entity(entity, entity_registry)
        entity_id = _clean(raw.get("entity_id"))
        if not entity_id and registry_record:
            entity_id = str(registry_record.get("entity_id", "") or "").strip()
        if not entity_id:
            entity_id = cast_id_by_surface.get(normalize_surface(entity), "")
        registry_class = effective_entity_class(registry_record)
        if registry_record:
            entity = str(registry_record.get("canonical_name", entity))
        declared_kind = _clean(raw.get("declared_kind")).casefold()
        original_kind = kind
        if kind in {"character_fate", "character_location"}:
            if registry_class == "non_embodied_system":
                kind = "system_status"
                declared_kind = original_kind
            elif registry_class == "location" and original_kind == "character_location":
                kind = "location_condition"
                declared_kind = original_kind
            elif registry_class == "physical_character":
                entity = cast_canonical.get(normalize_surface(entity), entity)
            else:
                kind = "entity_state"
                declared_kind = original_kind
        actor = _clean(raw.get("actor"))
        actor_id = _clean(raw.get("actor_id"))
        actor_record = resolve_entity(actor, entity_registry) if actor else None
        if actor_record:
            actor_surface = str(actor_record.get("canonical_name", actor))
            actor = cast_canonical.get(normalize_surface(actor_surface), actor_surface) if effective_entity_class(actor_record) == "physical_character" else actor_surface
        else:
            actor = cast_canonical.get(normalize_surface(actor), actor)
        if not actor_id and actor:
            actor_id = cast_id_by_surface.get(normalize_surface(actor), "")
        if not actor_id and actor_record:
            actor_id = str(actor_record.get("entity_id", "") or "").strip()
        from_state = _clean(raw.get("from_state"))
        to_state = _clean(raw.get("to_state"))
        for state_value in (from_state, to_state):
            state_record = resolve_entity(state_value, entity_registry)
            if state_record:
                if state_value == from_state:
                    from_state = str(state_record.get("canonical_name", from_state))
                else:
                    to_state = str(state_record.get("canonical_name", to_state))
        normalized = {
            "scene": int(raw.get("scene", 0) or 0), "kind": kind, "entity": entity,
            "entity_id": entity_id, "actor": actor, "actor_id": actor_id,
            "from_state": from_state, "to_state": to_state,
            "cause": _clean(raw.get("cause")),
        }
        if declared_kind:
            normalized["declared_kind"] = declared_kind
        normalized_events.append(normalized)
    return format_blueprint(records, fields, states, protagonist, normalized_events, entity_registry, entity_diagnostics)


# ---------------------------------------------------------------------------
# Canonical narrative entity registry
# ---------------------------------------------------------------------------
# Qwen owns semantic classification. Python verifies evidence, identity and
# cross-references without inferring types from names. Uncertain entities are
# preserved for review rather than demoted, deleted or silently rejected.

ENTITY_CLASSES = frozenset({
    "physical_character",
    "non_embodied_system",
    "non_present_person",
    "location",
    "object",
    "organization",
    "knowledge_item",
    "other",
    "unresolved",
})
EMBODIMENTS = frozenset({"embodied", "non_embodied", "not_applicable", "uncertain"})
CLASSIFICATION_STATUSES = frozenset({"confirmed", "uncertain"})
EVIDENCE_FIELDS = frozenset({
    "event", "purpose", "next_cause", "entry_location", "entry_character_ids",
    "on_screen_character_ids", "exit_location", "exit_present_ids", "scene_location",
    "opening", "state_event", "plot_field", "cast",
})


def normalize_surface(value: Any) -> str:
    """Normalization for exact identity matching only; never infers semantic type."""
    return " ".join(str(value or "").split()).casefold()


def _strings(value: Any) -> list[str]:
    values = value if isinstance(value, (list, tuple)) else [value]
    return [re.sub(r"\s+", " ", str(item or "")).strip() for item in values if str(item or "").strip()]


def _source_text(data: Mapping[str, Any], scene: int, field: str) -> str:
    scenes = data.get("scenes") if isinstance(data.get("scenes"), list) else []
    opening = data.get("opening") if isinstance(data.get("opening"), dict) else {}
    if field == "opening":
        return _EVIDENCE_FIELD_SEPARATOR.join(
            [str(opening.get("location", "") or ""), *_strings(opening.get("present_character_ids"))]
        )
    if field == "cast":
        chunks: list[str] = []
        for item in data.get("cast") or []:
            if isinstance(item, dict):
                chunks.extend(str(item.get(key, "") or "") for key in (
                    "character_id", "name", "kind", "embodiment", "role", "wants", "pressure",
                    "voice", "fate_status",
                ))
                chunks.extend(_strings(item.get("aliases")))
        return _EVIDENCE_FIELD_SEPARATOR.join(chunks)
    if field == "entry_location":
        if 1 <= scene <= len(scenes) and isinstance(scenes[scene - 1], dict) and scenes[scene - 1].get("entry_location"):
            return str(scenes[scene - 1].get("entry_location") or "")
        if scene <= 1:
            return str(opening.get("location", "") or "")
        if 1 < scene <= len(scenes):
            previous = scenes[scene - 2]
            return str(previous.get("exit_location", "") or "") if isinstance(previous, dict) else ""
    if field == "entry_character_ids":
        if 1 <= scene <= len(scenes) and isinstance(scenes[scene - 1], dict) and scenes[scene - 1].get("entry_character_ids"):
            return _EVIDENCE_FIELD_SEPARATOR.join(_strings(scenes[scene - 1].get("entry_character_ids")))
        if scene <= 1:
            return _EVIDENCE_FIELD_SEPARATOR.join(_strings(opening.get("present_character_ids")))
        if 1 < scene <= len(scenes):
            previous = scenes[scene - 2]
            return _EVIDENCE_FIELD_SEPARATOR.join(_strings(previous.get("exit_present_ids"))) if isinstance(previous, dict) else ""
    if field == "state_event":
        chunks = []
        for item in data.get("state_events") or []:
            if not isinstance(item, dict):
                continue
            try:
                event_scene = int(item.get("scene", 0) or 0)
            except (TypeError, ValueError):
                event_scene = -1
            if event_scene != scene:
                continue
            chunks.extend(str(item.get(key, "") or "") for key in (
                "entity", "actor", "from_state", "to_state", "cause", "kind"
            ))
        return _EVIDENCE_FIELD_SEPARATOR.join(chunks)
    if field == "plot_field":
        return _EVIDENCE_FIELD_SEPARATOR.join(str(data.get(key, "") or "") for key in (
            "logline", "protagonist_goal", "opposition", "pressure", "story_engine",
            "reversal", "climax_choice", "resolution", "relationships", "named_entities", "key_objects",
        ))
    if 1 <= scene <= len(scenes):
        item = scenes[scene - 1]
        if isinstance(item, dict):
            if field in {"on_screen_character_ids", "exit_present_ids"}:
                return _EVIDENCE_FIELD_SEPARATOR.join(_strings(item.get(field)))
            if field == "scene_location":
                return str(item.get("exit_location", "") or "")
            return str(item.get(field, "") or "")
    return ""


def verify_entity_evidence(data: Mapping[str, Any], evidence: Any, scene_count: int) -> tuple[bool, str]:
    """Verify every supplied anchor against its declared Architect field.

    Missing or inaccurate evidence marks the classification unverified; it does not
    invalidate the entity record or the whole plan.
    """
    if not isinstance(evidence, list) or not evidence:
        return False, "no evidence anchor supplied"
    failures: list[str] = []
    verified = 0
    for index, item in enumerate(evidence, 1):
        if not isinstance(item, dict):
            failures.append(f"evidence {index} is not an object")
            continue
        try:
            scene = int(item.get("scene", 0) or 0)
        except (TypeError, ValueError):
            scene = -1
        field = str(item.get("field", "") or "").strip().casefold()
        quote = str(item.get("quote", "") or "").strip()
        global_fields = {"opening", "cast", "plot_field"}
        scene_field = field not in global_fields
        if (
            field not in EVIDENCE_FIELDS or scene < 0 or scene > scene_count or not quote
            or (scene_field and scene == 0) or (not scene_field and scene != 0)
        ):
            failures.append(f"evidence {index} has invalid scene/field/quote scope")
            continue
        source = _source_text(data, scene, field)
        compact_source = re.sub(r"\s+", " ", source).strip().casefold()
        compact_quote = re.sub(r"\s+", " ", quote).strip().casefold()
        if compact_quote and compact_quote in compact_source:
            verified += 1
        else:
            failures.append(f"evidence {index} quote is not present in {field} scene={scene}")
    if verified:
        # At least one trustworthy anchor is enough to retain a Qwen classification.
        # Other bad anchors are reported but do not erase the valid evidence.
        return True, "; ".join(failures)
    return False, "; ".join(failures) or "no verifiable evidence anchor"


def normalize_entity_registry(data: Mapping[str, Any], scene_count: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize Qwen classifications and add structurally typed reference records.

    Explicitly typed schema fields can seed a registry record (CAST => physical character;
    opening/exit location => location; ledger kind => its declared domain). A free-form name
    is never classified from words such as 'AI', 'robot', 'vault' or a numeric code.
    """
    warnings: list[str] = []
    raw_records = data.get("entity_registry") if isinstance(data.get("entity_registry"), list) else []
    records: list[dict[str, Any]] = []

    for index, raw in enumerate(raw_records):
        if not isinstance(raw, dict):
            warnings.append(f"ENTITY_REGISTRY_MALFORMED: entity_registry[{index}] is not an object; preserved as diagnostic")
            continue
        name = re.sub(r"\s+", " ", str(raw.get("canonical_name", "") or "")).strip()
        if not name:
            warnings.append(f"ENTITY_REGISTRY_MALFORMED: entity_registry[{index}] has no canonical_name")
            continue
        raw_entity_id = re.sub(r"\s+", " ", str(raw.get("entity_id", "") or "")).strip()
        if not raw_entity_id:
            warnings.append(
                f"ENTITY_ID_MISSING: entity_registry[{index}] {name!r} has no stable Qwen entity_id; "
                "a deterministic plan-local diagnostic ID was assigned"
            )
        declared_class = str(raw.get("entity_class", "unresolved") or "unresolved").strip().casefold()
        semantic_type = re.sub(r"\s+", " ", str(raw.get("semantic_type", "") or "")).strip()
        embodiment = str(raw.get("embodiment", "uncertain") or "uncertain").strip().casefold()
        status = str(raw.get("classification_status", "uncertain") or "uncertain").strip().casefold()
        entity_class = declared_class
        if declared_class not in ENTITY_CLASSES:
            warnings.append(
                f"ENTITY_CLASS_EXTENDED: {name!r} declared Qwen class {declared_class!r}; retained verbatim for semantic review"
            )
        if embodiment not in EMBODIMENTS:
            warnings.append(
                f"ENTITY_EMBODIMENT_EXTENDED: {name!r} declared Qwen embodiment {embodiment!r}; retained verbatim"
            )
        if status not in CLASSIFICATION_STATUSES:
            status = "uncertain"
        aliases: list[str] = []
        seen_aliases = {normalize_surface(name)}
        for alias in _strings(raw.get("aliases")):
            key = normalize_surface(alias)
            if key and key not in seen_aliases:
                aliases.append(alias)
                seen_aliases.add(key)
        evidence = []
        for item in raw.get("evidence") or []:
            if isinstance(item, dict):
                try:
                    ev_scene = int(item.get("scene", 0) or 0)
                except (TypeError, ValueError):
                    ev_scene = -1
                evidence.append({
                    "scene": ev_scene,
                    "field": str(item.get("field", "") or "").strip().casefold(),
                    "quote": str(item.get("quote", "") or "").strip(),
                })
        evidence_ok, evidence_reason = verify_entity_evidence(data, evidence, scene_count)
        if not evidence_ok:
            # Evidence anchoring and semantic classification are separate dimensions. Qwen owns
            # the class; a bad scene/field/quote pointer must not demote a supported Qwen class.
            warnings.append(
                f"ENTITY_EVIDENCE_UNVERIFIED: {name!r} classification={entity_class!r} retained; "
                f"only the evidence pointer is unverified ({evidence_reason})"
            )
        effective = entity_class if status == "confirmed" else "unresolved"
        # Only a direct contradiction between two explicit Qwen fields lowers confidence.
        # Unknown/uncertain embodiment is not evidence that Qwen's semantic class is wrong.
        definite_conflict = (
            (entity_class == "physical_character" and embodiment == "non_embodied")
            or (entity_class == "non_embodied_system" and embodiment == "embodied")
        )
        if definite_conflict:
            warnings.append(
                f"ENTITY_CLASS_EMBODIMENT_CONFLICT: {name!r} class={entity_class!r} embodiment={embodiment!r}; "
                "both Qwen fields retained and classification marked uncertain for semantic review"
            )
            effective = "unresolved"
            status = "uncertain"
        records.append({
            "entity_id": raw_entity_id,
            "canonical_name": name,
            "aliases": aliases,
            "entity_class": entity_class,
            "semantic_type": semantic_type or (entity_class if entity_class != "unresolved" else "unclassified entity"),
            "embodiment": embodiment,
            "classification_status": status,
            "description": str(raw.get("description", "") or "").strip(),
            "evidence": evidence,
            "evidence_verified": bool(evidence_ok),
            "evidence_status": "verified" if evidence_ok else "unverified",
            "effective_class": effective,
        })

    # Coalesce repeated declarations only when Qwen gave the same type and embodiment.
    # Conflicting declarations remain visible and become uncertain; no type is selected by Python.
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(normalize_surface(record["canonical_name"]), record.get("entity_id") or "")].append(record)
    coalesced: list[dict[str, Any]] = []
    for key, group in grouped.items():
        if len(group) == 1:
            coalesced.append(group[0])
            continue
        type_pairs = {(item["entity_class"], item["embodiment"]) for item in group}
        if len(type_pairs) > 1:
            for item in group:
                item["classification_status"] = "uncertain"
                item["effective_class"] = "unresolved"
            warnings.append(
                f"ENTITY_IDENTITY_AMBIGUOUS: canonical {group[0]['canonical_name']!r} has conflicting Qwen classifications; all preserved"
            )
            coalesced.extend(group)
            continue
        merged = dict(group[0])
        merged["aliases"] = list(group[0]["aliases"])
        merged["evidence"] = list(group[0]["evidence"])
        for duplicate in group[1:]:
            canonical_key = normalize_surface(merged["canonical_name"])
            alias_keys = {normalize_surface(alias) for alias in merged["aliases"]}
            for alias in duplicate["aliases"]:
                if normalize_surface(alias) not in alias_keys and normalize_surface(alias) != canonical_key:
                    merged["aliases"].append(alias)
                    alias_keys.add(normalize_surface(alias))
            merged["evidence"].extend(duplicate["evidence"])
        merged["evidence_verified"] = all(item["evidence_verified"] for item in group)
        semantic_types = {str(item.get("semantic_type", "") or "") for item in group if item.get("semantic_type")}
        semantic_type_conflict = len(semantic_types) > 1
        if semantic_type_conflict:
            merged["semantic_type"] = " / ".join(sorted(semantic_types))
            warnings.append(
                f"ENTITY_SEMANTIC_TYPE_CONFLICT: {merged['canonical_name']!r} has conflicting semantic descriptions; "
                "all proposals preserved as uncertain"
            )
        # A coalesced record is confirmed only when every duplicate agrees on the class,
        # embodiment, semantic type, status and evidence. Do not overwrite a conflict-induced
        # uncertainty with the source records' individual 'confirmed' labels.
        merge_uncertain = (
            semantic_type_conflict
            or not all(item["classification_status"] == "confirmed" for item in group)
        )
        merged["classification_status"] = "uncertain" if merge_uncertain else "confirmed"
        merged["effective_class"] = (
            merged["entity_class"] if merged["classification_status"] == "confirmed" else "unresolved"
        )
        merged["evidence_status"] = "verified" if merged["evidence_verified"] else "unverified"
        coalesced.append(merged)
    records = coalesced

    def owners_for(surface: str) -> list[dict[str, Any]]:
        key = normalize_surface(surface)
        if not key:
            return []
        return [r for r in records if key == normalize_surface(r["canonical_name"])
                or key in {normalize_surface(a) for a in r["aliases"]}]

    def add_typed(name: Any, entity_class: str, embodiment: str, field: str, scene: int = 0) -> None:
        canonical = re.sub(r"\s+", " ", str(name or "")).strip()
        if not canonical or owners_for(canonical):
            return
        records.append({
            "canonical_name": canonical, "aliases": [],
            "entity_class": entity_class, "semantic_type": entity_class,
            "embodiment": embodiment,
            "classification_status": "confirmed", "description": "Derived from an explicitly typed Architect field.",
            "evidence": [{"scene": scene, "field": field, "quote": canonical}],
            "evidence_verified": True, "effective_class": entity_class,
        })

    def add_unresolved(name: Any, scene: int, field: str, description: str) -> None:
        canonical = re.sub(r"\s+", " ", str(name or "")).strip()
        if not canonical or owners_for(canonical):
            return
        records.append({
            "canonical_name": canonical, "aliases": [], "entity_class": "unresolved",
            "semantic_type": "unclassified referenced entity", "embodiment": "uncertain",
            "classification_status": "uncertain", "description": description,
            "evidence": [{"scene": scene, "field": field, "quote": canonical}],
            "evidence_verified": True, "effective_class": "unresolved",
        })

    # These are semantic types declared by the output schema, not guessed from names.
    for item in data.get("cast") or []:
        if isinstance(item, dict):
            embodiment = str(item.get("embodiment", "") or "").strip().casefold()
            if embodiment == "embodied":
                cast_class = "physical_character"
            elif embodiment == "non_embodied":
                cast_class = "non_embodied_system"
            else:
                cast_class = "unresolved"
            add_typed(item.get("name"), cast_class, embodiment or "uncertain", "cast", 0)
    opening = data.get("opening") if isinstance(data.get("opening"), dict) else {}
    add_typed(opening.get("location"), "location", "not_applicable", "opening", 0)
    for scene_no, scene in enumerate(data.get("scenes") or [], 1):
        if isinstance(scene, dict):
            add_typed(scene.get("exit_location"), "location", "not_applicable", "scene_location", scene_no)

    event_types = {
        "object_custody": ("object", "not_applicable"),
        "object_condition": ("object", "not_applicable"),
        "knowledge_acquisition": ("knowledge_item", "not_applicable"),
        "system_status": ("non_embodied_system", "non_embodied"),
        "location_condition": ("location", "not_applicable"),
    }
    for event in data.get("state_events") or []:
        if not isinstance(event, dict):
            continue
        kind = str(event.get("kind", "") or "").casefold()
        # Fate/location events do NOT prove that the entity is a physical character.
        # This is intentionally the key distinction from D32's original AI-7 bug.
        typed = event_types.get(kind)
        if typed:
            add_typed(event.get("entity"), typed[0], typed[1], "state_event", int(event.get("scene", 0) or 0))
        for key in ("entity", "actor"):
            add_unresolved(
                event.get(key), int(event.get("scene", 0) or 0), "state_event",
                "Referenced by a state event; semantic entity type is not established.",
            )

    cast_name_by_id = {
        str(item.get("character_id", "") or "").strip(): str(item.get("name", "") or "").strip()
        for item in data.get("cast") or []
        if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
    }

    # Presence IDs remain exact references to Qwen-authored CAST identities.
    for character_id in _strings(opening.get("present_character_ids")):
        surface = cast_name_by_id.get(character_id, character_id)
        add_unresolved(surface, 0, "opening", "Appears in the opening presence field without a Qwen classification.")
    for scene_no, scene in enumerate(data.get("scenes") or [], 1):
        if isinstance(scene, dict):
            for field in ("on_screen_character_ids", "exit_present_ids"):
                for character_id in _strings(scene.get(field)):
                    surface = cast_name_by_id.get(character_id, character_id)
                    add_unresolved(surface, scene_no, field, "Appears in a physical-presence field without a Qwen classification.")

    # Cross-check presence fields using explicit IDs/aliases only; never infer identity from names.
    cast_by_id = {
        str(item.get("character_id", "") or "").strip(): item
        for item in data.get("cast") or []
        if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
    }
    for scene_no, scene in enumerate(data.get("scenes") or [], 1):
        if not isinstance(scene, dict):
            continue
        for field in ("on_screen_character_ids", "exit_present_ids"):
            for character_id in _strings(scene.get(field)):
                member = cast_by_id.get(character_id)
                surface = str(member.get("name", "")) if member else character_id
                for record in owners_for(surface):
                    cls = str(record.get("effective_class", "unresolved"))
                    if cls == "non_embodied_system":
                        record["consistency_status"] = "needs_review"
                        warnings.append(
                            f"ENTITY_CLASS_PRESENCE_CONFLICT: {record['canonical_name']!r} is Qwen-classified non_embodied_system "
                            f"but is referenced by {field.upper()} scene {scene_no}; Qwen class retained, reference conflict needs review"
                        )
                if member is None:
                    warnings.append(
                        f"ENTITY_REFERENCE_UNRESOLVED: scene {scene_no:02d} {field.upper()} references unknown character_id {character_id!r}"
                    )
    for cast_item in data.get("cast") or []:
        if not isinstance(cast_item, dict):
            continue
        for record in owners_for(cast_item.get("name")):
            cls = str(record.get("effective_class", "unresolved"))
            if cls not in {"unresolved", "physical_character"}:
                record["consistency_status"] = "needs_review"
                warnings.append(
                    f"ENTITY_CLASS_CAST_CONFLICT: {record['canonical_name']!r} is in CAST but Qwen registry proposes "
                    f"{record.get('entity_class')!r}; Qwen classification preserved; CAST/registry disagreement needs review"
                )

    # Detect canonical/alias collisions. Keep every record and mark ambiguity; never guess.
    surfaces: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        surfaces[normalize_surface(record["canonical_name"])].append(index)
        for alias in record["aliases"]:
            surfaces[normalize_surface(alias)].append(index)
    for surface, indexes in surfaces.items():
        unique = sorted(set(indexes))
        if surface and len(unique) > 1:
            for index in unique:
                records[index]["consistency_status"] = "needs_review"
            warnings.append(f"ENTITY_IDENTITY_AMBIGUOUS: {surface!r} maps to multiple entities; all candidates and Qwen classifications preserved")

    # Preserve Qwen-authored stable entity IDs. Legacy calls without an ID receive a
    # deterministic diagnostic fallback after collision analysis; live JSON mode requires
    # entity_id in the schema. Never use canonical-name matching as the update identity.
    id_counts: dict[str, int] = defaultdict(int)
    for record in records:
        explicit = str(record.get("entity_id", "") or "").strip()
        if explicit:
            record["entity_id"] = explicit
            id_counts[explicit] += 1
            continue
        digest = hashlib.sha256(normalize_surface(record["canonical_name"]).encode("utf-8")).hexdigest()[:12]
        id_counts[digest] += 1
        suffix = f"_{id_counts[digest]}" if id_counts[digest] > 1 else ""
        record["entity_id"] = f"ent_{digest}{suffix}"
    seen_ids: dict[str, int] = defaultdict(int)
    for record in records:
        seen_ids[record["entity_id"]] += 1
    for entity_id, count in seen_ids.items():
        if count > 1:
            warnings.append(
                f"ENTITY_ID_AMBIGUOUS: entity_id {entity_id!r} is repeated across {count} entity_registry records"
            )

    # Missing/unverified classification is explicitly diagnostic, not a structural rejection.
    # This is how arbitrary codenames (AI-8, The Oracle, etc.) remain represented until Qwen
    # can classify them from context in the existing semantic-audit request.
    for record in records:
        if effective_entity_class(record) == "unresolved":
            warnings.append(
                f"ENTITY_CLASSIFICATION_NEEDS_REVIEW: {record['canonical_name']!r} retained; "
                f"declared_class={record.get('entity_class')!r}; semantic_type={record.get('semantic_type')!r}; "
                "Python did not reject, demote or delete this entity"
            )

    return records, list(dict.fromkeys(warnings))


def resolve_entity(value: Any, records: list[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Resolve exact canonical name or unique alias; no fuzzy matching or semantic guessing."""
    key = normalize_surface(value)
    if not key:
        return None
    matches = [record for record in records or [] if key in {
        normalize_surface(record.get("entity_id")),
        normalize_surface(record.get("canonical_name")),
        *(normalize_surface(a) for a in record.get("aliases", ()) or ()),
    }]
    return matches[0] if len(matches) == 1 else None


def effective_entity_class(record: Mapping[str, Any] | None) -> str:
    """Return Qwen's confirmed semantic class verbatim; Python does not remap it."""
    if not record:
        return "unresolved"
    value = str(record.get("entity_class", "unresolved") or "unresolved").strip().casefold()
    status = str(record.get("classification_status", "uncertain") or "uncertain").casefold()
    if status == "confirmed" and value:
        return value
    return "unresolved"
