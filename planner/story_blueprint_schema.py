"""Schema-constrained Architect output.

The Architect returns JSON that vLLM enforces with a JSON schema. That JSON is the only source of the plan:
``planner.story_contracts.build_plan`` turns it into an immutable ``StoryPlan`` and every validator, the repair, the
audit and the Author prompt read that structure directly. :func:`format_blueprint` is a one-way output adapter that
renders a plan as text for the Author prompt and diagnostics; no code reads that text back.

Nothing here judges story quality. Presence lists drive a cast member's on-screen scenes mechanically.
"""
from __future__ import annotations

import json
import re
import hashlib
from collections import defaultdict
from typing import Any, Mapping

STORY_PLAN_SCHEMA_VERSION = "3.1"
_EVIDENCE_FIELD_SEPARATOR = "\u241e"

PLOT_TEXT_FIELDS = (
    "logline", "protagonist_goal", "opposition", "pressure", "story_engine", "reversal",
    "climax_choice", "resolution", "relationships", "named_entities", "key_objects",
)
SCENE_LIST_FIELDS = ("entry_present", "on_screen_present", "exit_present")
SCENE_ORDER = (
    "purpose", "entry_location", "entry_present", "on_screen_present",
    "event", "exit_location", "exit_present", "next_cause",
)
# What the model writes per scene. Entry state is never authored after scene 1: every scene starts exactly
# where the previous one ended, so the boundary continuity the checkers verify holds by construction.
AUTHORED_SCENE_FIELDS = ("purpose", "on_screen_present", "event", "exit_location", "exit_present", "next_cause")
OPENING_FIELDS = ("location", "present")
_ENTRY_FROM_EXIT = {"entry_location": "exit_location", "entry_present": "exit_present"}
KINDS = ("person", "animal", "embodied agent")


# Cap on the Architect's critical-state ledger; diagnostics report whether a run reached it.
STATE_EVENT_LIMIT = 10


def entity_registry_schema(scene_count: int) -> dict:
    """Strict Qwen-authored entity registry schema shared by Architect and patch calls."""
    entity_evidence = {
        "type": "object",
        "properties": {
            "scene": {"type": "integer", "minimum": 0, "maximum": int(scene_count)},
            "field": {"type": "string", "enum": [
                "event", "purpose", "next_cause", "entry_location", "entry_present",
                "on_screen_present", "exit_location", "exit_present", "scene_location",
                "opening", "state_event", "plot_field", "cast",
            ]},
            "quote": {"type": "string", "minLength": 1, "maxLength": 240},
        },
        "required": ["scene", "field", "quote"],
        "additionalProperties": False,
    }
    entity_record = {
        "type": "object",
        "properties": {
            "canonical_name": {"type": "string", "minLength": 1, "maxLength": 100},
            "semantic_type": {"type": "string", "minLength": 1, "maxLength": 64},
            "aliases": {"type": "array", "maxItems": 8, "items": {"type": "string", "minLength": 1, "maxLength": 100}},
            "entity_class": {"type": "string", "enum": [
                "physical_character", "non_embodied_system", "non_present_person", "location",
                "object", "organization", "knowledge_item", "other", "unresolved",
            ]},
            "embodiment": {"type": "string", "enum": [
                "embodied", "non_embodied", "not_applicable", "uncertain",
            ]},
            "classification_status": {"type": "string", "enum": ["confirmed", "uncertain"]},
            "description": {"type": "string", "minLength": 1, "maxLength": 180},
            "evidence": {"type": "array", "maxItems": 3, "items": entity_evidence},
        },
        "required": [
            "canonical_name", "semantic_type", "aliases", "entity_class", "embodiment",
            "classification_status", "description", "evidence",
        ],
        "additionalProperties": False,
    }
    return {"type": "array", "maxItems": 96, "items": entity_record}

def blueprint_json_schema(scene_count: int) -> dict:
    def text(max_length: int | None = None) -> dict:
        value = {"type": "string", "minLength": 1}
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
    scene_text_limits = {
        "purpose": 180,
        "event": 520,
        "exit_location": 120,
        "next_cause": 280,
    }
    scene_props = {
        key: (names if key in SCENE_LIST_FIELDS else text(scene_text_limits.get(key, 320)))
        for key in AUTHORED_SCENE_FIELDS
    }
    # Require enough structured detail for the Author to dramatize a scene. These are
    # schema-shape safeguards on Architect EVENT/PURPOSE fields, not prose word-count
    # gates and not Python judgements of narrative meaning.
    scene_props["purpose"] = {"type": "string", "minLength": 45, "maxLength": scene_text_limits["purpose"]}
    scene_props["event"] = {"type": "string", "minLength": 140, "maxLength": scene_text_limits["event"]}
    scene_item = {
        "type": "object",
        "properties": scene_props,
        "required": list(AUTHORED_SCENE_FIELDS),
        "additionalProperties": False,
    }
    opening = {
        "type": "object",
        "properties": {"location": text(120), "present": names},
        "required": list(OPENING_FIELDS),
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
    # The protagonist is named explicitly so the continuity summary never guesses it from who is listed first.
    properties = {"cast": {"type": "array", "minItems": 1, "items": cast_item}, "protagonist": text(80)}
    plot_text_limits = {
        "logline": 320, "protagonist_goal": 240, "opposition": 420, "pressure": 360,
        "story_engine": 420, "reversal": 360, "climax_choice": 480, "resolution": 360,
        "relationships": 300, "named_entities": 300, "key_objects": 360,
    }
    for key in PLOT_TEXT_FIELDS:
        properties[key] = text(plot_text_limits.get(key, 420))
    properties["setup_payoff_map"] = {"type": "array", "minItems": 1, "maxItems": 8, "items": payoff_item}
    properties["entity_registry"] = entity_registry_schema(scene_count)
    # Sparse ConWriter-inspired state ledger. Only plot-critical transitions belong here;
    # ordinary props and routine movement stay in natural prose.
    state_event = {
        "type": "object",
        "properties": {
            "scene": {"type": "integer", "minimum": 1, "maximum": scene_count},
            "kind": {"type": "string", "enum": [
                "object_custody", "object_condition", "knowledge_acquisition",
                "character_location", "character_fate", "system_status", "location_condition", "entity_state",
            ]},
            "entity": text(100),
            "actor": {"type": "string", "maxLength": 80},
            "from_state": {"type": "string", "maxLength": 120},
            "to_state": text(120),
            "cause": text(180),
            # Set by deterministic normalization when Qwen's provisional event kind is
            # preserved as a generic entity_state pending semantic confirmation.
            "declared_kind": {"type": "string", "maxLength": 40},
        },
        "required": ["scene", "kind", "entity", "actor", "from_state", "to_state", "cause"],
        "additionalProperties": False,
    }
    properties["state_events"] = {"type": "array", "maxItems": STATE_EVENT_LIMIT, "items": state_event}
    properties["opening"] = opening
    properties["scenes"] = {"type": "array", "minItems": scene_count, "maxItems": scene_count, "items": scene_item}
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


def derive_on_screen_scenes(
    name: str, aliases: list[str], scenes: list[dict], shared_parts: set[str] | None = None,
) -> list[int]:
    """Scenes whose ON_SCREEN_PRESENT list names this person (full name, alias, or an unshared name part)."""
    shared_parts = shared_parts or set()
    parts = [t for t in re.split(r"\s+", name) if len(t) > 2 and t.casefold() not in shared_parts]
    needles = [x.casefold() for x in [name] + [a for a in aliases if a] + parts]
    found: list[int] = []
    for number, scene in enumerate(scenes, 1):
        present = scene.get("on_screen_present") or []
        present = present if isinstance(present, list) else [present]
        haystack = [re.sub(r"\s+", " ", str(p)).strip().casefold() for p in present]
        if any(h == n or re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", h) for h in haystack for n in needles):
            found.append(number)
    return found


def _as_list(value: object) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return [re.sub(r"\s+", " ", str(v)).strip() for v in values if str(v or "").strip()]


def resolve_scenes(data: dict) -> list[dict]:
    """Complete scene states from the authored fields.

    Scene 1 starts in ``opening``; every later scene starts exactly where the previous one ended, and anyone
    present at either boundary is on screen by definition. Plans that still carry explicit entry_* fields
    (older traces) keep them.
    """
    opening = data.get("opening") if isinstance(data.get("opening"), dict) else {}
    resolved: list[dict] = []
    for index, authored in enumerate(data.get("scenes") or []):
        scene = dict(authored) if isinstance(authored, dict) else {}
        for entry_key, exit_key in _ENTRY_FROM_EXIT.items():
            if scene.get(entry_key):
                continue
            if index == 0:
                scene[entry_key] = opening.get(entry_key[len("entry_"):], "")
            else:
                scene[entry_key] = resolved[-1].get(exit_key, "")
        union: list[str] = []
        for name in _as_list(scene.get("entry_present")) + _as_list(scene.get("on_screen_present")) + _as_list(scene.get("exit_present")):
            if name.casefold() not in {u.casefold() for u in union} and name.casefold() not in {"none", "nobody", "no one"}:
                union.append(name)
        scene["on_screen_present"] = union
        resolved.append(scene)
    return resolved


def derive_continuity_ledger(data: dict, scenes: list[dict] | None = None) -> str:
    """Derive the short global continuity summary from the plan (the model never writes it).

    It names the protagonist, where the story starts and ends, the declared key objects and the protagonist's
    fate, and always stays within the 35-70 word contract. Per-scene state is only location and presence.
    """
    opening = data.get("opening") if isinstance(data.get("opening"), dict) else {}
    resolved = scenes if scenes is not None else resolve_scenes(data)
    first = resolved[0] if resolved else {}
    last = resolved[-1] if resolved else {}

    def clip_words(value: object, maximum: int, fallback: str) -> str:
        text = _clean(value)
        if not text or text.casefold() in {"none", "n/a", "-"}:
            return fallback
        matches = list(re.finditer(r"\b[\w'’-]+\b", text))
        if len(matches) <= maximum:
            return text
        return text[:matches[maximum - 1].end()].rstrip(" ,;:.") + "…"

    opening_present = _as_list(opening.get("present")) or _as_list(first.get("on_screen_present"))
    lead_name = opening_present[0] if opening_present else ""
    # An explicit protagonist wins when it names a cast member (by name or alias); otherwise the old rule applies.
    declared = _clean(data.get("protagonist"))
    for member in data.get("cast") or []:
        if isinstance(member, dict) and declared and declared.casefold() in {
            _clean(member.get("name")).casefold(), *(_clean(a).casefold() for a in _as_list(member.get("aliases")))
        }:
            lead_name = _clean(member.get("name"))
            break
    lead = clip_words(lead_name or "The protagonist", 2, "The protagonist")
    start_location = clip_words(opening.get("location") or first.get("entry_location"), 4, "the opening location")
    end_location = clip_words(last.get("exit_location"), 4, "the final location")
    key_objects = clip_words(data.get("key_objects"), 18, "none declared")
    lead_fate = "survives"
    for member in data.get("cast") or []:
        if isinstance(member, dict) and str(member.get("name", "")).casefold() == lead_name.casefold():
            lead_fate = "dies" if str(member.get("fate", "survives")).casefold() == "dies" else "survives"
            break
    summary = (
        f"{lead} begins at {start_location} and ends at {end_location}. Key objects: {key_objects}. {lead} {lead_fate}. "
        "Scene snapshots govern location and presence, CAST governs character fate, the setup and payoff map governs "
        "planted evidence, and numbered scenes preserve chronology."
    )
    words = list(re.finditer(r"\b[\w'’-]+\b", summary))
    if len(words) > 70:
        summary = summary[:words[69].end()].rstrip(" ,;:.") + "."
    return re.sub(r"\s+", " ", summary).strip()


def cast_records(data: dict, scenes: list[dict], scene_count: int) -> tuple[list[dict], list[str]]:
    """One record per cast member that some scene's on_screen_present names, plus the names that no scene shows.

    Cast means beings that are physically on screen. A listed "cast member" that no scene names (a storm, an
    institution, a person only mentioned) is not cast; its name is returned in ``gone`` so the caller can report it.
    A declared death is also a physical appearance: nobody is on screen after their death scene, and the death
    scene itself counts.
    """
    records: list[dict] = []
    gone: list[str] = []
    cast = [m for m in (data.get("cast") or []) if isinstance(m, dict)]
    part_owners: dict[str, int] = {}
    for member in cast:
        for token in {t.casefold() for t in re.split(r"\s+", _clean(member.get("name"))) if len(t) > 2}:
            part_owners[token] = part_owners.get(token, 0) + 1
    shared = {token for token, count in part_owners.items() if count > 1}
    for member in cast:
        name = re.sub(r"[()]", "", _clean(member.get("name")))
        aliases = [_clean(a) for a in (member.get("aliases") or []) if _clean(a)]
        scene_numbers = derive_on_screen_scenes(name, aliases, scenes, shared)
        fate, death = "survives", 0
        if str(member.get("fate", "")).casefold() == "dies":
            try:
                death = int(member.get("death_scene") or 0)
            except (TypeError, ValueError):
                death = 0
            # A declared death is itself a claimed physical appearance. Preserve the
            # record even when the scene snapshot omitted the character: the state
            # contract must report that mismatch so the bounded Architect patch can
            # repair CAST, presence and fate together. Do not silently drop the person.
            if 1 <= death <= scene_count:
                scene_numbers = sorted(set(scene_numbers) | {death})
            elif scene_numbers:
                death = max(scene_numbers)
            else:
                gone.append(name)
                continue
            fate = f"dies in scene {death:02d}"
            scene_numbers = sorted({v for v in scene_numbers if v <= death} | {death})
        elif not scene_numbers:
            gone.append(name)
            continue
        records.append({
            "name": name, "aliases": aliases, "scenes": scene_numbers, "fate": fate, "death": death,
            "kind": _clean(member.get("kind")).casefold(), "role": _clean(member.get("role")),
            "wants": _clean(member.get("wants")), "pressure": _clean(member.get("pressure")),
            "voice": _clean(member.get("voice")),
        })
    return records, gone


def cast_metadata(record: dict) -> str:
    """The parenthesised CAST metadata for one record, in the one canonical spelling every contract parses."""
    return (
        f"kind: {record['kind']}; role: {record['role']}; wants: {record['wants']}; "
        f"pressure: {record['pressure']}; voice: {record['voice']}; "
        f"aliases: {', '.join(record['aliases']) if record['aliases'] else 'none'}; "
        f"on-screen scenes: {', '.join(f'{v:02d}' for v in record['scenes'])}; fate: {record['fate']}"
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
    """One scene's authored-plus-inherited state with the same string values the text blueprint carries."""
    return {
        key.upper(): (_join(scene.get(key)) if key in SCENE_LIST_FIELDS else (_clean(scene.get(key)) or "none"))
        for key in SCENE_ORDER
    }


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
        lines.extend(f"- {str(item)}" for item in entity_diagnostics[:24])
    for label, _key in PLOT_FIELD_LABELS:
        if label in fields:
            lines.append(f"{label}: {fields[label]}")
    for label in ("SETUP_PAYOFF_MAP", "CONTINUITY_LEDGER"):
        if label in fields:
            lines.append(f"{label}: {fields[label]}")
    for number in sorted(states):
        lines.append(
            f"SCENE {number:02d}: " + "; ".join(f"{key.upper()}={states[number][key.upper()]}" for key in SCENE_ORDER if key.upper() in states[number])
        )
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
    """Render a JSON plan with the same entity-aware normalization used by build_plan.

    This compatibility helper is used by regression tests and traces. It does not infer entity
    types from names; it uses the Qwen registry plus explicitly typed schema fields, preserving
    unresolved references in the rendered plan.
    """
    scenes = resolve_scenes(data)
    if len(scenes) != scene_count:
        raise RuntimeError(
            f"Story Architect returned {len(scenes)} scenes; exactly {scene_count} are required."
        )
    entity_registry, entity_diagnostics = normalize_entity_registry(data, scene_count)
    records, gone = cast_records(data, scenes, scene_count)
    if dropped is not None:
        dropped.extend(gone)
    if gone:
        relationships = _clean(data.get("relationships"))
        prefix = "" if not relationships or relationships.casefold() == "none" else relationships + ". "
        data = dict(data, relationships=prefix + "Named but never on screen: " + ", ".join(gone))
    title_re = re.compile(
        r"^(?:dr|doctor|mr|mrs|ms|miss|prof|professor|captain|capt|colonel|col|lieutenant|lt|major|maj|commander|cmdr|admiral|adm|general|gen|sir|lady|sergeant|sgt|officer|detective|inspector|reverend|rev)\.?\s+",
        re.I,
    )
    for record in records:
        title = title_re.match(record["name"])
        if title:
            original = record["name"]
            aliases = list(record.get("aliases", []))
            if original.casefold() not in {value.casefold() for value in aliases}:
                aliases.append(original)
            record["aliases"] = aliases
            record["name"] = original[title.end():].strip()
        if record["death"]:
            record["fate"] = f"dies in scene {record['death']}"
        record["metadata"] = cast_metadata(record)
    fields = {label: _clean(data.get(key)) or "none" for label, key in PLOT_FIELD_LABELS}
    fields["SETUP_PAYOFF_MAP"] = setup_payoff_text(data)
    fields["CONTINUITY_LEDGER"] = derive_continuity_ledger(data, scenes)
    states = {number: scene_state(scene) for number, scene in enumerate(scenes, 1)}
    declared = _clean(data.get("protagonist")).casefold()
    protagonist = next(
        (record["name"] for record in records
         if declared in {record["name"].casefold(), *(_clean(a).casefold() for a in record["aliases"])}),
        "",
    )
    cast_canonical = {
        normalize_surface(surface): record["name"]
        for record in records for surface in [record["name"], *record["aliases"]]
    }
    normalized_events = []
    for raw in data.get("state_events") or []:
        if not isinstance(raw, dict):
            continue
        kind = _clean(raw.get("kind")).casefold()
        entity = _clean(raw.get("entity"))
        registry_record = resolve_entity(entity, entity_registry)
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
        actor_record = resolve_entity(actor, entity_registry) if actor else None
        if actor_record:
            actor_surface = str(actor_record.get("canonical_name", actor))
            actor = cast_canonical.get(normalize_surface(actor_surface), actor_surface) if effective_entity_class(actor_record) == "physical_character" else actor_surface
        else:
            actor = cast_canonical.get(normalize_surface(actor), actor)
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
            "actor": actor, "from_state": from_state, "to_state": to_state,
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
    "event", "purpose", "next_cause", "entry_location", "entry_present",
    "on_screen_present", "exit_location", "exit_present", "scene_location",
    "opening", "state_event", "plot_field", "cast",
})


def normalize_surface(value: Any) -> str:
    """Normalization for identity matching only; never used to infer semantic type."""
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _strings(value: Any) -> list[str]:
    values = value if isinstance(value, (list, tuple)) else [value]
    return [re.sub(r"\s+", " ", str(item or "")).strip() for item in values if str(item or "").strip()]


def _source_text(data: Mapping[str, Any], scene: int, field: str) -> str:
    scenes = data.get("scenes") if isinstance(data.get("scenes"), list) else []
    opening = data.get("opening") if isinstance(data.get("opening"), dict) else {}
    if field == "opening":
        return _EVIDENCE_FIELD_SEPARATOR.join(
            [str(opening.get("location", "") or ""), *_strings(opening.get("present"))]
        )
    if field == "cast":
        chunks: list[str] = []
        for item in data.get("cast") or []:
            if isinstance(item, dict):
                chunks.extend(str(item.get(key, "") or "") for key in ("name", "kind", "role", "wants", "pressure", "voice"))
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
    if field == "entry_present":
        if 1 <= scene <= len(scenes) and isinstance(scenes[scene - 1], dict) and scenes[scene - 1].get("entry_present"):
            return _EVIDENCE_FIELD_SEPARATOR.join(_strings(scenes[scene - 1].get("entry_present")))
        if scene <= 1:
            return _EVIDENCE_FIELD_SEPARATOR.join(_strings(opening.get("present")))
        if 1 < scene <= len(scenes):
            previous = scenes[scene - 2]
            return _EVIDENCE_FIELD_SEPARATOR.join(_strings(previous.get("exit_present"))) if isinstance(previous, dict) else ""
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
            if field in {"on_screen_present", "exit_present"}:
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
        declared_class = str(raw.get("entity_class", "unresolved") or "unresolved").strip().casefold()
        semantic_type = re.sub(r"\s+", " ", str(raw.get("semantic_type", "") or "")).strip()[:64]
        embodiment = str(raw.get("embodiment", "uncertain") or "uncertain").strip().casefold()
        status = str(raw.get("classification_status", "uncertain") or "uncertain").strip().casefold()
        if declared_class not in ENTITY_CLASSES:
            warnings.append(f"ENTITY_CLASS_UNSUPPORTED: {name!r} declared {declared_class!r}; retained unresolved")
            entity_class = "unresolved"
            status = "uncertain"
        else:
            entity_class = declared_class
        if embodiment not in EMBODIMENTS:
            warnings.append(f"ENTITY_EMBODIMENT_UNSUPPORTED: {name!r} declared {embodiment!r}; marked uncertain")
            embodiment = "uncertain"
            status = "uncertain"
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
            "canonical_name": name,
            "aliases": aliases,
            "entity_class": entity_class,
            "semantic_type": semantic_type or (entity_class if entity_class != "unresolved" else "unclassified entity"),
            "embodiment": embodiment,
            "classification_status": status,
            "description": str(raw.get("description", "") or "").strip()[:180],
            "evidence": evidence[:3],
            "evidence_verified": bool(evidence_ok),
            "evidence_status": "verified" if evidence_ok else "unverified",
            "effective_class": effective,
        })

    # Coalesce repeated declarations only when Qwen gave the same type and embodiment.
    # Conflicting declarations remain visible and become uncertain; no type is selected by Python.
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[normalize_surface(record["canonical_name"])].append(record)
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
            alias_keys = {normalize_surface(alias) for alias in merged["aliases"]}
            for alias in duplicate["aliases"]:
                if normalize_surface(alias) not in alias_keys and normalize_surface(alias) != key:
                    merged["aliases"].append(alias)
                    alias_keys.add(normalize_surface(alias))
            merged["evidence"].extend(duplicate["evidence"])
        merged["evidence"] = merged["evidence"][:3]
        merged["evidence_verified"] = all(item["evidence_verified"] for item in group)
        semantic_types = {str(item.get("semantic_type", "") or "") for item in group if item.get("semantic_type")}
        semantic_type_conflict = len(semantic_types) > 1
        if semantic_type_conflict:
            merged["semantic_type"] = " / ".join(sorted(semantic_types))[:64]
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
            add_typed(item.get("name"), "physical_character", "embodied", "cast", 0)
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

    # Presence-only surfaces remain unresolved until Qwen classifies them.
    for surface in _strings(opening.get("present")):
        add_unresolved(surface, 0, "opening", "Appears in the opening presence field without a Qwen classification.")
    for scene_no, scene in enumerate(data.get("scenes") or [], 1):
        if isinstance(scene, dict):
            for field in ("on_screen_present", "entry_present", "exit_present"):
                for surface in _strings(scene.get(field)):
                    add_unresolved(surface, scene_no, field, "Appears in a physical-presence field without a Qwen classification.")

    # Cross-check every physical-presence field without changing Qwen's proposed class.
    cast_surfaces = {
        normalize_surface(surface)
        for item in data.get("cast", []) if isinstance(item, dict)
        for surface in [item.get("name"), *_strings(item.get("aliases"))]
        if normalize_surface(surface)
    }
    for scene_no, scene in enumerate(data.get("scenes") or [], 1):
        if not isinstance(scene, dict):
            continue
        for field in ("entry_present", "on_screen_present", "exit_present"):
            for surface in _strings(scene.get(field)):
                for record in owners_for(surface):
                    cls = str(record.get("effective_class", "unresolved"))
                    if cls == "non_embodied_system":
                        record["consistency_status"] = "needs_review"
                        warnings.append(
                            f"ENTITY_CLASS_PRESENCE_CONFLICT: {record['canonical_name']!r} is Qwen-classified non_embodied_system "
                            f"but is referenced by {field.upper()} scene {scene_no}; Qwen class retained, reference conflict needs review"
                        )
                    elif cls == "physical_character":
                        entity_surfaces = {
                            normalize_surface(record["canonical_name"]),
                            *(normalize_surface(alias) for alias in record.get("aliases", [])),
                        }
                        if not entity_surfaces.intersection(cast_surfaces):
                            record["consistency_status"] = "needs_review"
                            warnings.append(
                                f"ENTITY_CLASS_CAST_CONFLICT: {record['canonical_name']!r} is present in scene {scene_no} "
                                "and Qwen-classified physical_character but is not in CAST; Qwen class retained, roster conflict needs review"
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

    # Assign stable plan-local IDs after alias/collision analysis. IDs are derived from normalized
    # canonical identity, never used to infer semantic type. Colliding identities remain distinct
    # and receive deterministic suffixes so no record is silently overwritten.
    id_counts: dict[str, int] = defaultdict(int)
    for record in records:
        digest = hashlib.sha256(normalize_surface(record["canonical_name"]).encode("utf-8")).hexdigest()[:12]
        id_counts[digest] += 1
        suffix = f"_{id_counts[digest]}" if id_counts[digest] > 1 else ""
        record["entity_id"] = f"ent_{digest}{suffix}"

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

    if len(records) > 96:
        warnings.append(f"ENTITY_REGISTRY_LARGE: {len(records)} records; no records were truncated")
    raw_key_objects = data.get("key_objects")
    key_objects = [item.strip() for item in re.split(r"[,;|\n]", raw_key_objects) if item.strip()] if isinstance(raw_key_objects, str) else _strings(raw_key_objects)
    if len(key_objects) == 1 and key_objects[0].casefold() in {"none", "n/a", "null"}:
        key_objects = []
    object_source = " ".join(
        str(value or "")
        for value in [
            *(data.get("opening", {}) or {}).values(),
            *[
                scene.get(field, "")
                for scene in (data.get("scenes", []) or []) if isinstance(scene, dict)
                for field in ("purpose", "event", "next_cause", "scene_location", "entry_location", "exit_location", "on_screen_present", "entry_present", "exit_present")
            ],
            *(data.get("state_events", []) or []),
        ]
    ).casefold()
    for item in key_objects:
        words = re.findall(r"[a-z0-9]+", item.casefold())
        head = words[-1] if words else ""
        if head.endswith("ies"):
            head = head[:-3] + "y"
        elif head.endswith("s") and not head.endswith(("ss", "us", "is")):
            head = head[:-1]
        if head and not re.search(r"(?<!\w)" + re.escape(head) + r"(?!\w)", object_source):
            warnings.append(
                f"ENTITY_REFERENCE_UNRESOLVED: key object {item!r} has no matching scene/opening/state-event reference; remove it or dramatize its use."
            )
    return records, list(dict.fromkeys(warnings))


def resolve_entity(value: Any, records: list[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Resolve exact canonical name or unique alias; no fuzzy matching or semantic guessing."""
    key = normalize_surface(value)
    if not key:
        return None
    matches = [record for record in records or [] if key == normalize_surface(record.get("canonical_name"))
               or key in {normalize_surface(a) for a in record.get("aliases", ()) or ()}]
    return matches[0] if len(matches) == 1 else None


def effective_entity_class(record: Mapping[str, Any] | None) -> str:
    """Return Qwen's confirmed semantic class; evidence and reference consistency stay separate."""
    if not record:
        return "unresolved"
    value = str(record.get("entity_class", "unresolved") or "unresolved").casefold()
    status = str(record.get("classification_status", "uncertain") or "uncertain").casefold()
    if status == "confirmed" and value in ENTITY_CLASSES and value != "unresolved":
        return value
    return "unresolved"
