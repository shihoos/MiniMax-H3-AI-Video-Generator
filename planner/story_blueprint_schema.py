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

STORY_PLAN_SCHEMA_VERSION = "3.0"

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
    # PURPOSE is required and bounded, but has no arbitrary minimum word count.
    # Specificity is judged semantically by the Author/semantic audit, not by character length.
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
    # Sparse ConWriter-inspired state ledger. Only plot-critical transitions belong here;
    # ordinary props and routine movement stay in natural prose.
    state_event = {
        "type": "object",
        "properties": {
            "scene": {"type": "integer", "minimum": 1, "maximum": scene_count},
            "kind": {"type": "string", "enum": [
                "object_custody", "object_condition", "knowledge_acquisition",
                "character_location", "character_fate",
            ]},
            "entity": text(100),
            "actor": {"type": "string", "maxLength": 80},
            "from_state": {"type": "string", "maxLength": 120},
            "to_state": text(120),
            "cause": text(180),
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
) -> str:
    """The text the Author prompt and diagnostics read. One-way: rendered from the structured plan, never re-parsed.

    Only what the plan holds is written, so a deliberately incomplete plan (a regression fixture) renders as such.
    """
    lines = ["CAST: " + " | ".join(f"{r['name']} ({r['metadata']})" for r in cast)]
    if protagonist:
        lines.append(f"PROTAGONIST: {protagonist}")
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
                "from={from_state} | to={to_state} | cause={cause}".format(
                    scene=int(event["scene"]), kind=event["kind"], entity=event["entity"],
                    actor=event.get("actor") or "unspecified", from_state=event.get("from_state") or "unknown",
                    to_state=event["to_state"], cause=event["cause"],
                )
            )
    return "\n".join(lines)


def render_blueprint_text(data: dict, scene_count: int, dropped: list[str] | None = None) -> str:
    """Serialise a validated JSON plan to the text blueprint (kept for tests and traces; production uses build_plan)."""
    scenes = resolve_scenes(data)
    if len(scenes) != scene_count:
        raise RuntimeError(
            f"Story Architect returned {len(scenes)} scenes; exactly {scene_count} are required."
        )
    records, gone = cast_records(data, scenes, scene_count)
    if dropped is not None:
        dropped.extend(gone)
    if gone:
        relationships = _clean(data.get("relationships"))
        prefix = "" if not relationships or relationships.casefold() == "none" else relationships + ". "
        data = dict(data, relationships=prefix + "Named but never on screen: " + ", ".join(gone))
    for record in records:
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
    canonical_names = {
        surface.casefold(): record["name"]
        for record in records
        for surface in [record["name"], *record["aliases"]]
    }
    normalized_events = []
    for raw in data.get("state_events") or []:
        if not isinstance(raw, dict):
            continue
        kind = _clean(raw.get("kind")).casefold()
        entity = _clean(raw.get("entity"))
        if kind in {"object_custody", "object_condition", "knowledge_acquisition"}:
            entity = re.sub(r"[^a-z0-9]+", "_", entity.casefold()).strip("_")[:100]
        elif kind in {"character_location", "character_fate"}:
            entity = canonical_names.get(entity.casefold(), entity)
        actor = canonical_names.get(_clean(raw.get("actor")).casefold(), _clean(raw.get("actor")))
        from_state = _clean(raw.get("from_state"))
        to_state = _clean(raw.get("to_state"))
        from_state = canonical_names.get(from_state.casefold(), from_state)
        to_state = canonical_names.get(to_state.casefold(), to_state)
        normalized_events.append({
            "scene": int(raw.get("scene", 0) or 0), "kind": kind, "entity": entity,
            "actor": actor, "from_state": from_state, "to_state": to_state,
            "cause": _clean(raw.get("cause")),
        })
    return format_blueprint(records, fields, states, protagonist, normalized_events)
