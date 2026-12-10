"""Compact structural story-plan contracts and production shot-coverage utilities.

Narrative state is carried by the causal outline, not a per-scene knowledge/object ledger
or a prose-regex rule engine. Production visual continuity is maintained separately.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

TITLE_RE = re.compile(
    r"^(?:dr|doctor|mr|mrs|ms|miss|prof|professor|captain|capt|colonel|col|"
    r"lieutenant|lt|major|maj|commander|cmdr|admiral|adm|general|gen|"
    r"sir|lady|sergeant|sgt|officer|detective|inspector|reverend|rev)\.?\s+",
    re.IGNORECASE,
)



SCENE_STATE_KEYS = ("PURPOSE", "SETTING", "ON_SCREEN_PRESENT", "EVENT", "NEXT_CAUSE")


# Printed in the diagnostic artifacts so the code version that ran is unambiguous.
CONTRACTS_REVISION = "2026-12-10.3.0-ledger-lite"

# Only objective outline defects are fatal: missing structure, invalid cast/fate references,
# invalid scene fields, and setup/payoff ordering. No prose-semantic or inventory rule is used.
HARD_FINDING_MARKERS = (
    "missing structured plot fields",
    "missing canonical CAST line",
    "expected exactly",
    "CAST contains no named",
    "duplicate canonical character",
    "has no planned on-screen scenes",
    "out-of-range on-screen scene",
    "repeats an on-screen scene",
    "unsupported fate metadata",
    "death scene must be included",
    "physical appearances after their planned death",
    "missing plan fields",
    "PURPOSE is too vague",
    "SETTING is too vague",
    "event is too thin to dramatize",
    "has no NEXT_CAUSE handoff",
    "final scene NEXT_CAUSE",
    "ON_SCREEN_PRESENT contains unrostered identity",
    "CAST appearance",
    "ON_SCREEN_PRESENT includes",
    "repeats an on-screen scene",
    "is underdeveloped",
    "blueprint scene has",
    "scene beat has",
    "SETUP_PAYOFF_MAP must contain",
    "SETUP_PAYOFF_MAP plant and payoff descriptions",
    "SETUP_PAYOFF_MAP has invalid ordering",
    "repeats the preceding scene event",
)

# Kept for compatibility with diagnostics consumers; the prose audit no longer emits semantic findings.
HARD_PROSE_MARKERS = ()


def split_contract_findings(findings: list[str], hard_markers: tuple[str, ...] = HARD_FINDING_MARKERS) -> tuple[list[str], list[str]]:
    """Fail closed: every remaining plan finding is structural and blocks the Author pass."""
    return list(dict.fromkeys(str(item) for item in findings if str(item).strip())), []


# Size floors reject an outline too thin to guide the Author; they do not cap useful detail.
SOFT_SIZE_RATIO = 0.6


def blueprint_field_floor(name: str) -> int:
    if name == "SETUP_PAYOFF_MAP":
        prompted = 12
    elif name in {"LOGLINE", "STORY_ENGINE", "CLIMAX_CHOICE"}:
        prompted = 10
    else:
        prompted = 7
    return max(4, int(prompted * SOFT_SIZE_RATIO))


def blueprint_beat_floor(prompted_minimum: int) -> int:
    return max(30, int(prompted_minimum * SOFT_SIZE_RATIO))


def word_tokens(value: str) -> list[str]:
    """Count words consistently across plan fields."""
    result: list[str] = []
    for token in re.findall(r"[A-Za-z0-9](?:[A-Za-z0-9'’-]*[A-Za-z0-9])?", str(value or "")):
        normalized = token.casefold()
        normalized = re.sub(r"['’]s$", "", normalized)
        if normalized:
            result.append(normalized)
    return result


def _fields_and_beats(blueprint: str) -> tuple[dict[str, str], dict[int, str], str]:
    fields: dict[str, str] = {}
    beats: dict[int, str] = {}
    cast_line = ""
    for line in str(blueprint or "").splitlines():
        if line.startswith("CAST:"):
            cast_line = line
            continue
        m = re.match(r"^([A-Z_]+):\s*(.*)$", line)
        if m and m.group(1) != "SCENE":
            fields[m.group(1)] = m.group(2).strip()
            continue
        scene = re.match(r"^SCENE\s+(\d{2}):\s*(.+)$", line)
        if scene:
            beats[int(scene.group(1))] = scene.group(2).strip()
    return fields, beats, cast_line


def parse_scene_state(beat: str) -> dict[str, str]:
    """Parse the compact per-scene outline fields; no entry/exit ledger is inferred."""
    result: dict[str, str] = {}
    text = str(beat or "")
    pattern = re.compile(r"(?:^|;\s*)(PURPOSE|SETTING|ON_SCREEN_PRESENT|EVENT|NEXT_CAUSE)\s*=\s*", re.I)
    matches = list(pattern.finditer(text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        result[match.group(1).upper()] = text[match.end():end].strip(" ;|")
    return result


def is_non_person_cast_entry(name: str, metadata: str, fields: dict[str, str] | None = None) -> bool:
    """Recognize non-embodied opposition entries so forces/systems are never audited as people.

    Explicit ``kind`` metadata is authoritative. For older Architect output without kind,
    a narrowly-scoped compatibility rule excludes a generic, voiceless ``opposition`` entry
    only when the same named entity is independently declared in OPPOSITION. This avoids
    treating a storm, infrastructure failure, or other impersonal antagonist as a physical
    cast member while retaining ordinary named human antagonists with a real role.
    """
    metadata = str(metadata or "")
    kind_match = re.search(r"\b(?:kind|entity[_ ]type|category)\s*:\s*([^;,]+)", metadata, re.I)
    if kind_match:
        kind = re.sub(r"[\s_/-]+", " ", kind_match.group(1).strip().casefold())
        if kind in {"person", "human", "animal", "creature", "embodied agent", "sentient embodied character"}:
            return False
        # An explicit but unrecognized type is not silently promoted to a physical person.
        # The prompt's allowed values are closed; add a new embodied type deliberately.
        return True

    role = metadata.split(";", 1)[0].strip().casefold()
    known_non_person_role = re.compile(
        r"\b(?:non[- ]human|relentless force|environmental force|weather system|weather phenomenon|"
        r"natural phenomenon|natural disaster|environmental hazard|infrastructure|system|location|place|"
        r"building|object|device|machine|artifact|organization|organisation|company|corporation|abstract concept)\b",
        re.I,
    )
    if known_non_person_role.search(role):
        return True

    voice_match = re.search(r"\bvoice\s*:\s*([^;]+)", metadata, re.I)
    voice_is_none = bool(voice_match and voice_match.group(1).strip().casefold() in {"none", "n/a", "-", "silent/no voice"})
    generic_opposition_role = role in {"opposition", "opposing force", "environmental opposition", "natural force"}
    opposition_text = str((fields or {}).get("OPPOSITION", "") or "")
    name = re.sub(r"\s+", " ", str(name or "")).strip()
    name_is_grounded_as_opposition = bool(
        name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", opposition_text, re.I)
    )
    return generic_opposition_role and voice_is_none and name_is_grounded_as_opposition


def parse_cast(blueprint: str) -> list[dict[str, Any]]:
    """Parse physical character entries; exclude non-person opposition forces/systems."""
    fields, _, cast_line = _fields_and_beats(blueprint)
    result: list[dict[str, Any]] = []
    if not cast_line:
        return result
    for raw in cast_line.partition(":")[2].split("|"):
        item = raw.strip()
        m = re.match(r"^([^()]+?)\s*\((.*)\)\s*$", item)
        if not m:
            continue
        name = re.sub(r"\s+", " ", m.group(1)).strip()
        if TITLE_RE.match(name):
            name = TITLE_RE.sub("", name).strip()
        metadata = m.group(2)
        if is_non_person_cast_entry(name, metadata, fields):
            continue
        alias_match = re.search(r"aliases\s*:\s*([^;]+)", metadata, re.I)
        aliases: list[str] = []
        if alias_match and alias_match.group(1).strip().casefold() not in {"none", "n/a", "-"}:
            aliases = [v.strip() for v in re.split(r",|/", alias_match.group(1)) if v.strip()]
        scene_match = re.search(r"on-screen scenes\s*:\s*([0-9, ]+)", metadata, re.I)
        scenes = [int(v) for v in re.findall(r"\d+", scene_match.group(1))] if scene_match else []
        fate_match = re.search(r"fate\s*:\s*([^;]+)", metadata, re.I)
        fate = fate_match.group(1).strip() if fate_match else "unspecified"
        result.append({"name": name, "aliases": aliases, "scenes": scenes, "fate": fate, "metadata": metadata})
    return result


def reconcile_cast_scenes(blueprint: str, expected_scenes: int = 12) -> str:
    """Derive CAST scene ranges from the single authored on-screen list per scene.

    Presence is authored once.  There are no separate entry/exit snapshots to reconcile.
    """
    fields, beats, cast_line = _fields_and_beats(blueprint)
    if not cast_line or set(beats) != set(range(1, expected_scenes + 1)):
        return blueprint

    entries: list[tuple[str, dict[str, Any]]] = []
    for raw in cast_line.partition(":")[2].split("|"):
        raw = raw.strip()
        parsed_match = re.match(r"^([^()]+?)\s*\((.*)\)\s*$", raw)
        if parsed_match and is_non_person_cast_entry(parsed_match.group(1).strip(), parsed_match.group(2), fields):
            continue
        parsed = parse_cast("CAST: " + raw)
        if len(parsed) == 1:
            entries.append((raw, parsed[0]))

    states = {number: parse_scene_state(beats[number]) for number in beats}
    rebuilt: list[str] = []
    for raw, item in entries:
        present = [
            number for number in sorted(states)
            if _name_is_present(states[number].get("ON_SCREEN_PRESENT", ""), item)
        ]
        fate_match = re.fullmatch(r"dies in scene\s+(\d+)", str(item.get("fate", "")).casefold())
        if fate_match:
            death_scene = int(fate_match.group(1))
            present = sorted({scene for scene in present if scene <= death_scene} | {death_scene})
        if present:
            raw = re.sub(
                r"on-screen scenes\s*:\s*[0-9, ]+",
                "on-screen scenes: " + ", ".join(f"{value:02d}" for value in present),
                raw, count=1, flags=re.IGNORECASE,
            )
        rebuilt.append(raw)
    if not rebuilt:
        return blueprint
    return blueprint.replace(cast_line, "CAST: " + " | ".join(rebuilt), 1)


def _name_surfaces(name: str, aliases: list[str] | None = None) -> list[str]:
    values = [str(name or "").strip(), *(str(v).strip() for v in (aliases or []))]
    surfaces: list[str] = []
    for value in values:
        if not value:
            continue
        titleless = TITLE_RE.sub("", value).strip()
        surfaces.extend([value, titleless])
        first = titleless.split()[0] if titleless.split() else ""
        if len(first) >= 3:
            surfaces.append(first)
        # People are also referred to by surname ("Petrov") and by a quoted call sign ('K-9 Unit "Rook"' -> Rook).
        unquoted = re.sub(r"[\"“”‘’]", "", titleless).strip()
        tokens = unquoted.split()
        if len(tokens) >= 2 and len(tokens[-1]) >= 3 and re.search(r"[A-Za-z]", tokens[-1]):
            surfaces.append(tokens[-1])
        if unquoted != titleless:
            surfaces.append(unquoted)
        for quoted in re.findall(r"[\"“‘]([^\"”’]{2,30})[\"”’]", titleless):
            surfaces.append(quoted.strip())
    return list(dict.fromkeys(v for v in surfaces if v))


def _name_is_present(value: str, item: dict[str, Any]) -> bool:
    raw = str(value or "")
    return any(
        re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", raw, re.I)
        for surface in _name_surfaces(item["name"], item.get("aliases", []))
    )


def _normalized_identity(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def validate_blueprint_data_contract(data: dict[str, Any], expected_scenes: int = 12) -> list[str]:
    """Validate the canonical JSON outline directly, without rendering and reparsing text.

    This is the primary Architect gate. The line-oriented renderer exists only to provide
    readable context to the Author and downstream shot planner.
    """
    from planner.config import STORY_PLAN_BEAT_MIN_WORDS

    errors: list[str] = []
    if not isinstance(data, dict):
        return ["story blueprint must be a JSON object"]

    from planner.story_blueprint_schema import PLOT_TEXT_FIELDS
    for field in PLOT_TEXT_FIELDS:
        value = str(data.get(field, "") or "").strip()
        if not value:
            errors.append(f"missing structured plot field: {field}")
            continue
        optional_none = field in {"relationships", "named_entities", "key_objects"} and value.casefold() in {"none", "n/a", "-"}
        if not optional_none and len(word_tokens(value)) < blueprint_field_floor(field.upper()):
            errors.append(f"plot field {field} is underdeveloped")

    cast = data.get("cast") if isinstance(data.get("cast"), list) else []
    scenes = data.get("scenes") if isinstance(data.get("scenes"), list) else []
    if not cast:
        errors.append("CAST contains no named core people")
    if len(scenes) != expected_scenes:
        errors.append(f"expected exactly {expected_scenes} scene beats")
        return list(dict.fromkeys(errors))

    names: dict[str, dict[str, Any]] = {}
    for index, member in enumerate(cast):
        if not isinstance(member, dict):
            errors.append(f"CAST entry {index + 1} is not an object")
            continue
        name = str(member.get("name", "")).strip()
        identity = _normalized_identity(name)
        if not identity:
            errors.append(f"CAST entry {index + 1} has no canonical name")
            continue
        if identity in names:
            errors.append(f"CAST contains duplicate canonical character identity: {name}")
            continue
        names[identity] = member

    visible_by_identity: dict[str, list[int]] = {key: [] for key in names}
    events: list[str] = []
    beat_minimum = blueprint_beat_floor(STORY_PLAN_BEAT_MIN_WORDS)
    for number, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            errors.append(f"scene {number:02d} is not an object")
            continue
        required_scene_fields = ("purpose", "setting", "on_screen_present", "event", "next_cause")
        missing = [key for key in required_scene_fields if not scene.get(key)]
        if missing:
            errors.append(f"scene {number:02d} missing plan fields: {', '.join(missing)}")
            continue
        purpose = str(scene.get("purpose", ""))
        setting = str(scene.get("setting", ""))
        event = str(scene.get("event", ""))
        next_cause = str(scene.get("next_cause", "")).strip()
        visible = scene.get("on_screen_present")
        if not isinstance(visible, list):
            visible = [visible] if visible else []
        visible = [str(value).strip() for value in visible if str(value or "").strip()]
        beat_text = " ".join((purpose, setting, " ".join(visible), event, next_cause))
        if len(word_tokens(beat_text)) < beat_minimum:
            errors.append(f"scene {number:02d} blueprint scene has fewer than {beat_minimum} words")
        if len(word_tokens(purpose)) < 7:
            errors.append(f"scene {number:02d} PURPOSE is too vague")
        if len(word_tokens(setting)) < 2:
            errors.append(f"scene {number:02d} SETTING is too vague")
        if len(word_tokens(event)) < 6:
            errors.append(f"scene {number:02d} event is too thin to dramatize")
        normalized_cause = next_cause.casefold()
        if number < expected_scenes and normalized_cause in {"none", "n/a", "na", "resolved", "complete", "no next cause", "-"}:
            errors.append(f"scene {number:02d} has no NEXT_CAUSE handoff")
        if number == expected_scenes and normalized_cause not in {"none", "n/a", "na", "resolved", "complete", "-"}:
            errors.append("final scene NEXT_CAUSE must be none/resolved")

        for visible_name in visible:
            identity = _normalized_identity(visible_name)
            member = names.get(identity)
            if member is None:
                # Exact canonical name or explicit alias only; no surname guessing.
                member = next((item for item in names.values() if any(
                    _normalized_identity(alias) == identity for alias in (item.get("aliases") or [])
                )), None)
            if member is None:
                errors.append(f"scene {number:02d} ON_SCREEN_PRESENT contains unrostered identity: {visible_name}")
                continue
            canonical = _normalized_identity(member.get("name"))
            visible_by_identity[canonical].append(number)
        events.append(re.sub(r"[^a-z0-9]+", " ", event.casefold()).strip())

    for identity, member in names.items():
        name = str(member.get("name", "")).strip()
        visible_scenes = visible_by_identity.get(identity, [])
        if not visible_scenes:
            errors.append(f"CAST character {name!r} has no planned on-screen scenes")
        fate = str(member.get("fate", "survives")).casefold().strip()
        try:
            death_scene = int(member.get("death_scene", 0) or 0)
        except (TypeError, ValueError):
            death_scene = -1
        if fate == "dies":
            if not 1 <= death_scene <= expected_scenes:
                errors.append(f"CAST character {name!r} has unsupported fate metadata")
            elif death_scene not in visible_scenes:
                errors.append(f"CAST character {name!r} death scene must be included in on-screen scenes")
            elif any(scene_no > death_scene for scene_no in visible_scenes):
                errors.append(f"CAST character {name!r} has physical appearances after their planned death")
        elif fate != "survives" or death_scene != 0:
            errors.append(f"CAST character {name!r} has unsupported fate metadata")

    payoff_map = data.get("setup_payoff_map") if isinstance(data.get("setup_payoff_map"), list) else []
    if not payoff_map:
        errors.append("SETUP_PAYOFF_MAP must contain at least one explicit PLANT / PAYOFF pair")
    map_words = 0
    for item in payoff_map:
        if not isinstance(item, dict):
            errors.append("SETUP_PAYOFF_MAP plant and payoff descriptions must both be non-empty")
            continue
        plant = str(item.get("plant", "")).strip()
        payoff = str(item.get("payoff", "")).strip()
        map_words += len(word_tokens(plant)) + len(word_tokens(payoff))
        try:
            plant_scene = int(item.get("plant_scene", 0))
            payoff_scene = int(item.get("payoff_scene", 0))
        except (TypeError, ValueError):
            plant_scene = payoff_scene = 0
        if not plant or not payoff:
            errors.append("SETUP_PAYOFF_MAP plant and payoff descriptions must both be non-empty")
        if not (1 <= plant_scene < payoff_scene <= expected_scenes):
            errors.append(f"SETUP_PAYOFF_MAP has invalid ordering/range: plant scene {plant_scene:02d}, payoff scene {payoff_scene:02d}")
    if payoff_map and map_words < blueprint_field_floor("SETUP_PAYOFF_MAP"):
        errors.append("SETUP_PAYOFF_MAP plant and payoff descriptions are underdeveloped")

    for index in range(1, len(events)):
        if events[index] and events[index] == events[index - 1]:
            errors.append(f"scene {index + 1:02d} repeats the preceding scene event")
    return list(dict.fromkeys(errors))


def validate_blueprint_state_contract(blueprint: str, expected_scenes: int = 12) -> list[str]:
    """Validate only compact plan structure, cast presence/fates and plant/payoff ordering.

    This intentionally does not infer physical movement, private knowledge, object custody,
    or semantic story continuity from prose. Those duplicated state snapshots were the source
    of a large, brittle rule engine.
    """
    fields, beats, cast_line = _fields_and_beats(blueprint)
    required_fields = {
        "LOGLINE", "PROTAGONIST_GOAL", "OPPOSITION", "PRESSURE", "STORY_ENGINE", "REVERSAL",
        "CLIMAX_CHOICE", "RESOLUTION", "RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS",
        "SETUP_PAYOFF_MAP",
    }
    errors: list[str] = []
    missing = sorted(name for name in required_fields if not fields.get(name))
    if missing:
        errors.append("missing structured plot fields: " + ", ".join(missing))
    if not cast_line:
        errors.append("missing canonical CAST line")
    if set(beats) != set(range(1, expected_scenes + 1)):
        errors.append(f"expected exactly {expected_scenes} scene beats")
        return errors

    cast = parse_cast(blueprint)
    if not cast:
        errors.append("CAST contains no named core people")
    names = [str(member.get("name", "")).casefold() for member in cast]
    if len(names) != len(set(names)):
        errors.append("CAST contains duplicate canonical character identities")

    for member in cast:
        name = str(member.get("name", ""))
        scenes = list(member.get("scenes") or [])
        if not scenes:
            errors.append(f"CAST character {name!r} has no planned on-screen scenes")
        if any(not isinstance(number, int) or number < 1 or number > expected_scenes for number in scenes):
            errors.append(f"CAST character {name!r} has an out-of-range on-screen scene")
        if len(scenes) != len(set(scenes)):
            errors.append(f"CAST character {name!r} repeats an on-screen scene")
        fate = str(member.get("fate", "unspecified")).casefold()
        if fate not in {"unspecified", "survives", "alive"} and not re.fullmatch(r"dies in scene\s+\d{1,2}", fate):
            errors.append(f"CAST character {name!r} has unsupported fate metadata {member.get('fate')!r}")
        death = re.fullmatch(r"dies in scene\s+(\d+)", fate)
        if death:
            death_scene = int(death.group(1))
            if death_scene not in scenes:
                errors.append(f"CAST character {name!r} death scene must be included in on-screen scenes")
            elif any(scene > death_scene for scene in scenes):
                errors.append(f"CAST character {name!r} has physical appearances after their planned death")

    from planner.config import STORY_PLAN_BEAT_MIN_WORDS
    for field, value in fields.items():
        optional_none = field in {"RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS"} and value.casefold() in {"none", "n/a", "-"}
        if value and not optional_none and len(word_tokens(value)) < blueprint_field_floor(field):
            errors.append(f"plot field {field} is underdeveloped")
    for number in range(1, expected_scenes + 1):
        state = parse_scene_state(beats[number])
        if len(word_tokens(beats[number])) < blueprint_beat_floor(STORY_PLAN_BEAT_MIN_WORDS):
            errors.append(f"scene {number:02d} blueprint scene has fewer than {blueprint_beat_floor(STORY_PLAN_BEAT_MIN_WORDS)} words")
        missing_state = [key for key in SCENE_STATE_KEYS if not state.get(key)]
        if missing_state:
            errors.append(f"scene {number:02d} missing plan fields: {', '.join(missing_state)}")
            continue
        if len(word_tokens(state["PURPOSE"])) < 7:
            errors.append(f"scene {number:02d} PURPOSE is too vague; provide a concrete scene-specific dramatic change")
        if len(word_tokens(state["SETTING"])) < 2:
            errors.append(f"scene {number:02d} SETTING is too vague; name the physical place")
        if len(word_tokens(state["EVENT"])) < 6:
            errors.append(f"scene {number:02d} event is too thin to dramatize")
        if number < expected_scenes and state["NEXT_CAUSE"].casefold().strip() in {
            "none", "n/a", "na", "resolved", "complete", "no next cause", "-",
        }:
            errors.append(f"scene {number:02d} has no NEXT_CAUSE handoff")
        if number == expected_scenes and state["NEXT_CAUSE"].casefold().strip() not in {
            "none", "n/a", "na", "resolved", "complete", "-",
        }:
            errors.append("final scene NEXT_CAUSE must be none/resolved")

        present_values = [value.strip() for value in state["ON_SCREEN_PRESENT"].split(",") if value.strip()]
        present_values = [value for value in present_values if value.casefold() not in {"none", "nobody", "no one", "empty"}]
        for value in present_values:
            if not any(_name_is_present(value, member) for member in cast):
                errors.append(f"scene {number:02d} ON_SCREEN_PRESENT contains unrostered identity: {value}")
        for member in cast:
            is_present = _name_is_present(state["ON_SCREEN_PRESENT"], member)
            if is_present and number not in (member.get("scenes") or []):
                errors.append(
                    f"scene {number:02d} ON_SCREEN_PRESENT includes {member['name']!r}, but CAST scene list omits it"
                )
            if number in (member.get("scenes") or []) and not is_present:
                errors.append(
                    f"scene {number:02d} CAST appearance for {member['name']!r} is absent from ON_SCREEN_PRESENT"
                )

    payoff_map = str(fields.get("SETUP_PAYOFF_MAP", "") or "").strip()
    payoff_pairs = re.findall(
        r"PLANT\s+Scene\s+(\d{1,2})\s*:\s*(.+?)\s*;\s*"
        r"PAYOFF\s+Scene\s+(\d{1,2})\s*:\s*(.+?)"
        r"(?=\s*\|\s*PLANT\s+Scene\s+|$)", payoff_map, flags=re.IGNORECASE,
    )
    if not payoff_pairs:
        errors.append("SETUP_PAYOFF_MAP must contain at least one explicit PLANT / PAYOFF pair")
    for plant_raw, plant_text, payoff_raw, payoff_text in payoff_pairs:
        plant_scene, payoff_scene = int(plant_raw), int(payoff_raw)
        if not plant_text.strip() or not payoff_text.strip():
            errors.append("SETUP_PAYOFF_MAP plant and payoff descriptions must both be non-empty")
        if not (1 <= plant_scene < payoff_scene <= expected_scenes):
            errors.append(
                f"SETUP_PAYOFF_MAP has invalid ordering/range: plant scene {plant_scene:02d}, payoff scene {payoff_scene:02d}"
            )

    # Consecutive duplicate events are an objective structural defect; broader prose semantics
    # are intentionally not reconstructed with lexical rules here.
    events = [parse_scene_state(beats[number]).get("EVENT", "") for number in range(1, expected_scenes + 1)]
    normalized = [re.sub(r"[^a-z0-9]+", " ", event.casefold()).strip() for event in events]
    for index in range(1, len(normalized)):
        if normalized[index] and normalized[index] == normalized[index - 1]:
            errors.append(f"scene {index + 1:02d} repeats the preceding scene event")
    return list(dict.fromkeys(errors))


def audit_story_against_blueprint(
    story: str,
    blueprint: str,
    source_story: str = "",
    expected_scenes: int = 12,
) -> list[str]:
    """Check only the story's scene-block structure.

    The former prose rule engine tried to infer location, presence, knowledge, object custody,
    relationships and event semantics with word-overlap and regex heuristics.  Those checks
    produced brittle false positives and repair cascades.  Semantic fidelity is guided by the
    detailed outline and can be reviewed by the optional critic; this function remains a small
    structural gate only.
    """
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n+", str(story or "")) if paragraph.strip()]
    if len(paragraphs) != expected_scenes:
        return [f"story/blueprint audit expected {expected_scenes} paragraphs, found {len(paragraphs)}"]
    fields, beats, cast_line = _fields_and_beats(blueprint)
    if not cast_line or set(beats) != set(range(1, expected_scenes + 1)):
        return ["story/blueprint audit received an incomplete compact plan"]
    return []


def ensure_cinematic_coverage(shots: list[dict], scene_id: str = "") -> tuple[list[dict], list[str]]:
    """Guarantee distinct shot framings without forcing camera movement or inventing action."""
    if not isinstance(shots, list):
        return [], [f"{scene_id}: shots must be a list"]
    result = [dict(s) if isinstance(s, dict) else s for s in shots]
    try:
        from planner.qwen_director_prompts import CAMERA_SHOT_OPTIONS, CAMERA_MOVEMENT_OPTIONS, DEFAULT_CAMERA_SHOT
        valid_frames = list(CAMERA_SHOT_OPTIONS)
        valid_moves = set(CAMERA_MOVEMENT_OPTIONS)
    except Exception:
        valid_frames = [
            "extreme wide", "wide", "full", "medium wide", "medium", "medium close-up",
            "close-up", "extreme close-up", "over-the-shoulder", "two-shot", "pov", "insert",
        ]
        valid_moves = {"static", "pan", "tilt", "dolly", "tracking", "handheld", "crane", "push-in", "orbit"}
        DEFAULT_CAMERA_SHOT = "medium wide"

    object_re = re.compile(r"\b(key|map|journal|diary|photograph|photo|screen|monitor|panel|console|document|letter|file|note|device|instrument|blade|ring|token|seal|permit|record|evidence|switch|lever|handle|lock)\b", re.I)
    motion_re = re.compile(r"\b(run|ran|walk|walked|cross|crossed|climb|climbed|drive|drove|move|moved|enter|entered|leave|left|follow|followed|approach|approached|carry|carried|chase|chased|sprint|sprinted)\b", re.I)
    reaction_re = re.compile(r"\b(face|eyes|expression|realiz\w*|react\w*|hesitat\w*|fear|grief|shock|stare|watched|looked|turn\w*|whisper\w*)\b", re.I)

    def preference(shot: dict) -> list[str]:
        text = " ".join(str(shot.get(k, "") or "") for k in ("action", "visual_prompt", "composition_notes"))
        chars = shot.get("characters") or []
        if object_re.search(text):
            return ["insert", "close-up", "extreme close-up", "medium", "over-the-shoulder"]
        if motion_re.search(text):
            return ["full", "wide", "medium wide", "over-the-shoulder"]
        if len(chars) >= 2:
            return ["two-shot", "over-the-shoulder", "medium", "medium wide"]
        if reaction_re.search(text):
            return ["close-up", "medium close-up", "over-the-shoulder", "medium"]
        return ["wide", "medium", "medium close-up", "close-up", "full", "extreme wide"]

    used: set[str] = set()
    adjustments: list[str] = []
    coverage_notes = {
        "extreme wide": "Use the frame to clarify the full environment and spatial relationships.",
        "wide": "Keep the subject grounded in the surrounding geography.",
        "full": "Keep full-body movement and blocking readable.",
        "medium wide": "Show the subject and nearby physical context together.",
        "medium": "Prioritize the character's action within the scene geography.",
        "medium close-up": "Emphasize the character's response while retaining context.",
        "close-up": "Emphasize the supported facial response or decisive detail.",
        "extreme close-up": "Isolate only a detail already established in the shot text.",
        "over-the-shoulder": "Clarify the established eyeline and relationship between subjects.",
        "two-shot": "Keep both established participants and their spatial relationship visible.",
        "pov": "Use only the established viewpoint and its visible target.",
        "insert": "Isolate only an object or evidence item already established in the shot text.",
    }
    for index, shot in enumerate(result):
        if not isinstance(shot, dict):
            continue
        raw = str(shot.get("camera_shot", "") or "").strip().lower()
        frame = raw if raw in valid_frames else DEFAULT_CAMERA_SHOT
        if frame in used:
            candidates = [v for v in preference(shot) if v in valid_frames and v not in used]
            # Never invent a POV, second participant, or isolated prop merely to meet
            # a framing-diversity requirement. The generic fallback uses neutral
            # coverage sizes; specific shot types require evidence in the shot.
            candidates += [
                v for v in (
                    "extreme wide", "wide", "full", "medium wide", "medium",
                    "medium close-up", "close-up", "extreme close-up",
                ) if v in valid_frames and v not in used
            ]
            replacement = candidates[0] if candidates else frame
            if replacement != frame:
                frame = replacement
                adjustments.append(f"{scene_id or 'scene'} shot {index + 1}: repeated framing normalized to {frame!r}")
        if raw not in valid_frames or str(shot.get("camera_shot", "")).strip().lower() != frame:
            shot["camera_shot"] = frame
            if raw not in valid_frames:
                adjustments.append(f"{scene_id or 'scene'} shot {index + 1}: unsupported framing normalized to {frame!r}")
        used.add(frame)

        raw_move = str(shot.get("camera_movement", "static") or "static").strip().lower()
        if raw_move not in valid_moves:
            shot["camera_movement"] = "static"
            adjustments.append(f"{scene_id or 'scene'} shot {index + 1}: unsupported movement normalized to static")

        existing = str(shot.get("composition_notes", "") or "").strip()
        note = coverage_notes.get(frame, "Use a distinct, story-grounded composition.")
        if note.casefold() not in existing.casefold():
            shot["composition_notes"] = (existing + " " + note).strip()[:240]
    return result, adjustments


def validate_cinematic_coverage(shots: list[dict], scene_id: str = "") -> list[str]:
    """Hard-check framing diversity; report rather than rewrite near-duplicate actions."""
    errors: list[str] = []
    valid = [s for s in shots if isinstance(s, dict)]
    frames = [str(s.get("camera_shot", "") or "").casefold() for s in valid]
    if len(valid) >= 3 and len(set(frames)) < 3:
        errors.append(f"{scene_id}: fewer than three distinct framings")
    actions = [re.sub(r"\W+", " ", str(s.get("action", "") or "").casefold()).strip() for s in valid]
    for i in range(len(actions)):
        for j in range(i + 1, len(actions)):
            if len(actions[i].split()) >= 8 and SequenceMatcher(None, actions[i], actions[j]).ratio() >= 0.88:
                errors.append(f"{scene_id}: shots {i + 1} and {j + 1} describe near-duplicate actions")
    return errors
