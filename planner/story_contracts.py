"""Deterministic story, entity, continuity and cinematic coverage contracts.

The contracts validate explicit planning metadata and high-confidence prose facts. They
intentionally fail closed on identity, scene-state and dialogue-integrity violations,
without pretending that lexical checks can replace human judgement of dramatic quality.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from types import MappingProxyType
from typing import Any, Mapping

from planner.story_blueprint_schema import (
    PLOT_FIELD_LABELS,
    SCENE_ORDER,
    cast_metadata,
    cast_records,
    derive_continuity_ledger,
    format_blueprint,
    resolve_scenes,
    scene_state,
    setup_payoff_text,
    STORY_PLAN_SCHEMA_VERSION,
    _clean,
)
from planner.story_blueprint_schema import (
    normalize_entity_registry, resolve_entity, effective_entity_class, normalize_surface,
)

TITLE_RE = re.compile(
    r"^(?:dr|doctor|mr|mrs|ms|miss|prof|professor|captain|capt|colonel|col|"
    r"lieutenant|lt|major|maj|commander|cmdr|admiral|adm|general|gen|"
    r"sir|lady|sergeant|sgt|officer|detective|inspector|reverend|rev)\.?\s+",
    re.IGNORECASE,
)

RELATIONSHIP_TERMS = {
    "mother", "father", "mom", "mum", "dad", "brother", "sister", "sibling",
    "twin", "husband", "wife", "spouse", "son", "daughter", "child", "children",
    "grandmother", "grandfather", "grandma", "grandpa", "aunt", "uncle", "cousin",
    "nephew", "niece", "stepmother", "stepfather", "stepsister", "stepbrother",
    "fiance", "fiancee", "exwife", "exhusband", "girlfriend", "boyfriend", "partner",
    "grandson", "granddaughter", "halfbrother", "halfsister", "fatherinlaw", "motherinlaw",
    "brotherinlaw", "sisterinlaw",
}

COMMON_SENTENCE_STARTERS = {
    "after", "although", "and", "as", "at", "before", "beneath", "but", "by",
    "during", "even", "finally", "for", "from", "he", "her", "his", "however",
    "in", "inside", "it", "later", "meanwhile", "near", "next", "once", "outside",
    "she", "since", "that", "the", "their", "then", "there", "they", "this", "though",
    "through", "throughout", "under", "until", "when", "while", "with", "without",
}

STOP_WORDS = {
    "about", "after", "again", "against", "along", "although", "among", "and", "another",
    "around", "because", "before", "being", "between", "could", "every", "from", "have",
    "herself", "himself", "into", "itself", "might", "other", "ourselves", "should", "their",
    "theirs", "there", "these", "they", "this", "those", "through", "under", "until", "very",
    "was", "were", "what", "when", "where", "which", "while", "whose", "would", "with",
    "without", "your", "yours", "then", "than", "them", "therefore", "that", "has", "had",
    "onto", "over", "upon", "also", "only", "more", "most", "some", "such", "many", "much",
    "each", "both", "same", "still", "just", "like", "once", "back", "away", "here", "will",
    "shall", "from", "have", "into", "the", "who", "whom", "whose", "where", "why", "how",
}

SCENE_STATE_KEYS = (
    "PURPOSE", "ENTRY_LOCATION", "ENTRY_PRESENT", "ON_SCREEN_PRESENT",
    "EVENT", "EXIT_LOCATION", "EXIT_PRESENT", "NEXT_CAUSE",
)

# Pre-ledger-lite plans carried per-scene knowledge/object snapshots. They are never validated, but they must
# still delimit the neighbouring fields so old plan text is not absorbed into ON_SCREEN_PRESENT and friends.



# Printed in the diagnostic artifacts so the code version that ran is unambiguous.
CONTRACTS_REVISION = "2026-12-17.1.0"

# Hard findings cover structural facts and continuity contradictions: missing/invalid structure,
# impossible cast state, ungrounded setup/payoff evidence, physical location jumps, and declared key-object
# custody/state changes that the EVENT does not perform. Purely lexical NEXT_CAUSE paraphrase checks remain
# advisory; the validator must not confuse wording variation with a broken causal chain.
HARD_FINDING_MARKERS = (
    "missing structured plot/continuity fields",
    "SETUP_PAYOFF_MAP must contain",
    "SETUP_PAYOFF_MAP plant and payoff details",
    "SETUP_PAYOFF_MAP has invalid ordering",
    "missing canonical CAST line",
    "expected exactly",
    "CAST contains no named",
    "duplicate canonical character",
    "has no planned on-screen scenes",
    "out-of-range",
    "repeats an on-screen scene",
    "repeats the preceding scene beat",
    "unsupported fate metadata",
    "death scene must be included",
    "physical appearances after their planned death",
    "CAST appearance for",
    "ON_SCREEN_PRESENT includes",
    "CHARACTER_FATE_ALIGNMENT",
    "STATE_EVENT_CAUSE_ALIGNMENT",
    "missing state fields",
    "NEXT_CAUSE must be none/resolved",
    "kills ",
    "CONTINUITY_LEDGER does not identify any canonical cast member",
    "survivor fate is unresolved",
    "CAST fate says",
    "death of ",
    "has no NEXT_CAUSE handoff",
    # Scene 10's semantic realization is checked against the canonical plan by the Qwen evidence auditor.
)
# Prose findings that may stop a run: invented people/organisations/relationships and the dead acting.
# Semantic identity/relationship/entity grounding is adjudicated by the evidence-grounded Qwen auditor.
# Python keeps only high-confidence state/structural prose findings fatal.
HARD_PROSE_MARKERS = (
    "has out-of-range appearance scene",
)


def split_contract_findings(findings: list[str], hard_markers: tuple[str, ...] = HARD_FINDING_MARKERS) -> tuple[list[str], list[str]]:
    """Return (fatal, warnings), keeping lexical/style preferences advisory and state contradictions fatal."""
    fatal: list[str] = []
    soft: list[str] = []
    for item in findings:
        (fatal if any(marker in item for marker in hard_markers) else soft).append(item)
    return fatal, soft


# Size gates. The prompt still asks the Architect for full-size fields and beats; these floors only reject output
# too thin to carry its structure (60% of the prompted size). Content is enforced by the contracts, not by a word count.
SOFT_SIZE_RATIO = 0.6


def blueprint_field_floor(name: str) -> int:
    if name == "CONTINUITY_LEDGER":
        prompted = 35
    elif name == "SETUP_PAYOFF_MAP":
        prompted = 12
    elif name in {"LOGLINE", "STORY_ENGINE", "CLIMAX_CHOICE"}:
        prompted = 10
    else:
        prompted = 7
    return max(4, int(prompted * SOFT_SIZE_RATIO))


def blueprint_beat_floor(prompted_minimum: int) -> int:
    return max(30, int(prompted_minimum * SOFT_SIZE_RATIO))


def word_tokens(value: str) -> list[str]:
    # Normalize possessives to their lexical base. Without this, "Elara's" and
    # "Elara" never intersect, creating false causal-handoff warnings.
    result: list[str] = []
    for token in re.findall(r"[A-Za-z0-9](?:[A-Za-z0-9'’-]*[A-Za-z0-9])?", str(value or "")):
        normalized = token.casefold()
        normalized = re.sub(r"['’]s$", "", normalized)
        if normalized:
            result.append(normalized)
    return result


def content_tokens(value: str) -> set[str]:
    return {
        w for w in word_tokens(value)
        if len(w) > 2 and w not in STOP_WORDS and w not in {"scene", "scenes"} and not w.isdigit()
    }









def _strip_cast_surfaces(text: str, cast: list[dict[str, Any]]) -> str:
    value = str(text or "")
    surfaces: list[str] = []
    for item in cast:
        surfaces.extend(_name_surfaces(item.get("name", ""), item.get("aliases", [])))
    for surface in sorted(set(surfaces), key=len, reverse=True):
        if surface:
            value = re.sub(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", " ", value, flags=re.I)
    return value








@dataclass(frozen=True, slots=True, eq=False)
class SceneRecord:
    """One scene's canonical state: the boundary state, full-scene presence, the event and the causal hand-off.

    ``state`` is read-only and keyed by the uppercase scene-state names (PURPOSE, ENTRY_LOCATION, ...). Presence
    lists are comma-joined strings, exactly as the validators have always read them.
    """
    number: int
    state: Mapping[str, str]

    @property
    def text(self) -> str:
        """The one-line rendering of this scene (word counts and the audit's plan vocabulary read it)."""
        return "; ".join(f"{key.upper()}={self.state[key.upper()]}" for key in SCENE_ORDER if key.upper() in self.state)


def _thaw(value: Any) -> Any:
    """Convert recursively frozen canonical values into JSON-safe detached objects."""
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True, slots=True, eq=False)
class StoryPlan:
    """The canonical, immutable story plan. The Architect's JSON is its only source; nothing parses text into it.

    Validators, repair, the audit and the Author prompt read these fields directly. ``render()`` is a one-way output
    adapter (the Author prompt and diagnostics); no code reads that text back.
    """
    plot_fields: Mapping[str, str]
    cast: tuple[Mapping[str, Any], ...]
    scenes: Mapping[int, SceneRecord]
    protagonist: str = ""
    setup_payoff_map: tuple[Mapping[str, Any], ...] = ()
    state_events: tuple[Mapping[str, Any], ...] = ()
    entity_registry: tuple[Mapping[str, Any], ...] = ()
    entity_diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-safe canonical snapshot; never serialize rendered text."""
        return {
            "schema_version": STORY_PLAN_SCHEMA_VERSION,
            "protagonist": self.protagonist,
            "plot_fields": _thaw(self.plot_fields),
            "cast": _thaw(self.cast),
            "scenes": {str(n): _thaw(record.state) for n, record in sorted(self.scenes.items())},
            "setup_payoff_map": _thaw(self.setup_payoff_map),
            "state_events": _thaw(self.state_events),
            "entity_registry": _thaw(self.entity_registry),
            "entity_diagnostics": list(self.entity_diagnostics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StoryPlan":
        """Restore a canonical snapshot; schema 3.0 migrates with an unverified empty registry."""
        if not isinstance(payload, Mapping):
            raise TypeError("canonical StoryPlan snapshot must be a mapping")
        version = str(payload.get("schema_version", "") or "")
        if version not in {"3.0", STORY_PLAN_SCHEMA_VERSION}:
            raise RuntimeError(
                f"StoryPlan checkpoint schema {version!r} is incompatible with {STORY_PLAN_SCHEMA_VERSION!r}."
            )
        raw_scenes = payload.get("scenes", {})
        if not isinstance(raw_scenes, Mapping):
            raise TypeError("canonical StoryPlan snapshot scenes must be a mapping")
        states = {int(number): dict(state) for number, state in raw_scenes.items()}
        diagnostics = list(payload.get("entity_diagnostics", ()) or ())
        if version == "3.0" and not payload.get("entity_registry"):
            diagnostics.append("LEGACY_ENTITY_REGISTRY_MISSING: schema 3.0 checkpoint has no semantic entity registry; unresolved references remain preserved")
        return _assemble_plan(
            [dict(item) for item in payload.get("cast", ())],
            dict(payload.get("plot_fields", {})), states,
            str(payload.get("protagonist", "") or ""),
            [dict(item) for item in payload.get("setup_payoff_map", ())],
            [dict(item) for item in payload.get("state_events", ())],
            [dict(item) for item in payload.get("entity_registry", ())], diagnostics,
        )

    @property
    def cast_line(self) -> str:
        return "CAST: " + " | ".join(f"{entry['name']} ({entry['metadata']})" for entry in self.cast)

    def render(self, *, include_entity_diagnostics: bool = True) -> str:
        """Render the canonical plan; diagnostics can be omitted from compact model prompts."""
        return format_blueprint(
            [dict(entry) for entry in self.cast],
            dict(self.plot_fields),
            {number: dict(record.state) for number, record in self.scenes.items()},
            self.protagonist,
            [dict(item) for item in self.state_events],
            [dict(item) for item in self.entity_registry],
            list(self.entity_diagnostics),
            include_entity_diagnostics=include_entity_diagnostics,
        )

    def __str__(self) -> str:
        return self.render()

    @property
    def fingerprint(self) -> str:
        """Deterministic SHA-256 of the plan's content, for diagnostics and reproducibility."""
        payload = json.dumps(
            self.to_dict(),
            sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def with_scene_state(self, number: int, state: Mapping[str, str]) -> "StoryPlan":
        """A new plan whose scene ``number`` carries ``state``; this plan is never modified."""
        states = {n: dict(record.state) for n, record in self.scenes.items()}
        states[number] = dict(state)
        return _assemble_plan(
            [{"name": e["name"], "metadata": e["metadata"], "aliases": e["aliases"], "scenes": e["scenes"], "fate": e["fate"]}
             for e in self.cast],
            dict(self.plot_fields), states, self.protagonist,
            [dict(item) for item in self.setup_payoff_map],
            [dict(item) for item in self.state_events],
            [dict(item) for item in self.entity_registry],
            list(self.entity_diagnostics),
        )


def _require_plan(plan: Any) -> StoryPlan:
    if not isinstance(plan, StoryPlan):
        raise TypeError(f"a canonical StoryPlan is required, not {type(plan).__name__}")
    return plan


def _fields_and_beats(plan: StoryPlan) -> tuple[dict[str, str], dict[int, SceneRecord], str]:
    plan = _require_plan(plan)
    return dict(plan.plot_fields), dict(plan.scenes), plan.cast_line


def parse_scene_state(record: SceneRecord) -> dict[str, str]:
    """A scene's canonical state as a plain dict.

    Mid-scene transitions are derived from presence deltas between ON_SCREEN_PRESENT and the ENTRY/EXIT boundary
    fields (entry = ON_SCREEN_PRESENT - ENTRY_PRESENT; exit = ON_SCREEN_PRESENT - EXIT_PRESENT), so a stale
    duplicate list can never drift out of sync with the ledger.
    """
    if not isinstance(record, SceneRecord):
        raise TypeError(f"a canonical SceneRecord is required, not {type(record).__name__}")
    return dict(record.state)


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


def parse_cast(plan: StoryPlan) -> list[dict[str, Any]]:
    """The physical cast of the plan (non-person opposition forces were already excluded when it was built)."""
    return [dict(item, aliases=list(item["aliases"]), scenes=list(item["scenes"])) for item in _require_plan(plan).cast]


_TITLE_PREFIX_RE = re.compile(
    r"^(?:dr|doctor|mr|mrs|ms|prof|professor|captain|capt|colonel|col|sir|lady|sergeant|sgt)\.?\s+", re.IGNORECASE
)
_NON_PERSON_KIND_RE = re.compile(
    r"\b(?:non[- ]human|environmental force|weather system|weather phenomenon|location|place|building|object|device|machine|"
    r"artifact|organization|organisation|company|corporation|abstract concept)\b",
    re.IGNORECASE,
)
_NONE_LIKE_RE = re.compile(
    r"^[\s*_`\"'(\[]*(?:none|n/?a|nil|not applicable|"
    r"no (?:material |significant |relevant |personal |family |named |key |physical |specific )*"
    r"(?:relationships?|entities|entity|objects?|props?|evidence))\b",
    re.IGNORECASE,
)


def build_plan(
    data: dict, scene_count: int, beat_min_words: int, dropped: list[str] | None = None,
    event_diagnostics: list[str] | None = None,
) -> StoryPlan:
    """Normalise the Architect's JSON into the canonical plan; nothing is serialised and re-parsed.

    This is the single place that enforces the plan's hard shape: the scene count, a named person in the cast with a
    specific goal and no duplicates, developed plot fields and scene records, and a last scene with no next cause.
    A declared death contributes its scene to the CAST's expected appearance range, but the function does not invent
    scene-presence entries: the state contract reports any mismatch for the bounded Architect repair. Everything the
    Author and the audit read is rendered from the result once, and the parsers read the structure directly.
    """
    scenes = resolve_scenes(data)
    if len(scenes) != scene_count:
        raise RuntimeError(f"Story Architect returned {len(scenes)} scenes; exactly {scene_count} are required.")
    scenes[-1]["next_cause"] = "none"  # the last scene has no next scene, whatever the model wrote
    entity_registry, entity_warnings = normalize_entity_registry(data, scene_count)
    plan_entity_diagnostics = list(entity_warnings)
    if event_diagnostics is not None:
        event_diagnostics.extend(entity_warnings)
    records, gone = cast_records(data, scenes, scene_count)
    if dropped is not None:
        dropped.extend(gone)
    relationships_value = _clean(data.get("relationships"))
    if gone:
        prefix = "" if not relationships_value or relationships_value.casefold() == "none" else relationships_value + ". "
        relationships_value = prefix + "Named but never on screen: " + ", ".join(gone)

    fields: dict[str, str] = {}
    for label, key in PLOT_FIELD_LABELS:
        value = relationships_value if key == "relationships" else _clean(data.get(key))
        value = re.sub(r"\s+", " ", value or "none").strip()
        optional = label in {"RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS"}
        if optional and _NONE_LIKE_RE.match(value):
            value = "none"  # "None.", "N/A", "No named entities" all mean none
        words = 0 if optional and value.casefold() in {"none", "n/a", "-"} else len(re.findall(r"\b[\w'’-]+\b", value))
        minimum = blueprint_field_floor(label)
        if words < minimum and not (optional and value.casefold() == "none"):
            raise RuntimeError(f"Story Architect field {label} is underdeveloped ({words} words; minimum {minimum}).")
        fields[label] = value
    fields["SETUP_PAYOFF_MAP"] = setup_payoff_text(data)
    for label in ("SETUP_PAYOFF_MAP", "CONTINUITY_LEDGER"):
        if label == "CONTINUITY_LEDGER":
            fields[label] = derive_continuity_ledger(data, scenes)
        words = len(re.findall(r"\b[\w'’-]+\b", fields[label]))
        if words < blueprint_field_floor(label):
            raise RuntimeError(f"Story Architect field {label} is underdeveloped ({words} words; minimum {blueprint_field_floor(label)}).")

    cast: list[dict[str, Any]] = []
    names: list[str] = []
    for record in records:
        name = record["name"]
        title = _TITLE_PREFIX_RE.match(name)
        if title:
            # Deterministic repair of a formatting slip: the honorific moves from the name into the role.
            honorific = title.group(0).strip()
            original_name = name
            name = name[title.end():].strip()
            if not name:
                raise RuntimeError(f"CAST name {record['name']!r} is only a title; give a name.")
            # Keep the authored form as an alias, but deduplicate aliases by normalized
            # case-folded text so "dr. Lars Hagen" and "Dr. Lars Hagen" are one identity.
            normalized_aliases: list[str] = []
            seen_aliases: set[str] = set()
            for alias in record.get("aliases", []):
                alias_text = re.sub(r"\s+", " ", str(alias or "")).strip()
                alias_key = alias_text.casefold()
                if alias_text and alias_key not in seen_aliases:
                    normalized_aliases.append(alias_text)
                    seen_aliases.add(alias_key)
            original_key = re.sub(r"\s+", " ", original_name).strip().casefold()
            if original_key and original_key not in seen_aliases:
                normalized_aliases.append(original_name)
            record["aliases"] = normalized_aliases
            record["role"] = f"{record['role']}, addressed as {honorific}" if record["role"] else f"addressed as {honorific}"
            record["name"] = name
        if record["death"]:
            record["fate"] = f"dies in scene {record['death']}"  # the canonical spelling every later contract parses
        record["metadata"] = cast_metadata(record)
        # The Qwen-authored entity registry is stored with the canonical plan. Any conflict
        # between it and CAST has already been marked uncertain by normalize_entity_registry;
        # Python preserves both representations and never chooses a semantic type from names.
        if len(record["wants"]) < 3:
            raise RuntimeError(f"CAST entry {name!r} is missing a specific 'wants' goal.")
        key = re.sub(r"\s+", " ", name).casefold()
        if key in {n.casefold() for n in names}:
            raise RuntimeError(f"Story Architect CAST line contains duplicate name {name!r}.")
        names.append(name)
        cast.append(record)
    if not cast:
        raise RuntimeError("Story Architect CAST line must contain at least one named person.")

    # Do not synthesize scene presence from CAST fate. A death declaration without
    # a matching physical presence is a cross-record defect that the bounded
    # Architect patch must repair; silently inserting the name hides the defect.
    for record in cast:
        shown = [n for n, scene in enumerate(scenes, 1) if _name_is_present(", ".join(scene["on_screen_present"]), record)]
        if record["death"]:
            shown = sorted({n for n in shown if n <= record["death"]} | {record["death"]})
        if shown:
            record["scenes"] = shown
        record["metadata"] = cast_metadata(record)

    states = {number: scene_state(scene) for number, scene in enumerate(scenes, 1)}
    # Presence entries without a confident physical-character registration are not rejected by Python.
    # The canonical registry retains them and the Author/auditor can interpret them in narrative context.
    cast_surface_keys = {
        normalize_surface(surface)
        for record in cast for surface in (record["name"], *record.get("aliases", []))
        if normalize_surface(surface)
    }
    for number, scene in enumerate(scenes, 1):
        for field_name in ("entry_present", "on_screen_present", "exit_present"):
            for surface in (scene.get(field_name) or []):
                surface = _clean(surface)
                if not surface or surface.casefold() in {"none", "nobody", "no one", "empty"}:
                    continue
                registry_record = resolve_entity(surface, entity_registry)
                if normalize_surface(surface) not in cast_surface_keys and (
                    not registry_record or effective_entity_class(registry_record) != "physical_character"
                ):
                    diagnostic = (
                        f"ENTITY_PRESENCE_REVIEW: scene {number:02d} {field_name.upper()} contains {surface!r}; "
                        "not confirmed as a physical CAST identity; preserved without Python reclassification"
                    )
                    plan_entity_diagnostics.append(diagnostic)
                    if event_diagnostics is not None:
                        event_diagnostics.append(diagnostic)
    floor = blueprint_beat_floor(beat_min_words)
    for number, state in states.items():
        text = "; ".join(f"{key.upper()}={state[key.upper()]}" for key in SCENE_ORDER)
        words = len(re.findall(r"\b[\w'’-]+\b", text))
        if words < floor:
            raise RuntimeError(f"Story Architect scene {number:02d} beat has {words} words; expected at least {floor}.")

    declared_raw = re.sub(r"\s+", " ", str(data.get("protagonist") or "")).strip()
    # Canonicalize an honorific-only formatting variant to the same underlying CAST identity.
    declared = _TITLE_PREFIX_RE.sub("", declared_raw).strip().casefold()
    protagonist = ""
    if declared:
        # Exact name/alias first; then a unique token match ("Elena" -> "Elena Voss"). Never fatal:
        # an unresolved value leaves the protagonist empty and the continuity summary uses the first person present.
        tokens = set(re.findall(r"[\w'’-]+", declared))
        exact = [r["name"] for r in cast if declared in {r["name"].casefold(), *(a.casefold() for a in r["aliases"])}]
        loose = [
            r["name"] for r in cast
            if tokens and any(
                tokens <= set(re.findall(r"[\w'’-]+", label.casefold())) or set(re.findall(r"[\w'’-]+", label.casefold())) <= tokens
                for label in (r["name"], *r["aliases"])
            )
        ]
        protagonist = exact[0] if exact else (loose[0] if len(loose) == 1 else "")

    setup_payoff_map = []
    for index, item in enumerate(data.get("setup_payoff_map") or [], 1):
        if not isinstance(item, dict):
            raise RuntimeError(f"setup_payoff_map item {index} must be an object.")
        record = {
            "plant_scene": int(item.get("plant_scene", 0) or 0),
            "plant": _clean(item.get("plant")),
            "payoff_scene": int(item.get("payoff_scene", 0) or 0),
            "payoff": _clean(item.get("payoff")),
        }
        if not record["plant"] or not record["payoff"]:
            raise RuntimeError(f"setup_payoff_map item {index} has an empty plant or payoff.")
        if not (1 <= record["plant_scene"] < record["payoff_scene"] <= scene_count):
            raise RuntimeError(
                f"setup_payoff_map item {index} has invalid ordering "
                f"{record['plant_scene']} -> {record['payoff_scene']}."
            )
        setup_payoff_map.append(record)

    state_events = []
    allowed_event_kinds = {
        "object_custody", "object_condition", "knowledge_acquisition",
        "character_location", "character_fate", "system_status", "location_condition", "entity_state",
    }
    cast_canonical = {
        normalize_surface(alias): record["name"]
        for record in cast for alias in [record["name"], *record.get("aliases", [])]
    }
    seen_events = set()
    for index, item in enumerate(data.get("state_events") or [], 1):
        if not isinstance(item, dict):
            raise RuntimeError(f"state_events item {index} must be an object.")
        event = {
            "scene": int(item.get("scene", 0) or 0),
            "kind": _clean(item.get("kind")).casefold(),
            "entity": _clean(item.get("entity")),
            "actor": _clean(item.get("actor")),
            "from_state": _clean(item.get("from_state")),
            "to_state": _clean(item.get("to_state")),
            "cause": _clean(item.get("cause")),
        }
        declared_kind = _clean(item.get("declared_kind")).casefold()
        registry_record = resolve_entity(event["entity"], entity_registry)
        registry_class = effective_entity_class(registry_record)
        if registry_record:
            event["entity"] = str(registry_record.get("canonical_name", event["entity"]))
            if registry_class == "unresolved":
                diagnostic = (
                    f"ENTITY_EVENT_ENTITY_UNRESOLVED: scene {event['scene']:02d} state_events[{index - 1}].entity="
                    f"{event['entity']!r} kind={event['kind']!r}; entity and transition preserved for Qwen semantic classification"
                )
                plan_entity_diagnostics.append(diagnostic)
                if event_diagnostics is not None:
                    event_diagnostics.append(diagnostic)
        original_kind = event["kind"]
        if original_kind in {"character_fate", "character_location"}:
            if registry_class == "non_embodied_system":
                event["kind"] = "system_status"
                event["declared_kind"] = original_kind
                diagnostic = (
                    f"ENTITY_EVENT_NORMALIZED: scene {event['scene']:02d} {event['entity']!r} "
                    f"{original_kind} -> system_status from Qwen-confirmed entity registry"
                )
                plan_entity_diagnostics.append(diagnostic)
                if event_diagnostics is not None:
                    event_diagnostics.append(diagnostic)
            elif registry_class == "location" and original_kind == "character_location":
                event["kind"] = "location_condition"
                event["declared_kind"] = original_kind
            elif registry_class == "physical_character":
                canonical_character = cast_canonical.get(normalize_surface(event["entity"]))
                if canonical_character:
                    event["entity"] = canonical_character
                else:
                    event["kind"] = "entity_state"
                    event["declared_kind"] = original_kind
                    diagnostic = (
                        f"ENTITY_CAST_ALIGNMENT_UNCERTAIN: scene {event['scene']:02d} state_events[{index - 1}] "
                        f"entity={event['entity']!r} is Qwen-classified physical_character but is not in CAST; "
                        "event preserved as entity_state for semantic review"
                    )
                    plan_entity_diagnostics.append(diagnostic)
                    if event_diagnostics is not None:
                        event_diagnostics.append(diagnostic)
            elif registry_class == "non_present_person":
                # A person can have a fate or known-location transition without physically
                # appearing in the story. Keep the character event type, but never promote
                # this entity into the physical CAST.
                event["entity"] = str(registry_record.get("canonical_name", event["entity"]))
            else:
                event["kind"] = "entity_state"
                event["declared_kind"] = original_kind
                diagnostic = (
                    f"ENTITY_REFERENCE_UNRESOLVED: scene {event['scene']:02d} state_events[{index - 1}] "
                    f"entity={event['entity']!r} declared_kind={original_kind!r}; preserved as entity_state; "
                    "Python did not guess or reject the entity class"
                )
                plan_entity_diagnostics.append(diagnostic)
                if event_diagnostics is not None:
                    event_diagnostics.append(diagnostic)
        elif declared_kind:
            event["declared_kind"] = declared_kind
        if event["kind"] not in allowed_event_kinds:
            raise RuntimeError(f"state_events item {index} has unsupported kind {event['kind']!r}.")
        if not (1 <= event["scene"] <= scene_count) or not event["entity"] or not event["to_state"] or not event["cause"]:
            raise RuntimeError(f"state_events item {index} is missing a valid scene, entity, resulting state or cause.")
        if event["kind"] in {"character_fate", "system_status"} or str(event.get("declared_kind", "")).casefold() in {"character_fate", "system_status"}:
            anchored, method = anchor_lifecycle_cause(event["cause"], states[event["scene"]].get("EVENT", ""))
            if method and anchored != event["cause"]:
                diagnostic = (
                    f"STATE_EVENT_CAUSE_ANCHORED: scene {event['scene']:02d} state_events[{index - 1}] "
                    f"{event['kind']} for {event['entity']!r}: cause re-anchored to the exact same-scene EVENT quote "
                    f"({method}); original={event['cause']!r}; anchored={anchored!r}"
                )
                plan_entity_diagnostics.append(diagnostic)
                if event_diagnostics is not None:
                    event_diagnostics.append(diagnostic)
                event["cause"] = anchored
        actor_record = resolve_entity(event["actor"], entity_registry) if event["actor"] else None
        if actor_record:
            actor_surface = str(actor_record.get("canonical_name", event["actor"]))
            actor_class = effective_entity_class(actor_record)
            event["actor"] = (
                cast_canonical.get(normalize_surface(actor_surface), actor_surface)
                if actor_class == "physical_character" else actor_surface
            )
            if actor_class == "unresolved":
                diagnostic = (
                    f"ENTITY_ACTOR_UNRESOLVED: scene {event['scene']:02d} state_events[{index - 1}].actor="
                    f"{event['actor']!r}; attribution preserved verbatim for Qwen semantic classification"
                )
                plan_entity_diagnostics.append(diagnostic)
                if event_diagnostics is not None:
                    event_diagnostics.append(diagnostic)
        elif event["actor"]:
            diagnostic = (
                f"ENTITY_ACTOR_UNRESOLVED: scene {event['scene']:02d} state_events[{index - 1}].actor="
                f"{event['actor']!r}; attribution preserved verbatim"
            )
            plan_entity_diagnostics.append(diagnostic)
            if event_diagnostics is not None:
                event_diagnostics.append(diagnostic)
        for state_key in ("from_state", "to_state"):
            state_record = resolve_entity(event[state_key], entity_registry)
            if state_record:
                event[state_key] = str(state_record.get("canonical_name", event[state_key]))
        fingerprint = tuple(event.values())
        if fingerprint in seen_events:
            raise RuntimeError(f"state_events contains duplicate transition at item {index}.")
        seen_events.add(fingerprint)
        state_events.append(event)

    # Object custody is a chain: each declared transfer must start from the previous recorded holder.
    custody_by_object: dict[str, list[dict[str, Any]]] = {}
    for event in state_events:
        if event["kind"] == "object_custody":
            custody_by_object.setdefault(event["entity"].casefold(), []).append(event)
    for object_id, events in custody_by_object.items():
        events.sort(key=lambda event: event["scene"])
        previous_holder = ""
        for event in events:
            source_holder = event["from_state"].casefold()
            if previous_holder and source_holder and source_holder not in {"unknown", "initial", previous_holder}:
                raise RuntimeError(
                    f"Object custody chain for {object_id!r} breaks in scene {event['scene']}: "
                    f"expected holder {previous_holder!r}, got {event['from_state']!r}."
                )
            previous_holder = event["to_state"].casefold()

    return _assemble_plan(
        [{"name": r["name"], "aliases": list(r["aliases"]), "scenes": list(r["scenes"]), "fate": r["fate"], "metadata": r["metadata"]}
         for r in cast],
        fields, states, protagonist, setup_payoff_map, state_events, entity_registry, plan_entity_diagnostics,
    )


def _freeze(value: Any) -> Any:
    """Read-only deep copy: mappings become MappingProxyType, lists become tuples."""
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _assemble_plan(
    cast: list[dict[str, Any]], fields: dict[str, str], states: dict[int, dict[str, str]], protagonist: str = "",
    setup_payoff_map: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    state_events: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    entity_registry: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    entity_diagnostics: list[str] | tuple[str, ...] = (),
) -> StoryPlan:
    """Freeze the normalised plan: a read-only deep copy, so nothing can change it after validation."""
    return StoryPlan(
        plot_fields=_freeze(dict(fields)),
        cast=_freeze(list(cast)),
        scenes=MappingProxyType({number: SceneRecord(number, _freeze(dict(state))) for number, state in sorted(states.items())}),
        protagonist=protagonist,
        setup_payoff_map=_freeze(list(setup_payoff_map)),
        state_events=_freeze(list(state_events)),
        entity_registry=_freeze(list(entity_registry)),
        entity_diagnostics=tuple(str(item) for item in entity_diagnostics),
    )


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


def _unknown_named_surfaces(value: str, cast: list[dict[str, Any]]) -> list[str]:
    """Find capitalized person-like surfaces in a presence list not in the canonical roster."""
    known = [surface.casefold() for item in cast for surface in _name_surfaces(item["name"], item["aliases"])]
    # An honorific before a name is not a second person: "Dr. Elara Voss" is Elara Voss.
    value = re.sub(
        r"\b(?:Dr|Doctor|Mr|Mrs|Ms|Miss|Prof|Professor|Captain|Capt|Colonel|Col|Lieutenant|Lt|Major|Maj|Commander|Cmdr|Admiral|Adm|General|Gen|Sir|Lady|Sergeant|Sgt|Officer|Detective|Inspector|Reverend|Rev)\.?\s+(?=[A-Z])",
        "", str(value or ""),
    )
    candidates = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b", str(value or ""))
    out = []
    for candidate in candidates:
        normalized = candidate.casefold()
        if normalized in known or normalized in {"none", "no one", "nobody"}:
            continue
        # Ignore sentence-start/generic labels and names embedded within a known full name.
        if normalized.split()[0] in COMMON_SENTENCE_STARTERS:
            continue
        if any(normalized in full or full in normalized for full in known):
            continue
        out.append(candidate)
    return list(dict.fromkeys(out))


def _stemmed_content_tokens(value: str) -> set[str]:
    """Small conservative suffix normalizer for prose/plan anchor matching."""
    result = set()
    for token in content_tokens(value):
        word = token
        if len(word) > 5 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
            if len(word) > 2 and word[-1:] == word[-2:-1]:
                word = word[:-1]
        elif len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 4 and word.endswith("es"):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        result.add(word)
    return result


_PLOT_GENERIC_ANCHORS = {
    "scene", "plant", "payoff", "event", "story", "plot", "character", "person",
    "find", "finds", "found", "discover", "discovers", "discovered", "locate", "locates",
    "reveal", "reveals", "revealed", "show", "shows", "showed", "confirm", "confirms",
    "confirmed", "use", "uses", "used", "attempt", "attempts", "attempted", "make", "makes",
    "made", "must", "need", "needs", "needed", "because", "therefore", "warning", "warns",
    "warned", "link", "links", "linked", "death", "dies", "died", "true", "nature",
    "security", "protocol", "protocols", "contents", "access", "station", "vault", "room",
    "label", "labels", "labeled", "labelled", "formula", "formulas",
    "leav", "leave", "leaves", "left", "die", "dies", "died", "death", "retriev", "find",
    "discover", "inspect", "read", "measur", "test", "examin", "scan", "review", "check",
    "detect", "observ", "notic", "spot", "uncover", "handle", "pick", "take", "calibrat",
    "control", "archive", "archives", "laboratory", "laboratories", "lab", "arctic",
    "storm", "experiment", "instability", "unstable", "result", "results", "consequence",
}


_ANCHOR_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "his", "her", "its", "their", "them", "then",
    "into", "onto", "over", "under", "about", "after", "before", "while", "when", "than", "are", "was",
    "were", "been", "being", "has", "have", "had", "who", "whom", "which", "not", "but", "out", "off",
})
_ANCHOR_TRIM = " \t\r\n\"'\u201c\u201d\u2018\u2019.!?,:;\u2026"
LIFECYCLE_CAUSE_ANCHOR_MIN_COVERAGE = 0.6
LIFECYCLE_CAUSE_ANCHOR_MIN_MARGIN = 0.15
LIFECYCLE_CAUSE_MAX_CHARS = 180  # matches the Architect schema maxLength for state_events.cause


_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])"
    + "".join(rf"(?<!\b{abbr}\.)" for abbr in (
        "Dr", "Mr", "Mrs", "Ms", "Prof", "St", "Capt", "Col", "Lt", "Gen", "Sgt", "Mt", "Jr", "Sr", "Cmdr", "Maj",
    ))
    + r"\s+"
)


def split_event_sentences(text: str) -> list[str]:
    """Sentence split that does not break after honorifics ("Dr. Hale"); every piece is a literal slice of ``text``."""
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(str(text or "")) if part.strip()]


def _anchor_tokens(text: str) -> set[str]:
    """Content-word stems (5-char prefixes) used only to locate WHICH sentence a paraphrased cause points at."""
    tokens: set[str] = set()
    for word in re.findall(r"[a-z0-9]+", str(text or "").casefold()):
        if len(word) >= 3 and word not in _ANCHOR_STOPWORDS:
            tokens.add(word[:5])
    return tokens


def anchor_lifecycle_cause(cause: str, event_text: str) -> tuple[str, str]:
    """Re-anchor a character_fate/system_status ``cause`` to a literal quote of the same scene's EVENT.

    The Architect contract requires ``cause`` to be an exact contiguous substring of the assigned scene's
    EVENT. Small models routinely emit the right idea with a trailing period, different case or a light
    paraphrase ("Elena escapes ... with Thorne." vs EVENT "Elena and Thorne escape ..."). That is a
    quote-pointer defect, not a story defect, so it is repaired here without a model call:

    1. punctuation/case/whitespace-only difference -> use the EVENT's own text for that span;
    2. light paraphrase -> use the single EVENT sentence that clearly covers the cause's content words.

    Nothing is invented: the returned text is always a literal slice of ``event_text``. If the cause points
    at another scene's content (low overlap with this EVENT) or is ambiguous, it is returned unchanged and
    the hard STATE_EVENT_CAUSE_ALIGNMENT finding stays in force. Whether the quote truly depicts the
    transition remains the Qwen semantic audit's job.

    Returns (cause, method) where method is "" when nothing changed.
    """
    cause = str(cause or "").strip()
    event_text = str(event_text or "").strip()
    if not cause or not event_text or cause in event_text:
        return cause, ""
    core = cause.strip(_ANCHOR_TRIM)
    words = core.split()
    if len(words) >= 3:
        pattern = r"\s+".join(re.escape(part) for part in words)
        match = re.search(pattern, event_text, re.IGNORECASE)
        if match and len(match.group(0)) <= LIFECYCLE_CAUSE_MAX_CHARS:
            return match.group(0), "punctuation_or_case"
    cause_tokens = _anchor_tokens(cause)
    if len(cause_tokens) < 3:
        return cause, ""
    sentences = split_event_sentences(event_text)
    scored = sorted(
        ((len(cause_tokens & _anchor_tokens(s)) / len(cause_tokens), index) for index, s in enumerate(sentences)),
        reverse=True,
    )
    if not scored or scored[0][0] < LIFECYCLE_CAUSE_ANCHOR_MIN_COVERAGE:
        return cause, ""
    if len(scored) > 1 and scored[0][0] - scored[1][0] < LIFECYCLE_CAUSE_ANCHOR_MIN_MARGIN:
        return cause, ""
    best = sentences[scored[0][1]]
    if best not in event_text or len(best) > LIFECYCLE_CAUSE_MAX_CHARS:
        return cause, ""
    return best, "sentence_overlap"


def validate_blueprint_state_contract(blueprint: StoryPlan, expected_scenes: int = 12) -> list[str]:
    """Check the plan's structured state: topology, cast roster, fates, presence, setup/payoff references.

    Only facts that can be read directly from the typed plan are checked. Whether prose or an EVENT sentence
    "shows" a move, a plant or a payoff is judged by the Qwen semantic audit, never by wording rules here.
    """
    fields, beats, cast_line = _fields_and_beats(blueprint)
    required_fields = {
        "LOGLINE", "PROTAGONIST_GOAL", "OPPOSITION", "PRESSURE", "STORY_ENGINE", "REVERSAL",
        "CLIMAX_CHOICE", "RESOLUTION", "RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS",
        "SETUP_PAYOFF_MAP", "CONTINUITY_LEDGER",
    }
    errors: list[str] = []
    missing = sorted(name for name in required_fields if not fields.get(name))
    if missing:
        errors.append("missing structured plot/continuity fields: " + ", ".join(missing))
    if not cast_line:
        errors.append("missing canonical CAST line")
    if set(beats) != set(range(1, expected_scenes + 1)):
        errors.append(f"expected exactly {expected_scenes} scene-state beats")
        return errors

    cast = parse_cast(blueprint)
    if not cast:
        errors.append("CAST contains no named core people")

    payoff_pairs = list(getattr(blueprint, "setup_payoff_map", ()) or ())
    if not payoff_pairs:
        errors.append("SETUP_PAYOFF_MAP must contain at least one typed plant/payoff pair")
    for pair in payoff_pairs:
        plant_scene = int(pair.get("plant_scene", 0) or 0)
        payoff_scene = int(pair.get("payoff_scene", 0) or 0)
        plant_detail = str(pair.get("plant", "") or "")
        payoff_detail = str(pair.get("payoff", "") or "")
        if not plant_detail.strip() or not payoff_detail.strip():
            errors.append("SETUP_PAYOFF_MAP plant and payoff details must both be concrete")
        if not (1 <= plant_scene < payoff_scene <= expected_scenes):
            errors.append(
                f"SETUP_PAYOFF_MAP has invalid ordering/range: plant scene {plant_scene:02d}, payoff scene {payoff_scene:02d}"
            )
            continue

    # Typed sparse state ledger: deterministic checks enforce references and monotonic custody;
    # semantic realization in prose is checked separately by the Qwen evidence auditor.
    allowed_state_kinds = {
        "object_custody", "object_condition", "knowledge_acquisition",
        "character_location", "character_fate", "system_status", "location_condition", "entity_state",
    }
    previous_custody: dict[str, tuple[int, str]] = {}
    state_events = list(getattr(blueprint, "state_events", ()) or ())
    for event_index, event in enumerate(state_events):
        kind = str(event.get("kind", "")).casefold()
        scene_number = int(event.get("scene", 0) or 0)
        entity = str(event.get("entity", "") or "").strip()
        if kind not in allowed_state_kinds or not (1 <= scene_number <= expected_scenes) or not entity:
            errors.append(f"STATE_EVENT_INVALID: invalid kind, scene or entity in {dict(event)!r}")
            continue
        # Character/system lifecycle evidence is a hard same-scene contract. The Architect
        # prompt already requires a literal EVENT quote; enforce it here so a fate ledger
        # cannot pass merely because its scene number and terminal state happen to align.
        # This is deliberately limited to lifecycle kinds; other sparse ledger domains keep
        # their existing semantic-review policy.
        if kind in {"character_fate", "system_status"} or str(event.get("declared_kind", "")).casefold() in {"character_fate", "system_status"}:
            cause = str(event.get("cause", "") or "").strip()
            scene_event = parse_scene_state(beats[scene_number]).get("EVENT", "") if scene_number in beats else ""
            if cause and cause not in scene_event:
                other_scenes = [
                    number for number, beat in beats.items()
                    if number != scene_number and cause in parse_scene_state(beat).get("EVENT", "")
                ]
                relocation = (
                    "; exact cause text appears in scene(s) [" + ", ".join(f"{n:02d}" for n in other_scenes) + "]"
                    if other_scenes else ""
                )
                errors.append(
                    f"STATE_EVENT_CAUSE_ALIGNMENT: state_events[{event_index}] {kind} for {entity!r} "
                    f"cause is not an exact contiguous substring of EVENT in scene {scene_number:02d}{relocation}"
                )
        if kind == "object_custody":
            key = entity.casefold()
            from_state = str(event.get("from_state", "") or "").strip().casefold()
            to_state = str(event.get("to_state", "") or "").strip().casefold()
            prior = previous_custody.get(key)
            if prior and from_state not in {"", "unknown", "initial", prior[1]}:
                errors.append(
                    f"OBJECT_CUSTODY_INVALID: {entity!r} in scene {scene_number} starts with {from_state!r}; "
                    f"previous holder after scene {prior[0]} was {prior[1]!r}"
                )
            previous_custody[key] = (scene_number, to_state)

    cast_names = [c["name"].casefold() for c in cast]
    if len(cast_names) != len(set(cast_names)):
        errors.append("CAST contains duplicate canonical character identities")
    for item in cast:
        if not item["scenes"]:
            errors.append(f"CAST character {item['name']!r} has no planned on-screen scenes")
        if any(scene < 1 or scene > expected_scenes for scene in item["scenes"]):
            errors.append(f"CAST character {item['name']!r} has an out-of-range on-screen scene")
        if len(item["scenes"]) != len(set(item["scenes"])):
            errors.append(f"CAST character {item['name']!r} repeats an on-screen scene")
        if item["fate"].casefold() != "unspecified":
            fate = item["fate"].casefold()
            if fate not in {"survives", "alive"} and not re.fullmatch(r"dies in scene\s+\d{1,2}", fate):
                errors.append(f"CAST character {item['name']!r} has unsupported fate metadata {item['fate']!r}")
            if fate.startswith("dies"):
                death_scene = int(re.search(r"\d+", fate).group(0)) if re.search(r"\d+", fate) else None
                if death_scene is None or death_scene not in item["scenes"]:
                    errors.append(f"CAST character {item['name']!r} death scene must be included in on-screen scenes")
                elif any(scene > death_scene for scene in item["scenes"]):
                    errors.append(f"CAST character {item['name']!r} has physical appearances after their planned death")

    # Terminal character fate is a cross-record contract: CAST, the typed fate event,
    # and the scene presence snapshot must describe the same transition. The auditor
    # judges whether EVENT prose truly depicts the death; Python checks only that the
    # structured records agree and that the declared death scene is physically present.
    cast_by_surface = {
        surface.casefold(): item
        for item in cast
        for surface in _name_surfaces(item["name"], item.get("aliases", []))
    }
    terminal_fates: dict[str, list[int]] = {}
    unresolved_fates: dict[str, list[int]] = {}
    for event in getattr(blueprint, "state_events", ()) or ():
        kind = str(event.get("kind", "")).casefold()
        target = str(event.get("entity", "") or "").strip()
        state = re.sub(r"[^a-z]+", " ", str(event.get("to_state", "") or "").casefold()).strip()
        is_terminal = state in {"dead", "deceased", "killed", "dies", "destroyed", "terminated", "non functional"}
        if kind == "character_fate" and is_terminal:
            canonical = cast_by_surface.get(target.casefold())
            if canonical is None:
                # A Qwen-confirmed character fate with a non-roster identity is a semantic/roster
                # reconciliation issue. Preserve it as a diagnostic rather than letting Python
                # invent or discard a character.
                unresolved_fates.setdefault(target.casefold(), []).append(int(event.get("scene", 0) or 0))
                continue
            terminal_fates.setdefault(canonical["name"].casefold(), []).append(int(event.get("scene", 0) or 0))
        elif kind == "entity_state" and str(event.get("declared_kind", "")).casefold() == "character_fate" and is_terminal:
            # The registry or its evidence was uncertain. Keep the event and do not convert that
            # uncertainty into a fatal CAST mismatch; the Qwen semantic audit can adjudicate it.
            canonical = cast_by_surface.get(target.casefold())
            if canonical is not None:
                unresolved_fates.setdefault(canonical["name"].casefold(), []).append(int(event.get("scene", 0) or 0))
            else:
                unresolved_fates.setdefault(target.casefold(), []).append(int(event.get("scene", 0) or 0))
    for item in cast:
        fate = item["fate"].casefold()
        key = item["name"].casefold()
        event_scenes = terminal_fates.get(key, [])
        uncertain_scenes = unresolved_fates.get(key, [])
        if fate.startswith("dies in scene"):
            death_match = re.search(r"\d+", fate)
            death_scene = int(death_match.group(0)) if death_match else 0
            if len(event_scenes) != 1 or event_scenes[0] != death_scene:
                if not uncertain_scenes:
                    errors.append(
                        f"CHARACTER_FATE_ALIGNMENT: CAST death scene {death_scene:02d} for {item['name']!r} "
                        f"does not match exactly one terminal character_fate event; event scenes={event_scenes}"
                    )
        elif event_scenes and not uncertain_scenes:
            errors.append(
                f"CHARACTER_FATE_ALIGNMENT: CAST says {item['name']!r} survives but a terminal "
                f"character_fate event marks them dead in scene(s) {event_scenes}"
            )

    for number in range(1, expected_scenes + 1):
        state = parse_scene_state(beats[number])
        missing_state = [k for k in SCENE_STATE_KEYS if not state.get(k)]
        if missing_state:
            errors.append(f"scene {number:02d} missing state fields: {', '.join(missing_state)}")
            continue
        if len(word_tokens(state["EVENT"])) < 6:
            errors.append(f"scene {number:02d} event is too thin to dramatize")
        normalized_cause = re.sub(r"[\W_]+", " ", state["NEXT_CAUSE"].casefold()).strip()
        if number < expected_scenes and normalized_cause in {
            "none", "n a", "na", "resolved", "complete", "no next cause", "no next scene", "-",
        }:
            errors.append(f"scene {number:02d} has no NEXT_CAUSE handoff")
        if number == expected_scenes and state["NEXT_CAUSE"].casefold() not in {"none", "resolved", "complete", "n/a"}:
            errors.append("scene 12 NEXT_CAUSE must be none/resolved; the final beat must not promise another episode")

        # Do not reject capitalized/unknown surfaces using Python name heuristics. The Qwen-authored
        # registry retains all such references; unresolved ones are diagnostics for the semantic audit.
        for item in cast:
            on_screen = _name_is_present(state["ON_SCREEN_PRESENT"], item)
            at_entry = _name_is_present(state["ENTRY_PRESENT"], item)
            at_exit = _name_is_present(state["EXIT_PRESENT"], item)
            if (at_entry or at_exit) and not on_screen:
                errors.append(
                    f"scene {number:02d} boundary presence for {item['name']!r} is missing from ON_SCREEN_PRESENT"
                )
            if number in item["scenes"] and not on_screen:
                errors.append(f"scene {number:02d} CAST appearance for {item['name']!r} is absent from ON_SCREEN_PRESENT")
            if on_screen and number not in item["scenes"]:
                errors.append(
                    f"scene {number:02d} ON_SCREEN_PRESENT includes {item['name']!r}, but the CAST on-screen scene list omits it"
                )
            # CAST fate is the single authoritative death declaration: a character who dies in scene N may not
            # remain in that scene's EXIT_PRESENT. Whether the EVENT or prose shows the death is a semantic judgement.
            death_match = re.fullmatch(r"dies in scene\s+(\d+)", item["fate"].casefold())
            if death_match and int(death_match.group(1)) == number and at_exit:
                errors.append(
                    f"scene {number:02d} CAST fate says {item['name']!r} dies here but EXIT_PRESENT still includes them"
                )

    return list(dict.fromkeys(errors))


def audit_story_against_blueprint(
    story: str,
    blueprint: StoryPlan,
    source_story: str = "",
    expected_scenes: int = 12,
) -> list[str]:
    """Roster facts only: every planned character is named in each scene the plan lists them.

    Invented people, relationships, setups and payoffs, travel, arrivals and whether a scene realizes its planned
    event are meaning judgements, made by the Qwen semantic audit against exact evidence, not by wording rules.
    """
    cast = parse_cast(blueprint)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", str(story or "")) if p.strip()]
    if len(paragraphs) != expected_scenes:
        return [f"story/blueprint audit expected {expected_scenes} paragraphs, found {len(paragraphs)}"]
    errors: list[str] = []

    for item in cast:
        if not item["scenes"]:
            errors.append(f"CAST character {item['name']!r} has no planned on-screen scenes")
            continue
        surfaces = _name_surfaces(item["name"], item["aliases"])
        for scene_number in item["scenes"]:
            if not 1 <= scene_number <= len(paragraphs):
                errors.append(f"CAST character {item['name']!r} has out-of-range appearance scene {scene_number}")
                continue
            if not any(re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", paragraphs[scene_number - 1], re.I) for surface in surfaces):
                errors.append(f"planned character {item['name']!r} is missing from physical scene {scene_number:02d}")

    return list(dict.fromkeys(errors))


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
