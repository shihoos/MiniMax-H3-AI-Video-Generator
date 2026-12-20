"""Deterministic story, entity, continuity and cinematic coverage contracts.

The contracts validate explicit planning metadata and high-confidence prose facts. They
intentionally fail closed on identity, scene-state and dialogue-integrity violations,
without pretending that lexical checks can replace human judgement of dramatic quality.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from planner.text_ops import collapse_ws, find_scene_markers, is_none_like, normalize_word_space, split_char_runs, split_paragraphs
from planner.legacy.story_blueprint_schema import (
    APPEARANCE_CONTEXTS,
    CAST_EMBODIMENTS,
    FATE_STATUSES,
    PLOT_FIELD_LABELS,
    SCENE_ORDER,
    cast_metadata,
    cast_records,
    derive_continuity_ledger,
    format_blueprint,
    resolve_scenes,
    scene_state,
    setup_payoff_text,
    resolve_cast_member,
    STORY_PLAN_SCHEMA_VERSION,
    _clean,
)
from planner.legacy.story_blueprint_schema import (
    normalize_entity_registry, effective_entity_class, normalize_surface,
    SOURCE_FACT_CATEGORIES, SOURCE_FACT_CERTAINTIES,
)
from planner.legacy.story_models import (
    CanonicalStoryPlanModel, CharacterId, EntityId, SetupPayoffId, StateEventId,
    canonical_plan_from_story_plan,
)
from planner.legacy.findings import FindingCode, FindingSeverity, coerce_finding_code



SCENE_STATE_KEYS = (
    "PURPOSE", "ENTRY_LOCATION", "ENTRY_PRESENT", "ON_SCREEN_PRESENT",
    "EVENT", "EXIT_LOCATION", "EXIT_PRESENT", "NEXT_CAUSE",
)

# Pre-ledger-lite plans carried per-scene knowledge/object snapshots. They are never validated, but they must
# still delimit the neighbouring fields so old plan text is not absorbed into ON_SCREEN_PRESENT and friends.



# Printed in the diagnostic artifacts so the code version that ran is unambiguous.
CONTRACTS_REVISION = "2026-12-18.1.0"

# Findings are typed contract results rather than lexical marker matches. A structural
# finding is fatal; an advisory finding is recorded for review. Plain-string findings from
# older callers remain fatal so no existing safety check is silently downgraded.
class ContractFinding(str):
    """A contract message carrying typed routing metadata.

    ``hard`` decides whether the finding blocks; ``code`` names the defect family;
    ``scenes`` and ``fields`` carry the exact targets so repair scope and patch
    batching never re-parse prose with substring marker lists.
    """

    hard: bool
    code: str
    scenes: tuple[int, ...]
    fields: tuple[str, ...]
    characters: tuple[str, ...]
    event_ids: tuple[str, ...]
    pair_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]

    def __new__(
        cls,
        message: str,
        *,
        hard: bool = True,
        code: str = "",
        scenes: tuple[int, ...] | list[int] | None = None,
        fields: tuple[str, ...] | list[str] | None = None,
        characters: tuple[str, ...] | list[str] | None = None,
        event_ids: tuple[str, ...] | list[str] | None = None,
        pair_ids: tuple[str, ...] | list[str] | None = None,
        entity_ids: tuple[str, ...] | list[str] | None = None,
    ):
        obj = super().__new__(cls, str(message))
        obj.hard = bool(hard)
        obj.code = coerce_finding_code(str(code or ""))
        obj.severity = FindingSeverity.ERROR if obj.hard else FindingSeverity.WARNING
        obj.stage = "story_contract"
        obj.repairable = bool(obj.hard)
        obj.repair_scope = ()
        cleaned_scenes: list[int] = []
        for value in scenes or ():
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if number > 0 and number not in cleaned_scenes:
                cleaned_scenes.append(number)
        obj.scenes = tuple(sorted(cleaned_scenes))
        obj.fields = tuple(str(item) for item in (fields or ()) if str(item or "").strip())
        cleaned_chars: list[str] = []
        for value in characters or ():
            text = str(value or "").strip()
            if text and text not in cleaned_chars:
                cleaned_chars.append(text)
        obj.characters = tuple(cleaned_chars)
        obj.event_ids = tuple(str(item).strip() for item in (event_ids or ()) if str(item or "").strip())
        obj.pair_ids = tuple(str(item).strip() for item in (pair_ids or ()) if str(item or "").strip())
        obj.entity_ids = tuple(str(item).strip() for item in (entity_ids or ()) if str(item or "").strip())
        obj.repair_scope = tuple(obj.fields)
        if not hasattr(obj, "severity"):
            obj.severity = FindingSeverity.ERROR if obj.hard else FindingSeverity.WARNING
        return obj


def structural_finding(
    message: str,
    *,
    code: str = "",
    scenes: tuple[int, ...] | list[int] | None = None,
    fields: tuple[str, ...] | list[str] | None = None,
    characters: tuple[str, ...] | list[str] | None = None,
    event_ids: tuple[str, ...] | list[str] | None = None,
    pair_ids: tuple[str, ...] | list[str] | None = None,
    entity_ids: tuple[str, ...] | list[str] | None = None,
) -> ContractFinding:
    return ContractFinding(message, hard=True, code=code, scenes=scenes, fields=fields, characters=characters,
                           event_ids=event_ids, pair_ids=pair_ids, entity_ids=entity_ids)


def advisory_finding(
    message: str,
    *,
    code: str = "",
    scenes: tuple[int, ...] | list[int] | None = None,
    fields: tuple[str, ...] | list[str] | None = None,
    characters: tuple[str, ...] | list[str] | None = None,
    event_ids: tuple[str, ...] | list[str] | None = None,
    pair_ids: tuple[str, ...] | list[str] | None = None,
    entity_ids: tuple[str, ...] | list[str] | None = None,
) -> ContractFinding:
    return ContractFinding(message, hard=False, code=code, scenes=scenes, fields=fields, characters=characters,
                           event_ids=event_ids, pair_ids=pair_ids, entity_ids=entity_ids)


def split_contract_findings(findings: list[str], *_args, **_kwargs) -> tuple[list[str], list[str]]:
    """Return (fatal, warnings) using each finding's typed category, not substring matching."""
    fatal: list[str] = []
    soft: list[str] = []
    for item in findings:
        hard = bool(getattr(item, "hard", True))
        (fatal if hard else soft).append(item)
    return fatal, soft











@dataclass(frozen=True, slots=True, eq=False, init=False)
class SceneRecord:
    """One scene's canonical typed state.

    Presence fields are stored as typed ``CharacterId`` tuples. ``state`` is a
    read-only compatibility adapter that renders the legacy comma-joined wire
    form for old checkpoints, prompts and serialization.
    """
    number: int
    purpose: str
    entry_location: str
    entry_present_ids: tuple[CharacterId, ...]
    on_screen_character_ids: tuple[CharacterId, ...]
    event: str
    exit_location: str
    exit_present_ids: tuple[CharacterId, ...]
    next_cause: str
    _extra_state: Mapping[str, str]

    @staticmethod
    def _coerce_ids(value: Any) -> tuple[CharacterId, ...]:
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            parts = [str(item).strip() for item in value]
        else:
            raw = str(value).strip()
            if not raw or raw.casefold() == "none":
                return ()
            parts = [part.strip() for part in raw.split(",")]
        return tuple(
            CharacterId(part)
            for part in parts
            if part and part.casefold() != "none"
        )

    def __init__(
        self,
        number: int,
        state: Mapping[str, Any] | None = None,
        *,
        purpose: str = "",
        entry_location: str = "",
        entry_present_ids: Any = (),
        on_screen_character_ids: Any = (),
        event: str = "",
        exit_location: str = "",
        exit_present_ids: Any = (),
        next_cause: str = "",
        extra_state: Mapping[str, str] | None = None,
    ) -> None:
        if state is not None:
            normalized = {
                str(key).upper(): value for key, value in dict(state).items()
            }
            known = {
                "PURPOSE", "ENTRY_LOCATION", "ENTRY_PRESENT", "ON_SCREEN_PRESENT",
                "EVENT", "EXIT_LOCATION", "EXIT_PRESENT", "NEXT_CAUSE",
            }
            extras = {
                key: str(value)
                for key, value in normalized.items()
                if key not in known and value is not None
            }
            values = {
                "number": int(number),
                "purpose": str(normalized.get("PURPOSE", "") or ""),
                "entry_location": str(normalized.get("ENTRY_LOCATION", "") or ""),
                "entry_present_ids": self._coerce_ids(normalized.get("ENTRY_PRESENT")),
                "on_screen_character_ids": self._coerce_ids(normalized.get("ON_SCREEN_PRESENT")),
                "event": str(normalized.get("EVENT", "") or ""),
                "exit_location": str(normalized.get("EXIT_LOCATION", "") or ""),
                "exit_present_ids": self._coerce_ids(normalized.get("EXIT_PRESENT")),
                "next_cause": str(normalized.get("NEXT_CAUSE", "") or ""),
                "_extra_state": MappingProxyType(dict(extras)),
            }
        else:
            values = {
                "number": int(number),
                "purpose": str(purpose or ""),
                "entry_location": str(entry_location or ""),
                "entry_present_ids": self._coerce_ids(entry_present_ids),
                "on_screen_character_ids": self._coerce_ids(on_screen_character_ids),
                "event": str(event or ""),
                "exit_location": str(exit_location or ""),
                "exit_present_ids": self._coerce_ids(exit_present_ids),
                "next_cause": str(next_cause or ""),
                "_extra_state": MappingProxyType(dict(extra_state or {})),
            }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def state(self) -> Mapping[str, str]:
        """Read-only wire-format adapter for checkpoints, prompts and legacy callers."""
        rendered = {
            "PURPOSE": self.purpose,
            "ENTRY_LOCATION": self.entry_location,
            "ENTRY_PRESENT": ", ".join(self.entry_present_ids) or "none",
            "ON_SCREEN_PRESENT": ", ".join(self.on_screen_character_ids) or "none",
            "EVENT": self.event,
            "EXIT_LOCATION": self.exit_location,
            "EXIT_PRESENT": ", ".join(self.exit_present_ids) or "none",
            "NEXT_CAUSE": self.next_cause,
        }
        for key, value in self._extra_state.items():
            rendered.setdefault(key, value)
        return MappingProxyType(rendered)

    @property
    def text(self) -> str:
        """The one-line rendering of this scene (word counts and the audit's plan vocabulary read it)."""
        state = self.state
        return "; ".join(f"{key.upper()}={state[key.upper()]}" for key in SCENE_ORDER if key.upper() in state)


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
    source_fact_ledger: tuple[Mapping[str, Any], ...] = ()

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
            "source_fact_ledger": _thaw(self.source_fact_ledger),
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
            [dict(item) for item in (payload.get("source_fact_ledger", ()) or ())],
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
            [dict(item) for item in self.source_fact_ledger],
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
            [dict(e) for e in self.cast],
            dict(self.plot_fields), states, self.protagonist,
            [dict(item) for item in self.setup_payoff_map],
            [dict(item) for item in self.state_events],
            [dict(item) for item in self.entity_registry],
            list(self.entity_diagnostics),
            [dict(item) for item in self.source_fact_ledger],
        )


    def derived_on_screen_scenes(self) -> dict[str, list[int]]:
        """Mechanical reverse index of Qwen-authored scene presence.

        Derived from canonical scene ``on_screen_character_ids``; no identity or
        presence decision is inferred here.
        """
        result: dict[str, list[int]] = {
            str(entry.get("character_id", "") or ""): []
            for entry in self.cast
            if str(entry.get("character_id", "") or "").strip()
        }
        for number in sorted(self.scenes):
            for cid in dict.fromkeys(self.scenes[number].on_screen_character_ids):
                result.setdefault(str(cid), []).append(int(number))
        return result

    def canonical_model(self) -> CanonicalStoryPlanModel:
        return canonical_plan_from_story_plan(self)


def _require_plan(plan: Any) -> StoryPlan:
    if not isinstance(plan, StoryPlan):
        raise TypeError(f"a canonical StoryPlan is required, not {type(plan).__name__}")
    return plan


def _fields_and_beats(plan: StoryPlan) -> tuple[dict[str, str], dict[int, SceneRecord], str]:
    plan = _require_plan(plan)
    return dict(plan.plot_fields), dict(plan.scenes), plan.cast_line


def parse_scene_state(record: SceneRecord) -> dict[str, str]:
    """A scene's canonical state as a plain dict.

    Presence values contain the Qwen-authored character_ids exactly as resolved by ``resolve_scenes``:
    Python inherits entry state from the previous exit state but never infers or unions presence.
    """
    if not isinstance(record, SceneRecord):
        raise TypeError(f"a canonical SceneRecord is required, not {type(record).__name__}")
    return dict(record.state)


def parse_scene_state_typed(record: SceneRecord) -> dict[str, Any]:
    """Typed view: character IDs are tuples and legacy comma/``none`` keys are omitted."""
    if not isinstance(record, SceneRecord):
        raise TypeError(f"a canonical SceneRecord is required, not {type(record).__name__}")
    return {
        "PURPOSE": record.purpose,
        "EVENT": record.event,
        "ENTRY_LOCATION": record.entry_location,
        "EXIT_LOCATION": record.exit_location,
        "NEXT_CAUSE": record.next_cause,
        "ENTRY_PRESENT_IDS": record.entry_present_ids,
        "ON_SCREEN_CHARACTER_IDS": record.on_screen_character_ids,
        "EXIT_PRESENT_IDS": record.exit_present_ids,
    }


def parse_cast(plan: StoryPlan) -> list[dict[str, Any]]:
    """The Qwen-authored cast records of the plan, including typed identity and lifecycle fields."""
    return [
        {
            **dict(item),
            "aliases": list(item.get("aliases", ()) or ()),
            "scenes": list(item.get("scenes", ()) or ()),
            "on_screen_scenes": list(item.get("on_screen_scenes", ()) or ()),
            "authored_on_screen_scenes": list(item.get("authored_on_screen_scenes", ()) or ()),
            "appearances": [dict(entry) for entry in (item.get("appearances", ()) or ()) if isinstance(entry, Mapping)],
        }
        for item in _require_plan(plan).cast
    ]




def expected_event_kind_for_class(kind: str, registry_class: str, linked_cast: bool) -> str:
    """Return a conflicting expected kind for Qwen-authored event/class pairs, or "".

    Python never rewrites Qwen's event kind. This helper only identifies cross-field
    inconsistencies so the validator can report them for bounded Architect repair.
    """
    value = str(kind or "").strip().casefold()
    cls = str(registry_class or "").strip().casefold()
    if value not in {"character_fate", "character_location"}:
        return ""
    if cls in {"", "unresolved", "non_present_person"}:
        return ""
    if cls == "physical_character":
        return "" if linked_cast else "entity_state"
    if cls == "non_embodied_system":
        return "system_status"
    if cls == "location":
        return "location_condition" if value == "character_location" else "entity_state"
    return "entity_state"


def build_plan(
    data: dict, scene_count: int, beat_min_words: int, dropped: list[str] | None = None,
    event_diagnostics: list[str] | None = None,
) -> StoryPlan:
    """Normalise the Qwen-authored JSON into the canonical plan without semantic inference.

    Scene-level physical presence is authoritative. CAST ``on_screen_scenes`` and
    physical ``appearances`` are mechanically derived from those scene IDs; the original
    Qwen-authored reverse list is retained only for migration diagnostics. Fate status and
    non-physical appearance contexts remain Qwen-authored. Cross-record contradictions are
    reported by ``validate_blueprint_state_contract`` for bounded repair; this function
    never infers character identity, scene membership or fate from names or prose.
    """
    scenes = resolve_scenes(data)
    if len(scenes) != scene_count:
        raise RuntimeError(f"Story Architect returned {len(scenes)} scenes; exactly {scene_count} are required.")
    scenes[-1]["next_cause"] = "none"
    entity_registry, entity_warnings = normalize_entity_registry(data, scene_count)
    plan_entity_diagnostics = list(entity_warnings)
    if event_diagnostics is not None:
        event_diagnostics.extend(entity_warnings)
    if dropped is not None:
        dropped.extend([])
    records, _gone = cast_records(data, scenes, scene_count)
    relationships_value = _clean(data.get("relationships"))
    fields: dict[str, str] = {}
    for label, key in PLOT_FIELD_LABELS:
        value = relationships_value if key == "relationships" else _clean(data.get(key))
        value = collapse_ws(value or "none")
        optional = label in {"RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS"}
        if optional and is_none_like(value):
            value = "none"
        fields[label] = value
    fields["SETUP_PAYOFF_MAP"] = setup_payoff_text(data) or "none"
    fields["CONTINUITY_LEDGER"] = derive_continuity_ledger(data, scenes)

    cast: list[dict[str, Any]] = []
    for record in records:
        record = dict(record)
        record["metadata"] = cast_metadata(record)
        cast.append(record)

    states = {number: scene_state(scene) for number, scene in enumerate(scenes, 1)}
    # Scene-level on_screen_character_ids is the authoritative physical-presence
    # source. Keep the authored CAST reverse list for migration diagnostics only,
    # and derive the canonical reverse index mechanically.
    derived_on_screen: dict[str, list[int]] = {
        str(record.get("character_id", "") or "").strip(): []
        for record in cast
        if str(record.get("character_id", "") or "").strip()
    }
    for number in sorted(states):
        for cid in _state_id_tokens(states[number].get("ON_SCREEN_PRESENT", "")):
            derived_on_screen.setdefault(str(cid), []).append(int(number))
    for record in cast:
        cid = str(record.get("character_id", "") or "").strip()
        authored = [
            int(value) for value in (record.get("on_screen_scenes", ()) or ())
            if isinstance(value, int) and not isinstance(value, bool)
        ]
        record["authored_on_screen_scenes"] = authored
        canonical_scenes = sorted(derived_on_screen.get(cid, []))
        record["on_screen_scenes"] = canonical_scenes
        record["scenes"] = canonical_scenes
        # Physical appearance contexts are another representation of scene-level
        # presence; derive them from the canonical scenes too. Non-physical
        # contexts (flashback/recording/hologram/memory/remote_voice) remain
        # Qwen-authored and are preserved.
        existing_appearances = [
            dict(entry) for entry in (record.get("appearances", ()) or ())
            if isinstance(entry, Mapping)
        ]
        non_physical = [
            entry for entry in existing_appearances
            if str(entry.get("context", "") or "").strip().casefold() != "physical"
        ]
        physical = [
            {"scene": number, "context": "physical"} for number in canonical_scenes
        ]
        record["appearances"] = physical + sorted(
            non_physical, key=lambda entry: (int(entry.get("scene", 0) or 0), str(entry.get("context", "")))
        )
        record["metadata"] = cast_metadata(record)
    declared_raw = _clean(data.get("protagonist"))
    declared_member = resolve_cast_member(data, declared_raw) if declared_raw else None
    protagonist = str(declared_member.get("name", "") or "") if declared_member else ""
    if declared_raw and not protagonist and cast:
        plan_entity_diagnostics.append(
            f"PROTAGONIST_UNRESOLVED: {declared_raw!r} does not exactly match a Qwen character_id, name or explicit alias; no identity was guessed."
        )

    setup_payoff_map = []
    for index, item in enumerate(data.get("setup_payoff_map") or [], 1):
        if not isinstance(item, dict):
            raise RuntimeError(f"setup_payoff_map item {index} must be an object.")
        pair_id = _clean(item.get("pair_id"))
        record = {
            "pair_id": pair_id,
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
    seen_events = set()
    # Stable references only: missing state-event entity_id/actor_id must never be
    # reconstructed from display names, aliases, CAST surfaces or registry surface keys.
    registry_by_stable_id = {
        normalize_surface(record.get("entity_id")): record
        for record in entity_registry
        if isinstance(record, Mapping) and str(record.get("entity_id", "") or "").strip()
    }
    cast_by_stable_id = {
        normalize_surface(record.get("character_id")): record
        for record in cast
        if isinstance(record, Mapping) and str(record.get("character_id", "") or "").strip()
    }
    for index, item in enumerate(data.get("state_events") or [], 1):
        if not isinstance(item, dict):
            raise RuntimeError(f"state_events item {index} must be an object.")
        event = {
            "state_event_id": _clean(item.get("state_event_id")),
            "scene": int(item.get("scene", 0) or 0),
            "kind": _clean(item.get("kind")).casefold(),
            "entity": _clean(item.get("entity")),
            "entity_id": _clean(item.get("entity_id")),
            "actor": _clean(item.get("actor")),
            "actor_id": _clean(item.get("actor_id")),
            "from_state": _clean(item.get("from_state")),
            "to_state": _clean(item.get("to_state")),
            "cause": _clean(item.get("cause")),
        }
        declared_kind = _clean(item.get("declared_kind")).casefold()
        # Identity resolution uses only explicit stable IDs. Display strings are preserved
        # verbatim so the structural validator can reject any ID/display mismatch.
        entity_key = normalize_surface(event["entity_id"])
        registry_record = registry_by_stable_id.get(entity_key) if entity_key else None
        cast_entity_record = cast_by_stable_id.get(entity_key) if entity_key else None
        if registry_record is not None:
            registry_class = effective_entity_class(registry_record)
        else:
            registry_class = "unresolved"
        if registry_class == "unresolved" and event["entity"]:
            diagnostic = (
                f"ENTITY_EVENT_ENTITY_UNRESOLVED: scene {event['scene']:02d} state_events[{index - 1}].entity="
                f"{event['entity']!r} kind={event['kind']!r}; entity and transition preserved for Qwen semantic classification"
            )
            plan_entity_diagnostics.append(diagnostic)
            if event_diagnostics is not None:
                event_diagnostics.append(diagnostic)
        original_kind = event["kind"]
        linked_character = (
            str(registry_record.get("character_id", "") or "").strip()
            if isinstance(registry_record, Mapping) else ""
        )
        linked_cast = bool(linked_character and linked_character in cast_by_stable_id)
        expected_kind = expected_event_kind_for_class(original_kind, registry_class, linked_cast)
        if expected_kind:
            diagnostic = (
                f"STATE_EVENT_KIND_CLASS_CONFLICT: scene {event['scene']:02d} state_events[{index - 1}] "
                f"kind={original_kind!r} entity={event['entity']!r} registry_class={registry_class!r}; "
                f"expected {expected_kind!r}; Qwen kind preserved for bounded Architect repair"
            )
            plan_entity_diagnostics.append(diagnostic)
            if event_diagnostics is not None:
                event_diagnostics.append(diagnostic)
        scene_event_ref = _clean(item.get("scene_event_id"))
        if scene_event_ref:
            event["scene_event_id"] = scene_event_ref
        if declared_kind:
            event["declared_kind"] = declared_kind
        if not event["kind"]:
            raise RuntimeError(f"state_events item {index} has no kind.")
        if not (1 <= event["scene"] <= scene_count) or not event["entity"] or not event["to_state"] or not event["cause"]:
            raise RuntimeError(f"state_events item {index} is missing a valid scene, entity, resulting state or cause.")
        actor_key = normalize_surface(event["actor_id"]) if event["actor_id"] else ""
        actor_registry_record = registry_by_stable_id.get(actor_key) if actor_key else None
        actor_cast_record = cast_by_stable_id.get(actor_key) if actor_key else None
        if actor_registry_record is not None:
            actor_class = effective_entity_class(actor_registry_record)
            if actor_class == "unresolved":
                diagnostic = (
                    f"ENTITY_ACTOR_UNRESOLVED: scene {event['scene']:02d} state_events[{index - 1}].actor="
                    f"{event['actor']!r}; attribution preserved verbatim for Qwen semantic classification"
                )
                plan_entity_diagnostics.append(diagnostic)
                if event_diagnostics is not None:
                    event_diagnostics.append(diagnostic)
        elif actor_cast_record is not None:
            pass
        elif event["actor"]:
            diagnostic = (
                f"ENTITY_ACTOR_UNRESOLVED: scene {event['scene']:02d} state_events[{index - 1}].actor="
                f"{event['actor']!r}; attribution preserved verbatim"
            )
            plan_entity_diagnostics.append(diagnostic)
            if event_diagnostics is not None:
                event_diagnostics.append(diagnostic)
        # Preserve Qwen's exact from_state/to_state wording; Python never rewrites
        # transition values through alias/name resolution.
        fingerprint = tuple(event.values())
        if fingerprint in seen_events:
            raise RuntimeError(f"state_events contains duplicate transition at item {index}.")
        seen_events.add(fingerprint)
        state_events.append(event)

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

    raw_ledger = data.get("source_fact_ledger")
    if raw_ledger is None:
        source_fact_ledger: list[dict[str, Any]] = []
    elif not isinstance(raw_ledger, list):
        source_fact_ledger = [{"_malformed_ledger_type": type(raw_ledger).__name__}]
    else:
        source_fact_ledger = []
        for index, item in enumerate(raw_ledger):
            if not isinstance(item, dict):
                source_fact_ledger.append({"_malformed_fact_index": str(index)})
                continue
            source_fact_ledger.append({
                "fact_id": str(item.get("fact_id", "") or "").strip(),
                "category": str(item.get("category", "") or "").strip().casefold(),
                "certainty": str(item.get("certainty", "") or "").strip().casefold(),
                "statement": str(item.get("statement", "") or "").strip(),
                "evidence_quote": str(item.get("evidence_quote", "") or "").strip(),
                "character_ids": [str(v).strip() for v in (item.get("character_ids", ()) or ()) if str(v).strip()],
                "entity_ids": [str(v).strip() for v in (item.get("entity_ids", ()) or ()) if str(v).strip()],
            })

    return _assemble_plan(
        [{
            **r,
            "aliases": list(r.get("aliases", ()) or ()),
            "scenes": list(r.get("scenes", ()) or ()),
            "on_screen_scenes": list(r.get("on_screen_scenes", ()) or ()),
            "appearances": [dict(item) for item in (r.get("appearances", ()) or ())],
        } for r in cast],
        fields, states, protagonist, setup_payoff_map, state_events, entity_registry, plan_entity_diagnostics,
        source_fact_ledger,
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
    source_fact_ledger: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> StoryPlan:
    """Freeze the normalised plan: a read-only deep copy, so nothing can change it after validation."""
    return StoryPlan(
        plot_fields=_freeze(dict(fields)),
        cast=_freeze(list(cast)),
        scenes=MappingProxyType({
            number: SceneRecord(
                number,
                purpose=str(state.get("PURPOSE", "") or ""),
                entry_location=str(state.get("ENTRY_LOCATION", "") or ""),
                entry_present_ids=state.get("ENTRY_PRESENT", ()),
                on_screen_character_ids=state.get("ON_SCREEN_PRESENT", ()),
                event=str(state.get("EVENT", "") or ""),
                exit_location=str(state.get("EXIT_LOCATION", "") or ""),
                exit_present_ids=state.get("EXIT_PRESENT", ()),
                next_cause=str(state.get("NEXT_CAUSE", "") or ""),
                extra_state={
                    str(key): str(value) for key, value in state.items()
                    if str(key) not in {"PURPOSE", "ENTRY_LOCATION", "ENTRY_PRESENT", "ON_SCREEN_PRESENT", "EVENT", "EXIT_LOCATION", "EXIT_PRESENT", "NEXT_CAUSE"}
                },
            )
            for number, state in sorted(states.items())
        }),
        protagonist=protagonist,
        setup_payoff_map=_freeze(list(setup_payoff_map)),
        state_events=_freeze(list(state_events)),
        entity_registry=_freeze(list(entity_registry)),
        entity_diagnostics=tuple(str(item) for item in entity_diagnostics),
        source_fact_ledger=_freeze(list(source_fact_ledger)),
    )


def validate_source_fact_ledger(blueprint: StoryPlan, source_story: str = "") -> list[str]:
    """Validate the Qwen-authored Expand source-fact ledger structurally.

    Python checks fact shape, stable IDs, source-evidence grounding and CAST/registry
    references only. It never authors, rewrites or infers source facts.
    """
    plan = _require_plan(blueprint)
    findings: list[ContractFinding] = []
    seen_codes: set[tuple[str, str]] = set()

    def add(message: str, *, fields_: tuple[str, ...] = (), characters: tuple[str, ...] = (), entity_ids: tuple[str, ...] = (), code: str = "source_fact_ledger") -> None:
        key = (code, message)
        if key in seen_codes:
            return
        seen_codes.add(key)
        findings.append(structural_finding(message, code=code, fields=fields_, characters=characters, entity_ids=entity_ids))

    ledger = list(plan.source_fact_ledger or ())
    if not ledger:
        add(
            "Expand mode requires a non-empty Qwen-authored source_fact_ledger with stable fact_id, category, certainty (fixed/optional/ambiguous), statement and exact source evidence_quote.",
            fields_=("source_fact_ledger",),
        )
        return findings
    cast_ids = {
        normalize_surface(item.get("character_id")): str(item.get("character_id", "") or "").strip()
        for item in parse_cast(plan)
        if str(item.get("character_id", "") or "").strip()
    }
    entity_ids = {
        normalize_surface(item.get("entity_id")): str(item.get("entity_id", "") or "").strip()
        for item in plan.entity_registry
        if isinstance(item, Mapping) and str(item.get("entity_id", "") or "").strip()
    }
    source_norm = collapse_ws(source_story).casefold()
    seen_fact_ids: set[str] = set()
    fixed_count = 0
    for index, raw_fact in enumerate(ledger, 1):
        if not isinstance(raw_fact, Mapping):
            add(f"source_fact_ledger item {index} must be an object.", fields_=("source_fact_ledger",))
            continue
        if "_malformed_ledger_type" in raw_fact or "_malformed_fact_index" in raw_fact:
            add(f"source_fact_ledger item {index} is malformed and cannot be validated.", fields_=("source_fact_ledger",))
            continue
        fact_id = str(raw_fact.get("fact_id", "") or "").strip()
        category = str(raw_fact.get("category", "") or "").strip().casefold()
        certainty = str(raw_fact.get("certainty", "") or "").strip().casefold()
        statement = str(raw_fact.get("statement", "") or "").strip()
        evidence_quote = str(raw_fact.get("evidence_quote", "") or "").strip()
        fact_character_ids = [str(value).strip() for value in (raw_fact.get("character_ids", ()) or ()) if str(value).strip()]
        fact_entity_ids = [str(value).strip() for value in (raw_fact.get("entity_ids", ()) or ()) if str(value).strip()]
        fields_for_fact = (f"source_fact_ledger[{fact_id or index}].fact_id",)
        if not fact_id:
            add(f"source_fact_ledger item {index} is missing a stable fact_id.", fields_=("source_fact_ledger",))
        elif normalize_surface(fact_id) in seen_fact_ids:
            add(f"source_fact_ledger repeats fact_id {fact_id!r}.", fields_=fields_for_fact)
        else:
            seen_fact_ids.add(normalize_surface(fact_id))
        if category not in SOURCE_FACT_CATEGORIES:
            add(
                f"source_fact_ledger fact {fact_id or index} has invalid category {category!r}; expected one of {sorted(SOURCE_FACT_CATEGORIES)}.",
                fields_=fields_for_fact,
            )
        if certainty not in SOURCE_FACT_CERTAINTIES:
            add(
                f"source_fact_ledger fact {fact_id or index} has invalid certainty {certainty!r}; expected one of {sorted(SOURCE_FACT_CERTAINTIES)}.",
                fields_=fields_for_fact,
            )
        elif certainty == "fixed":
            fixed_count += 1
        if not statement:
            add(f"source_fact_ledger fact {fact_id or index} has an empty statement.", fields_=fields_for_fact)
        if not evidence_quote:
            add(f"source_fact_ledger fact {fact_id or index} has empty source evidence_quote.", fields_=fields_for_fact)
        elif source_norm and collapse_ws(evidence_quote).casefold() not in source_norm:
            add(
                f"source_fact_ledger fact {fact_id or index} evidence_quote is not an exact excerpt from the supplied source story.",
                fields_=fields_for_fact,
            )
        for character_id in fact_character_ids:
            if normalize_surface(character_id) not in cast_ids:
                add(
                    f"source_fact_ledger fact {fact_id or index} references unknown CAST character_id {character_id!r}.",
                    characters=(character_id,),
                    fields_=fields_for_fact,
                )
        for entity_id in fact_entity_ids:
            if normalize_surface(entity_id) not in entity_ids:
                add(
                    f"source_fact_ledger fact {fact_id or index} references unknown registry entity_id {entity_id!r}.",
                    entity_ids=(entity_id,),
                    fields_=fields_for_fact,
                )
    if fixed_count < 1:
        add(
            "source_fact_ledger must distinguish fixed source facts from optional/ambiguous details; no fact is marked certainty=fixed.",
            fields_=("source_fact_ledger",),
        )
    return findings


def _state_id_tokens(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").split(",") if part.strip() and part.strip().casefold() != "none"]


def _cast_identity_keys(item: Mapping[str, Any]) -> set[str]:
    return {
        normalize_surface(surface)
        for surface in [item.get("character_id"), item.get("name"), *(item.get("aliases", ()) or ())]
        if normalize_surface(surface)
    }


def validate_blueprint_state_contract(blueprint: StoryPlan, expected_scenes: int = 12) -> list[str]:
    """Validate Qwen-authored IDs, presence, fate and cross-record references structurally.

    Python never infers identity from name parts, aliases not authored by Qwen, or prose.
    """
    fields, beats, cast_line = _fields_and_beats(blueprint)
    findings: list[ContractFinding] = []
    seen: set[tuple[str, str]] = set()

    def add(message: str, code: str, *, scenes: tuple[int, ...] | list[int] = (), fields_: tuple[str, ...] | list[str] = (), characters: tuple[str, ...] | list[str] = (), event_ids: tuple[str, ...] | list[str] = (), pair_ids: tuple[str, ...] | list[str] = (), entity_ids: tuple[str, ...] | list[str] = (), hard: bool = True) -> None:
        key = (code, message)
        if key in seen:
            return
        seen.add(key)
        factory = structural_finding if hard else advisory_finding
        findings.append(factory(message, code=code, scenes=scenes, fields=fields_, characters=characters,
                                event_ids=event_ids, pair_ids=pair_ids, entity_ids=entity_ids))

    required_fields = {
        "LOGLINE", "PROTAGONIST_GOAL", "OPPOSITION", "PRESSURE", "STORY_ENGINE", "REVERSAL",
        "CLIMAX_CHOICE", "RESOLUTION", "RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS",
        "SETUP_PAYOFF_MAP", "CONTINUITY_LEDGER",
    }
    missing = sorted(name for name in required_fields if not fields.get(name))
    if missing:
        add("missing structured plot/continuity fields: " + ", ".join(missing), "missing_plot_fields", fields_=missing)
    if not cast_line:
        add("missing canonical CAST line", "cast_line")
    if set(beats) != set(range(1, expected_scenes + 1)):
        add(f"expected exactly {expected_scenes} scene-state beats", "scene_topology")
        return findings

    cast = parse_cast(blueprint)
    # --- CAST identity and typed lifecycle records -----------------------------------------
    # Qwen owns cast membership and count; an empty cast is valid when the story has no characters.
    id_seen: dict[str, str] = {}
    name_seen: dict[str, str] = {}
    # One global exact namespace: IDs, canonical names and aliases may not collide across identities.
    surface_owners: dict[str, set[str]] = {}
    surface_owner_names: dict[str, set[str]] = {}
    surface_owner_ids: dict[str, set[str]] = {}
    def register_surface(surface: str, identity: str, display: str, owner_id: str = "") -> None:
        key = normalize_surface(surface)
        if key:
            surface_owners.setdefault(key, set()).add(identity)
            surface_owner_names.setdefault(key, set()).add(display)
            surface_owner_ids.setdefault(key, set()).add(owner_id or display)
    for item in cast:
        cid = str(item.get("character_id", "") or "").strip()
        name = str(item.get("name", "") or "").strip()
        identity = normalize_surface(cid) or normalize_surface(name) or f"missing_{len(cast)}"
        if not cid:
            add(f"CAST character {name!r} has no Qwen-authored character_id", "cast_identity", characters=(name,))
        elif normalize_surface(cid) in id_seen:
            add(f"CAST contains duplicate character_id {cid!r}", "cast_duplicate", characters=(cid,))
        else:
            id_seen[normalize_surface(cid)] = name
        if not name:
            add(f"CAST character {cid!r} has no canonical name", "cast_identity", characters=(cid,))
        elif normalize_surface(name) in name_seen:
            add(f"CAST contains duplicate canonical name {name!r}", "cast_duplicate", characters=(cid,))
        else:
            name_seen[normalize_surface(name)] = cid
        register_surface(cid, identity, name or cid, cid or name)
        register_surface(name, identity, name or cid, cid or name)
        aliases = [str(a).strip() for a in (item.get("aliases", ()) or ()) if str(a).strip()]
        alias_keys: set[str] = set()
        for alias in aliases:
            key = normalize_surface(alias)
            if key == normalize_surface(name) or key == normalize_surface(cid):
                add(f"CAST alias {alias!r} for {name!r} duplicates its own identity", "cast_duplicate", characters=(cid,))
            elif key in alias_keys:
                add(f"CAST repeats alias {alias!r} for {name!r}", "cast_duplicate", characters=(cid,))
            else:
                register_surface(alias, identity, name or cid, cid or name)
            alias_keys.add(key)
    for key, owners in surface_owners.items():
        if len(owners) > 1:
            names = sorted(surface_owner_names.get(key, set()))
            add(
                f"CAST identity surface {key!r} is ambiguous across {len(owners)} characters: {', '.join(names)}",
                "cast_duplicate", characters=tuple(sorted(surface_owner_ids.get(key, set()) or names)),
            )

    for item in cast:
        cid = str(item.get("character_id", "") or "").strip()
        name = str(item.get("name", "") or "").strip()
        kind = str(item.get("kind", "") or "").strip()
        embodiment = str(item.get("embodiment", "") or "").strip().casefold()
        if not kind:
            add(f"CAST character {name!r} has no entity kind", "cast_identity", characters=(cid,))
        if embodiment not in CAST_EMBODIMENTS:
            add(f"CAST character {name!r} has invalid embodiment {embodiment!r}", "cast_identity", characters=(cid,), fields_=("embodiment",))
        fate_status = str(item.get("fate_status", "") or "").strip().casefold()
        if fate_status not in FATE_STATUSES:
            add(f"CAST character {name!r} has invalid fate_status {fate_status!r}", "character_fate", characters=(cid,), fields_=("fate_status",))
        death_scene = item.get("death_scene")
        if isinstance(death_scene, bool) or (death_scene is not None and not isinstance(death_scene, int)):
            add(f"CAST character {name!r} death_scene must be an integer or null", "character_fate", characters=(cid,), fields_=("death_scene",))
            death_scene = None
        if death_scene is not None and not (1 <= death_scene <= expected_scenes):
            add(f"CAST character {name!r} has out-of-range death_scene {death_scene!r}", "character_fate", scenes=(death_scene,), characters=(cid,), fields_=("death_scene",))
        if embodiment == "non_embodied" and fate_status == "dead":
            add(
                f"CAST character {name!r} is non_embodied and cannot have fate_status 'dead'; use terminated/destroyed",
                "character_fate", characters=(cid,), fields_=("fate_status", "embodiment"),
            )
        if fate_status in {"dead", "terminated", "destroyed"}:
            if not isinstance(death_scene, int):
                add(f"CAST character {name!r} fate_status={fate_status!r} requires a typed death_scene", "character_fate", characters=(cid,), fields_=("death_scene",))
        elif isinstance(death_scene, int):
            add(f"CAST character {name!r} fate_status={fate_status!r} must have death_scene=null", "character_fate", characters=(cid,), fields_=("death_scene",))

        on_screen_scenes = list(item.get("on_screen_scenes", ()) or item.get("scenes", ()) or ())
        if not on_screen_scenes:
            add(f"CAST character {name!r} has no planned on-screen scenes", "cast_no_scenes", characters=(cid,), hard=False)
        if any(not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= expected_scenes for v in on_screen_scenes):
            add(f"CAST character {name!r} has an out-of-range on-screen scene", "cast_presence", characters=(cid,), fields_=("on_screen_scenes",))
        if len(on_screen_scenes) != len(set(on_screen_scenes)):
            add(f"CAST character {name!r} repeats an on-screen scene", "cast_presence", characters=(cid,), fields_=("on_screen_scenes",))

        appearances = list(item.get("appearances", ()) or ())
        physical_scenes: list[int] = []
        for entry in appearances:
            if not isinstance(entry, Mapping):
                add(f"CAST character {name!r} has a malformed appearances entry", "appearance_context", characters=(cid,), fields_=("appearances",))
                continue
            scene_no = entry.get("scene")
            context = str(entry.get("context", "") or "").strip().casefold()
            if isinstance(scene_no, bool) or not isinstance(scene_no, int) or not 1 <= scene_no <= expected_scenes:
                add(f"CAST character {name!r} appearance scene {scene_no!r} is out of range", "appearance_context", characters=(cid,), fields_=("appearances",))
                continue
            if context not in APPEARANCE_CONTEXTS:
                add(f"CAST character {name!r} appearance scene {scene_no:02d} has invalid context {context!r}", "appearance_context", scenes=(scene_no,), characters=(cid,), fields_=("appearances",))
                continue
            if context == "physical":
                if scene_no in physical_scenes:
                    add(f"CAST character {name!r} repeats physical appearance in scene {scene_no:02d}", "appearance_context", scenes=(scene_no,), characters=(cid,), fields_=("appearances",))
                physical_scenes.append(scene_no)
        if sorted(physical_scenes) != sorted(v for v in on_screen_scenes if isinstance(v, int) and not isinstance(v, bool)):
            add(
                f"CAST character {name!r} on_screen_scenes {sorted(on_screen_scenes)!r} does not match its physical appearance contexts {sorted(physical_scenes)!r}",
                "appearance_context", characters=(cid,), fields_=("appearances", "on_screen_scenes"),
            )
        if isinstance(death_scene, int):
            for entry in appearances:
                if isinstance(entry, Mapping) and entry.get("scene") == death_scene and str(entry.get("context", "")).casefold() == "physical":
                    pass
            for scene_no in physical_scenes:
                if scene_no > death_scene:
                    add(
                        f"scene {scene_no:02d} CAST character {name!r}: physical appearance after declared death scene {death_scene:02d}",
                        "character_fate", scenes=(scene_no,), characters=(cid,), fields_=("appearances", "on_screen_scenes"),
                    )

    # --- Typed setup/payoff map -------------------------------------------------------------
    payoff_pairs = list(getattr(blueprint, "setup_payoff_map", ()) or ())
    seen_pair_ids: set[str] = set()
    for pair in payoff_pairs:
        pair_id = str(pair.get("pair_id", "") or "").strip()
        plant_scene = int(pair.get("plant_scene", 0) or 0)
        payoff_scene = int(pair.get("payoff_scene", 0) or 0)
        pair_ids = (pair_id,) if pair_id else ()
        if not pair_id:
            add("SETUP_PAYOFF_MAP pair is missing its stable pair_id", "setup_payoff_map", scenes=(plant_scene, payoff_scene))
        elif normalize_surface(pair_id) in seen_pair_ids:
            add(f"SETUP_PAYOFF_MAP contains duplicate pair_id {pair_id!r}", "setup_payoff_map", scenes=(plant_scene, payoff_scene), pair_ids=pair_ids)
        else:
            seen_pair_ids.add(normalize_surface(pair_id))
        plant_detail = str(pair.get("plant", "") or "")
        payoff_detail = str(pair.get("payoff", "") or "")
        if not plant_detail.strip() or not payoff_detail.strip():
            add("SETUP_PAYOFF_MAP plant and payoff details must both be concrete", "setup_payoff_map", scenes=(plant_scene, payoff_scene), pair_ids=pair_ids)
        if not (1 <= plant_scene < payoff_scene <= expected_scenes):
            add(
                f"SETUP_PAYOFF_MAP has invalid ordering/range: plant scene {plant_scene:02d}, payoff scene {payoff_scene:02d}",
                "setup_payoff_map", scenes=(plant_scene, payoff_scene), pair_ids=pair_ids,
            )

    # --- State events and object custody ----------------------------------------------------
    previous_custody: dict[str, tuple[int, str]] = {}
    state_events = list(getattr(blueprint, "state_events", ()) or ())
    seen_event_ids: set[str] = set()
    registry_by_id_ref = {
        str(record.get("entity_id", "") or "").strip(): record
        for record in (getattr(blueprint, "entity_registry", ()) or [])
        if isinstance(record, Mapping) and str(record.get("entity_id", "") or "").strip()
    }
    cast_by_id_ref = {
        str(member.get("character_id", "") or "").strip(): member
        for member in cast
        if isinstance(member, Mapping) and str(member.get("character_id", "") or "").strip()
    }
    def _stable_ref_matches(ref: str, display: str) -> bool:
        key = normalize_surface(display)
        if not key:
            return True
        if ref in cast_by_id_ref:
            member = cast_by_id_ref[ref]
            surfaces = [member.get("character_id"), member.get("name"), *(member.get("aliases", []) or [])]
        elif ref in registry_by_id_ref:
            record = registry_by_id_ref[ref]
            surfaces = [record.get("entity_id"), record.get("canonical_name"), *(record.get("aliases", []) or [])]
        else:
            return True
        return key in {normalize_surface(surface) for surface in surfaces if normalize_surface(surface)}
    for event_index, event in enumerate(state_events):
        event_id = str(event.get("state_event_id", "") or "").strip()
        if not event_id:
            add(f"STATE_EVENT_INVALID: state_events[{event_index}] is missing its stable state_event_id", "state_event")
        elif normalize_surface(event_id) in seen_event_ids:
            add(f"STATE_EVENT_INVALID: duplicate state_event_id {event_id!r}", "state_event")
        else:
            seen_event_ids.add(normalize_surface(event_id))
        kind = str(event.get("kind", "")).casefold()
        scene_number = int(event.get("scene", 0) or 0)
        entity = str(event.get("entity", "") or "").strip()
        if not kind or not (1 <= scene_number <= expected_scenes) or not entity:
            add(f"STATE_EVENT_INVALID: invalid kind, scene or entity in {dict(event)!r}", "state_event", scenes=(scene_number,), event_ids=(event_id,) if event_id else ())
            continue
        # Stable state-event references: entity_id must be an entity_registry entity_id;
        # actor_id may be a CAST character_id or entity_registry entity_id. CAST IDs are
        # never accepted in the registry-only entity_id field. Python never guesses from names.
        registry_ids_for_ref = {
            str(record.get("entity_id", "") or "").strip()
            for record in (getattr(blueprint, "entity_registry", ()) or [])
            if isinstance(record, Mapping) and str(record.get("entity_id", "") or "").strip()
        }
        cast_ids_for_ref = {
            str(member.get("character_id", "") or "").strip()
            for member in cast
            if isinstance(member, Mapping) and str(member.get("character_id", "") or "").strip()
        }
        entity_ref = str(event.get("entity_id", "") or "").strip()
        actor_ref = str(event.get("actor_id", "") or "").strip()
        event_refs = (event_id,) if event_id else ()
        scene_event_ref = str(event.get("scene_event_id", "") or "").strip()
        if scene_event_ref:
            expected_scene_event_id = f"scene_{int(scene_number):02d}_event"
            if scene_event_ref != expected_scene_event_id:
                add(
                    f"STATE_EVENT_INVALID: state_events[{event_index}] scene_event_id {scene_event_ref!r} must reference {expected_scene_event_id!r} for scene {scene_number:02d}",
                    "state_event", scenes=(scene_number,), event_ids=event_refs, fields_=("scene_event_id",),
                )
        if not entity_ref:
            add(
                f"STATE_EVENT_INVALID: state_events[{event_index}] is missing its stable entity_id",
                "state_event", scenes=(scene_number,), event_ids=event_refs, fields_=("entity_id",),
            )
        elif entity_ref not in registry_ids_for_ref:
            cast_hint = " (CAST character_id is not a valid registry entity_id)" if entity_ref in cast_ids_for_ref else ""
            add(
                f"STATE_EVENT_INVALID: state_events[{event_index}] entity_id {entity_ref!r} is absent from the entity registry{cast_hint}",
                "state_event", scenes=(scene_number,), event_ids=event_refs, entity_ids=(entity_ref,),
                fields_=("entity_id", "entity"),
            )
        registry_record_for_event = registry_by_id_ref.get(entity_ref) if entity_ref else None
        registry_class_for_event = effective_entity_class(registry_record_for_event)
        linked_cast_for_event = bool(
            registry_record_for_event
            and str(registry_record_for_event.get("character_id", "") or "").strip() in cast_by_id_ref
        )
        expected_kind = expected_event_kind_for_class(kind, registry_class_for_event, linked_cast_for_event)
        if expected_kind:
            add(
                f"STATE_EVENT_KIND_CLASS_CONFLICT: state_events[{event_index}] kind {kind!r} for entity_id "
                f"{entity_ref!r} conflicts with registry class {registry_class_for_event!r}; expected {expected_kind!r}",
                "state_event", scenes=(scene_number,), event_ids=event_refs,
                entity_ids=(entity_ref,) if entity_ref else (), fields_=("kind",),
            )
        actor_name = str(event.get("actor", "") or "").strip()
        if "actor_id" not in event or (actor_name and not actor_ref):
            add(
                f"STATE_EVENT_INVALID: state_events[{event_index}] is missing its stable actor_id",
                "state_event", scenes=(scene_number,), event_ids=event_refs, fields_=("actor_id",),
            )
        elif actor_ref and actor_ref not in registry_ids_for_ref and actor_ref not in cast_ids_for_ref:
            add(
                f"STATE_EVENT_INVALID: state_events[{event_index}] actor_id {actor_ref!r} is absent from CAST and the entity registry",
                "state_event", scenes=(scene_number,), event_ids=event_refs, entity_ids=(actor_ref,),
                fields_=("actor_id", "actor"),
            )
        if entity_ref and not _stable_ref_matches(entity_ref, entity):
            add(
                f"STATE_EVENT_INVALID: state_events[{event_index}] entity_id {entity_ref!r} does not match display entity {entity!r}",
                "state_event", scenes=(scene_number,), event_ids=event_refs, entity_ids=(entity_ref,), fields_=("entity_id", "entity"),
            )
        actor_display = str(event.get("actor", "") or "").strip()
        if actor_ref and actor_display and not _stable_ref_matches(actor_ref, actor_display):
            add(
                f"STATE_EVENT_INVALID: state_events[{event_index}] actor_id {actor_ref!r} does not match display actor {actor_display!r}",
                "state_event", scenes=(scene_number,), event_ids=event_refs, entity_ids=(actor_ref,), fields_=("actor_id", "actor"),
            )
        from_state_value = str(event.get("from_state", "") or "").strip()
        to_state_value = str(event.get("to_state", "") or "").strip()
        if from_state_value and to_state_value and normalize_surface(from_state_value) == normalize_surface(to_state_value):
            add(
                f"STATE_EVENT_INVALID: state_events[{event_index}] {kind} for {entity!r} has identical "
                f"from_state and to_state {from_state_value!r}",
                "state_event", scenes=(scene_number,), event_ids=(event_id,) if event_id else (),
                fields_=("from_state", "to_state"),
            )
        cause = str(event.get("cause", "") or "").strip()
        scene_event = parse_scene_state(beats[scene_number]).get("EVENT", "") if scene_number in beats else ""
        declared_kind = str(event.get("declared_kind", "") or "").casefold()
        if kind in {"character_fate", "system_status"} or declared_kind in {"character_fate", "system_status"}:
            if not cause or cause not in scene_event:
                other_scenes = [
                    number for number, beat in beats.items()
                    if number != scene_number and cause and cause in parse_scene_state(beat).get("EVENT", "")
                ]
                relocation = (
                    "; exact cause text appears in scene(s) [" + ", ".join(f"{n:02d}" for n in other_scenes) + "]"
                    if other_scenes else ""
                )
                add(
                    f"STATE_EVENT_CAUSE_ALIGNMENT: state_events[{event_index}] {kind} for {entity!r} "
                    f"cause is not an exact contiguous substring of EVENT in scene {scene_number:02d}{relocation}",
                    "state_event", scenes=(scene_number, *other_scenes),
                    event_ids=(event_id,) if event_id else (),
                    fields_=("cause",),
                )
        if kind == "object_custody":
            key = (entity_ref or entity).casefold()
            from_state = str(event.get("from_state", "") or "").strip().casefold()
            to_state = str(event.get("to_state", "") or "").strip().casefold()
            prior = previous_custody.get(key)
            if prior and from_state not in {"", "unknown", "initial", prior[1]}:
                add(
                    f"OBJECT_CUSTODY_INVALID: {entity!r} in scene {scene_number} starts with {from_state!r}; "
                    f"previous holder after scene {prior[0]} was {prior[1]!r}",
                    "object_custody", scenes=(prior[0], scene_number),
                    event_ids=(event_id,) if event_id else (),
                )
            previous_custody[key] = (scene_number, to_state)

    # --- Entity registry stable IDs and global surface namespace ---------------------------
    registry = list(getattr(blueprint, "entity_registry", ()) or ())
    seen_entity_ids: set[str] = set()
    linked_cast_ids: set[str] = set()
    entity_surface_owners: dict[str, set[str]] = {}
    entity_surface_names: dict[str, set[str]] = {}
    for record in registry:
        entity_id = str(record.get("entity_id", "") or "").strip()
        canonical_name = str(record.get("canonical_name", "") or "").strip()
        entity_ids = (entity_id,) if entity_id else ()
        if not entity_id:
            add("ENTITY_REGISTRY record is missing its stable entity_id", "entity_registry", entity_ids=())
            continue
        if normalize_surface(entity_id) in seen_entity_ids:
            add(f"ENTITY_REGISTRY contains duplicate entity_id {entity_id!r}", "entity_registry", entity_ids=entity_ids)
        else:
            seen_entity_ids.add(normalize_surface(entity_id))
        record_character_id = str(record.get("character_id", "") or "").strip()
        if record_character_id:
            if record_character_id not in cast_by_id_ref:
                add(
                    f"ENTITY_REGISTRY_CAST_LINK_INVALID: record {entity_id!r} links unknown CAST character_id {record_character_id!r}",
                    "entity_registry", characters=(record_character_id,),
                    entity_ids=entity_ids, fields_=("character_id",),
                )
            else:
                if record_character_id in linked_cast_ids:
                    add(
                        f"ENTITY_REGISTRY_CAST_LINK_DUPLICATE: CAST character_id {record_character_id!r} is linked by multiple entity_registry records",
                        "entity_registry", characters=(record_character_id,),
                        entity_ids=entity_ids, fields_=("character_id",),
                    )
                linked_cast_ids.add(record_character_id)
        surfaces = [canonical_name] + [str(a).strip() for a in (record.get("aliases", ()) or ()) if str(a).strip()]
        for surface in surfaces:
            key = normalize_surface(surface)
            if not key:
                continue
            entity_surface_owners.setdefault(key, set()).add(entity_id)
            entity_surface_names.setdefault(key, set()).add(canonical_name or entity_id)
    for key, owners in entity_surface_owners.items():
        if len(owners) > 1:
            names = sorted(entity_surface_names.get(key, set()))
            add(
                f"ENTITY_REGISTRY identity surface {key!r} is ambiguous across {len(owners)} records: {', '.join(names)}",
                "entity_registry", entity_ids=tuple(sorted(owners)),
            )
    for cid, member in cast_by_id_ref.items():
        if cid not in linked_cast_ids:
            add(
                f"ENTITY_REGISTRY_CAST_LINK_MISSING: CAST character_id {cid!r} has no registry record with character_id linking to it",
                "entity_registry", characters=(cid,), fields_=("character_id",),
            )

    # --- Typed CAST <-> state-event fate alignment ------------------------------------------
    registry_id_to_cast_id: dict[str, str] = {}
    for record in (getattr(blueprint, "entity_registry", ()) or []):
        if not isinstance(record, Mapping):
            continue
        entity_ref = str(record.get("entity_id", "") or "").strip()
        linked_character_id = str(record.get("character_id", "") or "").strip()
        if entity_ref and linked_character_id and linked_character_id in cast_by_id_ref:
            registry_id_to_cast_id[entity_ref] = linked_character_id
    terminal_events: dict[str, list[int]] = {}
    terminal_event_ids: dict[str, list[str]] = {}
    for event in state_events:
        kind = str(event.get("kind", "") or "").casefold()
        declared_kind = str(event.get("declared_kind", "") or "").casefold()
        if kind != "character_fate" and declared_kind != "character_fate":
            continue
        target_ref = str(event.get("entity_id", "") or "").strip()
        target = str(event.get("entity", "") or "").strip()
        target_record = registry_by_id_ref.get(target_ref) if target_ref else None
        target_class = effective_entity_class(target_record)
        if target_record is not None and target_class != "physical_character" and target_ref not in registry_id_to_cast_id:
            # A kind/class conflict finding already covers this event; do not also
            # misreport it as an unknown CAST fate identity.
            continue
        member = None
        if target_ref in registry_id_to_cast_id:
            member = cast_by_id_ref.get(registry_id_to_cast_id[target_ref])
        # Missing or unlinked stable refs fail closed; Python never infers fate identity from names.
        scene_number = int(event.get("scene", 0) or 0)
        event_id = str(event.get("state_event_id", "") or "").strip()
        if member is None:
            add(
                f"CHARACTER_FATE_ALIGNMENT: character_fate event targets unknown CAST identity {target_ref or target!r}",
                "character_fate", scenes=(scene_number,), event_ids=(event_id,) if event_id else (),
                fields_=("entity_id", "entity", "actor_id", "kind", "from_state", "to_state", "cause", "scene"),
            )
            continue
        cid = str(member.get("character_id", "") or "").strip()
        terminal_events.setdefault(normalize_surface(cid), []).append(scene_number)
        if event_id:
            terminal_event_ids.setdefault(normalize_surface(cid), []).append(event_id)
    for item in cast:
        cid = str(item.get("character_id", "") or "").strip()
        name = str(item.get("name", "") or "").strip()
        fate_status = str(item.get("fate_status", "") or "").strip().casefold()
        death_scene = item.get("death_scene")
        events_for_char = terminal_events.get(normalize_surface(cid), [])
        if fate_status in {"dead", "terminated", "destroyed"} and isinstance(death_scene, int):
            if len(events_for_char) != 1 or events_for_char[0] != death_scene:
                add(
                    f"CHARACTER_FATE_ALIGNMENT: CAST death scene {death_scene:02d} for {name!r} does not match exactly one terminal character_fate event; event scenes={events_for_char}",
                    "character_fate", scenes=(death_scene, *events_for_char), characters=(cid,),
                    event_ids=tuple(terminal_event_ids.get(normalize_surface(cid), ())),
                    fields_=("death_scene", "fate_status", "kind", "from_state", "to_state", "cause", "scene"),
                )
        elif fate_status not in {"dead", "terminated", "destroyed"} and events_for_char:
            add(
                f"CHARACTER_FATE_ALIGNMENT: CAST says {name!r} is {fate_status!r} but a character_fate event exists in scene(s) {events_for_char}",
                "character_fate", scenes=tuple(events_for_char), characters=(cid,),
                event_ids=tuple(terminal_event_ids.get(normalize_surface(cid), ())),
                fields_=("death_scene", "fate_status", "kind", "from_state", "to_state", "cause", "scene"),
            )

    # --- Per-scene presence must agree bidirectionally by character ID ----------------------
    cast_ids = {str(item.get("character_id", "") or "").strip() for item in cast}
    scene_presence: dict[int, set[str]] = {}
    for number in range(1, expected_scenes + 1):
        state = parse_scene_state(beats[number])
        missing_state = [k for k in SCENE_STATE_KEYS if not state.get(k)]
        if missing_state:
            add(f"scene {number:02d} missing state fields: {', '.join(missing_state)}", "scene_state_fields", scenes=(number,), fields_=missing_state)
            continue
        on_screen_ids = _state_id_tokens(state["ON_SCREEN_PRESENT"])
        entry_ids = _state_id_tokens(state["ENTRY_PRESENT"])
        exit_ids = _state_id_tokens(state["EXIT_PRESENT"])
        scene_presence[number] = set(on_screen_ids)
        for field_name, values in (
            ("ON_SCREEN_PRESENT", on_screen_ids), ("ENTRY_PRESENT", entry_ids), ("EXIT_PRESENT", exit_ids),
        ):
            for value in values:
                if value not in cast_ids:
                    add(
                        f"scene {number:02d} {field_name} references unknown character_id {value!r}",
                        "cast_presence", scenes=(number,), characters=(value,), fields_=(field_name,),
                    )
        for field_name, values in (("ENTRY_PRESENT", entry_ids), ("EXIT_PRESENT", exit_ids)):
            for value in values:
                if value not in on_screen_ids:
                    add(
                        f"scene {number:02d} {field_name} includes {value!r}, but ON_SCREEN_PRESENT omits it",
                        "cast_presence", scenes=(number,), characters=(value,), fields_=("ON_SCREEN_PRESENT", field_name),
                    )
        normalized_cause = normalize_word_space(state["NEXT_CAUSE"], casefold=True, keep_underscore=False)
        if number < expected_scenes and normalized_cause in {
            "none", "n a", "na", "resolved", "complete", "no next cause", "no next scene", "-",
        }:
            add(f"scene {number:02d} has no NEXT_CAUSE handoff", "next_cause", scenes=(number,), fields_=("NEXT_CAUSE",))
        if number == expected_scenes and state["NEXT_CAUSE"].casefold() not in {"none", "resolved", "complete", "n/a"}:
            add(
                f"scene {expected_scenes:02d} NEXT_CAUSE must be none/resolved; the final beat must not promise another episode",
                "next_cause", scenes=(expected_scenes,), fields_=("NEXT_CAUSE",),
            )
    for item in cast:
        cid = str(item.get("character_id", "") or "").strip()
        name = str(item.get("name", "") or "").strip()
        planned = {
            int(v) for v in (item.get("on_screen_scenes", ()) or ())
            if isinstance(v, int) and not isinstance(v, bool)
        }
        for number in range(1, expected_scenes + 1):
            present = cid in scene_presence.get(number, set())
            if number in planned and not present:
                add(
                    f"scene {number:02d} CAST appearance for {name!r} ({cid}) is absent from ON_SCREEN_PRESENT",
                    "cast_presence", scenes=(number,), characters=(cid,), fields_=("ON_SCREEN_PRESENT",),
                )
            if present and number not in planned:
                add(
                    f"scene {number:02d} ON_SCREEN_PRESENT includes {name!r} ({cid}), but the CAST on_screen_scenes omits it",
                    "cast_presence", scenes=(number,), characters=(cid,), fields_=("on_screen_scenes",),
                )

    # Single production rule registry integration: deterministic Python rules are
    # enforced in this same validation path. Findings already covered by a legacy
    # check with the same repair code and overlapping target are not duplicated.
    from planner.legacy.contract_rules import run_story_contract_rules
    legacy_code = {
        "DUPLICATE_CHARACTER_ID": "cast_duplicate",
        "UNKNOWN_CHARACTER_REFERENCE": "cast_presence",
        "CHARACTER_FATE_ALIGNMENT": "character_fate",
        "SCENE_PRESENCE_INCONSISTENT": "cast_presence",
        "STATE_EVENT_REFERENCE_INVALID": "state_event",
        "SETUP_PAYOFF_REFERENCE_INVALID": "setup_payoff_map",
        "entity_registry": "entity_registry",
        "state_event": "state_event",
    }
    existing = list(findings)

    def overlaps(existing_item, rule_item) -> bool:
        for attr in ("scenes", "characters", "entity_ids", "event_ids", "pair_ids"):
            left = set(getattr(existing_item, attr, ()) or ())
            right = set(getattr(rule_item, attr, ()) or ())
            if left and right and left & right:
                return True
        left_fields = set(getattr(existing_item, "fields", ()) or ())
        right_fields = set(rule_item.fields or ())
        if left_fields and right_fields and left_fields & right_fields:
            return True
        return False

    for rule_finding in run_story_contract_rules(blueprint):
        code = legacy_code.get(str(rule_finding.code), str(rule_finding.code))
        proxy = structural_finding(
            rule_finding.message, code=code,
            scenes=tuple(rule_finding.scenes or ()),
            fields=tuple(rule_finding.fields or ()),
            characters=tuple(rule_finding.characters or ()),
            entity_ids=tuple(rule_finding.entities or ()),
            event_ids=tuple(rule_finding.events or ()),
            pair_ids=tuple(rule_finding.pairs or ()),
        )
        if any(str(getattr(item, "code", "")) == code and overlaps(item, proxy) for item in existing):
            continue
        add(
            rule_finding.message, code,
            scenes=tuple(rule_finding.scenes or ()),
            fields_=tuple(rule_finding.fields or ()),
            characters=tuple(rule_finding.characters or ()),
            entity_ids=tuple(rule_finding.entities or ()),
            event_ids=tuple(rule_finding.events or ()),
            pair_ids=tuple(rule_finding.pairs or ()),
        )
        existing.append(proxy)
    return findings


def audit_story_against_blueprint(
    story: str,
    blueprint: StoryPlan,
    source_story: str = "",
    expected_scenes: int = 12,
) -> list[str]:
    """Structural scene-boundary contract only.

    Whether a planned character actually appears in prose is a semantic decision owned by
    the Qwen semantic audit; Python never regex-matches names in prose.
    """
    _require_plan(blueprint)
    _paragraphs, boundary_errors = story_scene_blocks(story, expected_scenes)
    if boundary_errors:
        return [structural_finding(item, code="scene_topology") for item in boundary_errors]
    return []


def story_scene_blocks(story: str, expected_scenes: int) -> tuple[list[str], list[str]]:
    """Return story scene blocks and structural boundary errors.

    Numbered ``[[SCENE_XX]]`` markers are authoritative when present; otherwise
    paragraphs are the scene blocks. This is structural parsing only, never a
    judgement of prose quality.
    """
    value = str(story or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not value:
        return [], ["story is empty"]
    markers = find_scene_markers(value)
    if markers:
        actual = [marker["number"] for marker in markers]
        expected = list(range(1, int(expected_scenes) + 1))
        if actual != expected:
            return [], [
                f"story scene markers must appear exactly once and in order as [[SCENE_01]] through "
                f"[[SCENE_{int(expected_scenes):02d}]]; found {actual}"
            ]
        blocks: list[str] = []
        for index, marker in enumerate(markers):
            start = marker["end"]
            end = markers[index + 1]["start"] if index + 1 < len(markers) else len(value)
            block = collapse_ws(split_char_runs(value[start:end], {" ", "\t", "\n"}))
            if not block:
                return [], [f"story scene marker [[SCENE_{index + 1:02d}]] has no prose"]
            blocks.append(block)
        return blocks, []
    paragraphs = split_paragraphs(value)
    if len(paragraphs) != int(expected_scenes):
        return [], [
            f"story/blueprint audit expected {int(expected_scenes)} scene paragraphs, found {len(paragraphs)}"
        ]
    return paragraphs, []


def ensure_cinematic_coverage(shots: list[dict], scene_id: str = "") -> tuple[list[dict], list[str]]:
    """Validate the Qwen-authored framing/movement contract without changing composition.

    Python never selects replacement creative framings or appends composition notes.
    Repeated or unsupported camera fields are reported with the affected shot IDs so
    the caller can request one bounded Qwen composition correction (or fail closed).
    """
    if not isinstance(shots, list):
        return [], [f"{scene_id}: shots must be a list"]
    result = [dict(s) if isinstance(s, dict) else s for s in shots]
    try:
        from planner.legacy.qwen_director_prompts import CAMERA_SHOT_OPTIONS, CAMERA_MOVEMENT_OPTIONS, DEFAULT_CAMERA_SHOT
        valid_frames = list(CAMERA_SHOT_OPTIONS)
        valid_moves = set(CAMERA_MOVEMENT_OPTIONS)
        _ = DEFAULT_CAMERA_SHOT
    except Exception:
        valid_frames = [
            "extreme wide", "wide", "full", "medium wide", "medium", "medium close-up",
            "close-up", "extreme close-up", "over-the-shoulder", "two-shot", "pov", "insert",
        ]
        valid_moves = {"static", "pan", "tilt", "dolly", "tracking", "handheld", "crane", "push-in", "orbit"}

    issues: list[str] = []
    seen_frames: dict[str, str] = {}
    valid_shots: list[dict] = []
    for index, shot in enumerate(result):
        if not isinstance(shot, dict):
            continue
        valid_shots.append(shot)
        shot_id = str(shot.get("shot_id", "") or "").strip() or f"shot_{index + 1:03d}"
        raw = str(shot.get("camera_shot", "") or "").strip().lower()
        if raw not in valid_frames:
            issues.append(
                f"{scene_id or 'scene'} shot {shot_id}: unsupported camera_shot {raw!r}; Qwen correction required"
            )
        elif raw in seen_frames:
            issues.append(
                f"{scene_id or 'scene'} shot {shot_id}: repeated camera_shot {raw!r} "
                f"(already used by {seen_frames[raw]}); Qwen correction required"
            )
        else:
            seen_frames[raw] = shot_id
        raw_move = str(shot.get("camera_movement", "static") or "static").strip().lower()
        if raw_move not in valid_moves:
            issues.append(
                f"{scene_id or 'scene'} shot {shot_id}: unsupported camera_movement {raw_move!r}; Qwen correction required"
            )
    if len(valid_shots) >= 3:
        frames = [str(shot.get("camera_shot", "") or "").strip().lower() for shot in valid_shots]
        if len(set(frame for frame in frames if frame in valid_frames)) < 3:
            affected = [
                str(shot.get("shot_id", "") or "").strip() or f"shot_{index + 1:03d}"
                for index, shot in enumerate(valid_shots)
            ]
            summary = (
                f"{scene_id or 'scene'}: fewer than three distinct framings; "
                f"affected shot_ids={affected}"
            )
            if not any("Qwen correction required" in issue for issue in issues):
                issues.append(summary)
            else:
                issues.append(summary + "; Qwen correction required")
    return result, issues


def validate_cinematic_coverage(shots: list[dict], scene_id: str = "") -> list[str]:
    """Hard-check structural framing diversity only; action distinctness belongs to Qwen."""
    errors: list[str] = []
    valid = [s for s in shots if isinstance(s, dict)]
    frames = [str(s.get("camera_shot", "") or "").casefold() for s in valid]
    if len(valid) >= 3 and len(set(frames)) < 3:
        errors.append(f"{scene_id}: fewer than three distinct framings")
    # Action/beat distinctness is a semantic judgement owned by the Qwen critic's
    # typed findings; Python validates only the structural framing contract here.
    return errors
