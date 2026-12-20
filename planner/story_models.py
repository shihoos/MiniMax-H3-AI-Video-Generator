"""Pydantic v2 models for the Qwen story blueprint, canonical plan and repair patch.

The models are the authoritative typed contract. ``story_blueprint_schema`` derives
its vLLM JSON Schema from these models; legacy helpers continue to expose the same
JSON shapes and dataclass compatibility views.
"""
from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, NewType

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from planner.story_schema_constants import (
    APPEARANCE_CONTEXTS,
    CAST_EMBODIMENTS,
    EVIDENCE_FIELDS,
    FATE_STATUSES,
    PLOT_TEXT_FIELDS,
    SOURCE_FACT_CATEGORIES,
    SOURCE_FACT_CERTAINTIES,
    STORY_PLAN_SCHEMA_VERSION,
)

CharacterId = NewType("CharacterId", str)
EntityId = NewType("EntityId", str)
StateEventId = NewType("StateEventId", str)
SetupPayoffId = NewType("SetupPayoffId", str)
SceneId = NewType("SceneId", str)
ShotId = NewType("ShotId", str)

Text = Annotated[str, Field(min_length=1)]
IdText = Annotated[str, Field(min_length=1)]


class AppearanceContext(str, Enum):
    PHYSICAL = "physical"
    FLASHBACK = "flashback"
    RECORDING = "recording"
    HOLOGRAM = "hologram"
    MEMORY = "memory"
    REMOTE_VOICE = "remote_voice"


class CastEmbodiment(str, Enum):
    EMBODIED = "embodied"
    NON_EMBODIED = "non_embodied"
    UNCERTAIN = "uncertain"


class FateStatus(str, Enum):
    ALIVE = "alive"
    DEAD = "dead"
    UNKNOWN = "unknown"
    TERMINATED = "terminated"
    DESTROYED = "destroyed"


class EvidenceField(str, Enum):
    EVENT = "event"
    PURPOSE = "purpose"
    NEXT_CAUSE = "next_cause"
    ENTRY_LOCATION = "entry_location"
    ENTRY_CHARACTER_IDS = "entry_character_ids"
    ON_SCREEN_CHARACTER_IDS = "on_screen_character_ids"
    EXIT_LOCATION = "exit_location"
    EXIT_PRESENT_IDS = "exit_present_ids"
    SCENE_LOCATION = "scene_location"
    OPENING = "opening"
    STATE_EVENT = "state_event"
    PLOT_FIELD = "plot_field"
    CAST = "cast"


class SourceFactCategory(str, Enum):
    CHARACTER = "character"
    RELATIONSHIP = "relationship"
    SETTING_OR_ENTITY = "setting_or_entity"
    CHRONOLOGY = "chronology"
    DECISION_OR_CONSEQUENCE = "decision_or_consequence"
    REVEAL_OR_TWIST = "reveal_or_twist"
    CHARACTER_OUTCOME = "character_outcome"
    MUST_NOT_CONTRADICT = "must_not_contradict"


class SourceFactCertainty(str, Enum):
    FIXED = "fixed"
    OPTIONAL = "optional"
    AMBIGUOUS = "ambiguous"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AppearanceModel(StrictModel):
    scene: Annotated[int, Field(ge=1, le=12)]
    context: AppearanceContext


class CastMemberModel(StrictModel):
    character_id: IdText
    name: Text
    kind: Text
    embodiment: CastEmbodiment
    role: Text
    wants: Text
    pressure: Text
    voice: Text
    aliases: list[IdText]
    fate_status: FateStatus
    death_scene: Annotated[int, Field(ge=1, le=12)] | None
    on_screen_scenes: list[Annotated[int, Field(ge=1, le=12)]]
    appearances: list[AppearanceModel]

    @field_validator("on_screen_scenes")
    @classmethod
    def unique_scenes(cls, value: list[int]) -> list[int]:
        if len(value) != len(set(value)):
            raise ValueError("on_screen_scenes must not contain duplicates")
        return value


class EntityEvidenceModel(StrictModel):
    scene: Annotated[int, Field(ge=0, le=12)]
    field: EvidenceField
    quote: Text


class EntityRecordModel(StrictModel):
    entity_id: IdText
    character_id: IdText | None
    canonical_name: Text
    semantic_type: Text
    aliases: list[IdText]
    entity_class: Text
    embodiment: Text
    classification_status: Text
    description: Text
    evidence: list[EntityEvidenceModel]


class AuthoredSceneModel(StrictModel):
    purpose: Text
    on_screen_character_ids: list[IdText]
    event: Text
    exit_location: Text
    exit_present_ids: list[IdText]
    next_cause: Text


class OpeningModel(StrictModel):
    location: Text
    present_character_ids: list[IdText]


class SetupPayoffPairModel(StrictModel):
    pair_id: IdText
    plant_scene: Annotated[int, Field(ge=1, le=12)]
    plant: Text
    payoff_scene: Annotated[int, Field(ge=1, le=12)]
    payoff: Text


class StateEventModel(StrictModel):
    state_event_id: IdText
    scene: Annotated[int, Field(ge=1, le=12)]
    kind: Text
    entity: Text
    entity_id: IdText
    actor: str
    actor_id: str
    from_state: str
    to_state: Text
    cause: Text
    declared_kind: str | None = None
    scene_event_id: str | None = None


class SourceFactModel(StrictModel):
    fact_id: IdText
    category: SourceFactCategory
    certainty: SourceFactCertainty
    statement: Text
    evidence_quote: Text
    character_ids: list[IdText]
    entity_ids: list[IdText]


class ArchitectBlueprintModel(StrictModel):
    cast: list[CastMemberModel]
    protagonist: Text
    logline: Text
    protagonist_goal: Text
    opposition: Text
    pressure: Text
    story_engine: Text
    reversal: Text
    climax_choice: Text
    resolution: Text
    relationships: Text
    named_entities: Text
    key_objects: Text
    setup_payoff_map: list[SetupPayoffPairModel]
    entity_registry: list[EntityRecordModel]
    state_events: list[StateEventModel]
    opening: OpeningModel
    scenes: list[AuthoredSceneModel]
    source_fact_ledger: list[SourceFactModel] = Field(default_factory=list)

    @field_validator("scenes")
    @classmethod
    def exact_scene_count(cls, value: list[AuthoredSceneModel]) -> list[AuthoredSceneModel]:
        if len(value) != 12:
            raise ValueError("blueprint must contain exactly 12 ordered scenes")
        return value

    def model_post_init(self, __context: Any) -> None:
        if len(self.scenes) != 12:
            raise ValueError("blueprint must contain exactly 12 ordered scenes")


class CanonicalSceneRecord(StrictModel):
    number: int
    purpose: str
    entry_location: str
    entry_present_ids: list[CharacterId]
    on_screen_character_ids: list[CharacterId]
    event: str
    exit_location: str
    exit_present_ids: list[CharacterId]
    next_cause: str

    @property
    def on_screen_character_ids_tuple(self) -> tuple[CharacterId, ...]:
        return tuple(self.on_screen_character_ids)


class CanonicalStoryPlanModel(StrictModel):
    schema_version: str = STORY_PLAN_SCHEMA_VERSION
    protagonist: str = ""
    plot_fields: dict[str, str]
    cast: list[CastMemberModel]
    scenes: list[CanonicalSceneRecord]
    setup_payoff_map: list[SetupPayoffPairModel]
    state_events: list[StateEventModel]
    entity_registry: list[EntityRecordModel]
    entity_diagnostics: list[str] = Field(default_factory=list)
    source_fact_ledger: list[SourceFactModel] = Field(default_factory=list)

    def derived_on_screen_scenes(self) -> dict[str, list[int]]:
        def get(item: Any, key: str, default: Any = None) -> Any:
            return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)
        result: dict[str, list[int]] = {
            str(get(member, "character_id", "") or ""): []
            for member in self.cast
            if str(get(member, "character_id", "") or "").strip()
        }
        ordered = sorted(self.scenes, key=lambda item: int(get(item, "number", 0) or 0))
        for scene in ordered:
            number = int(get(scene, "number", 0) or 0)
            for cid in dict.fromkeys(get(scene, "on_screen_character_ids", []) or []):
                result.setdefault(str(cid), []).append(number)
        return result


class RepairPatchModel(StrictModel):
    """Restricted repair envelope; per-record scope is checked against the base plan.

    Record arrays remain mappings here so legacy/partial repair fixtures can be
    diff-validated field-by-field without silently dropping their stable IDs.
    """
    scenes: list[dict[str, Any]] = Field(default_factory=list)
    plot_fields: dict[str, str] | None = None
    setup_payoff_map: list[dict[str, Any]] | None = None
    cast: list[dict[str, Any]] | None = None
    state_events: list[dict[str, Any]] | None = None
    entity_registry: list[dict[str, Any]] | None = None
    source_fact_ledger: list[dict[str, Any]] | None = None


def _strip_schema_noise(node: Any) -> Any:
    if isinstance(node, dict):
        cleaned = {}
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                cleaned[key] = {name: _strip_schema_noise(spec) for name, spec in value.items()}
                continue
            if key in {"title", "description", "default"}:
                continue
            cleaned[key] = _strip_schema_noise(value)
        return cleaned
    if isinstance(node, list):
        return [_strip_schema_noise(item) for item in node]
    return node


def _deref_schema(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            target = _deref_schema(defs.get(ref.split("/")[-1], {}), defs)
            merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
            return _deref_schema(merged, defs)
        return {key: _deref_schema(value, defs) for key, value in node.items() if key != "$defs"}
    if isinstance(node, list):
        return [_deref_schema(item, defs) for item in node]
    return node


def _normalize_blueprint_schema(schema: dict[str, Any], scene_count: int, include_source_fact_ledger: bool) -> dict[str, Any]:
    defs = dict(schema.get("$defs", {}) or {})
    body = _deref_schema({k: v for k, v in schema.items() if k != "$defs"}, defs)
    body = _strip_schema_noise(body)
    props = body.get("properties", {}) or {}
    if not include_source_fact_ledger:
        props.pop("source_fact_ledger", None)
    body["required"] = list(props)
    # Apply configured scene bounds and sorted enums for deterministic vLLM schemas.
    def walk(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            if key in {"scene", "plant_scene", "payoff_scene", "death_scene"} and "type" in node and node.get("type") == "integer":
                if node.get("minimum") != 0:
                    node["minimum"] = 1
                node["maximum"] = int(scene_count)
            if key == "evidence" and node.get("type") == "object":
                pass
            if isinstance(node.get("enum"), list):
                node["enum"] = sorted(node["enum"])
            for child_key, value in node.items():
                if child_key == "scenes" and isinstance(value, dict) and value.get("type") == "array" and "items" in value:
                    value["minItems"] = int(scene_count)
                    value["maxItems"] = int(scene_count)
                walk(value, child_key)
        elif isinstance(node, list):
            for item in node:
                walk(item, key)
    walk(body)
    # Pydantic models use decimal constraints on integers in some versions; keep min/max exact.
    state_event = props.get("state_events", {}).get("items", {})
    if isinstance(state_event, dict):
        state_props = state_event.get("properties", {})
        for optional_name in ("declared_kind", "scene_event_id"):
            if optional_name in state_props:
                state_props[optional_name] = {"type": "string"}
        state_event["required"] = [
            key for key in (
                "state_event_id", "scene", "kind", "entity", "entity_id", "actor", "actor_id",
                "from_state", "to_state", "cause",
            ) if key in state_props
        ]
    return body


def architect_blueprint_json_schema(scene_count: int, *, include_source_fact_ledger: bool = False) -> dict[str, Any]:
    """Generate the vLLM blueprint JSON Schema directly from the Pydantic model."""
    schema = ArchitectBlueprintModel.model_json_schema()
    return _normalize_blueprint_schema(schema, int(scene_count), include_source_fact_ledger)


def validate_blueprint_model(data: dict[str, Any], *, include_source_fact_ledger: bool = False) -> ArchitectBlueprintModel:
    model = ArchitectBlueprintModel.model_validate(data)
    if include_source_fact_ledger and not model.source_fact_ledger:
        raise ValueError("Expand blueprint requires a non-empty source_fact_ledger")
    return model


def canonical_plan_from_story_plan(plan: Any) -> CanonicalStoryPlanModel:
    payload = plan.to_dict()
    scenes = []
    for number in sorted(plan.scenes):
        state = dict(plan.scenes[number].state)
        def ids(key: str) -> list[str]:
            raw = str(state.get(key, "") or "").strip()
            if not raw or raw.casefold() == "none":
                return []
            return [part.strip() for part in raw.split(",") if part.strip() and part.strip().casefold() != "none"]
        scenes.append({
            "number": int(number),
            "purpose": state.get("PURPOSE", ""),
            "entry_location": state.get("ENTRY_LOCATION", ""),
            "entry_present_ids": ids("ENTRY_PRESENT"),
            "on_screen_character_ids": ids("ON_SCREEN_PRESENT"),
            "event": state.get("EVENT", ""),
            "exit_location": state.get("EXIT_LOCATION", ""),
            "exit_present_ids": ids("EXIT_PRESENT"),
            "next_cause": state.get("NEXT_CAUSE", ""),
        })
    data = {
        "schema_version": payload.get("schema_version", STORY_PLAN_SCHEMA_VERSION),
        "protagonist": payload.get("protagonist", ""),
        "plot_fields": payload.get("plot_fields", {}),
        "cast": payload.get("cast", []),
        "scenes": scenes,
        "setup_payoff_map": payload.get("setup_payoff_map", []),
        "state_events": [
            {k: v for k, v in event.items() if k in StateEventModel.model_fields}
            for event in payload.get("state_events", [])
        ],
        "entity_registry": payload.get("entity_registry", []),
        "entity_diagnostics": payload.get("entity_diagnostics", []),
        "source_fact_ledger": payload.get("source_fact_ledger", []),
    }
    from pydantic import ValidationError
    try:
        return CanonicalStoryPlanModel.model_validate(data)
    except ValidationError:
        # Preserve invalid/legacy payloads for structural validators; strict callers can
        # still call CanonicalStoryPlanModel.model_validate directly.
        return CanonicalStoryPlanModel.model_construct(**data)


# Convenience names used by architecture tests and new call sites.
ArchitectBlueprint = ArchitectBlueprintModel
CanonicalStoryPlan = CanonicalStoryPlanModel
RepairPatch = RepairPatchModel
