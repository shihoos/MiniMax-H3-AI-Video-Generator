"""Typed contract findings, rule registry and diagnostic histograms.

The legacy ``ContractFinding`` string subclass remains for compatibility with older
validation call sites, but every finding now carries a typed ``FindingCode`` when
known, explicit severity/stage/repair metadata, and can be converted to the
Pydantic ``Finding`` model.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, ConfigDict, Field


class FindingCode(str, Enum):
    """Stable finding codes used by structural validators and Qwen repair routing."""

    # Legacy contract codes (kept as exact values for existing repair routing).
    CAST_IDENTITY = "cast_identity"
    CAST_DUPLICATE = "cast_duplicate"
    CAST_LINE = "cast_line"
    CAST_NO_SCENES = "cast_no_scenes"
    CAST_PRESENCE = "cast_presence"
    APPEARANCE_CONTEXT = "appearance_context"
    CHARACTER_FATE = "character_fate"
    DIALOGUE_LIMIT = "dialogue_limit"
    DROPPED_SOURCE_CHARACTER = "dropped_source_character"
    ENTITY_REGISTRY = "entity_registry"
    MISSING_PLOT_FIELDS = "missing_plot_fields"
    NEXT_CAUSE = "next_cause"
    OBJECT_CUSTODY = "object_custody"
    SCENE_STATE_FIELDS = "scene_state_fields"
    SCENE_TOPOLOGY = "scene_topology"
    SEMANTIC_AUDIT = "semantic_audit"
    SETUP_PAYOFF_MAP = "setup_payoff_map"
    STATE_EVENT = "state_event"
    SOURCE_FACT_LEDGER = "source_fact_ledger"
    ENTITY_STATE = "entity_state"
    UNKNOWN = "unknown"
    UNKNOWN_CODE = "unknown_code"
    DUPLICATE_SCENE = "duplicate_scene"
    CAST_CONTINUITY = "cast_continuity"
    SEMANTIC_AUDIT_UNVERIFIED = "semantic_audit_unverified"
    UNCLASSIFIED = "unclassified"

    # Semantic audit finding codes (must remain in sync with story_semantic_audit).
    UNPLANNED_CHARACTER = "UNPLANNED_CHARACTER"
    CHARACTER_IDENTITY_DRIFT = "CHARACTER_IDENTITY_DRIFT"
    CHARACTER_FATE_CONTRADICTION = "CHARACTER_FATE_CONTRADICTION"
    LOCATION_TRANSITION_UNCLEAR = "LOCATION_TRANSITION_UNCLEAR"
    OBJECT_STATE_CONTRADICTION = "OBJECT_STATE_CONTRADICTION"
    KNOWLEDGE_LEAK = "KNOWLEDGE_LEAK"
    SETUP_NOT_REALIZED = "SETUP_NOT_REALIZED"
    PAYOFF_NOT_REALIZED = "PAYOFF_NOT_REALIZED"
    CAUSAL_DISCONTINUITY = "CAUSAL_DISCONTINUITY"
    CLIMAX_NOT_ENACTED = "CLIMAX_NOT_ENACTED"
    RESOLUTION_CONTRADICTION = "RESOLUTION_CONTRADICTION"
    UNSEEDED_ENTITY = "UNSEEDED_ENTITY"
    STORY_CONTRADICTION = "STORY_CONTRADICTION"
    DUPLICATE_SCENE_AUDIT = "DUPLICATE_SCENE"
    REPEATED_DIALOGUE = "REPEATED_DIALOGUE"
    REPEATED_ACTION = "REPEATED_ACTION"

    # Explicit architecture-plan codes.
    CHARACTER_FATE_ALIGNMENT = "CHARACTER_FATE_ALIGNMENT"
    STATE_EVENT_CAUSE_ALIGNMENT = "STATE_EVENT_CAUSE_ALIGNMENT"
    ENTITY_REFERENCE_UNRESOLVED = "ENTITY_REFERENCE_UNRESOLVED"
    ENTITY_CLASS_PRESENCE_CONFLICT = "ENTITY_CLASS_PRESENCE_CONFLICT"
    STATE_EVENT_REFERENCE_INVALID = "STATE_EVENT_REFERENCE_INVALID"
    DUPLICATE_CHARACTER_ID = "DUPLICATE_CHARACTER_ID"
    UNKNOWN_CHARACTER_REFERENCE = "UNKNOWN_CHARACTER_REFERENCE"
    SCENE_PRESENCE_INCONSISTENT = "SCENE_PRESENCE_INCONSISTENT"
    SETUP_PAYOFF_REFERENCE_INVALID = "SETUP_PAYOFF_REFERENCE_INVALID"
    REPAIR_SCOPE_VIOLATION = "REPAIR_SCOPE_VIOLATION"

    def __str__(self) -> str:
        return self.value


class FindingSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

    def __str__(self) -> str:
        return self.value


class Finding(BaseModel):
    """Typed structured Pydantic finding returned by deterministic rules and diagnostics."""
    model_config = ConfigDict(extra="forbid")

    code: FindingCode
    message: str = Field(min_length=1)
    severity: FindingSeverity = FindingSeverity.ERROR
    stage: str = "story_contract"
    characters: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    events: tuple[str, ...] = ()
    pairs: tuple[str, ...] = ()
    scenes: tuple[int, ...] = ()
    fields: tuple[str, ...] = ()
    repairable: bool = True
    repair_scope: tuple[str, ...] = ()
    details: dict[str, Any] = Field(default_factory=dict)

    def to_model(self) -> "Finding":
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @property
    def explanation(self) -> str:
        return self.message


FindingModel = Finding


def coerce_finding_code(code: str):
    """Return the FindingCode member for known codes, otherwise preserve the string."""
    value = str(code or "").strip()
    if not value:
        return ""
    for member in FindingCode:
        if member.value == value or member.name == value:
            return member
    return value


def finding_signature(item: Any) -> tuple[str, str, tuple[int, ...], tuple[str, ...], tuple[str, ...]]:
    """Stable logical identity used to deduplicate repeated stage diagnostics."""
    if isinstance(item, FindingModel):
        return (str(item.code), item.message, tuple(sorted(item.scenes)), tuple(item.characters), tuple(item.entities))
    if isinstance(item, Finding):
        return (str(item.code), item.message, tuple(sorted(item.scenes)), tuple(item.characters), tuple(item.entities))
    code = str(getattr(item, "code", "") or "unclassified")
    message = str(item)
    scenes = tuple(sorted(int(v) for v in (getattr(item, "scenes", ()) or ())))
    characters = tuple(str(v) for v in (getattr(item, "characters", ()) or ()))
    entities = tuple(str(v) for v in (getattr(item, "entity_ids", ()) or ()))
    return (code, message, scenes, characters, entities)


def build_finding_histogram(
    findings: Iterable[Any],
    *,
    mode: str = "unknown",
    stage: str = "unknown",
) -> dict[str, Any]:
    """Return unique logical findings and total/stage occurrence counts by code and severity."""
    unique: dict[tuple, dict[str, Any]] = {}
    occurrences = 0
    per_code_occurrences: Counter[str] = Counter()
    per_stage_occurrences: Counter[str] = Counter()
    per_severity_occurrences: Counter[str] = Counter()
    for item in findings:
        occurrences += 1
        signature = finding_signature(item)
        code = str(signature[0])
        severity = str(getattr(item, "severity", "error") or "error")
        item_stage = str(getattr(item, "stage", stage) or stage)
        per_code_occurrences[code] += 1
        per_stage_occurrences[item_stage] += 1
        per_severity_occurrences[severity] += 1
        if signature not in unique:
            unique[signature] = {
                "code": code,
                "message": signature[1],
                "severity": severity,
                "stage": item_stage,
                "mode": mode,
                "occurrences": 1,
                "scenes": list(signature[2]),
                "characters": list(signature[3]),
                "entities": list(signature[4]),
            }
        else:
            unique[signature]["occurrences"] += 1
    items = sorted(unique.values(), key=lambda row: (row["code"], row["message"]))
    return {
        "mode": mode,
        "stage": stage,
        "unique_finding_count": len(items),
        "occurrence_count": occurrences,
        "duplicate_occurrence_count": max(0, occurrences - len(items)),
        "by_code_unique": dict(sorted(Counter(row["code"] for row in items).items())),
        "by_code_occurrences": dict(sorted(per_code_occurrences.items())),
        "by_stage_occurrences": dict(sorted(per_stage_occurrences.items())),
        "by_severity_occurrences": dict(sorted(per_severity_occurrences.items())),
        "findings": items,
    }


def finding_from_legacy(item: Any, *, stage: str = "story_contract") -> Finding:
    if isinstance(item, Finding):
        return item
    code = coerce_finding_code(getattr(item, "code", "") or "unclassified")
    if not isinstance(code, FindingCode):
        code = FindingCode.UNCLASSIFIED
    hard = bool(getattr(item, "hard", True))
    return Finding(
        code=code,
        message=str(item),
        severity=FindingSeverity.ERROR if hard else FindingSeverity.WARNING,
        stage=str(getattr(item, "stage", stage) or stage),
        characters=tuple(str(v) for v in (getattr(item, "characters", ()) or ())),
        entities=tuple(str(v) for v in (getattr(item, "entity_ids", ()) or ())),
        events=tuple(str(v) for v in (getattr(item, "event_ids", ()) or ())),
        pairs=tuple(str(v) for v in (getattr(item, "pair_ids", ()) or ())),
        scenes=tuple(int(v) for v in (getattr(item, "scenes", ()) or ())),
        fields=tuple(str(v) for v in (getattr(item, "fields", ()) or ())),
        repairable=hard,
        repair_scope=tuple(str(v) for v in (getattr(item, "fields", ()) or ())),
    )


class FindingRegistry:
    """Small deterministic rule registry; rules return typed findings without semantic guessing."""

    def __init__(self) -> None:
        self._rules: list[tuple[str, Any]] = []

    def register(self, code: FindingCode | str, rule):
        self._rules.append((str(getattr(code, "value", code)), rule))
        return rule

    def run(self, payload: Mapping[str, Any]) -> list[Finding]:
        findings: list[Finding] = []
        for _code, rule in self._rules:
            result = rule(payload)
            if result:
                findings.extend(result)
        return findings
