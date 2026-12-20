"""Evidence-grounded semantic verification for the Qwen Director.

The model judges narrative meaning; this module verifies that each finding is grounded in
exact story/plan evidence and points to a valid canonical plan location. It does not use
regex to decide whether prose semantically proves a transition or payoff.
"""
from __future__ import annotations
from planner.text_ops import collapse_ws, word_tokens

from typing import Any

from planner.legacy.story_blueprint_schema import ENTITY_CLASSES, EMBODIMENTS, normalize_surface


AUDIT_CODES = {
    "UNPLANNED_CHARACTER",
    "CHARACTER_IDENTITY_DRIFT",
    "CHARACTER_FATE_CONTRADICTION",
    "LOCATION_TRANSITION_UNCLEAR",
    "OBJECT_STATE_CONTRADICTION",
    "KNOWLEDGE_LEAK",
    "SETUP_NOT_REALIZED",
    "PAYOFF_NOT_REALIZED",
    "CAUSAL_DISCONTINUITY",
    "CLIMAX_NOT_ENACTED",
    "RESOLUTION_CONTRADICTION",
    "UNSEEDED_ENTITY",
    # Story-vs-story (ConStory-style): a later scene contradicts a fact the story itself established earlier
    # (time, duration, appearance, name, quantity, ability). Needs two exact quotes; no plan evidence.
    "STORY_CONTRADICTION",
    "DUPLICATE_SCENE",
    "REPEATED_DIALOGUE",
    "REPEATED_ACTION",
}
BLOCKING_CODES = set(AUDIT_CODES)
SEVERITIES = {"critical", "error", "warning"}
CHARACTER_FINDING_CODES = frozenset({
    "UNPLANNED_CHARACTER",
    "CHARACTER_IDENTITY_DRIFT",
    "CHARACTER_FATE_CONTRADICTION",
    "REPEATED_DIALOGUE",
    "REPEATED_ACTION",
})


def story_audit_schema(scene_count: int = 12) -> dict[str, Any]:
    finding = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "enum": sorted(AUDIT_CODES)},
            "severity": {"type": "string", "enum": sorted(SEVERITIES)},
            "scene_number": {"type": "integer", "minimum": 1, "maximum": scene_count},
            "entity_id": {"type": "string"},
            "story_quote": {"type": "string", "minLength": 1},
            "plan_pointer": {"type": "string"},
            "plan_evidence": {"type": "string"},
            "earlier_quote": {"type": "string"},
            "explanation": {"type": "string", "minLength": 1},
            "repair_scope": {"type": "string", "enum": ["scene", "adjacent_scenes", "whole_story"]},
        },
        "required": [
            "code", "severity", "scene_number", "entity_id", "story_quote",
            "plan_pointer", "plan_evidence", "earlier_quote", "explanation", "repair_scope",
        ],
        "additionalProperties": False,
    }
    entity_assessment = {
        "type": "object",
        "properties": {
            "entity_id": {"type": "string", "minLength": 1},
            "character_id": {
                "anyOf": [
                    {"type": "string", "minLength": 1},
                    {"type": "null"},
                ]
            },
            "canonical_name": {"type": "string", "minLength": 1},
            "aliases": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "entity_class": {"type": "string", "minLength": 1},
            "semantic_type": {"type": "string", "minLength": 1},
            "embodiment": {"type": "string", "minLength": 1},
            "classification_status": {"type": "string", "minLength": 1},
            "material": {"type": "boolean"},
            "scene_number": {"type": "integer", "minimum": 1, "maximum": scene_count},
            "story_quote": {"type": "string", "minLength": 1},
            "explanation": {"type": "string", "minLength": 1},
        },
        "required": [
            "entity_id", "character_id", "canonical_name", "aliases", "entity_class", "semantic_type",
            "embodiment", "classification_status", "material", "scene_number",
            "story_quote", "explanation",
        ],
        "additionalProperties": False,
    }
    coverage = {
        "type": "object",
        "properties": {
            "scene_numbers": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1, "maximum": int(scene_count)},
            },
            "character_ids": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "state_event_ids": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "pair_ids": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "entity_ids": {"type": "array", "items": {"type": "string", "minLength": 1}},
        },
        "required": ["scene_numbers", "character_ids", "state_event_ids", "pair_ids", "entity_ids"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "coverage": coverage,
            "verdict": {"type": "string", "enum": ["pass", "review"]},
            "findings": {"type": "array", "items": finding},
            # Reassess only unresolved/ambiguous registry entries and material named entities
            # introduced in the finished prose. This is part of the same audit request.
            "entity_assessments": {"type": "array", "items": entity_assessment},
        },
        "required": ["coverage", "verdict", "findings", "entity_assessments"],
        "additionalProperties": False,
    }


def story_audit_system_prompt() -> str:
    return """You are an independent semantic continuity auditor for a short-film story.
Compare the completed story against the supplied canonical StoryPlan and source premise.

Your task is to detect only consequential factual, state, identity, chronology or causal defects.
Do NOT grade prose style, word choice, sentence structure, movement verbs, PURPOSE length, or whether
the author used a particular phrase. Natural-language paraphrase is valid when it preserves meaning.

MANDATORY PLAN CROSS-CHECK BEFORE REPORTING:
- Read the complete `cast`, `state_events`, `scenes`, and `setup_payoff_map` sections before judging a death,
  shutdown, location change, object transition or payoff. A transition recorded in `state_events` is planned even
  when the prose describes it with different words, but it must still be enacted in the same scene and with the same
  material state/location. Do not claim a planned death or state change is absent if the matching typed event exists;
  report only a narrower, separately provable mismatch such as the wrong room, wrong scene or missing physical cause.
- Compare each story paragraph with the EVENT and PURPOSE for the same scene number. An event happening in a later
  scene does not satisfy an earlier scene's planned event. Check each payoff endpoint against its actual scene: a
  realization/decision pays off where it is reached, not where a later character executes it.
- Check that each state-event `scene` and `cause` refer to the scene where the transition is dramatized. A doorway
  appearance is not entry into a different room unless the prose says so; an object is not opened before the scene
  where the prose opens it.
- JSON Pointer examples for this plan: `/scenes/7/EVENT`, `/state_events/2/cause`, `/cast/1/fate`,
  `/setup_payoff_map/0/payoff`. Array indices are zero-based; scene keys in `scenes` are one-based strings.

CHECK:
1. Cast: a new physically active person not in the approved cast; identity/alias confusion; an approved
   character silently removed, replaced or given a contradictory identity. A mention, memory, document,
   recording or remote voice alone is not a new physically active character.
2. Fate and presence: a character acts after a planned death; a meaningful disappearance/reappearance
   contradicts the plan; a physical presence or exit is impossible.
3. Location: a move is genuinely impossible or materially unexplained in context. Do not require a
   particular movement verb or destination phrase. A transition can be established across sentences.
4. Critical objects: ownership, condition, destruction, recovery or use contradicts the plan's state_events.
   Do not report ordinary untracked props.
5. Knowledge: a character acts on a consequential fact before acquiring it, or forgets/contradicts a
   fact in a way that changes the plot.
6. Setup/payoff: the mapped plant is absent, or the same distinctive evidence does not cause the mapped
   consequential payoff. Do not require identical wording.
7. Causality and drama: compare every scene's actual paragraph to its own planned EVENT and NEXT_CAUSE. Report
   a material planned action that is omitted, moved to another scene, or contradicted; do not accept a later scene
   as a substitute for the specified scene. Scene 10 must enact the planned irreversible choice, Scene 11 its direct
   consequence, and Scene 12 the resolution. Check state_events at their exact scene before calling a transition absent.
8. Story contradictions (STORY_CONTRADICTION): a later scene contradicts a concrete fact the story itself
   established in an earlier scene: time of day or duration, a person's appearance or name, a quantity, a
   skill or knowledge. These usually appear in the middle scenes against facts set in scenes 2-4, so compare
   those scenes first. Put the later sentence in story_quote and the earlier sentence it contradicts in
   earlier_quote (both exact; the earlier one must come from an earlier scene). Leave plan_pointer and
   plan_evidence empty for this code. An intentional reveal, lie or change that the story explains is NOT a
   contradiction.
9. Unseeded entities: a newly invented named person, organization, facility or protocol materially enters
   the story without source/plan support. Do not flag ordinary nouns, generic roles or incidental mentions.
9a. Duplication/repetition: report DUPLICATE_SCENE when two scene blocks repeat the same dramatized beat or
   substantially duplicate each other; report REPEATED_DIALOGUE when a substantial spoken line is repeated
   without a story purpose; report REPEATED_ACTION when shots/actions repeat the same observable action.
   These are semantic judgements; Python does not compute text similarity.
10. Entity identity/type review: inspect the canonical entity registry. For each entry marked uncertain/unresolved,
    each material entity whose registry class conflicts with its story role, and each newly introduced plot-relevant
    named entity, provide an entity_assessment. Use the assigned registry `entity_id` verbatim for existing entries.
    Set `character_id` to the exact linked CAST character_id for a CAST identity (matching the registry record), or
    null for non-CAST entities; never derive links from display names. For a newly discovered entity absent from the registry, author a new unique stable id beginning `ent_` and report
    `material: true` if it materially affects the plot; the run remains unverified/materially rejected until Qwen
    resolves it through registry repair. Non-material incidental discoveries must set `material: false`. Never match
    entities to registry records by name. Classify from the complete story context, not from its name.
    `entity_class` is the broad category; `semantic_type` is open-vocabulary detail. A location is a place, area,
    building or room; weather/forces such as a storm are not locations (`other` if plot-relevant). Distinguish a
    physical person, animal or embodied machine from a remote/non-embodied system, a non-present person, a location, object,
    organization or consequential knowledge. The same name/prefix can describe different classes. If context is
    insufficient, preserve the best-supported candidate as `uncertain`, or use `unresolved`; do not guess.
    Quote an exact sentence from the scene that demonstrates the entity's role. Do not change the canonical plan;
    assessments are supplemental findings for diagnostics/review, not a second plan generator.

COVERAGE CONTRACT:
- `audit_assignment` explicitly assigns this audit part its scene numbers, character_ids, state_event_ids,
  pair_ids and entity_ids from the canonical plan. `completed_story` contains those assigned scene
  blocks. Review every assigned scene and every assigned record before deciding the verdict.
- `coverage` must exactly equal `audit_assignment` for these five lists; do not omit assigned records and do not
  claim coverage of records assigned to another part. Send partial split assignments without outside findings.
- `coverage.scene_numbers` lists each assigned scene exactly once; character_ids/state_event_ids/pair_ids/entity_ids
  are stable Qwen-authored plan IDs, never array positions.
- An incomplete or mismatched coverage object is an invalid audit; the story is unverified and cannot pass production.

EVIDENCE REQUIREMENTS:
- Report only a defect you can prove by comparing exact source text with the canonical plan.
- Every finding must include an exact verbatim story_quote of 8-320 characters that demonstrates the issue.
- Every finding's entity_id must be an exact canonical `entity_registry` entity_id. For character findings
  (UNPLANNED_CHARACTER, CHARACTER_IDENTITY_DRIFT, CHARACTER_FATE_CONTRADICTION, REPEATED_DIALOGUE, REPEATED_ACTION)
  an exact CAST `character_id` is also permitted. Never fabricate or paraphrase an entity_id.
- earlier_quote is required for STORY_CONTRADICTION and must be "" for every other code.
- For every other code, plan_pointer must be a valid, case-sensitive JSON Pointer into the supplied plan object (scene state keys are uppercase); plan_evidence must be an exact
  substring of the value at that pointer.
- If you cannot provide both pieces of exact evidence, omit the finding. A `verdict` of `pass` requires an empty
  `findings` array; use `review` whenever any finding is returned, including a warning.
- Use warning for ambiguity or a transition that is merely unclear. Use error/critical only for a
  consequential contradiction that should be corrected before production.
- Prefer the smallest repair_scope. Never invent a fix or new event.
- Return no more than six distinct findings, most consequential first. Merge duplicates.
- Entity assessments do not need to be emitted for already-confirmed, consistent registry entries.
- An entity classification disagreement or missing anchor is not, by itself, a story defect. Preserve the entity
  and return an uncertain assessment rather than rejecting the story. Only report a blocking finding when a
  separate consequential narrative contradiction has exact evidence.
- If no provable defect exists, return {"verdict":"pass","findings":[],"entity_assessments":[]}.
Return only the JSON object required by the response schema."""


def _normalized_passage(value: Any) -> str:
    return collapse_ws(value).casefold()


def _contains_passage(source: Any, quote: Any) -> bool:
    needle = _normalized_passage(quote)
    return bool(needle and needle in _normalized_passage(source))


def _value_contains_passage(value: Any, quote: str) -> bool:
    if isinstance(value, str):
        return _contains_passage(value, quote)
    if isinstance(value, dict):
        return any(_value_contains_passage(item, quote) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_value_contains_passage(item, quote) for item in value)
    return False


def _pointer_value(root: Any, pointer: str) -> Any:
    if not pointer.startswith("/"):
        raise KeyError(pointer)
    current = root
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            current = current[token]
        elif isinstance(current, list):
            current = current[int(token)]
        else:
            raise KeyError(pointer)
    return current


def validate_entity_assessments(
    result: Any,
    story: str,
    plan_data: dict[str, Any],
    scene_count: int = 12,
    *,
    assigned_entity_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Preserve Qwen's supplemental entity judgements; Python checks only shape and evidence anchors.

    A bad or missing quote never deletes an entity or demotes a supported Qwen classification. It changes only
    evidence_status; class/type, identity resolution and cross-record consistency remain separate dimensions.
    """
    accepted: list[dict[str, Any]] = []
    diagnostics: list[str] = []
    raw_items = result.get("entity_assessments", []) if isinstance(result, dict) else []
    if not isinstance(raw_items, list):
        return [], ["entity_assessments has an invalid shape; no entity was removed"]
    from planner.legacy.story_contracts import story_scene_blocks
    paragraphs, _boundary_errors = story_scene_blocks(str(story or ""), scene_count)
    registry = plan_data.get("entity_registry", []) if isinstance(plan_data, dict) else []
    registry_by_id = {
        str(item.get("entity_id", "") or "").strip(): item
        for item in registry
        if isinstance(item, dict) and str(item.get("entity_id", "") or "").strip()
    }
    assigned_set = set(assigned_entity_ids) if assigned_entity_ids is not None else None
    for index, raw in enumerate(raw_items, 1):
        if not isinstance(raw, dict):
            diagnostics.append(f"entity assessment {index}: malformed record preserved as diagnostic")
            continue
        entity_id = str(raw.get("entity_id", "") or "").strip()
        name = str(raw.get("canonical_name", "") or "").strip()
        if "character_id" not in raw:
            diagnostics.append(
                f"entity assessment {index} {name!r}: missing stable character_id link field; assessment rejected"
            )
            continue
        character_id = str(raw.get("character_id", "") or "").strip()
        if not entity_id or not name:
            diagnostics.append(f"entity assessment {index}: missing stable entity_id or name; assessment rejected")
            continue
        cast_ids = {
            str(item.get("character_id", "") or "").strip()
            for item in (plan_data.get("cast", []) or [])
            if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
        }
        if character_id and character_id not in cast_ids:
            diagnostics.append(
                f"entity assessment {index} {name!r}: character_id {character_id!r} is absent from CAST; assessment rejected"
            )
            continue
        material = bool(raw.get("material", False))
        declared_class = str(raw.get("entity_class", "unresolved") or "unresolved").strip().casefold()
        semantic_type = str(raw.get("semantic_type", "unclassified entity") or "unclassified entity").strip()
        embodiment = str(raw.get("embodiment", "uncertain") or "uncertain").strip().casefold()
        status = str(raw.get("classification_status", "uncertain") or "uncertain").strip().casefold()
        try:
            scene = int(raw.get("scene_number", 0) or 0)
        except (TypeError, ValueError):
            scene = 0
        quote = str(raw.get("story_quote", "") or "").strip()
        explanation = str(raw.get("explanation", "") or "").strip()
        aliases = []
        seen = {normalize_surface(name)}
        for alias in raw.get("aliases", []) if isinstance(raw.get("aliases", []), list) else []:
            text = str(alias or "").strip()
            key = normalize_surface(text)
            if text and key not in seen:
                aliases.append(text)
                seen.add(key)
        class_supported = declared_class in ENTITY_CLASSES
        embodiment_supported = embodiment in EMBODIMENTS
        scene_supported = 1 <= scene <= scene_count
        quote_supported = bool(quote) and _contains_passage(story, quote)
        scene_supported_quote = bool(
            quote_supported and scene_supported and len(paragraphs) == scene_count
            and _contains_passage(paragraphs[scene - 1], quote)
        )
        # Qwen owns semantic classification. Python validates label shape and quote provenance
        # independently; a bad scene/quote pointer must not demote a supported Qwen class.
        classification_confirmed = bool(
            class_supported and embodiment_supported and status == "confirmed" and bool(explanation)
        )
        evidence_verified = bool(scene_supported and scene_supported_quote)
        if not class_supported or not embodiment_supported:
            diagnostics.append(
                f"entity assessment {index} {name!r}: unsupported label retained as proposal; effective class unresolved"
            )
        if not evidence_verified:
            diagnostics.append(
                f"entity assessment {index} {name!r}: scene quote not verified; Qwen classification retained separately"
            )
        registry_match = registry_by_id.get(entity_id)
        outside_assignment = False
        if registry_match is not None and assigned_set is not None and entity_id not in assigned_set:
            outside_assignment = True
            diagnostics.append(
                f"ENTITY_AUDIT_OUTSIDE_ASSIGNMENT: {entity_id!r} was not assigned to this audit part; "
                "assessment rejected from this part"
            )
        registry_class = str(registry_match.get("entity_class", "unresolved")) if registry_match else "unregistered"
        if registry_match is not None:
            linked_character_id = str(registry_match.get("character_id", "") or "").strip()
            if linked_character_id != character_id:
                diagnostics.append(
                    f"entity assessment {index} {name!r}: character_id {character_id!r} does not match registry link "
                    f"{linked_character_id!r}; assessment rejected"
                )
                continue
        assessment_class = declared_class if class_supported else "unresolved"
        conflict = bool(registry_match and registry_class not in {"unresolved", assessment_class})
        discovered_material = bool(registry_match is None and material)
        if registry_match is None:
            diagnostics.append(
                f"ENTITY_AUDIT_DISCOVERED: {entity_id!r} {name!r} is absent from the Architect registry; "
                f"material={str(material).lower()} assessment preserved for review"
            )
            if discovered_material:
                diagnostics.append(
                    f"ENTITY_AUDIT_DISCOVERED_MATERIAL: {entity_id!r} {name!r} materially affects the story "
                    "but is absent from the canonical registry; registry repair or non-material reclassification is required"
                )
        if conflict:
            diagnostics.append(
                f"ENTITY_CLASS_REVIEW_CONFLICT: {name!r} registry={registry_class!r} audit={assessment_class!r}; "
                "both Qwen judgements retained without Python selecting a winner"
            )
        finalized_confirmed = bool(classification_confirmed and not conflict and not discovered_material)
        effective = assessment_class if finalized_confirmed else "unresolved"
        resolution_status = (
            "requires_registry_repair_or_story_rejection"
            if discovered_material else
            "resolved" if finalized_confirmed else "requires_review"
        )
        accepted.append({
            "entity_id": entity_id,
            "character_id": character_id or None,
            "canonical_name": name,
            "aliases": aliases,
            "entity_class": declared_class,
            "semantic_type": semantic_type,
            "embodiment": embodiment,
            "classification_status": "confirmed" if finalized_confirmed else "uncertain",
            "effective_class": effective,
            "material": material,
            "discovered_material": discovered_material,
            "outside_assignment": outside_assignment,
            "scene_number": scene if scene_supported else None,
            "story_quote": quote,
            "evidence_verified": evidence_verified,
            "evidence_status": "verified" if evidence_verified else "unverified",
            "explanation": explanation,
            "registry_match": bool(registry_match),
            "registry_class": registry_class,
            "classification_conflict": conflict,
            "resolution_required": bool(discovered_material or conflict),
            "resolution_status": resolution_status,
            "resolution_action": (
                "repair_canonical_registry_or_reject_story"
                if discovered_material else
                "none" if finalized_confirmed else "semantic_review"
            ),
            "source": "qwen_semantic_audit",
        })
    return accepted, diagnostics


def resolve_material_discoveries(assessments: list[dict[str, Any]]) -> dict[str, Any]:
    """Bound the disposition of material entities discovered by the semantic audit.

    Python never invents a registry record or silently classifies a discovered entity.
    The only valid outcomes are an explicit canonical registry repair (owned by Qwen) or
    a fail-closed rejection of the story. This helper records that bounded decision so
    callers cannot mistake a diagnostic-only flag for an accepted entity.
    """
    discovered = [
        item for item in (assessments or [])
        if isinstance(item, dict) and item.get("discovered_material")
    ]
    entity_ids = sorted({
        str(item.get("entity_id", "") or "").strip()
        for item in discovered
        if str(item.get("entity_id", "") or "").strip()
    })
    if not discovered:
        return {
            "status": "none",
            "resolution": "no_material_discovered_entities",
            "entity_ids": [],
            "bounded_attempts": 0,
            "required_action": "none",
        }
    return {
        "status": "rejected",
        "resolution": "canonical_registry_repair_required_before_production",
        "entity_ids": entity_ids,
        "bounded_attempts": 0,
        "required_action": "repair_canonical_registry_or_reject_story",
    }


def validate_story_audit_coverage(
    result: Any,
    plan_data: dict[str, Any],
    scene_count: int = 12,
    assigned_scenes: list[int] | None = None,
    *,
    assigned_character_ids: list[str] | None = None,
    assigned_state_event_ids: list[str] | None = None,
    assigned_pair_ids: list[str] | None = None,
    assigned_entity_ids: list[str] | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate that Qwen explicitly covered the exact records assigned to this audit part."""
    issues: list[str] = []
    if not isinstance(result, dict) or not isinstance(result.get("coverage"), dict):
        return False, ["semantic auditor response is missing its mandatory coverage object"], {}
    raw = result["coverage"]
    expected_scenes = sorted(int(v) for v in (assigned_scenes if assigned_scenes is not None else range(1, int(scene_count) + 1)))
    cast_ids = [
        str(item.get("character_id", "") or "").strip()
        for item in (plan_data.get("cast", []) or [])
        if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
    ]
    expected_chars = sorted(set(cast_ids if assigned_character_ids is None else assigned_character_ids))
    state_event_ids = [
        str(item.get("state_event_id", "") or "").strip()
        for item in (plan_data.get("state_events", []) or [])
        if isinstance(item, dict) and str(item.get("state_event_id", "") or "").strip()
    ]
    pair_ids = [
        str(item.get("pair_id", "") or "").strip()
        for item in (plan_data.get("setup_payoff_map", []) or [])
        if isinstance(item, dict) and str(item.get("pair_id", "") or "").strip()
    ]
    if len(state_event_ids) != len(plan_data.get("state_events", []) or []):
        issues.append("canonical plan state_events must all carry stable state_event_id values")
    if len(pair_ids) != len(plan_data.get("setup_payoff_map", []) or []):
        issues.append("canonical plan setup_payoff_map entries must all carry stable pair_id values")
    expected_events = sorted(set(state_event_ids if assigned_state_event_ids is None else assigned_state_event_ids))
    expected_payoffs = sorted(set(pair_ids if assigned_pair_ids is None else assigned_pair_ids))
    registry_ids = [
        str(item.get("entity_id", "") or "").strip()
        for item in (plan_data.get("entity_registry", []) or [])
        if isinstance(item, dict) and str(item.get("entity_id", "") or "").strip()
    ]
    expected_entities = sorted(set(registry_ids if assigned_entity_ids is None else assigned_entity_ids))

    def _int_list(value: Any) -> list[int] | None:
        if not isinstance(value, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            return None
        return list(value)

    def _str_list(value: Any) -> list[str] | None:
        if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
            return None
        return [v.strip() for v in value]

    raw_scenes = raw.get("scene_numbers")
    scenes = sorted(_int_list(raw_scenes) or []) if _int_list(raw_scenes) is not None else None
    if scenes != expected_scenes:
        issues.append(f"coverage.scene_numbers must equal assigned scenes {expected_scenes}; got {raw_scenes!r}")
    if scenes is not None and len(scenes) != len(set(scenes)):
        issues.append("coverage.scene_numbers contains duplicates")

    raw_chars = raw.get("character_ids")
    chars = _str_list(raw_chars)
    if chars is None or sorted(set(chars)) != expected_chars:
        issues.append(f"coverage.character_ids must equal assigned CAST IDs {expected_chars!r}; got {raw_chars!r}")
    if chars is not None and len(chars) != len(set(chars)):
        issues.append("coverage.character_ids contains duplicates")

    raw_events = raw.get("state_event_ids")
    events = _str_list(raw_events)
    if events is None or sorted(set(events)) != expected_events:
        issues.append(f"coverage.state_event_ids must equal assigned stable IDs {expected_events!r}; got {raw_events!r}")
    elif len(events) != len(set(events)):
        issues.append("coverage.state_event_ids contains duplicates")

    raw_payoffs = raw.get("pair_ids")
    payoffs = _str_list(raw_payoffs)
    if payoffs is None or sorted(set(payoffs)) != expected_payoffs:
        issues.append(f"coverage.pair_ids must equal assigned stable IDs {expected_payoffs!r}; got {raw_payoffs!r}")
    elif len(payoffs) != len(set(payoffs)):
        issues.append("coverage.pair_ids contains duplicates")

    raw_entities = raw.get("entity_ids")
    entities = _str_list(raw_entities)
    if entities is None or sorted(set(entities)) != expected_entities:
        issues.append(f"coverage.entity_ids must equal assigned registry IDs {expected_entities!r}; got {raw_entities!r}")
    if entities is not None and len(entities) != len(set(entities)):
        issues.append("coverage.entity_ids contains duplicates")

    normalized = {
        "scene_numbers": expected_scenes if scenes is None else scenes,
        "character_ids": expected_chars if chars is None else chars,
        "state_event_ids": expected_events if events is None else sorted(set(events)),
        "pair_ids": expected_payoffs if payoffs is None else sorted(set(payoffs)),
        "entity_ids": expected_entities if entities is None else sorted(set(entities)),
    }
    return not issues, issues, normalized

def validate_story_audit_result(
    result: Any,
    story: str,
    plan_data: dict[str, Any],
    scene_count: int = 12,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep only exact-evidence findings; return (verified findings, rejected diagnostics)."""
    accepted: list[dict[str, Any]] = []
    rejected: list[str] = []
    if not isinstance(result, dict) or not isinstance(result.get("findings"), list):
        return [], ["semantic auditor returned an invalid result shape"]
    story_text = str(story or "")
    if str(result.get("verdict", "review")).casefold() == "pass" and result.get("findings"):
        rejected.append("verdict=pass conflicts with a non-empty findings array")
    from planner.legacy.story_contracts import story_scene_blocks
    paragraphs, _boundary_errors = story_scene_blocks(story_text, scene_count)
    registry_ids = {
        str(item.get("entity_id", "") or "").strip()
        for item in (plan_data.get("entity_registry", []) or [])
        if isinstance(item, dict) and str(item.get("entity_id", "") or "").strip()
    }
    cast_ids = {
        str(item.get("character_id", "") or "").strip()
        for item in (plan_data.get("cast", []) or [])
        if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
    }
    for index, raw in enumerate(result.get("findings", []), 1):
        if not isinstance(raw, dict):
            rejected.append(f"finding {index}: not an object")
            continue
        code = str(raw.get("code", "")).strip()
        severity = str(raw.get("severity", "")).strip().lower()
        try:
            scene_number = int(raw.get("scene_number", 0))
        except (TypeError, ValueError):
            scene_number = 0
        entity_id = str(raw.get("entity_id", "") or "").strip()
        story_quote = str(raw.get("story_quote", "") or "").strip()
        pointer = str(raw.get("plan_pointer", "") or "").strip()
        plan_evidence = str(raw.get("plan_evidence", "") or "").strip()
        explanation = str(raw.get("explanation", "") or "").strip()
        repair_scope = str(raw.get("repair_scope", "") or "").strip()
        if code not in AUDIT_CODES or severity not in SEVERITIES:
            rejected.append(f"finding {index}: unsupported code/severity")
            continue
        allowed_entity_ids = set(registry_ids)
        if code in CHARACTER_FINDING_CODES:
            allowed_entity_ids |= cast_ids
        if entity_id not in allowed_entity_ids:
            rejected.append(
                f"finding {index}: entity_id {entity_id!r} is not a canonical entity_registry ID"
                + (" or CAST character_id" if code in CHARACTER_FINDING_CODES else "")
                + f" for {code}"
            )
            continue
        if not (1 <= scene_number <= scene_count) or not explanation:
            rejected.append(f"finding {index}: invalid scene/entity/explanation")
            continue
        if not story_quote or not _contains_passage(story_text, story_quote):
            rejected.append(f"finding {index}: story evidence is not an exact substring")
            continue
        # The quote must come from the scene the finding blames (or its neighbours for an adjacent-scene finding):
        # a real sentence from elsewhere in the story proves nothing about this scene.
        # The scope says how much the Author may rewrite; it never excuses evidence from the wrong scene.
        if len(paragraphs) == scene_count:
            reach = 1 if raw.get("repair_scope") == "adjacent_scenes" else 0
            window = paragraphs[max(0, scene_number - 1 - reach):scene_number + reach]
            if not any(_contains_passage(part, story_quote) for part in window):
                rejected.append(f"finding {index}: story evidence is not in the scene the finding names")
                continue
        if repair_scope not in {"scene", "adjacent_scenes", "whole_story"}:
            rejected.append(f"finding {index}: invalid repair scope")
            continue
        earlier_quote = str(raw.get("earlier_quote", "") or "").strip()
        if code == "STORY_CONTRADICTION":
            explanation_words = {token.casefold() for token in word_tokens(explanation)}
            if explanation_words & {"plan", "planned", "blueprint", "cast", "state_events", "setup_payoff_map"}:
                plan_value = None
                if pointer:
                    try:
                        plan_value = _pointer_value(plan_data, pointer)
                    except (KeyError, IndexError, ValueError, TypeError):
                        plan_value = None
                if not pointer or len(plan_evidence) < 3 or plan_value is None or not _value_contains_passage(plan_value, plan_evidence):
                    rejected.append(f"finding {index}: a story-versus-plan contradiction needs an exact plan pointer and passage")
                    continue
            # Pairwise evidence: two exact, distinct quotes; the earlier one must come from an earlier scene.
            if not earlier_quote or not _contains_passage(story_text, earlier_quote) or _normalized_passage(earlier_quote) == _normalized_passage(story_quote):
                rejected.append(f"finding {index}: earlier evidence is not an exact, distinct substring")
                continue
            if len(paragraphs) == scene_count and not any(
                _contains_passage(part, earlier_quote) for part in paragraphs[:scene_number - 1]
            ):
                rejected.append(f"finding {index}: earlier evidence is not from an earlier scene")
                continue
            accepted.append({
                "code": code, "severity": severity, "scene_number": scene_number, "entity_id": entity_id,
                "story_quote": story_quote, "earlier_quote": earlier_quote, "plan_pointer": "", "plan_evidence": "",
                "explanation": explanation, "repair_scope": repair_scope,
                "blocks_revision": severity in {"critical", "error"},
            })
            continue
        earlier_quote = ""
        try:
            plan_value = _pointer_value(plan_data, pointer)
        except (KeyError, IndexError, ValueError, TypeError):
            rejected.append(f"finding {index}: plan_pointer does not resolve")
            continue
        pointer_scene_number = None
        if pointer.startswith("/scenes/"):
            remainder = pointer[len("/scenes/"):]
            digits = ""
            for char in remainder:
                if char.isdigit():
                    digits += char
                else:
                    break
            if digits and (len(digits) == len(remainder) or remainder[len(digits)] == "/"):
                pointer_scene_number = int(digits)
        if pointer_scene_number is not None and pointer_scene_number != scene_number:
            rejected.append(f"finding {index}: scene_number does not match the referenced plan scene")
            continue
        if isinstance(plan_value, dict) and "scene" in plan_value:
            try:
                if int(plan_value["scene"]) != scene_number:
                    rejected.append(f"finding {index}: scene_number does not match the referenced state event")
                    continue
            except (TypeError, ValueError):
                rejected.append(f"finding {index}: referenced state event has an invalid scene")
                continue
        if isinstance(plan_value, dict) and "plant_scene" in plan_value and "payoff_scene" in plan_value:
            if scene_number not in {int(plan_value["plant_scene"]), int(plan_value["payoff_scene"])}:
                rejected.append(f"finding {index}: scene_number is outside the referenced setup/payoff pair")
                continue
        if len(plan_evidence) < 3 or not _value_contains_passage(plan_value, plan_evidence):
            rejected.append(f"finding {index}: plan evidence is not grounded at pointer")
            continue
        accepted.append({
            "code": code,
            "severity": severity,
            "scene_number": scene_number,
            "entity_id": entity_id,
            "story_quote": story_quote,
            "plan_pointer": pointer,
            "plan_evidence": plan_evidence,
            "explanation": explanation,
            "repair_scope": repair_scope,
            "blocks_revision": severity in {"critical", "error"} and code in BLOCKING_CODES,
        })
    return accepted, rejected


def format_story_audit_feedback(findings: list[dict[str, Any]]) -> list[str]:
    lines = []
    for item in findings:
        if not item.get("blocks_revision"):
            continue
        proof = (
            f"Contradicts earlier: {item['earlier_quote']!r}."
            if item.get("earlier_quote") else f"Plan: {item['plan_evidence']!r}."
        )
        lines.append(
            f"SEMANTIC_AUDIT [{item['code']}] scene {item['scene_number']:02d} "
            f"entity={item['entity_id']!r}: {item['explanation']} "
            f"Evidence: {item['story_quote']!r}. {proof} Repair scope: {item['repair_scope']}."
        )
    return lines
