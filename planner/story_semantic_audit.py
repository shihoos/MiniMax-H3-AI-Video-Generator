"""Evidence-grounded semantic verification for the Qwen Director.

The model judges narrative meaning; this module verifies that each finding is grounded in
exact story/plan evidence and points to a valid canonical plan location. It does not use
regex to decide whether prose semantically proves a transition or payoff.
"""
from __future__ import annotations

from typing import Any
import json
import re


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
}
BLOCKING_CODES = set(AUDIT_CODES)
SEVERITIES = {"critical", "error", "warning"}


def story_audit_schema(scene_count: int = 12) -> dict[str, Any]:
    finding = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "enum": sorted(AUDIT_CODES)},
            "severity": {"type": "string", "enum": sorted(SEVERITIES)},
            "scene_number": {"type": "integer", "minimum": 1, "maximum": scene_count},
            "entity_id": {"type": "string", "maxLength": 100},
            "story_quote": {"type": "string", "minLength": 8, "maxLength": 320},
            "plan_pointer": {"type": "string", "maxLength": 180},
            "plan_evidence": {"type": "string", "maxLength": 240},
            "earlier_quote": {"type": "string", "maxLength": 160},
            "explanation": {"type": "string", "minLength": 8, "maxLength": 240},
            "repair_scope": {"type": "string", "enum": ["scene", "adjacent_scenes", "whole_story"]},
        },
        "required": [
            "code", "severity", "scene_number", "entity_id", "story_quote",
            "plan_pointer", "plan_evidence", "earlier_quote", "explanation", "repair_scope",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "review"]},
            "findings": {"type": "array", "maxItems": 4, "items": finding},
        },
        "required": ["verdict", "findings"],
        "additionalProperties": False,
    }


def story_audit_system_prompt() -> str:
    return """You are an independent semantic continuity auditor for a short-film story.
Compare the completed story against the supplied canonical StoryPlan and source premise.

Your task is to detect only consequential factual, state, identity, chronology or causal defects.
Do NOT grade prose style, word choice, sentence structure, movement verbs, PURPOSE length, or whether
the author used a particular phrase. Natural-language paraphrase is valid when it preserves meaning.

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
7. Causality and drama: a scene materially contradicts its planned event/next cause; Scene 10 does not
   enact the protagonist's planned irreversible choice; Scene 11 does not show its consequence; Scene 12
   contradicts rather than resolves the established conflict.
8. Story contradictions (STORY_CONTRADICTION): a later scene contradicts a concrete fact the story itself
   established in an earlier scene: time of day or duration, a person's appearance or name, a quantity, a
   skill or knowledge. These usually appear in the middle scenes against facts set in scenes 2-4, so compare
   those scenes first. Put the later sentence in story_quote and the earlier sentence it contradicts in
   earlier_quote (both exact; the earlier one must come from an earlier scene). Leave plan_pointer and
   plan_evidence empty for this code. An intentional reveal, lie or change that the story explains is NOT a
   contradiction.
9. Unseeded entities: a newly invented named person, organization, facility or protocol materially enters
   the story without source/plan support. Do not flag ordinary nouns, generic roles or incidental mentions.

EVIDENCE REQUIREMENTS:
- Report only a defect you can prove by comparing exact source text with the canonical plan.
- Every finding must include an exact verbatim story_quote of 8-320 characters that demonstrates the issue.
- earlier_quote is required for STORY_CONTRADICTION and must be "" for every other code.
- For every other code, plan_pointer must be a valid, case-sensitive JSON Pointer into the supplied plan object (scene state keys are uppercase); plan_evidence must be an exact
  substring of the value at that pointer.
- If you cannot provide both pieces of exact evidence, omit the finding.
- Use warning for ambiguity or a transition that is merely unclear. Use error/critical only for a
  consequential contradiction that should be corrected before production.
- Prefer the smallest repair_scope. Never invent a fix or new event.
- Return no more than four distinct findings, most consequential first. Merge duplicates.
- If no provable defect exists, return {"verdict":"pass","findings":[]}.
Return only the JSON object required by the response schema."""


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
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", story_text) if part.strip()]
    for index, raw in enumerate(result.get("findings", [])[:4], 1):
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
        if not (1 <= scene_number <= scene_count) or not entity_id or len(explanation) < 8:
            rejected.append(f"finding {index}: invalid scene/entity/explanation")
            continue
        if len(story_quote) < 8 or story_quote not in story_text:
            rejected.append(f"finding {index}: story evidence is not an exact substring")
            continue
        # The quote must come from the scene the finding blames (or its neighbours for an adjacent-scene finding):
        # a real sentence from elsewhere in the story proves nothing about this scene.
        # The scope says how much the Author may rewrite; it never excuses evidence from the wrong scene.
        if len(paragraphs) == scene_count:
            reach = 1 if raw.get("repair_scope") in {"adjacent_scenes", "whole_story"} else 0
            window = paragraphs[max(0, scene_number - 1 - reach):scene_number + reach]
            if not any(story_quote in part for part in window):
                rejected.append(f"finding {index}: story evidence is not in the scene the finding names")
                continue
        if repair_scope not in {"scene", "adjacent_scenes", "whole_story"}:
            rejected.append(f"finding {index}: invalid repair scope")
            continue
        earlier_quote = str(raw.get("earlier_quote", "") or "").strip()
        if code == "STORY_CONTRADICTION":
            # Pairwise evidence: two exact, distinct quotes; the earlier one must come from an earlier scene.
            if len(earlier_quote) < 8 or earlier_quote not in story_text or earlier_quote == story_quote:
                rejected.append(f"finding {index}: earlier evidence is not an exact, distinct substring")
                continue
            if len(paragraphs) == scene_count and not any(
                earlier_quote in part for part in paragraphs[:scene_number - 1]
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
        pointer_scene = re.match(r"^/scenes/(\d+)(?:/|$)", pointer)
        if pointer_scene and int(pointer_scene.group(1)) != scene_number:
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
        if isinstance(plan_value, (dict, list)):
            comparable = json.dumps(plan_value, ensure_ascii=False, sort_keys=True)
        else:
            comparable = str(plan_value)
        if len(plan_evidence) < 3 or plan_evidence not in comparable:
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
