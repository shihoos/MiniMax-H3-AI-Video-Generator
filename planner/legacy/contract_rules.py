"""Small deterministic structural rules returning typed findings.

These rules validate explicit IDs, references, presence and lifecycle declarations.
They never infer identities from names, aliases, dialogue or prose.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from planner.legacy.findings import Finding, FindingCode, FindingRegistry, FindingSeverity


def _facts(plan: Any) -> dict[str, Any]:
    if hasattr(plan, "model_dump"):
        return dict(plan.model_dump(mode="python"))
    if isinstance(plan, Mapping):
        return dict(plan)
    if hasattr(plan, "to_dict"):
        return dict(plan.to_dict())
    raise TypeError("plan must be a canonical plan, Pydantic model or mapping")


def _cast(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(item) for item in (payload.get("cast", []) or []) if isinstance(item, Mapping)]


def _registry(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(item) for item in (payload.get("entity_registry", []) or []) if isinstance(item, Mapping)]


def _events(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(item) for item in (payload.get("state_events", []) or []) if isinstance(item, Mapping)]


def _pairs(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(item) for item in (payload.get("setup_payoff_map", []) or []) if isinstance(item, Mapping)]


def _scenes(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = payload.get("scenes", []) or []
    if isinstance(raw, Mapping):
        result = []
        for number, state in sorted(raw.items(), key=lambda row: int(row[0])):
            state = dict(state) if isinstance(state, Mapping) else {}
            def ids(key: str) -> list[str]:
                value = state.get(key, [])
                if isinstance(value, (list, tuple)):
                    return [str(v) for v in value if str(v).strip()]
                text = str(value or "").strip()
                if not text or text.casefold() == "none":
                    return []
                return [p.strip() for p in text.split(",") if p.strip() and p.strip().casefold() != "none"]
            result.append({
                "number": int(number),
                "on_screen_character_ids": ids("ON_SCREEN_CHARACTER_IDS") or ids("ON_SCREEN_PRESENT"),
                "entry_present_ids": ids("ENTRY_PRESENT_IDS") or ids("ENTRY_PRESENT"),
                "exit_present_ids": ids("EXIT_PRESENT_IDS") or ids("EXIT_PRESENT"),
                "event": state.get("EVENT", state.get("event", "")),
                "purpose": state.get("PURPOSE", state.get("purpose", "")),
            })
        return result
    result = []
    for index, scene in enumerate(raw, 1):
        scene = dict(scene) if isinstance(scene, Mapping) else {}
        result.append({
            "number": int(scene.get("number", index)),
            "on_screen_character_ids": [str(v) for v in (scene.get("on_screen_character_ids", scene.get("ON_SCREEN_CHARACTER_IDS", [])) or [])],
            "entry_present_ids": [str(v) for v in (scene.get("entry_present_ids", scene.get("ENTRY_PRESENT_IDS", [])) or [])],
            "exit_present_ids": [str(v) for v in (scene.get("exit_present_ids", scene.get("EXIT_PRESENT_IDS", [])) or [])],
            "event": str(scene.get("event", scene.get("EVENT", "")) or ""),
            "purpose": str(scene.get("purpose", scene.get("PURPOSE", "")) or ""),
        })
    return result


def rule_duplicate_character_ids(payload: Mapping[str, Any]) -> list[Finding]:
    data = _facts(payload)
    cast_ids = [str(item.get("character_id", "") or "").strip() for item in _cast(data)]
    entity_ids = [str(item.get("entity_id", "") or "").strip() for item in _registry(data)]
    event_ids = [str(item.get("state_event_id", "") or "").strip() for item in _events(data)]
    pair_ids = [str(item.get("pair_id", "") or "").strip() for item in _pairs(data)]
    findings: list[Finding] = []
    for label, values, code in (
        ("character_id", cast_ids, FindingCode.DUPLICATE_CHARACTER_ID),
        ("entity_id", entity_ids, FindingCode.CAST_DUPLICATE),
        ("state_event_id", event_ids, FindingCode.STATE_EVENT),
        ("pair_id", pair_ids, FindingCode.SETUP_PAYOFF_MAP),
    ):
        seen = set()
        for value in values:
            if not value:
                continue
            if value in seen:
                findings.append(Finding(
                    code=code,
                    message=f"duplicate stable {label} {value!r}",
                    fields=(label,),
                    repairable=True,
                    repair_scope=(label,),
                ))
            seen.add(value)
    return findings


def rule_unknown_character_references(payload: Mapping[str, Any]) -> list[Finding]:
    data = _facts(payload)
    known = {str(item.get("character_id", "") or "").strip() for item in _cast(data)}
    findings: list[Finding] = []
    for scene in _scenes(data):
        for field in ("on_screen_character_ids", "entry_present_ids", "exit_present_ids"):
            for cid in scene.get(field, []) or []:
                if str(cid) not in known:
                    findings.append(Finding(
                        code=FindingCode.UNKNOWN_CHARACTER_REFERENCE,
                        message=f"scene {scene.get('number')} {field} references unknown character_id {cid!r}",
                        characters=(str(cid),),
                        scenes=(int(scene.get("number", 0) or 0),),
                        fields=(field,),
                        repair_scope=(field,),
                    ))
    return findings


def rule_character_fate_consistency(payload: Mapping[str, Any]) -> list[Finding]:
    data = _facts(payload)
    findings: list[Finding] = []
    scenes = _scenes(data)
    for member in _cast(data):
        cid = str(member.get("character_id", "") or "").strip()
        fate = str(member.get("fate_status", "") or "").strip().casefold()
        death_scene = member.get("death_scene")
        requires_death = fate in {"dead", "terminated", "destroyed"}
        if requires_death and not isinstance(death_scene, int):
            findings.append(Finding(
                code=FindingCode.CHARACTER_FATE_ALIGNMENT,
                message=f"CAST character {cid!r} fate_status={fate!r} requires an integer death_scene",
                characters=(cid,),
                fields=("fate_status", "death_scene"),
                repair_scope=("fate_status", "death_scene"),
            ))
        if not requires_death and death_scene is not None:
            findings.append(Finding(
                code=FindingCode.CHARACTER_FATE_ALIGNMENT,
                message=f"CAST character {cid!r} has death_scene but fate_status={fate!r}",
                characters=(cid,),
                fields=("fate_status", "death_scene"),
                repair_scope=("fate_status", "death_scene"),
            ))
        if isinstance(death_scene, int) and 1 <= death_scene <= max(1, len(scenes)):
            for scene in scenes:
                if int(scene.get("number", 0)) > death_scene and cid in (scene.get("on_screen_character_ids", []) or []):
                    findings.append(Finding(
                        code=FindingCode.CHARACTER_FATE_ALIGNMENT,
                        message=f"CAST character {cid!r} appears on screen in scene {scene.get('number')} after death_scene {death_scene}",
                        characters=(cid,),
                        scenes=(int(scene.get("number", 0)),),
                        fields=("on_screen_character_ids", "death_scene"),
                        repair_scope=("on_screen_character_ids", "death_scene"),
                    ))
    return findings


def rule_scene_presence_consistency(payload: Mapping[str, Any]) -> list[Finding]:
    data = _facts(payload)
    scenes = _scenes(data)
    findings: list[Finding] = []
    for previous, current in zip(scenes, scenes[1:]):
        prev_exit = list(previous.get("exit_present_ids", []) or [])
        cur_entry = list(current.get("entry_present_ids", []) or [])
        if cur_entry != prev_exit:
            findings.append(Finding(
                code=FindingCode.SCENE_PRESENCE_INCONSISTENT,
                message=f"scene {current.get('number')} entry_present_ids does not inherit scene {previous.get('number')} exit_present_ids",
                scenes=(int(current.get("number", 0) or 0),),
                fields=("entry_present_ids",),
            ))
    return findings


def rule_state_event_reference_consistency(payload: Mapping[str, Any]) -> list[Finding]:
    data = _facts(payload)
    cast_ids = {str(item.get("character_id", "") or "").strip() for item in _cast(data)}
    entity_ids = {str(item.get("entity_id", "") or "").strip() for item in _registry(data)}
    scenes = _scenes(data)
    scene_numbers = {int(scene.get("number", 0)) for scene in scenes}
    scene_event_ids = {f"scene_{number:02d}_event": number for number in scene_numbers}
    findings: list[Finding] = []
    for event in _events(data):
        eid = str(event.get("state_event_id", "") or "").strip()
        scene = event.get("scene")
        if not isinstance(scene, int) or scene not in scene_numbers:
            findings.append(Finding(
                code=FindingCode.STATE_EVENT,
                message=f"state event {eid!r} references unknown scene {scene!r}",
                events=(eid,),
                fields=("scene",),
            ))
        entity_id = str(event.get("entity_id", "") or "").strip()
        if entity_id not in entity_ids:
            findings.append(Finding(
                code=FindingCode.STATE_EVENT,
                message=f"state event {eid!r} references unknown registry entity_id {entity_id!r}",
                events=(eid,),
                entities=(entity_id,),
                fields=("entity_id",),
            ))
        actor_id = str(event.get("actor_id", "") or "").strip()
        if actor_id and actor_id not in cast_ids and actor_id not in entity_ids:
            findings.append(Finding(
                code=FindingCode.STATE_EVENT,
                message=f"state event {eid!r} references unknown actor_id {actor_id!r}",
                events=(eid,),
                characters=(actor_id,),
                fields=("actor_id",),
            ))
        scene_event_id = str(event.get("scene_event_id", "") or "").strip()
        if scene_event_id:
            if scene_event_id not in scene_event_ids:
                findings.append(Finding(
                    code=FindingCode.STATE_EVENT_REFERENCE_INVALID,
                    message=f"state event {eid!r} references unknown scene_event_id {scene_event_id!r}",
                    events=(eid,),
                    fields=("scene_event_id",),
                ))
            elif isinstance(scene, int) and scene_event_ids[scene_event_id] != scene:
                findings.append(Finding(
                    code=FindingCode.STATE_EVENT_REFERENCE_INVALID,
                    message=f"state event {eid!r} scene_event_id {scene_event_id!r} belongs to scene {scene_event_ids[scene_event_id]}, declared scene {scene}",
                    events=(eid,),
                    scenes=(int(scene),),
                    fields=("scene_event_id", "scene"),
                ))
    return findings


def rule_entity_link_consistency(payload: Mapping[str, Any]) -> list[Finding]:
    data = _facts(payload)
    cast_ids = {str(item.get("character_id", "") or "").strip() for item in _cast(data)}
    registry_ids = {str(item.get("entity_id", "") or "").strip() for item in _registry(data)}
    linked_cast = {
        str(item.get("character_id", "") or "").strip()
        for item in _registry(data)
        if str(item.get("character_id", "") or "").strip() in cast_ids
    }
    findings: list[Finding] = []
    for member in _cast(data):
        cid = str(member.get("character_id", "") or "").strip()
        if cid and cid not in linked_cast:
            findings.append(Finding(
                code=FindingCode.ENTITY_REGISTRY,
                message=f"CAST character_id {cid!r} has no linked entity_registry record",
                characters=(cid,),
                fields=("entity_registry", "character_id"),
            ))
    for record in _registry(data):
        cid = str(record.get("character_id", "") or "").strip()
        if cid and cid not in cast_ids:
            findings.append(Finding(
                code=FindingCode.ENTITY_REGISTRY,
                message=f"entity {record.get('entity_id')!r} links unknown CAST character_id {cid!r}",
                characters=(cid,),
                entities=(str(record.get("entity_id", "") or ""),),
                fields=("character_id",),
            ))
    return findings


def rule_setup_payoff_references(payload: Mapping[str, Any]) -> list[Finding]:
    data = _facts(payload)
    scene_count = max(1, len(_scenes(data)))
    findings: list[Finding] = []
    for pair in _pairs(data):
        pid = str(pair.get("pair_id", "") or "").strip()
        plant = pair.get("plant_scene")
        payoff = pair.get("payoff_scene")
        if not isinstance(plant, int) or not isinstance(payoff, int) or not (1 <= plant < payoff <= scene_count):
            findings.append(Finding(
                code=FindingCode.SETUP_PAYOFF_REFERENCE_INVALID,
                message=f"setup/payoff {pid!r} has invalid plant/payoff scene ordering {plant!r}->{payoff!r}",
                pairs=(pid,),
                fields=("plant_scene", "payoff_scene"),
            ))
    return findings


def build_default_rule_registry() -> FindingRegistry:
    registry = FindingRegistry()
    registry.register(FindingCode.DUPLICATE_CHARACTER_ID, rule_duplicate_character_ids)
    registry.register(FindingCode.UNKNOWN_CHARACTER_REFERENCE, rule_unknown_character_references)
    registry.register(FindingCode.CHARACTER_FATE_ALIGNMENT, rule_character_fate_consistency)
    registry.register(FindingCode.SCENE_PRESENCE_INCONSISTENT, rule_scene_presence_consistency)
    registry.register(FindingCode.STATE_EVENT_CAUSE_ALIGNMENT, rule_state_event_reference_consistency)
    registry.register(FindingCode.ENTITY_REFERENCE_UNRESOLVED, rule_entity_link_consistency)
    registry.register(FindingCode.SETUP_PAYOFF_REFERENCE_INVALID, rule_setup_payoff_references)
    return registry


def run_story_contract_rules(plan: Any) -> list[Finding]:
    data = _facts(plan)
    return build_default_rule_registry().run(data)
