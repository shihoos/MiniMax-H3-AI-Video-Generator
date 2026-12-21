#!/usr/bin/env python3
"""Validate the simplified three-mode production JSON architecture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner.production_compiler import compile_production_plan
from planner.production_schema import ProductionPlan, parse_production_json, production_json_schema
from planner.story_director import StoryDirector


def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


def _schema_has_key(node, key):
    if isinstance(node, dict):
        return key in node or any(_schema_has_key(v, key) for v in node.values())
    if isinstance(node, list):
        return any(_schema_has_key(v, key) for v in node)
    return False


def _fixture():
    characters = [{
        "character_id": "char_001", "name": "Mara", "aliases": [], "description": "A courier.",
        "role": "Protagonist", "appearance": {}, "clothing": {}, "distinctive_features": [],
        "continuity_rules": [], "reference_paths": [],
    }]
    scenes = [{
        "scene_id": f"scene_{n:03d}", "scene_number": n, "location": "depot",
        "time_of_day": "night", "description": f"Mara crosses the depot in scene {n}.",
        "character_ids": ["char_001"], "continuity_notes": "", "atmosphere": "",
        "mood": "tense", "environment_details": [], "key_props": [],
    } for n in range(1, 13)]
    shots = []
    for scene_number in range(1, 13):
        for shot_number in range(1, 4):
            shots.append({
                "shot_id": f"scene_{scene_number:03d}_shot_{shot_number:03d}",
                "scene_id": f"scene_{scene_number:03d}", "shot_number": shot_number,
                "character_ids": ["char_001"], "action_character_ids": ["char_001"],
                "action": f"Mara crosses depot marker {scene_number}-{shot_number}.",
                "camera_shot": ("wide", "medium", "close-up")[shot_number - 1],
                "camera_angle": "eye level", "camera_movement": "static",
                "lens_and_depth_of_field": "normal lens", "composition_notes": "clear",
                "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
                "visual_prompt": f"Mara at depot marker {scene_number}-{shot_number} under cold light.",
                "dialogue_events": [], "continuity_notes": "",
                "continuity_start_state": {}, "continuity_end_state": {},
                "duration_seconds": 5.875, "location": "depot",
            })
    return {"title": "Depot", "story": "Mara crosses a storm-lit depot.", "characters": characters,
            "scenes": scenes, "shots": shots}


class FakeDirectorBackend:
    def __init__(self):
        self.calls = []
        self.schemas = []

    def _chat_json(self, system, user, **kwargs):
        self.calls.append(kwargs.get("call_name", ""))
        self.schemas.append(kwargs.get("response_schema"))
        payload = json.loads(user)
        if kwargs.get("call_name") == "story_director_overview":
            fixture = _fixture()
            return {"title": "Depot", "story": payload["story"],
                    "characters": fixture["characters"], "scenes": fixture["scenes"]}
        fixture = _fixture()
        requested = {scene["scene_id"] for scene in payload["scenes"]}
        shots = [shot for shot in fixture["shots"] if shot["scene_id"] in requested]
        return {"shots": shots}


def test_production_schema_is_shared_and_provider_compatible():
    schema = production_json_schema()
    _assert(_schema_has_key(schema, "characters") and _schema_has_key(schema, "shots"),
            "production schema must define characters, scenes and shots")
    _assert(not _schema_has_key(schema, "uniqueItems"),
            "vLLM-compatible production schema must not contain uniqueItems")
    plan = ProductionPlan.model_validate(_fixture())
    _assert(len(plan.scenes) == 12 and len(plan.shots) == 36,
            "production topology must remain 12 scenes x 3 shots")
    parsed = parse_production_json(json.dumps(_fixture()))
    _assert(parsed.title == "Depot", "pasted production JSON must parse through the same schema")


def test_qwen_conversion_uses_four_calls_and_no_repair_agent():
    backend = FakeDirectorBackend()
    plan = StoryDirector(backend=backend).convert_story("Mara crosses a storm-lit depot.")
    _assert(len(backend.calls) == 4 and backend.calls[0] == "story_director_overview"
            and backend.calls[1:] == [
                "story_director_shots_1", "story_director_shots_2", "story_director_shots_3",
            ], f"unexpected conversion calls: {backend.calls!r}")
    _assert(all(not _schema_has_key(schema, "uniqueItems") for schema in backend.schemas),
            "conversion response schemas must be vLLM compatible")
    _assert(len(plan.scenes) == 12 and len(plan.shots) == 36,
            "conversion must maintain the canonical production topology")


def test_production_compiler_produces_runtime_plan():
    plan = compile_production_plan(_fixture())
    _assert(len(plan["characters"]) == 1 and len(plan["scenes"]) == 12 and len(plan["shots"]) == 36,
            "compiler must preserve the production plan topology")
    _assert(plan["shots"][0]["characters"] == ["Mara"]
            and plan["shots"][0]["action_character_ids"] == ["char_001"],
            "compiler must attach runtime character names without changing stable IDs")
    _assert(plan["shots"][0]["frames_per_shot"] > 0 and plan["shots"][0]["h3_effective_duration_seconds"] > 0,
            "compiler must provide H3 timing defaults")
    _assert(plan["shots"][0]["order"] == 1 and plan["scenes"][0]["order"] == 1,
            "compiler must map shot_number/scene_number to runtime order")
    _assert(plan["shots"][0]["camera_angle"] == "eye level",
            "compiler must preserve camera_angle through runtime binding")
    _assert(plan["shots"][0]["duration_seconds"] > 0,
            "compiler must provide a runtime duration")


def test_runtime_contracts_accept_action_subset_and_remote_dialogue():
    data = _fixture()
    data["shots"][0]["action_character_ids"] = []
    data["shots"][0]["dialogue_events"] = [{
        "speaker_id": "narrator", "speaker": "Narrator", "text": "The storm closes in.",
        "delivery": "voice_over",
    }]
    plan = ProductionPlan.model_validate(data)
    runtime = compile_production_plan(plan)
    _assert(runtime["shots"][0]["action_character_ids"] == [], "empty action subset must survive compilation")
    _assert(runtime["shots"][0]["dialogue_events"][0]["speaker_id"] == "narrator",
            "remote/narrator dialogue identity must survive compilation")
    _assert(runtime["shots"][0]["dialogue_events"][0]["delivery"] == "voice_over",
            "extended dialogue delivery types must survive compilation")


def test_imported_json_is_normalized_and_environment_shots_stay_empty():
    data = _fixture()
    for shot in data["shots"]:
        if shot["scene_id"] == "scene_001" and shot["shot_number"] == 1:
            shot["character_ids"] = []
            shot["action_character_ids"] = []
    data["scenes"] = list(reversed(data["scenes"]))
    data["shots"] = list(reversed(data["shots"]))
    plan = ProductionPlan.model_validate(data)
    runtime = compile_production_plan(plan)
    assert [scene["scene_number"] for scene in runtime["scenes"]] == list(range(1, 13))
    assert [shot["order"] for shot in runtime["shots"][:3]] == [1, 2, 3]
    assert runtime["shots"][0]["character_ids"] == []
    assert runtime["shots"][0]["action_character_ids"] == []


def test_schema_rejects_inconsistent_character_membership_and_empty_direction():
    data = _fixture()
    data["scenes"][0]["character_ids"] = []
    try:
        ProductionPlan.model_validate(data)
    except Exception:
        pass
    else:
        raise AssertionError("shot character absent from parent scene must be rejected")
    data = _fixture()
    data["shots"][0]["action"] = ""
    data["shots"][0]["visual_prompt"] = ""
    try:
        ProductionPlan.model_validate(data)
    except Exception:
        pass
    else:
        raise AssertionError("empty shot direction must be rejected")


def main():
    tests = [test_production_schema_is_shared_and_provider_compatible,
             test_qwen_conversion_uses_four_calls_and_no_repair_agent,
             test_production_compiler_produces_runtime_plan,
             test_runtime_contracts_accept_action_subset_and_remote_dialogue,
             test_imported_json_is_normalized_and_environment_shots_stay_empty,
             test_schema_rejects_inconsistent_character_membership_and_empty_direction]
    for test in tests:
        test()
    print(f"Story mode validation PASSED ({len(tests)} checks).")


if __name__ == "__main__":
    main()
