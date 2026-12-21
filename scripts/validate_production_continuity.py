from __future__ import annotations

import copy
import sys
import tempfile
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner.config import H3_FRAMES_PER_SHOT
from planner.production_compiler import compile_production_plan
from planner.production_schema import ProductionPlan
from pipeline.continuity_ledger import ContinuityLedger
from pipeline.dialogue_timeline import DialogueTimeline
from pipeline.timeline import ProductionTimeline
from schemas.shot import Shot


def fixture_plan() -> ProductionPlan:
    characters = [{
        "character_id": "char_alex", "name": "Alex", "role": "protagonist",
        "description": "A determined young man.", "personality": "Focused.",
        "appearance": {"hair": "short dark hair"}, "clothing": {"jacket": "navy"},
    }]
    scenes = [{
        "scene_id": f"scene_{n:03d}", "scene_number": n,
        "location": "station" if n == 1 else "alley",
        "time_of_day": "night", "description": f"Scene {n}.",
        "character_ids": ["char_alex"], "mood": "urgent",
    } for n in range(1, 13)]
    shots = []
    for scene_number in range(1, 13):
        for shot_number in range(1, 4):
            shots.append({
                "shot_id": f"scene_{scene_number:03d}_shot_{shot_number:03d}",
                "scene_id": f"scene_{scene_number:03d}", "shot_number": shot_number,
                "character_ids": ["char_alex"], "action_character_ids": ["char_alex"],
                "action": "Alex moves through the scene.", "camera_shot": "wide",
                "camera_angle": "eye level", "camera_movement": "tracking",
                "lens_and_depth_of_field": "deep focus", "composition_notes": "leading lines",
                "lighting": "cool overhead light", "color_temperature": "cool", "mood": "urgent",
                "visual_prompt": "Alex moves through the scene.",
                "dialogue_events": [{
                    "speaker_id": "char_alex", "speaker": "Alex",
                    "text": '"We have to go now."', "delivery": "in_person",
                }],
                "continuity_start_state": {
                    "location": "station" if scene_number == 1 else "alley",
                    "state_description": "steady",
                },
                "continuity_end_state": {
                    "location": "station" if scene_number == 1 else "alley",
                    "state_description": "steady",
                },
                "continuity_notes": "Preserve continuity.",
            })
    return ProductionPlan.model_validate({
        "title": "Continuity", "story": "Alex crosses the station.",
        "characters": characters, "scenes": scenes, "shots": shots,
    })


def main() -> None:
    plan = compile_production_plan(fixture_plan())
    first = plan["shots"][0]
    second = plan["shots"][1]
    assert first["order"] == 1 and first["camera_angle"] == "eye level"
    assert isinstance(first["continuity_start_state"], dict)
    assert isinstance(first["continuity_end_state"], dict)

    shot_fields = {field.name for field in fields(Shot)}
    shot_obj = Shot(**{key: value for key, value in first.items() if key in shot_fields})
    prompt_text = shot_obj.h3_prompt()
    assert '"We have to go now."' in prompt_text and "Angle: eye level" in prompt_text

    source_dialogue = DialogueTimeline.snapshot_source_dialogue(plan)
    DialogueTimeline(plan["characters"]).apply_to_plan(plan)
    DialogueTimeline.assert_source_dialogue_preserved(plan, source_dialogue)

    for variant in ('  "padded"  ', 'line one\nline two', "\u201cWe have to go now.\u201d", "ok"):
        trial = copy.deepcopy(plan)
        trial["shots"][0]["dialogue_events"][0]["text"] = variant
        snap = DialogueTimeline.snapshot_source_dialogue(trial)
        DialogueTimeline(trial["characters"]).apply_to_plan(trial)
        DialogueTimeline.assert_source_dialogue_preserved(trial, snap)

    for tamper in ("drop", "alter"):
        broken = copy.deepcopy(plan)
        if tamper == "drop":
            broken["shots"][0]["dialogue_events"] = []
        else:
            broken["shots"][0]["dialogue_events"][0]["text"] += " (edited)"
        try:
            DialogueTimeline.assert_source_dialogue_preserved(broken, source_dialogue)
        except ValueError:
            pass
        else:
            raise AssertionError(f"dialogue guard accepted a {tamper}ped dialogue event")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ledger = ContinuityLedger(root, "validation")
        ledger.apply(plan, plan["characters"])
        ContinuityLedger.validate(plan)

        boundary_plan = copy.deepcopy(plan)
        boundary_plan["shots"] = [first, boundary_plan["shots"][3]]
        ledger2 = ContinuityLedger(root, "validation_boundary")
        ledger2.apply(boundary_plan, plan["characters"])
        boundary_shot = boundary_plan["shots"][1]
        assert boundary_shot["is_scene_boundary"] is True
        assert boundary_shot["continuity_start_state"]["scene_boundary_reset"] is True

        bad = copy.deepcopy(second)
        bad["continuity_start_state"] = {"state_description": "wrong"}
        try:
            ContinuityLedger.validate_proposed({"shots": [first, bad]})
        except Exception:
            pass
        else:
            raise AssertionError("Continuity mismatch was not rejected.")

    assert DialogueTimeline.h3_legal_frames(5.0) == H3_FRAMES_PER_SHOT
    assert DialogueTimeline.h3_legal_frames(15.0) == 362
    timing_plan = {"shots": [{"shot_id": "timing_001", "scene_id": "timing_scene", "order": 1, "duration_seconds": 5.2}]}
    ProductionTimeline(timing_plan).build()
    timing_shot = timing_plan["shots"][0]
    assert timing_shot["frames_per_shot"] == H3_FRAMES_PER_SHOT
    assert abs(timing_shot["h3_effective_duration_seconds"] - timing_shot["duration_seconds"]) < 5e-5

    print("PRODUCTION CONTINUITY VALIDATION PASSED")
    print("P0/P1/P2 regression gates PASSED.")


if __name__ == "__main__":
    main()
