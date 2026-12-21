"""Shared compiler from canonical production JSON to the existing H3 runtime plan."""
from __future__ import annotations

from typing import Any, Mapping

from planner.config import H3_FPS, H3_FRAMES_PER_SHOT
from planner.production_schema import ProductionPlan


class ProductionCompiler:
    """Prepare runtime Character/Scene/Shot structures without creative rewriting."""

    def compile(self, production: ProductionPlan | Mapping[str, Any], *, input_mode: str = "imported_json") -> dict[str, Any]:
        plan = (
            production
            if isinstance(production, ProductionPlan)
            else ProductionPlan.model_validate(dict(production))
        )
        runtime = plan.to_runtime_plan()
        runtime["scenes"] = sorted(runtime.get("scenes", []) or [], key=lambda item: int(item.get("scene_number") or 0))
        scene_number_by_id = {
            str(item.get("scene_id", "")): int(item.get("scene_number") or 0)
            for item in runtime.get("scenes", []) or []
        }
        runtime["shots"] = sorted(
            runtime.get("shots", []) or [],
            key=lambda item: (scene_number_by_id.get(str(item.get("scene_id", "")), 0), int(item.get("shot_number") or 0)),
        )
        character_names = {
            item["character_id"]: item["name"] for item in runtime["characters"]
        }
        scenes_by_id = {item["scene_id"]: item for item in runtime["scenes"]}
        default_duration = float(H3_FRAMES_PER_SHOT) / float(H3_FPS)

        for scene in runtime["scenes"]:
            order = int(scene.get("scene_number") or 0)
            scene["order"] = order
            scene["scene_number"] = order
            scene["characters"] = [
                character_names.get(cid, cid) for cid in scene.get("character_ids", []) or []
            ]
            scene["shot_ids"] = [
                shot.get("shot_id")
                for shot in runtime["shots"]
                if str(shot.get("scene_id", "")) == str(scene.get("scene_id", ""))
            ]

        for global_order, shot in enumerate(runtime["shots"], start=1):
            scene = scenes_by_id.get(str(shot.get("scene_id", "")), {})
            shot["order"] = global_order  # global 1..36: the runner sorts by order alone
            shot["characters"] = [
                character_names.get(cid, cid) for cid in shot.get("character_ids", []) or []
            ]
            shot["character_ids"] = list(shot.get("character_ids", []) or [])
            shot["action_character_ids"] = [
                cid for cid in (shot.get("action_character_ids", []) or [])
                if cid in set(shot["character_ids"])
            ]
            shot["duration_seconds"] = float(shot.get("duration_seconds") or default_duration)
            shot["location"] = str(shot.get("location") or scene.get("location", "") or "")
            if not str(shot.get("time_of_day", "") or "").strip():
                shot["time_of_day"] = str(scene.get("time_of_day", "") or "")
            if not str(shot.get("weather", "") or "").strip():
                shot["weather"] = str(scene.get("weather", "") or "")
            events = []
            for event in shot.get("dialogue_events", []) or []:
                item = dict(event)
                speaker_id = str(item.get("speaker_id", "") or "").strip()
                if not speaker_id:
                    raise ValueError(f"Shot {shot.get('shot_id')} dialogue event is missing speaker_id.")
                item["speaker_id"] = speaker_id
                if not str(item.get("speaker", "") or "").strip():
                    item["speaker"] = character_names.get(speaker_id, speaker_id)
                events.append(item)
            shot["dialogue_events"] = events
            shot.setdefault("frames_per_shot", int(H3_FRAMES_PER_SHOT))
            shot.setdefault("h3_effective_frames", int(H3_FRAMES_PER_SHOT))
            shot.setdefault("h3_effective_duration_seconds", default_duration)
            shot.setdefault("workflow_mode", "auto")
            shot.setdefault("is_scene_boundary", int(shot.get("shot_number") or 0) == 1)

        runtime["production_schema_version"] = plan.schema_version
        runtime["production_source"] = str(input_mode or "imported_json")
        runtime["story"] = plan.story
        runtime["title"] = plan.title
        return runtime

    def compile_to_runtime_plan(self, production: ProductionPlan | Mapping[str, Any], *, input_mode: str = "imported_json") -> dict[str, Any]:
        return self.compile(production, input_mode=input_mode)


def compile_production_plan(production: ProductionPlan | Mapping[str, Any], *, input_mode: str = "imported_json") -> dict[str, Any]:
    return ProductionCompiler().compile(production, input_mode=input_mode)
