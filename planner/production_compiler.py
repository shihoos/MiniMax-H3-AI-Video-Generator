"""Shared compiler from canonical production JSON to the existing H3 runtime plan."""
from __future__ import annotations

from typing import Any, Mapping

from planner.config import H3_FPS, H3_FRAMES_PER_SHOT
from planner.production_schema import ProductionPlan


class ProductionCompiler:
    """Prepare runtime Character/Scene/Shot structures without creative rewriting."""

    def compile(self, production: ProductionPlan | Mapping[str, Any]) -> dict[str, Any]:
        plan = (
            production
            if isinstance(production, ProductionPlan)
            else ProductionPlan.model_validate(dict(production))
        )
        runtime = plan.to_runtime_plan()
        character_names = {
            item["character_id"]: item["name"] for item in runtime["characters"]
        }
        scenes_by_id = {item["scene_id"]: item for item in runtime["scenes"]}
        for scene in runtime["scenes"]:
            scene["characters"] = [
                character_names.get(cid, cid) for cid in scene.get("character_ids", []) or []
            ]
        default_duration = float(H3_FRAMES_PER_SHOT) / float(H3_FPS)
        for shot in runtime["shots"]:
            scene = scenes_by_id.get(str(shot.get("scene_id", "")), {})
            shot["characters"] = [
                character_names.get(cid, cid) for cid in shot.get("character_ids", []) or []
            ]
            shot["duration_seconds"] = float(shot.get("duration_seconds") or default_duration)
            if not shot.get("location"):
                shot["location"] = str(scene.get("location", "") or "")
            shot.setdefault("frames_per_shot", int(H3_FRAMES_PER_SHOT))
            shot.setdefault("h3_effective_frames", int(H3_FRAMES_PER_SHOT))
            shot.setdefault("h3_effective_duration_seconds", default_duration)
        runtime["production_schema_version"] = plan.schema_version
        runtime["story"] = plan.story
        return runtime

    def compile_to_runtime_plan(self, production: ProductionPlan | Mapping[str, Any]) -> dict[str, Any]:
        return self.compile(production)


def compile_production_plan(production: ProductionPlan | Mapping[str, Any]) -> dict[str, Any]:
    return ProductionCompiler().compile(production)
