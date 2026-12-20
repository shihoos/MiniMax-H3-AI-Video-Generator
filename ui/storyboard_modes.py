"""Three production-input modes: Groq story, local-Qwen conversion, pasted JSON."""
from __future__ import annotations

from typing import Any

from planner.groq_provider import GroqProvider
from planner.production_compiler import compile_production_plan
from planner.production_schema import ProductionPlan, parse_production_json
from planner.story_director import StoryDirector


def generate_story_with_groq(instruction: str, *, progress_callback=None) -> str:
    return GroqProvider().generate_story(instruction, progress_callback=progress_callback)


def convert_story_with_qwen(story: str, *, title: str = "", progress_callback=None) -> dict[str, Any]:
    plan = StoryDirector().convert_story(story, title=title, progress_callback=progress_callback)
    return plan.model_dump(mode="python")


def convert_story_with_groq(story: str, *, title: str = "", progress_callback=None) -> dict[str, Any]:
    plan = GroqProvider().convert_story(story, title=title, progress_callback=progress_callback)
    return plan.model_dump(mode="python")


def import_production_json(raw: str | bytes) -> dict[str, Any]:
    return parse_production_json(raw).model_dump(mode="python")


def prepare_render_plan(production: ProductionPlan | dict[str, Any]) -> dict[str, Any]:
    return compile_production_plan(production)
