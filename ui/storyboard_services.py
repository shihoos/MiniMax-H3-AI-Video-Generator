"""Lightweight presentation and provider service helpers for the Gradio UI."""
from __future__ import annotations

from typing import Any, Mapping

from planner.groq_provider import GroqProvider
from planner.production_compiler import compile_production_plan
from planner.production_schema import ProductionPlan, parse_production_json
from planner.story_director import StoryDirector


def generate_story_with_groq(instruction: str, *, api_key: str = "", progress_callback=None) -> str:
    return GroqProvider(api_key or None).generate_story(instruction, progress_callback=progress_callback)


def convert_story_with_qwen(story: str, *, title: str = "", progress_callback=None) -> dict[str, Any]:
    plan = StoryDirector().convert_story(story, title=title, progress_callback=progress_callback)
    return plan.model_dump(mode="python")


def convert_story_with_groq(story: str, *, api_key: str = "", title: str = "", progress_callback=None) -> dict[str, Any]:
    plan = GroqProvider(api_key or None).convert_story(story, title=title, progress_callback=progress_callback)
    return plan.model_dump(mode="python")


def import_production_json(raw: str | bytes) -> dict[str, Any]:
    return parse_production_json(raw).model_dump(mode="python")


def prepare_render_plan(production: ProductionPlan | dict[str, Any]) -> dict[str, Any]:
    return compile_production_plan(production)


def runtime_status_cards(report: Mapping[str, Any]) -> tuple[str, str]:
    """Return the two markdown cards for runtime and VLM status."""
    gpus = report.get("gpus", []) or []
    gpu_text = ", ".join(map(str, gpus)) if gpus else "unavailable"
    runtime_text = f"**Runtime:** 🟢 {report.get('python', '')} · GPUs: {gpu_text}"
    vlm = report.get("vlm_configuration", {}) or {}
    if vlm.get("available"):
        vlm_text = (
            "**VLM:** 🟢 configured"
            f" · reference_analysis={bool(vlm.get('reference_analysis_enabled', False))}"
            f" · visual_qa={bool(vlm.get('visual_qa_enabled', False))}"
        )
    elif vlm.get("enabled"):
        vlm_text = "**VLM:** 🟡 enabled but endpoint/model not configured"
    else:
        vlm_text = "**VLM:** ⚪ disabled"
    return runtime_text, vlm_text
