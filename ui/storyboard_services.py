"""Small presentation/service helpers split out of the Gradio storyboard UI."""
from __future__ import annotations

from typing import Any, Mapping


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
