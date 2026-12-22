from __future__ import annotations

from typing import Any

from pipeline.quality_gate import ProductionQualityGate
from pipeline.vlm_analyzer import VLMAnalyzer
from planner.config import H3_QA_ENABLED, H3_VLM_ENABLED, H3_VLM_QA_REQUIRED, H3_VLM_VISUAL_QA


class VisualFeedbackEngine:
    """Turn deterministic frame observations and optional VLM evidence into QA data."""

    def __init__(
        self,
        observer,
        vision_analyzer: VLMAnalyzer | None = None,
        quality_gate: ProductionQualityGate | None = None,
    ):
        self.observer = observer
        self.vision_analyzer = vision_analyzer or VLMAnalyzer()
        self.quality_gate = quality_gate or ProductionQualityGate()

    def analyze(
        self,
        video_path,
        frame_path,
        expected_state: dict[str, Any] | None = None,
        review_frames: list[Any] | None = None,
    ) -> dict[str, Any]:
        policy_required = bool(H3_QA_ENABLED and H3_VLM_VISUAL_QA and H3_VLM_QA_REQUIRED and H3_VLM_ENABLED)
        qa_policy = "required" if policy_required else "optional_technical_only"
        observed: dict[str, Any] = {}
        try:
            observed = self.observer.observe_video_tail(video_path, frame_path)
        except Exception as exc:
            observed = {
                "observer_warning": f"Visual observer failed: {exc}",
                "observation_failed": True,
            }
        feedback: dict[str, Any] = {
            "observed_state": observed,
            "expected_state": dict(expected_state or {}),
            "deterministic_observation": not bool(observed.get("observation_failed")),
            "vision_escalated": False,
            "qa_policy": qa_policy,
        }
        if observed.get("observation_failed"):
            feedback["observation_failed"] = True
            feedback["warning"] = str(observed.get("observer_warning", "Visual observer failed."))
        vlm_requested = bool(H3_QA_ENABLED and H3_VLM_VISUAL_QA and H3_VLM_ENABLED)
        if H3_QA_ENABLED and H3_VLM_VISUAL_QA and not H3_VLM_ENABLED:
            feedback["vision_warning"] = (
                "VLM visual QA is enabled by features but H3_VLM_ENABLED=0; "
                "semantic QA degraded to technical-only observation."
            )
            feedback["semantic_qa_available"] = False
        if vlm_requested and self.vision_analyzer.available:
            try:
                candidates = [frame_path] + list(review_frames or [])
                unique = []
                seen = set()
                for candidate in candidates:
                    key = str(candidate)
                    if key not in seen:
                        unique.append(candidate)
                        seen.add(key)
                visual = self.vision_analyzer.score_frames(
                    unique[:3],
                    expected_state or {},
                )
                feedback["vision_state"] = visual
                feedback["vision_escalated"] = True
            except Exception as exc:
                feedback["vision_warning"] = str(exc)
                feedback["vlm_request_failed"] = True
        elif vlm_requested and not self.vision_analyzer.available:
            feedback["vision_warning"] = getattr(
                self.vision_analyzer,
                "configuration_warning",
                "VLM visual QA is enabled but the configured VLM runtime is unavailable.",
            )
            feedback["semantic_qa_available"] = False
        try:
            feedback["quality_gate"] = self.quality_gate.evaluate(feedback, technical_ok=True)
        except Exception as exc:
            feedback["quality_gate_exception"] = str(exc)
            feedback["quality_gate"] = ProductionQualityGate.failure_result(
                f"Quality gate exception: {exc}", technical_ok=False,
            )
        return feedback
