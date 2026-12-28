from __future__ import annotations

import math
from typing import Any
from planner.config import setting


class ProductionQualityGate:
    """Deterministic quality/retake decision layer.

    Semantic observations are evidence; this class owns the production decision.
    Structured VLM findings carry their own class/severity. Legacy free-text
    findings are never keyword-classified by Python.
    """

    RETAKE_THRESHOLDS = {"identity": 70.0, "continuity": 65.0, "technical": 80.0}
    SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
    FINDING_CLASSES = {"identity", "continuity", "audio", "technical", "semantic"}
    STATUS_RANK = {"accept": 0, "review": 1, "retake": 2}
    CLASS_PRIORITY = {"identity": 4, "continuity": 3, "technical": 2, "audio": 2, "semantic": 1}

    def __init__(self, *, accept_score: float | None = None, review_score: float | None = None, semantic_required: bool = False):
        self.accept_score = float(setting("features.qa_accept_score") if accept_score is None else accept_score)
        self.review_score = float(setting("features.qa_review_score") if review_score is None else review_score)
        self.semantic_required = bool(semantic_required)

    @staticmethod
    def _score(value: Any, default: float | None = None) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(number):
            return default
        return max(0.0, min(100.0, number))

    @classmethod
    def _finding_details(cls, finding: Any) -> tuple[str, str, str]:
        """Return (class, severity, description) from a typed finding.

        Free-text findings have no trusted structured metadata and therefore
        stay neutral ('semantic', 'low'); they are never scanned for keywords.
        """
        if isinstance(finding, dict):
            raw_class = str(
                finding.get("category")
                or finding.get("class")
                or finding.get("type")
                or "semantic"
            ).strip().lower()
            category = raw_class if raw_class in cls.FINDING_CLASSES else "semantic"
            raw_severity = str(finding.get("severity", "") or "").strip().lower()
            severity = raw_severity if raw_severity in cls.SEVERITY_RANK and raw_severity != "none" else "low"
            description = str(
                finding.get("description")
                or finding.get("message")
                or finding.get("text")
                or ""
            ).strip()
            return category, severity, description
        return "semantic", "low", str(finding or "")

    @classmethod
    def failure_result(cls, reason: str, *, technical_ok: bool = False) -> dict[str, Any]:
        """Explicit fail-safe QA decision when QA evidence or the gate itself fails.

        An unexpected QA exception must never leave a shot without a quality-gate record.
        """
        message = str(reason or "QA evaluation failed.")
        score = 70.0 if technical_ok else 0.0
        finding = {"category": "technical", "severity": "high", "description": message}
        return {
            "evidence_level": "technical_only",
            "status": "review",
            "overall_score": round(score, 2),
            "technical_score": round(score, 2),
            "identity_score": None,
            "continuity_score": None,
            "prompt_compliance_score": None,
            "semantic_score": None,
            "findings": [finding],
            "finding_classes": ["technical"],
            "finding_severities": ["high"],
            "recommended_action": "review",
            "decision_reason": "qa_evidence_unavailable",
            "retake_class": "technical",
            "retake_severity": "high",
            "error": message,
        }

    @classmethod
    def _most_severe_status(cls, *statuses: str) -> str:
        valid = [value for value in statuses if value in cls.STATUS_RANK]
        return max(valid, key=lambda value: cls.STATUS_RANK[value]) if valid else "accept"

    def evaluate(self, feedback: dict[str, Any], *, technical_ok: bool = True) -> dict[str, Any]:
        feedback = dict(feedback or {})
        vlm = feedback.get("vision_state") if isinstance(feedback.get("vision_state"), dict) else {}
        observed = feedback.get("observed_state") if isinstance(feedback.get("observed_state"), dict) else {}
        semantic_available = bool(vlm)
        technical_score = 100.0 if technical_ok and not observed.get("observer_warning") else 70.0

        if observed.get("observation_failed") or feedback.get("observation_failed"):
            result = self.failure_result(
                "Visual QA could not obtain required deterministic evidence: "
                + str(feedback.get("warning") or observed.get("observer_warning") or "observer unavailable"),
                technical_ok=False,
            )
            return result
        if feedback.get("vlm_request_failed"):
            result = self.failure_result(
                "VLM QA request failed; semantic evidence is unavailable: "
                + str(feedback.get("vision_warning") or "VLM request exception"),
                technical_ok=True,
            )
            result["decision_reason"] = "vlm_request_failed"
            return result

        findings = list(vlm.get("findings", []) or []) if isinstance(vlm.get("findings"), list) else []
        requested_action = str(vlm.get("recommended_action", "") or "").strip().lower()
        if requested_action not in {"accept", "review", "retake"}:
            requested_action = ""
        vlm_status = str(vlm.get("status", "") or "").strip().lower()

        if self.semantic_required and not semantic_available:
            return {
                "evidence_level": "technical_only",
                "status": "review",
                "overall_score": round(technical_score * 0.5, 2),
                "technical_score": round(technical_score, 2),
                "identity_score": None,
                "continuity_score": None,
                "prompt_compliance_score": None,
                "semantic_score": None,
                "findings": findings + ["Semantic VLM QA is required but unavailable."],
                "finding_classes": ["semantic"],
                "finding_severities": ["high"],
                "recommended_action": "review",
                "decision_reason": "vlm_unavailable",
                "retake_class": "semantic",
                "retake_severity": "high",
            }

        default_score = None if (self.semantic_required or semantic_available) else 100.0
        identity = self._score(vlm.get("identity_score"), default_score)
        continuity = self._score(vlm.get("continuity_score"), default_score)
        prompt = self._score(vlm.get("prompt_compliance_score"), default_score)
        semantic_values = [v for v in (identity, continuity, prompt) if v is not None]
        semantic_score = sum(semantic_values) / len(semantic_values) if semantic_values else None
        semantic_evidence_incomplete = bool(
            semantic_available and any(value is None for value in (identity, continuity, prompt))
        )

        weighted_fields = [
            (technical_score, 0.25),
            (identity, 0.30),
            (continuity, 0.25),
            (prompt, 0.20),
        ]
        available_weights = [(value, weight) for value, weight in weighted_fields if value is not None]
        overall_weight = sum(weight for _value, weight in available_weights)
        overall = round(
            sum(float(value) * weight for value, weight in available_weights) / overall_weight,
            2,
        ) if overall_weight > 0 else 0.0

        classes: list[str] = []
        severities: list[str] = []
        for finding in findings:
            category, severity, _description = self._finding_details(finding)
            classes.append(category)
            severities.append(severity)

        reason_class = (
            max(classes, key=lambda c: self.CLASS_PRIORITY.get(c, 0))
            if classes else "none"
        )
        max_severity = (
            max(severities, key=lambda s: self.SEVERITY_RANK[s])
            if severities else "none"
        )

        status = (
            "accept" if overall >= self.accept_score
            else "review" if overall >= self.review_score
            else "retake"
        )
        decision_reason = "score_threshold"

        # Hard safety rules override aggregate score.
        if not technical_ok or technical_score < self.RETAKE_THRESHOLDS["technical"]:
            status, reason_class, max_severity = "retake", "technical", "high"
            decision_reason = "technical_failure"
        elif identity is not None and identity < self.RETAKE_THRESHOLDS["identity"]:
            status, reason_class, max_severity = "retake", "identity", "high"
            decision_reason = "identity_failure"
        elif continuity is not None and continuity < self.RETAKE_THRESHOLDS["continuity"]:
            status, reason_class, max_severity = "retake", "continuity", "high"
            decision_reason = "continuity_failure"
        elif max_severity == "critical":
            status = "retake"
            decision_reason = "critical_semantic_failure"
        elif max_severity == "high" and reason_class in {"identity", "continuity", "technical"}:
            status = "retake"
            decision_reason = f"{reason_class}_high_severity"
        else:
            if semantic_evidence_incomplete:
                status = self._most_severe_status(status, "review")
                decision_reason = "semantic_evidence_incomplete"
            if vlm_status == "fail":
                status = self._most_severe_status(status, "retake")
                if decision_reason == "score_threshold":
                    decision_reason = "vlm_status_fail"
            elif vlm_status == "warning":
                status = self._most_severe_status(status, "review")
                if decision_reason == "score_threshold":
                    decision_reason = "vlm_status_warning"
            if requested_action:
                status = self._most_severe_status(status, requested_action)
                if requested_action != "accept" and decision_reason == "score_threshold":
                    decision_reason = f"vlm_requested_{requested_action}"

        if not semantic_available and feedback.get("vision_warning") and not self.semantic_required and decision_reason == "score_threshold":
            decision_reason = "technical_only_vlm_unavailable_optional_policy"
        return {
            "evidence_level": "semantic_vlm" if semantic_available else "technical_only",
            "status": status,
            "overall_score": overall,
            "technical_score": round(technical_score, 2),
            "identity_score": None if identity is None else round(identity, 2),
            "continuity_score": None if continuity is None else round(continuity, 2),
            "prompt_compliance_score": None if prompt is None else round(prompt, 2),
            "semantic_score": None if semantic_score is None else round(semantic_score, 2),
            "findings": findings,
            "finding_classes": classes,
            "finding_severities": severities,
            "retake_severity": max_severity,
            "recommended_action": "retake" if status == "retake" else "review" if status == "review" else "accept",
            "decision_reason": decision_reason,
            "retake_class": reason_class if reason_class != "none" else "semantic",
        }
