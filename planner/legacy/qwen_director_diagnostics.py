from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import re
from pathlib import Path
import time

from planner.legacy.story_contracts import CONTRACTS_REVISION
from planner.legacy.findings import Finding, FindingCode, FindingSeverity, build_finding_histogram, coerce_finding_code, finding_from_legacy
from planner.config import DIRECTOR_STORY_MAX_TOKENS, DIRECTOR_STORY_PLAN_MAX_TOKENS, DIRECTOR_STORY_SCENES, DIRECTOR_STORY_WRITER_MAX_TOKENS, DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS, STORY_ACCEPT_MIN_WORDS, STORY_ARCHITECT_REVISION_RETRIES, STORY_AUTHOR_REVISION_RETRIES, STORY_MIN_WORDS, STORY_SCENE_HARD_FLOOR_WORDS, STORY_TARGET_WORDS, story_scene_word_allocations


class QwenDirectorDiagnosticsMixin:
    def _story_generation_accounting(self) -> dict[str, object]:
        """Report model requests, logical revisions and patch requests as separate units."""
        telemetry = getattr(self, "_qwen_telemetry", {}) or {}
        calls = list(telemetry.get("calls", []) or []) if isinstance(telemetry, dict) else []
        ai_architect = {"ai_story_architecture_pass", "ai_story_architecture_patch"}
        expand_architect = {"expand_story_architecture_pass", "expand_story_architecture_patch"}
        author_names = {"ai_story_text_pass", "expand_story_text_pass"}
        architect_names = ai_architect | expand_architect
        architect_sequence = [
            str(item.get("call_name", "unknown")) for item in calls
            if isinstance(item, dict) and str(item.get("call_name", "")) in architect_names
        ]
        patch_sequence = [
            str(item.get("call_name", "unknown")) for item in calls
            if isinstance(item, dict) and str(item.get("call_name", "")).endswith("_architecture_patch")
        ]
        author_sequence = [
            str(item.get("call_name", "unknown")) for item in calls
            if isinstance(item, dict) and str(item.get("call_name", "")) in author_names
        ]
        architect_cycles = max(0, int(telemetry.get("architect_revision_cycles", 0) or 0))
        author_cycles = max(0, int(telemetry.get("author_revision_cycles", 0) or 0))
        return {
            "architect_calls": len(architect_sequence),
            "architect_revision_cycles": architect_cycles,
            "architect_patch_calls": len(patch_sequence),
            "repair_calls": len(patch_sequence),
            "author_calls": len(author_sequence),
            "author_draft_calls": max(0, len(author_sequence) - author_cycles),
            "author_revision_cycles": author_cycles,
            "architect_revisions": architect_cycles,
            "author_revisions": author_cycles,
            "architect_revision_limit": int(STORY_ARCHITECT_REVISION_RETRIES),
            "author_revision_limit": int(STORY_AUTHOR_REVISION_RETRIES),
            "total_story_revisions": architect_cycles + author_cycles,
            "infrastructure_retries": max(0, int(telemetry.get("retries", 0) or 0)),
            "runtime_retry_calls": max(0, int(telemetry.get("retries", 0) or 0)),
            "cache_hits": max(0, int(telemetry.get("cache_hits", 0) or 0)),
            "deterministic_fallbacks": max(0, int(telemetry.get("deterministic_fallbacks", telemetry.get("deterministic_recoveries", 0)) or 0)),
            "qwen_repair_events": max(0, int(telemetry.get("qwen_repair_events", 0) or 0)),
            "recovery_warnings": max(0, int(telemetry.get("recovery_warnings", 0) or 0)),
            # Backward-compatible alias now counts deterministic fallbacks only.
            "deterministic_recoveries": max(0, int(telemetry.get("deterministic_fallbacks", telemetry.get("deterministic_recoveries", 0)) or 0)),
            "architect_call_sequence": architect_sequence,
            "architect_patch_sequence": patch_sequence,
            "author_call_sequence": author_sequence,
        }

    def _story_run_ui_payload(self) -> dict:
        """Small JSON-safe summary for the Studio panel; full trace remains in diagnostics."""
        report = dict(getattr(self, "_last_story_run_report", {}) or {})
        if not report:
            report = {
                "run_id": str(getattr(self, "_story_run_id", "") or ""),
                "mode": str(getattr(self, "_story_mode", "") or ""),
                "status": "in_progress",
                "generation_policy": self._story_generation_accounting(),
            }
        return {
            "run_id": report.get("run_id", ""),
            "mode": report.get("mode", ""),
            "status": report.get("status", "unknown"),
            "final_word_count": report.get("final_word_count"),
            "scene_count": report.get("scene_count", DIRECTOR_STORY_SCENES),
            "wall_elapsed_seconds": report.get("wall_elapsed_seconds"),
            "qwen_usage": report.get("qwen_usage", {}),
            "stage_timings": report.get("stage_timings", {}),
            "generation_policy": report.get("generation_policy", {}),
            "quality_errors": report.get("quality_errors", []),
            "quality_warnings": report.get("quality_warnings", []),
            "diagnostics_json": report.get("diagnostics_json"),
            "diagnostics_text": report.get("diagnostics_text"),
        }

    def _save_failed_story_draft(
        self,
        story: str,
        *,
        reason: str,
        word_count: int | None = None,
        raw_story: str | None = None,
        processed_story: str | None = None,
        stage: str = "story_validation",
    ) -> None:
        """Atomically preserve raw Qwen output and the latest deterministic candidate."""
        try:
            root = Path(getattr(self, "project_root", None) or Path.cwd())
            root.mkdir(parents=True, exist_ok=True)
            destination = root / "story_author_last_failed.txt"
            temporary = destination.with_name(destination.name + ".tmp")
            raw_text = str(story if raw_story is None else raw_story or "")
            processed_text = str(story if processed_story is None else processed_story or "")
            accounting = self._story_generation_accounting()
            header = [
                "MINIMAX H3 — REJECTED AUTHOR DRAFT",
                f"stage: {stage}",
                f"reason: {reason}",
                f"usable_words: {word_count if word_count is not None else 'not measured'}",
                f"required_minimum: {getattr(self, '_story_min_words', STORY_ACCEPT_MIN_WORDS)}",
                (
                    "generation_policy: "
                    f"architect_calls={accounting['architect_calls']}; "
                    f"author_calls={accounting['author_calls']}; "
                    f"architect_revisions={accounting['architect_revisions']}; "
                    f"author_revisions={accounting['author_revisions']}; "
                    f"architect_revision_limit={accounting['architect_revision_limit']}; "
                    f"author_revision_limit={accounting['author_revision_limit']}; "
                    f"minimum_output_tokens={DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS}; "
                    f"total_story_revisions={accounting['total_story_revisions']}; "
                    f"runtime_retry_calls={accounting['runtime_retry_calls']}; "
                    f"repair_calls={accounting['repair_calls']}"
                ),
                "",
                "----- BEGIN RAW QWEN COMPLETION -----",
                raw_text,
                "----- END RAW QWEN COMPLETION -----",
                "",
                "----- BEGIN PROCESSED STORY CANDIDATE -----",
                processed_text,
                "----- END PROCESSED STORY CANDIDATE -----",
                "",
            ]
            temporary.write_text("\n".join(header), encoding="utf-8")
            temporary.replace(destination)
            trace_dir = getattr(self, "_trace_dir", None)
            if trace_dir is not None:
                trace_copy = Path(trace_dir) / destination.name
                trace_temporary = trace_copy.with_name(trace_copy.name + ".tmp")
                trace_temporary.write_text(destination.read_text(encoding="utf-8"), encoding="utf-8")
                trace_temporary.replace(trace_copy)
            print(f"[QWEN] rejected_story_saved={destination}", flush=True)
        except Exception:
            # A diagnostic write must never replace the real story-contract exception.
            pass

    def _save_story_run_diagnostics(
        self, *, status: str, stage: str, reason: str = "", word_count: int | None = None,
    ) -> None:
        """Write a complete, per-mode/per-run report without overwriting another mode's diagnostics."""
        try:
            telemetry = getattr(self, "_qwen_telemetry", {}) or {}
            calls = [dict(item) for item in (telemetry.get("calls", []) or []) if isinstance(item, dict)]
            accounting = self._story_generation_accounting()
            mode = str(getattr(self, "_story_mode", "") or "unknown")
            run_id = str(getattr(self, "_story_run_id", "") or "run_unknown")
            elapsed = (
                max(0.0, time.perf_counter() - float(self._story_run_started_at))
                if getattr(self, "_story_run_started_at", None) is not None else 0.0
            )
            architect_calls = [c for c in calls if str(c.get("call_name", "")).endswith(("architecture_pass", "architecture_patch"))]
            author_calls = [c for c in calls if str(c.get("call_name", "")).endswith("story_text_pass")]
            latest_author_call = author_calls[-1] if author_calls else {}
            character_calls = [c for c in calls if "character_entity_extraction" in str(c.get("call_name", ""))]
            semantic_audit_calls = [c for c in calls if "story_semantic_audit" in str(c.get("call_name", ""))]
            shot_calls = [c for c in calls if "shot_batch" in str(c.get("call_name", ""))]
            def seconds(items):
                return round(sum(float(x.get("elapsed_seconds", 0.0) or 0.0) for x in items), 2)
            stage_timings = {
                "architect_seconds": seconds(architect_calls),
                "author_seconds": seconds(author_calls),
                "character_extraction_seconds": seconds(character_calls),
                "semantic_audit_seconds": seconds(semantic_audit_calls),
                "shot_planning_seconds": seconds(shot_calls),
            }
            accounted_stage_time = sum(stage_timings.values())
            stage_timings["other_orchestration_seconds"] = round(max(0.0, elapsed - accounted_stage_time), 2)
            stage_timings["total_wall_seconds"] = round(elapsed, 2)
            author_failure_path = Path(getattr(self, "project_root", None) or Path.cwd()) / "story_author_last_failed.txt"
            rejected_draft_exists = author_failure_path.is_file()
            allocations = story_scene_word_allocations()
            scene_word_counts = dict(getattr(self, "_last_story_scene_word_counts", {}) or {})
            per_scene_shortfall = {
                f"scene_{index:02d}": max(0, int(allocation) - int(scene_word_counts.get(f"scene_{index:02d}", 0) or 0))
                for index, allocation in enumerate(allocations, 1)
            }
            actual_words = (
                int(word_count)
                if word_count is not None
                else int(
                    (getattr(self, "_last_story_word_counts", {}) or {}).get("after_cleanup")
                    or (getattr(self, "_last_story_word_counts", {}) or {}).get("after_raw_prose_normalization")
                    or 0
                )
            )
            audit_snapshot = deepcopy(getattr(self, "_last_story_semantic_audit", {}) or {})
            configured_author_limit = min(int(DIRECTOR_STORY_MAX_TOKENS), int(DIRECTOR_STORY_WRITER_MAX_TOKENS))
            completion_limit = int(
                latest_author_call.get("max_tokens", configured_author_limit)
                or configured_author_limit
            )
            completion_token_usage = int(
                latest_author_call.get("completion_tokens", 0)
                or (telemetry.get("completion_tokens", 0) if not author_calls else 0)
                or 0
            )
            prompt_token_usage = int(
                latest_author_call.get("prompt_tokens", 0)
                or (telemetry.get("prompt_tokens", 0) if not author_calls else 0)
                or 0
            )
            histogram_records: list[object] = []
            for item in (getattr(self, "_last_story_quality_errors", []) or []):
                histogram_records.append(finding_from_legacy(item, stage="author_validation"))
            for item in (getattr(self, "_last_story_quality_warnings", []) or []):
                record = finding_from_legacy(item, stage="author_validation")
                histogram_records.append(Finding(
                    code=record.code, message=record.message, severity=FindingSeverity.WARNING,
                    stage=record.stage, characters=record.characters, entities=record.entities,
                    events=record.events, pairs=record.pairs, scenes=record.scenes,
                    fields=record.fields, repairable=record.repairable, repair_scope=record.repair_scope,
                ))
            for item in (getattr(self, "_entity_reference_diagnostic_stages", []) or []):
                stage_name = str(item.get("stage", "architect") or "architect")
                for message in (item.get("items", []) or []):
                    text = str(message)
                    prefix = text.split(":", 1)[0].strip() if ":" in text else "entity_reference"
                    raw_code = prefix if prefix.replace("_", "").isalnum() else "entity_reference"
                    code = coerce_finding_code(raw_code)
                    if not isinstance(code, FindingCode):
                        code = FindingCode.UNCLASSIFIED
                    histogram_records.append(Finding(
                        code=code, message=text, severity=FindingSeverity.WARNING,
                        stage=f"entity_reference:{stage_name}", repairable=True,
                    ))
            semantic_snapshot = getattr(self, "_last_story_semantic_audit", {}) or {}
            for finding in (semantic_snapshot.get("findings", []) or []):
                if isinstance(finding, dict):
                    semantic_code = coerce_finding_code(str(finding.get("code", "semantic_audit") or "semantic_audit"))
                    if not isinstance(semantic_code, FindingCode):
                        semantic_code = FindingCode.UNCLASSIFIED
                    histogram_records.append(Finding(
                        code=semantic_code,
                        message=str(finding.get("explanation", finding.get("message", finding.get("code", "semantic finding"))) or "semantic finding"),
                        severity=FindingSeverity.ERROR,
                        stage="semantic_audit",
                        scenes=(int(finding.get("scene_number", 0) or 0),) if finding.get("scene_number") else (),
                        repairable=True,
                    ))
            for item in (semantic_snapshot.get("rejected_findings", []) or []):
                histogram_records.append(Finding(
                    code="semantic_audit_unverified", message=str(item),
                    severity=FindingSeverity.ERROR, stage="semantic_audit", repairable=False,
                ))
            finding_histogram = build_finding_histogram(
                histogram_records, mode=mode, stage=str(stage or "unknown"),
            )
            story_generation_telemetry = {
                "target_words": int(STORY_TARGET_WORDS),
                "minimum_words": int(STORY_MIN_WORDS),
                "actual_words": actual_words,
                "actual_words_per_scene": scene_word_counts,
                "scene_allocations": {
                    f"scene_{index:02d}": int(value) for index, value in enumerate(allocations, 1)
                },
                "per_scene_shortfall": per_scene_shortfall,
                "completion_token_usage": completion_token_usage,
                "configured_completion_limit": completion_limit,
                "finish_reason": str(latest_author_call.get("finish_reason", "") or ""),
                "prompt_tokens": prompt_token_usage,
                "revision_count": int(accounting["total_story_revisions"]),
                "author_revision_count": int(accounting["author_revision_cycles"]),
                "architect_revision_count": int(accounting["architect_revision_cycles"]),
                "author_request_count": len(author_calls),
                "audit_coverage": {
                    "status": str(audit_snapshot.get("status", "") or ""),
                    "verification_status": str(audit_snapshot.get("verification_status", "") or ""),
                    "coverage_verified": bool(audit_snapshot.get("coverage_verified", False)),
                    "diagnostic_only": bool(audit_snapshot.get("diagnostic_only", False)),
                    "diagnostic_complete": audit_snapshot.get("diagnostic_complete"),
                    "finding_count": len(audit_snapshot.get("findings", []) or []),
                    "rejected_finding_count": len(audit_snapshot.get("rejected_findings", []) or []),
                    "coverage": deepcopy(audit_snapshot.get("coverage", {}) or {}),
                },
            }
            report = {
                "schema": 3,
                "contracts_revision": CONTRACTS_REVISION,
                "run_id": run_id,
                "mode": mode,
                "run_seed": int(getattr(self, "_run_seed", 0) or 0),
                "stage_seeds": dict(getattr(self, "_stage_seeds", {}) or {}),
                "plan_fingerprint": str(getattr(self, "_plan_fingerprint", "") or ""),
                "architect_state_events": {
                    "count": len((getattr(self, "_last_blueprint_data", None) or {}).get("state_events") or []),
                },
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": str(status),
                "stage": str(stage),
                "reason": str(reason or ""),
                "wall_elapsed_seconds": round(elapsed, 2),
                "word_counts": dict(getattr(self, "_last_story_word_counts", {}) or {}),
                "scene_word_counts": dict(getattr(self, "_last_story_scene_word_counts", {}) or {}),
                "final_word_count": word_count,
                "required_minimum_words": int(getattr(self, "_story_min_words", STORY_ACCEPT_MIN_WORDS)),
                "required_scene_minimum_words": int(STORY_SCENE_HARD_FLOOR_WORDS),
                "scene_guidance_range_words": [120, 140],
                "scene_allocation_range_words": [min(allocations), max(allocations)],
                "target_words": int(STORY_TARGET_WORDS),
                "actual_words": actual_words,
                "actual_words_per_scene": scene_word_counts,
                "completion_token_usage": completion_token_usage,
                "configured_completion_limit": completion_limit,
                "finish_reason": story_generation_telemetry["finish_reason"],
                "prompt_tokens": prompt_token_usage,
                "per_scene_shortfall": per_scene_shortfall,
                "revision_count": int(accounting["total_story_revisions"]),
                "audit_coverage": story_generation_telemetry["audit_coverage"],
                "story_generation_telemetry": story_generation_telemetry,
                "finding_histogram": finding_histogram,
                "scenes_at_least_120_words": sum(
                    1 for value in (getattr(self, "_last_story_scene_word_counts", {}) or {}).values()
                    if int(value) >= 120
                ),
                "scene_count": DIRECTOR_STORY_SCENES,
                "qwen_usage": {
                    "model_requests": len(calls),
                    "total_tokens": int(telemetry.get("prompt_tokens", 0) or 0) + int(telemetry.get("completion_tokens", 0) or 0),
                    "prompt_tokens": int(telemetry.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(telemetry.get("completion_tokens", 0) or 0),
                    "infrastructure_retries": accounting["infrastructure_retries"],
                    "cache_hits": accounting["cache_hits"],
                    "deterministic_fallbacks": accounting["deterministic_fallbacks"],
                    "qwen_repair_events": accounting["qwen_repair_events"],
                    "recovery_warnings": accounting["recovery_warnings"],
                    "deterministic_recoveries": accounting["deterministic_recoveries"],
                },
                "stage_timings": stage_timings,
                "stage_call_counts": {
                    "architect": len(architect_calls),
                    "author": len(author_calls),
                    "character_extraction": len(character_calls),
                    "semantic_audit": len(semantic_audit_calls),
                    "shot_planning": len(shot_calls),
                },
                "generation_policy": {
                    **accounting,
                    "architect_max_tokens": DIRECTOR_STORY_PLAN_MAX_TOKENS,
                    "author_max_tokens": DIRECTOR_STORY_WRITER_MAX_TOKENS,
                    "author_minimum_output_tokens": DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS,
                    "story_revision_policy": (
                        "one conditional Architect revision cycle; Author prose revisions are disabled "
                        f"({int(STORY_AUTHOR_REVISION_RETRIES)} allowed); under-minimum word count alone never triggers a revision"
                    ),
                    "author_under_minimum_word_count_triggers_revision": False,
                    "patch_call_budget": self._PATCH_MAX_CALLS,
                    "patch_calls_attempted": int(getattr(self, "_architect_patch_calls", 0) or 0),
                },
                "patch_result": dict(getattr(self, "_last_patch_result", {}) or {}),
                "rejected_draft_artifact": "story_author_last_failed.txt" if rejected_draft_exists else None,
                "recovered_after_architect_revision": bool(status == "passed" and accounting["architect_revision_cycles"] > 0),
                "recovered_after_author_revision": bool(status == "passed" and accounting["author_revision_cycles"] > 0 and rejected_draft_exists),
                "needs_review": {
                    "architect": list(getattr(self, "_architect_needs_review", []) or []),
                    "author": list(getattr(self, "_author_needs_review", []) or []),
                },
                "blueprint_warnings": list(getattr(self, "_last_story_blueprint_warnings", []) or []),
                "entity_reference_diagnostics": {
                    "stage_count": len(getattr(self, "_entity_reference_diagnostic_stages", []) or []),
                    "item_count": sum(
                        int(item.get("count", 0) or 0)
                        for item in (getattr(self, "_entity_reference_diagnostic_stages", []) or [])
                    ),
                    "files": dict(getattr(self, "_last_entity_reference_diagnostic_paths", {}) or {}),
                },
                "prose_audit_warnings": list(getattr(self, "_last_story_contract_warnings", []) or []),
                "quality_warnings": list(getattr(self, "_last_story_quality_warnings", []) or []),
                "quality_errors": list(getattr(self, "_last_story_quality_errors", []) or []),
                "semantic_audit": deepcopy(getattr(self, "_last_story_semantic_audit", {}) or {}),
                "cleanup_events": list(getattr(self, "_last_story_cleanup_events", []) or []),
                "recovery_summary": {
                    "deterministic_fallbacks": accounting["deterministic_fallbacks"],
                    "qwen_repair_events": accounting["qwen_repair_events"],
                    "recovery_warnings": accounting["recovery_warnings"],
                    "events": list((telemetry.get("recovery_events", []) or [])[-50:]),
                },
                "call_trace": calls,
                "failed_draft_file": (
                    "story_author_last_failed.txt" if status != "passed" and "author" in str(stage).casefold() and author_failure_path.is_file() else None
                ),
            }
            project_root = Path(getattr(self, "project_root", None) or Path.cwd())
            mode_slug = re.sub(r"[^a-z0-9_-]+", "_", mode.casefold()).strip("_") or "story"
            diagnostic_root = project_root / "diagnostics" / mode_slug
            diagnostic_root.mkdir(parents=True, exist_ok=True)
            json_path = diagnostic_root / f"{run_id}_story_run_diagnostics.json"
            text_path = diagnostic_root / f"{run_id}_story_run_diagnostics.txt"
            trace_dir = getattr(self, "_trace_dir", None)
            if trace_dir is not None:
                trace_dir = Path(trace_dir)
                trace_dir.mkdir(parents=True, exist_ok=True)
                json_path = trace_dir / f"{run_id}_story_run_diagnostics.json"
                text_path = trace_dir / f"{run_id}_story_run_diagnostics.txt"
            report["diagnostics_json"] = str(json_path)
            report["diagnostics_text"] = str(text_path)
            lines = [
                "MINIMAX H3 — STORY RUN DIAGNOSTICS",
                f"run_id: {run_id}", f"mode: {mode}", f"status: {status}", f"stage: {stage}",
                f"reason: {reason or 'none'}", f"elapsed: {elapsed:.2f}s",
                f"words: {word_count if word_count is not None else 'not measured'}",
                f"Qwen requests: {report['qwen_usage']['model_requests']}",
                f"Tokens: {report['qwen_usage']['total_tokens']} total / {report['qwen_usage']['prompt_tokens']} prompt / {report['qwen_usage']['completion_tokens']} completion",
                f"Architect: {accounting['architect_calls']} requests · {accounting['architect_revision_cycles']} revision cycles · {accounting['architect_patch_calls']} patch requests",
                f"Author: {accounting['author_calls']} requests · {accounting['author_revision_cycles']} revision cycles",
                f"Retries: {accounting['infrastructure_retries']} · Cache hits: {accounting['cache_hits']} · "
                f"Deterministic fallbacks: {accounting['deterministic_fallbacks']} · "
                f"Qwen repair events: {accounting['qwen_repair_events']} · "
                f"Recovery warnings: {accounting['recovery_warnings']}",
                "Stage timings: " + json.dumps(stage_timings, sort_keys=True),
                "Entity reference diagnostics: " + json.dumps(
                    report["entity_reference_diagnostics"], ensure_ascii=False, sort_keys=True
                ),
                (
                    "generation_policy: "
                    f"architect_calls={accounting['architect_calls']}; author_calls={accounting['author_calls']}; "
                    f"architect_revisions={accounting['architect_revision_cycles']}; author_revisions={accounting['author_revision_cycles']}; "
                    f"architect_revision_limit={accounting['architect_revision_limit']}; author_revision_limit={accounting['author_revision_limit']}; "
                    f"architect_max_tokens={DIRECTOR_STORY_PLAN_MAX_TOKENS}; author_max_tokens={DIRECTOR_STORY_WRITER_MAX_TOKENS}; "
                    f"author_minimum_output_tokens={DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS}; "
                    f"total_story_revisions={accounting['total_story_revisions']}; "
                    f"runtime_retry_calls={accounting['runtime_retry_calls']}; repair_calls={accounting['repair_calls']}"
                ),
                "", "[BLUEPRINT WARNINGS]", *[f"- {x}" for x in report["blueprint_warnings"]],
                "", "[PROSE AUDIT WARNINGS]", *[f"- {x}" for x in report["prose_audit_warnings"]],
                "", "[QUALITY WARNINGS]", *[f"- {x}" for x in report["quality_warnings"]],
                "", "[QUALITY ERRORS]", *[f"- {x}" for x in report["quality_errors"]],
                "", "[SEMANTIC AUDIT]", json.dumps(report.get("semantic_audit", {}), ensure_ascii=False, sort_keys=True),
                "", "[DETERMINISTIC CLEANUP]", *[f"- {x}" for x in report["cleanup_events"]],
            ]
            text_payload = "\n".join(lines) + "\n"
            for path, payload in ((json_path, json.dumps(report, indent=2, ensure_ascii=False)), (text_path, text_payload)):
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name + ".tmp")
                temporary.write_text(payload, encoding="utf-8")
                temporary.replace(path)
            self._last_story_run_report = report
            self._last_story_run_diagnostics_paths = {"json": str(json_path), "text": str(text_path)}
            # Stable aliases are safe inside the isolated per-run trace folder and convenient
            # for tooling that expects these conventional filenames.
            if trace_dir is not None:
                for alias_name, source_path in (("story_run_diagnostics.json", json_path), ("story_run_diagnostics.txt", text_path)):
                    alias_path = trace_dir / alias_name
                    alias_tmp = alias_path.with_name(alias_path.name + ".tmp")
                    alias_tmp.write_text(source_path.read_text(encoding="utf-8"), encoding="utf-8")
                    alias_tmp.replace(alias_path)
            # Attach the complete report to the newest matching story-stage trace when one exists.
            if trace_dir is not None:
                names = (
                    "ai_story_text_pass", "expand_story_text_pass",
                    "ai_story_architecture_pass", "expand_story_architecture_pass",
                    "ai_story_architecture_patch", "expand_story_architecture_patch",
                )
                traces = sorted(
                    [file for name in names for file in trace_dir.glob(name + "_*.json")],
                    key=lambda item: item.stat().st_mtime, reverse=True,
                )
                if traces:
                    trace_path = traces[0]
                    try:
                        trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
                        trace_payload["post_generation_validation"] = report
                        trace_payload["post_generation_validation_text"] = text_payload
                        rejected_artifact = trace_dir / "story_author_last_failed.txt"
                        if rejected_artifact.is_file():
                            trace_payload["rejected_story_artifact"] = rejected_artifact.read_text(encoding="utf-8")
                        temporary = trace_path.with_name(trace_path.name + ".tmp")
                        temporary.write_text(json.dumps(trace_payload, indent=2, ensure_ascii=False), encoding="utf-8")
                        temporary.replace(trace_path)
                    except Exception:
                        pass
        except Exception:
            # Telemetry must not replace the actual generation exception.
            pass
