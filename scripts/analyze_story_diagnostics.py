#!/usr/bin/env python3
"""Build a deduplicated finding histogram from saved story diagnostics JSON files."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from planner.findings import Finding, FindingCode, FindingSeverity, build_finding_histogram, coerce_finding_code


def collect_records(root: Path) -> list[dict]:
    rows = []
    for path in sorted(Path(root).rglob("*story_run_diagnostics.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        mode = str(data.get("mode", "unknown"))
        stage = str(data.get("stage", "unknown"))
        for message in data.get("quality_errors", []) or []:
            rows.append({"code": "quality_error", "message": str(message), "severity": "error", "stage": stage, "mode": mode})
        for message in data.get("quality_warnings", []) or []:
            rows.append({"code": "quality_warning", "message": str(message), "severity": "warning", "stage": stage, "mode": mode})
        semantic = data.get("semantic_audit", {}) or {}
        for finding in semantic.get("findings", []) or []:
            if isinstance(finding, dict):
                rows.append({
                    "code": str(finding.get("code", "semantic_audit") or "semantic_audit"),
                    "message": str(finding.get("explanation", finding.get("message", "")) or ""),
                    "severity": "error", "stage": "semantic_audit", "mode": mode,
                })
        for message in semantic.get("rejected_findings", []) or []:
            rows.append({"code": "semantic_audit_unverified", "message": str(message), "severity": "error", "stage": "semantic_audit", "mode": mode})
        for saved in [data.get("finding_histogram", {}) or {}]:
            for item in saved.get("findings", []) or []:
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="diagnostics")
    args = parser.parse_args()
    records = collect_records(Path(args.root))
    findings = []
    for row in records:
        resolved_code = coerce_finding_code(str(row.get("code", "unclassified")))
        if not isinstance(resolved_code, FindingCode):
            resolved_code = FindingCode.UNCLASSIFIED
        findings.append(Finding(
            code=resolved_code,
            message=str(row.get("message", "") or "finding"),
            severity=FindingSeverity(str(row.get("severity", "error"))) if str(row.get("severity", "error")) in {"error", "warning", "info"} else FindingSeverity.ERROR,
            stage=str(row.get("stage", "unknown")),
        ))
    histogram = build_finding_histogram(findings, mode="all", stage="saved_diagnostics")
    print(json.dumps({
        "unique_finding_count": histogram["unique_finding_count"],
        "occurrence_count": histogram["occurrence_count"],
        "duplicate_occurrence_count": histogram["duplicate_occurrence_count"],
        "by_code_unique": histogram["by_code_unique"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
