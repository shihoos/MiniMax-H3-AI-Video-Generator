"""Optional Rust deterministic story contract core bridge.

The Rust binary is built outside Kaggle (see rust/story_contract_core) and attached
as an artifact. When present it is the preferred structural validation backend;
when absent, the equivalent Python rule registry is used and the backend is
reported explicitly. Set H3_RUST_CONTRACT_REQUIRED=1 to fail closed if the Rust
core is missing.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from planner.findings import Finding, finding_from_legacy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUST_CRATE_DIR = PROJECT_ROOT / "rust" / "story_contract_core"


@lru_cache(maxsize=1)
def find_rust_contract_binary() -> Path | None:
    configured = os.getenv("H3_RUST_CONTRACT_BIN", "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    for relative in (
        "rust/story_contract_core/target/release/story_contract_core",
        "rust/story_contract_core/target/debug/story_contract_core",
    ):
        candidates.append(PROJECT_ROOT / relative)
    found = shutil.which("story_contract_core")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return resolved
    return None


def rust_contract_core_available() -> bool:
    return find_rust_contract_binary() is not None


def _plan_payload(plan: Any) -> dict[str, Any]:
    if hasattr(plan, "model_dump"):
        return dict(plan.model_dump(mode="python"))
    if isinstance(plan, Mapping):
        return dict(plan)
    if hasattr(plan, "to_dict"):
        return dict(plan.to_dict())
    raise TypeError("plan must be a canonical plan, Pydantic model or mapping")


def run_rust_contract_core(plan: Any, *, timeout_seconds: float = 10.0) -> list[dict[str, Any]]:
    binary = find_rust_contract_binary()
    if binary is None:
        raise RuntimeError(
            "Rust story_contract_core binary is unavailable; build rust/story_contract_core "
            "or set H3_RUST_CONTRACT_BIN."
        )
    payload = json.dumps({"plan": _plan_payload(plan)}, ensure_ascii=False, separators=(",", ":"))
    completed = subprocess.run(
        [str(binary)],
        input=payload,
        capture_output=True,
        text=True,
        check=False,
        timeout=float(timeout_seconds),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Rust story_contract_core failed (rc={completed.returncode}): "
            f"{(completed.stderr or completed.stdout)[-1000:]}"
        )
    try:
        parsed = json.loads(completed.stdout or "{}")
    except ValueError as exc:
        raise RuntimeError("Rust story_contract_core returned invalid JSON.") from exc
    findings = parsed.get("findings")
    if not isinstance(findings, list):
        raise RuntimeError("Rust story_contract_core response is missing findings.")
    return [dict(item) for item in findings if isinstance(item, Mapping)]


def validate_story_contract(plan: Any, *, require_rust: bool | None = None) -> dict[str, Any]:
    """Run the Rust core when available, otherwise the same deterministic Python rules."""
    require = (
        bool(require_rust)
        if require_rust is not None
        else os.getenv("H3_RUST_CONTRACT_REQUIRED", "0").strip().lower() in {"1", "true", "yes", "on"}
    )
    if rust_contract_core_available():
        rows = run_rust_contract_core(plan)
        return {"backend": "rust", "rust_available": True, "findings": rows}
    if require:
        raise RuntimeError(
            "H3_RUST_CONTRACT_REQUIRED is set but the Rust story_contract_core binary is unavailable."
        )
    from planner.contract_rules import run_story_contract_rules
    findings = run_story_contract_rules(plan)
    return {
        "backend": "python_fallback",
        "rust_available": False,
        "findings": [finding_from_legacy(item).as_dict() if not isinstance(item, Finding) else item.as_dict() for item in findings],
    }
