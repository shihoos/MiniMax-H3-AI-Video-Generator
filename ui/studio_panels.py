"""Presentation panels for the H3 Film Studio: stage stepper, production dock, shot field, GPU meters.

Pure functions (no Gradio import). Everything shown is read from persisted state - the production plan,
the production checkpoint and nvidia-smi - never invented. The only estimate is the ETA, which is derived from
shots completed *while this process was watching* and is labelled as an estimate.
"""

from __future__ import annotations

import html
import json
import statistics
import subprocess
import threading
import time
from typing import Any, Callable, Iterable

STAGES = ("Story", "Storyboard", "Timeline", "Render")
_ACTIVE_JOB_STATES = {"queued", "running"}

_gpu_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])
_gpu_lock = threading.Lock()
_eta_lock = threading.Lock()
_eta_marks: dict[str, tuple[float, int, float, int]] = {}  # production_id -> (t0, done0, last_t, last_done)


def gpu_snapshot(max_age: float = 3.0) -> list[dict[str, Any]]:
    """Per-GPU memory from nvidia-smi (cached, 2 s timeout). Empty list when unavailable."""
    global _gpu_cache
    with _gpu_lock:
        now = time.monotonic()
        if now - _gpu_cache[0] < max_age:
            return _gpu_cache[1]
        rows: list[dict[str, Any]] = []
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2, check=True,
            ).stdout
            for line in out.strip().splitlines():
                index, used, total = [part.strip() for part in line.split(",")]
                rows.append({"index": int(index), "used_mib": float(used), "total_mib": float(total)})
        except Exception:
            rows = []
        _gpu_cache = (now, rows)
        return rows


def _eta_seconds(production_id: str, done: int, total: int, running: bool) -> float | None:
    """Estimate from completions observed by this process; needs at least two observed completions."""
    if not production_id or not running or total <= 0 or done >= total:
        return None
    now = time.monotonic()
    with _eta_lock:
        mark = _eta_marks.get(production_id)
        if mark is None or done < mark[1]:
            _eta_marks[production_id] = (now, done, now, done)
            return None
        t0, done0, _last_t, _last_done = mark
        _eta_marks[production_id] = (t0, done0, now, done)
        gained = done - done0
        if gained < 2:
            return None
        return (now - t0) / gained * (total - done)


def record_duration(timings_path: Any, kind: str, seconds: float) -> None:
    """Persist the duration of a completed operation (last 5 kept). Never raises."""
    try:
        from pathlib import Path
        path = Path(timings_path)
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        runs = [float(x) for x in data.get(kind, [])][-4:] + [float(seconds)]
        data[kind] = runs
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def estimate_duration(timings_path: Any, kind: str) -> tuple[float, int] | None:
    """Median of recorded runs and how many runs back it; None until a run has been recorded."""
    try:
        from pathlib import Path
        data = json.loads(Path(timings_path).read_text(encoding="utf-8"))
        runs = [float(x) for x in data.get(kind, []) if float(x) > 0]
        return (statistics.median(runs), len(runs)) if runs else None
    except Exception:
        return None


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def production_snapshot(
    plan_path_value: str,
    load_plan: Callable[[str], tuple[dict[str, Any], Any]],
    load_checkpoint: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    """Collect stage, shot states and counters for the dock. Never raises."""
    snap: dict[str, Any] = {
        "has_plan": False, "job_state": "", "stage_index": 0, "stage_state": "active",
        "shots": [], "done": 0, "total": 0, "percent": 0, "detail": "", "eta": None, "error": "",
    }
    if not str(plan_path_value or "").strip():
        return snap
    try:
        plan, _path = load_plan(plan_path_value)
    except Exception as exc:
        snap["error"] = f"{type(exc).__name__}: {str(exc)[:140]}"
        return snap
    snap["has_plan"] = True
    production_id = str(plan.get("production_id", "") or "").strip()
    job_state = str(plan.get("job_status", "") or "").strip().lower()
    snap["job_state"] = job_state
    shots = [s for s in (plan.get("shots", []) or []) if isinstance(s, dict) and str(s.get("shot_id", "")).strip()]
    checkpoint: dict[str, Any] = {}
    if production_id and job_state:
        try:
            checkpoint = load_checkpoint(production_id) or {}
        except Exception:
            checkpoint = {}
    completed = {str(v).strip() for v in (checkpoint.get("completed_shot_ids", []) or []) if str(v).strip()}
    records = checkpoint.get("completed_shots", {})
    if isinstance(records, dict):
        completed.update(str(v).strip() for v in records if str(v).strip())
    if job_state == "completed":
        completed = {str(s["shot_id"]).strip() for s in shots}
    running = job_state in _ACTIVE_JOB_STATES
    cells: list[dict[str, str]] = []
    active_marked = False
    for shot in shots:
        sid = str(shot["shot_id"]).strip()
        if sid in completed:
            state = "done"
        elif running and not active_marked:
            state, active_marked = "active", True
        elif job_state == "failed" and not active_marked:
            state, active_marked = "failed", True
        else:
            state = "queued"
        cells.append({"id": sid, "scene": str(shot.get("scene_id", "") or ""), "state": state})
    total = len(cells)
    done = sum(1 for c in cells if c["state"] == "done")
    snap.update(shots=cells, done=done, total=total, percent=int(round(done / total * 100)) if total else 0)
    stage = str(checkpoint.get("stage", "") or "").replace("_", " ").strip()
    scene = str(checkpoint.get("current_scene_id", "") or "").strip()
    snap["detail"] = (stage + (f" · {scene}" if scene else "")) if stage else ""
    snap["eta"] = _eta_seconds(production_id, done, total, running)
    if job_state == "completed":
        snap.update(stage_index=3, stage_state="done")
    elif job_state == "failed":
        snap.update(stage_index=3, stage_state="error")
    elif running:
        snap.update(stage_index=3, stage_state="active")
    else:
        snap.update(stage_index=2, stage_state="active")  # plan saved: review timeline, then approve
    return snap


def _stepper(snap: dict[str, Any]) -> str:
    items = []
    for index, name in enumerate(STAGES):
        if index < snap["stage_index"] or (index == snap["stage_index"] and snap["stage_state"] == "done"):
            state, mark = "done", "✓"
        elif index == snap["stage_index"]:
            state, mark = ("error", "!") if snap["stage_state"] == "error" else ("active", str(index + 1))
        else:
            state, mark = "todo", str(index + 1)
        items.append(
            f'<li class="h3-step is-{state}"><span class="h3-step-n" aria-hidden="true">{mark}</span>'
            f'<span class="h3-step-label">{html.escape(name)}</span></li>'
        )
    return '<ol class="h3-stepper" aria-label="Production stages">' + "".join(items) + "</ol>"


def _gpu_meters(gpus: Iterable[dict[str, Any]]) -> str:
    cells = []
    for gpu in gpus:
        pct = min(100, int(round(gpu["used_mib"] / gpu["total_mib"] * 100))) if gpu["total_mib"] else 0
        cells.append(
            '<div class="h3-gpu"><div class="h3-gpu-name">GPU '
            f'{gpu["index"]}</div><div class="h3-gpu-bar"><i style="width:{pct}%"></i></div>'
            f'<div class="h3-gpu-text">{gpu["used_mib"] / 1024:.1f} / {gpu["total_mib"] / 1024:.0f} GB</div></div>'
        )
    return "".join(cells)


def _segment_strip(shots: list[dict[str, str]]) -> str:
    if not shots:
        return '<div class="h3-strip is-empty" aria-hidden="true"></div>'
    segs = "".join(
        f'<i class="is-{c["state"]}" title="{html.escape(c["id"])} · {c["state"]}"></i>' for c in shots
    )
    return f'<div class="h3-strip" aria-hidden="true">{segs}</div>'


def render_dock(snap: dict[str, Any], gpus: list[dict[str, Any]], stage: dict[str, Any] | None = None) -> str:
    """Compact sticky bar shown on every tab."""
    job = snap["job_state"]
    if snap["error"]:
        headline, sub = "Plan unavailable", html.escape(snap["error"])
    elif not snap["has_plan"]:
        headline, sub = "No storyboard yet", "Write or import a story, then convert it to a production plan."
    elif job == "completed":
        headline, sub = "Film complete", f'{snap["done"]} of {snap["total"]} shots rendered'
    elif job == "failed":
        headline, sub = "Render needs attention", "Open the Render tab for the error and resume options."
    elif job in _ACTIVE_JOB_STATES:
        headline = "Rendering" if job == "running" else "Queued"
        sub = html.escape(snap["detail"] or "waiting for first render checkpoint")
    else:
        headline, sub = "Storyboard ready", "Review the timeline, then approve the final render."
    counts = f'{snap["done"]}<small> / {snap["total"] or "-"} shots</small>'
    eta = f'<span class="h3-dock-eta">ETA ~{_fmt_duration(snap["eta"])} (estimate)</span>' if snap["eta"] else ""
    chip = ""
    if stage and stage.get("state") == "running":
        total = stage.get("total_gib") or 0
        pct = int(round(stage["done_gib"] / total * 100)) if total else 0
        chip = f'<span class="h3-chip">Local Qwen copy {pct}% ({stage["done_gib"]:.1f}/{total:.1f} GB)</span>'
    return (
        '<section class="h3-dock" role="status" aria-live="off" aria-label="Production status">'
        f'{_stepper(snap)}'
        '<div class="h3-dock-main">'
        f'<div class="h3-dock-text"><strong>{html.escape(headline)}</strong><span>{sub}</span></div>'
        f'<div class="h3-dock-count">{counts}</div>'
        f'<div class="h3-dock-pct">{snap["percent"]}%</div>{eta}{chip}'
        '</div>'
        f'{_segment_strip(snap["shots"])}'
        f'<div class="h3-gpus">{_gpu_meters(gpus)}</div>'
        '</section>'
    )


def render_shot_field(snap: dict[str, Any]) -> str:
    """Perspective grid: one column per scene, one cell per shot, coloured by persisted state."""
    shots = snap["shots"]
    if not shots:
        return (
            '<div class="h3-field3d is-empty"><div class="h3-field-empty">'
            "The shot field appears here once a storyboard exists.</div></div>"
        )
    scenes: dict[str, list[dict[str, str]]] = {}
    for cell in shots:
        scenes.setdefault(cell["scene"] or "?", []).append(cell)
    cols = []
    for scene_id, cells in scenes.items():
        body = "".join(
            f'<div class="h3-cell is-{c["state"]}" title="{html.escape(c["id"])} · {c["state"]}">'
            f'<span>{html.escape(c["id"])}</span></div>'
            for c in cells
        )
        cols.append(f'<div class="h3-fcol"><div class="h3-fcol-h">{html.escape(scene_id)}</div>{body}</div>')
    legend = (
        '<div class="h3-legend"><span class="is-done">Done</span><span class="is-active">Rendering</span>'
        '<span class="is-queued">Queued</span><span class="is-failed">Failed</span></div>'
    )
    return (
        f'<div class="h3-field3d"><div class="h3-field-plane" style="--cols:{len(scenes)}">{"".join(cols)}</div>'
        f'{legend}</div>'
    )


def render_header() -> str:
    return (
        "<header class='h3-topbar'><div class='h3-brand'><span class='h3-logo'>H3</span>"
        "<div><div class='h3-brand-name'>MiniMax H3 Film Studio</div>"
        "<div class='h3-brand-sub'>Story → storyboard → timeline → final film · Groq writes, local Qwen directs</div>"
        "</div></div></header>"
    )


STUDIO_CSS = """
/* ---- Studio mix: spatial glass depth + control-room clarity (loaded after base CSS) ---- */
:root { --h3-live: #5eead4; --h3-live-2: #8b7cff; --h3-fail: #f2a18e; --h3-muted: #a7b0c0; }
.h3-topbar { padding: 4px 4px 0; }
.h3-brand { display: flex; align-items: center; gap: 14px; }
.h3-logo { width: 42px; height: 42px; display: grid; place-items: center; border-radius: 12px;
  font: 800 16px 'Space Grotesk', Inter, sans-serif; color: #07101a;
  background: linear-gradient(135deg, #f0cb88, #e6bc73 45%, #5eead4); box-shadow: 0 10px 28px rgba(94,234,212,.18); }
.h3-brand-name { font: 700 20px/1.2 'Space Grotesk', Inter, sans-serif; color: #f4f5f7; letter-spacing: .01em; }
.h3-brand-sub { font-size: 12px; color: var(--h3-muted); margin-top: 2px; }

.h3-dock-wrap { position: sticky; top: 0; z-index: 30; padding: 6px 0 !important; background: linear-gradient(#07080b 70%, transparent); }
.h3-dock { display: grid; grid-template-columns: auto 1fr auto; gap: 8px 22px; align-items: center; padding: 12px 18px 14px;
  border-radius: 18px; border: 1px solid rgba(255,255,255,.12);
  background: linear-gradient(160deg, rgba(30,36,52,.92), rgba(12,15,22,.96));
  box-shadow: 0 18px 44px rgba(0,0,0,.45), inset 0 1px rgba(255,255,255,.08); backdrop-filter: blur(10px); }
.h3-stepper { display: flex; gap: 6px; margin: 0; padding: 0; list-style: none; flex-wrap: wrap; }
.h3-step { display: flex; align-items: center; gap: 7px; padding: 6px 12px 6px 7px; border-radius: 999px;
  border: 1px solid rgba(255,255,255,.12); background: rgba(255,255,255,.035); color: #aab3c4; font: 600 12px Inter, sans-serif; }
.h3-step-n { width: 20px; height: 20px; display: grid; place-items: center; border-radius: 50%; font: 700 11px 'Space Grotesk', sans-serif;
  background: rgba(255,255,255,.1); color: #d7dce8; }
.h3-step.is-done { color: #c9f5ec; border-color: rgba(94,234,212,.35); }
.h3-step.is-done .h3-step-n { background: #2dd4bf; color: #04151a; }
.h3-step.is-active { color: #fff; border-color: var(--h3-live); background: rgba(94,234,212,.12); box-shadow: 0 0 18px rgba(94,234,212,.18); }
.h3-step.is-active .h3-step-n { background: var(--h3-live); color: #04151a; }
.h3-step.is-error { color: #ffe2da; border-color: var(--h3-fail); background: rgba(242,161,142,.12); }
.h3-step.is-error .h3-step-n { background: var(--h3-fail); color: #2a0d05; }
.h3-dock-main { display: flex; align-items: baseline; gap: 18px; min-width: 0; flex-wrap: wrap; }
.h3-dock-text { display: flex; flex-direction: column; min-width: 0; }
.h3-dock-text strong { font: 700 15px 'Space Grotesk', Inter, sans-serif; color: #f4f5f7; }
.h3-dock-text span { font-size: 12px; color: var(--h3-muted); overflow-wrap: anywhere; }
.h3-dock-count { font: 700 18px ui-monospace, Menlo, monospace; color: #f4f5f7; font-variant-numeric: tabular-nums; }
.h3-dock-count small { font: 500 11px Inter, sans-serif; color: var(--h3-muted); }
.h3-dock-pct { font: 800 22px 'Space Grotesk', Inter, sans-serif; color: var(--h3-live); font-variant-numeric: tabular-nums; }
.h3-dock-eta { font-size: 11px; color: var(--h3-muted); }
.h3-chip { font: 600 11px Inter, sans-serif; color: #04151a; background: var(--h3-live); border-radius: 999px; padding: 3px 10px; }
.h3-strip { grid-column: 1 / -1; display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 3px; height: 8px; }
.h3-strip i { border-radius: 3px; background: #2a3045; }
.h3-strip i.is-done, .h3-cell.is-done { background: linear-gradient(160deg, #2dd4bf, #0f766e); }
.h3-strip i.is-active { background: var(--h3-live-2); animation: h3-pulse 1.3s ease-in-out infinite; }
.h3-strip i.is-failed { background: var(--h3-fail); }
.h3-strip.is-empty { background: #20253a; border-radius: 4px; }
.h3-gpus { grid-column: 1 / -1; display: flex; gap: 14px; flex-wrap: wrap; }
.h3-gpus:empty { display: none; }
.h3-gpu { display: flex; align-items: center; gap: 8px; font: 500 11px Inter, sans-serif; color: var(--h3-muted); }
.h3-gpu-bar { width: 90px; height: 5px; border-radius: 3px; background: #2a3045; overflow: hidden; }
.h3-gpu-bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--h3-live), var(--h3-live-2)); }
@keyframes h3-pulse { 0%, 100% { opacity: 1; } 50% { opacity: .45; } }

.h3-field3d { perspective: 1300px; padding: 6px 2px 2px; }
.h3-field3d.is-empty { perspective: none; }
.h3-field-empty { padding: 26px; text-align: center; color: var(--h3-muted); font-size: 13px; border: 1px dashed rgba(255,255,255,.2); border-radius: 14px; }
.h3-field-plane { display: grid; grid-template-columns: repeat(var(--cols, 12), minmax(0, 1fr)); gap: 8px;
  transform: rotateX(16deg); transform-origin: 50% 100%; }
.h3-fcol { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.h3-fcol-h { font: 700 10px 'Space Grotesk', sans-serif; letter-spacing: .08em; color: var(--h3-muted); text-align: center; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.h3-cell { aspect-ratio: 1.55; border-radius: 8px; display: flex; align-items: flex-end; padding: 3px 6px; background: #2a3045;
  border: 1px solid rgba(255,255,255,.1); font: 700 10px 'Space Grotesk', sans-serif; color: #d7dce8; overflow: hidden; }
.h3-cell.is-done { color: #04151a; border-color: rgba(255,255,255,.28); }
.h3-cell.is-active { background: linear-gradient(160deg, #8b7cff, #5b46d6); color: #fff; border-color: #c4baff;
  box-shadow: 0 0 20px rgba(139,124,255,.7); animation: h3-pulse 1.3s ease-in-out infinite; }
.h3-cell.is-failed { background: #7a2f1f; color: #ffe2da; border-color: var(--h3-fail); }
.h3-legend { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 14px; font: 500 12px Inter, sans-serif; color: var(--h3-muted); }
.h3-legend span:before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; background: #2a3045; }
.h3-legend .is-done:before { background: #2dd4bf; } .h3-legend .is-active:before { background: var(--h3-live-2); }
.h3-legend .is-failed:before { background: var(--h3-fail); }

/* Glass depth for cards, focus clarity, calmer motion */
.h3-card, .h3-result-card { backdrop-filter: blur(6px); }
.h3-shell :focus-visible { outline: 2px solid var(--h3-live) !important; outline-offset: 2px !important; }
.h3-render-fill { background: linear-gradient(90deg, #2dd4bf, #8b7cff) !important; }
.h3-final-action { border-color: rgba(94,234,212,.3) !important; }
.h3-final-action button.primary { min-height: 58px !important; font-size: 16px !important; }
@media (max-width: 900px) {
  .h3-dock { grid-template-columns: 1fr; padding: 10px 12px 12px; }
  .h3-dock-main { gap: 10px; }
  .h3-field-plane { transform: rotateX(8deg); gap: 4px; }
  .h3-cell { padding: 2px 3px; font-size: 8px; }
}
@media (prefers-reduced-motion: reduce) {
  .h3-strip i.is-active, .h3-cell.is-active { animation: none; }
  .h3-field-plane { transform: none; }
}
"""
