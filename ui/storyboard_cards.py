"""Visual storyboard: character cards, scene cards with shot tiles, and full per-shot detail.

Pure functions returning HTML (no Gradio import). Every dynamic value is escaped. Nothing from the production plan
is dropped compared with the old text dump: the summary view is visual, the detail view lists every field.
"""

from __future__ import annotations

import html
import json
from typing import Any, Iterable

_e = html.escape


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _chips(values: Iterable[Any], cls: str = "") -> str:
    items = [_text(v) for v in (values or []) if _text(v)]
    return "".join(f'<span class="h3-chip {cls}">{_e(v)}</span>' for v in items)


def _meta(label: str, value: Any) -> str:
    text = _text(value)
    if not text:
        return ""
    return f'<div class="h3-meta"><span>{_e(label)}</span><b>{_e(text)}</b></div>'


def _duration(shot: dict[str, Any]) -> float:
    try:
        return float(shot.get("duration_seconds", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _qa(shot: dict[str, Any]) -> tuple[str, str]:
    gate = shot.get("quality_gate", {}) or {}
    status = _text(gate.get("status", "")).lower() if isinstance(gate, dict) else ""
    if shot.get("retake_recommended"):
        return "retake", "Retake recommended"
    if status in {"pass", "passed", "ok"}:
        return "pass", "QA pass"
    if status in {"fail", "failed"}:
        return "fail", "QA fail"
    if status:
        return "warn", f"QA {status}"
    return "none", "QA pending"


def character_cards(characters: list[dict[str, Any]]) -> str:
    if not characters:
        return '<div class="h3-empty">No named characters are required for this story.</div>'
    cards = []
    for ch in characters:
        name = _text(ch.get("name")) or "Unnamed"
        appearance = ch.get("appearance", {}) or {}
        if isinstance(appearance, dict):
            looks = "".join(
                f'<div class="h3-meta"><span>{_e(str(k).replace("_", " "))}</span><b>{_e(_text(v))}</b></div>'
                for k, v in appearance.items() if _text(v)
            )
        else:
            looks = _meta("appearance", appearance)
        rules = _chips(ch.get("continuity_rules", []), "is-rule")
        cards.append(
            '<article class="h3-char">'
            f'<div class="h3-avatar" aria-hidden="true">{_e(name[:1].upper())}</div>'
            f'<div class="h3-char-body"><h4>{_e(name)}</h4>'
            f'<div class="h3-role">{_e(_text(ch.get("role")))}</div>'
            f'<p>{_e(_text(ch.get("description")))}</p>'
            f'{_meta("Personality", ch.get("personality"))}'
            f'<details><summary>Appearance &amp; continuity</summary>{looks}'
            f'<div class="h3-chips">{rules}</div></details></div></article>'
        )
    return f'<div class="h3-char-grid">{"".join(cards)}</div>'


def _shot_tile(shot: dict[str, Any]) -> str:
    qa_cls, qa_label = _qa(shot)
    dialogue = _text(shot.get("speech_text"))
    return (
        f'<div class="h3-tile is-{qa_cls}">'
        f'<div class="h3-tile-top"><b>{_e(_text(shot.get("shot_id")))}</b><span>{_duration(shot):g}s</span></div>'
        f'<div class="h3-tile-cam">{_e(_text(shot.get("camera_shot")))}'
        f'{" · " + _e(_text(shot.get("camera_movement"))) if _text(shot.get("camera_movement")) else ""}</div>'
        f'<div class="h3-tile-act">{_e(_text(shot.get("action"))[:140])}</div>'
        f'<div class="h3-tile-foot"><span class="h3-qa is-{qa_cls}">{_e(qa_label)}</span>'
        f'{"<span class=h3-dlg>dialogue</span>" if dialogue else ""}'
        f'<span class="h3-cont">{_e(_text(shot.get("continuity_mode")) or "chained")}</span></div></div>'
    )


def scene_cards(scenes: list[dict[str, Any]], shots: list[dict[str, Any]]) -> str:
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for shot in shots:
        by_scene.setdefault(_text(shot.get("scene_id")), []).append(shot)
    runtime = sum(_duration(s) for s in shots)
    flagged = sum(1 for s in shots if _qa(s)[0] in {"retake", "fail"})
    dialogue = sum(1 for s in shots if _text(s.get("speech_text")))
    stats = (
        '<div class="h3-stats">'
        f'<div><b>{len(scenes)}</b><span>scenes</span></div><div><b>{len(shots)}</b><span>shots</span></div>'
        f'<div><b>{int(runtime // 60)}:{int(runtime % 60):02d}</b><span>runtime</span></div>'
        f'<div><b>{dialogue}</b><span>dialogue shots</span></div>'
        f'<div class="{"is-flag" if flagged else ""}"><b>{flagged}</b><span>need review</span></div></div>'
    )
    if not scenes:
        return stats + '<div class="h3-empty">No scenes in this plan yet.</div>'
    cards = []
    seen: set[str] = set()
    for scene in scenes:
        sid = _text(scene.get("scene_id"))
        seen.add(sid)
        tiles = "".join(_shot_tile(s) for s in by_scene.get(sid, []))
        scene_runtime = sum(_duration(s) for s in by_scene.get(sid, []))
        cards.append(
            '<article class="h3-scene">'
            f'<header><span class="h3-scene-id">{_e(sid)}</span>'
            f'<h4>{_e(_text(scene.get("title")) or _text(scene.get("location")))}</h4>'
            f'<span class="h3-scene-rt">{scene_runtime:g}s</span></header>'
            f'<p>{_e(_text(scene.get("description")))}</p>'
            f'<div class="h3-chips">{_chips(scene.get("characters", []), "is-char")}'
            f'{_chips(scene.get("key_props", []), "is-prop")}{_chips(scene.get("environment_details", []))}</div>'
            f'<div class="h3-tiles">{tiles or "<div class=h3-empty>No shots for this scene.</div>"}</div>'
            '<details class="h3-scene-more"><summary>Location, light, mood and continuity</summary>'
            '<div class="h3-metas">'
            f'{_meta("Location", scene.get("location"))}{_meta("Time", scene.get("time_of_day"))}'
            f'{_meta("Weather", scene.get("weather"))}{_meta("Mood", scene.get("mood"))}'
            f'{_meta("Lighting", scene.get("lighting"))}{_meta("Colour", scene.get("color_temperature"))}'
            f'{_meta("Atmosphere", scene.get("atmosphere"))}</div>'
            f'{_meta("Continuity", scene.get("continuity_notes"))}</details></article>'
        )
    orphans = [s for sid, group in by_scene.items() if sid not in seen for s in group]
    if orphans:
        cards.append(
            '<article class="h3-scene"><header><span class="h3-scene-id">?</span><h4>Shots without a matching scene</h4></header>'
            f'<div class="h3-tiles">{"".join(_shot_tile(s) for s in orphans)}</div></article>'
        )
    return stats + f'<div class="h3-scene-list">{"".join(cards)}</div>'


_SHOT_FIELDS = (
    ("Scene", "scene_id"), ("Duration", "duration_seconds"), ("Characters", "characters"), ("Camera", "camera_shot"),
    ("Movement", "camera_movement"), ("Lens / DOF", "lens_and_depth_of_field"), ("Composition", "composition_notes"),
    ("Lighting", "lighting"), ("Colour temperature", "color_temperature"), ("Mood", "mood"), ("Action", "action"),
    ("Soundscape", "overall_soundscape"), ("Music", "non_diegetic_music"), ("Dialogue", "speech_text"),
    ("Continuity", "continuity_notes"), ("Continuity mode", "continuity_mode"),
)


def shot_detail_list(shots: list[dict[str, Any]]) -> str:
    if not shots:
        return '<div class="h3-empty">No shots in this plan yet.</div>'
    blocks = []
    for shot in shots:
        qa_cls, qa_label = _qa(shot)
        rows = "".join(
            _meta(label, ", ".join(map(_text, value)) if isinstance(value, list) else value)
            for label, key in _SHOT_FIELDS
            for value in [shot.get(key)]
        )
        direction = _text(shot.get("detailed_description") or shot.get("visual_prompt"))
        gate = shot.get("quality_gate", {}) or {}
        blocks.append(
            '<details class="h3-shot-detail">'
            f'<summary><b>{_e(_text(shot.get("shot_id")))}</b><span>{_e(_text(shot.get("action"))[:90])}</span>'
            f'<span class="h3-qa is-{qa_cls}">{_e(qa_label)}</span></summary>'
            f'<div class="h3-metas">{rows}</div>'
            f'<div class="h3-direction"><span>Visual direction</span><p>{_e(direction)}</p></div>'
            f'<div class="h3-direction"><span>Quality gate</span><pre>{_e(json.dumps(gate, ensure_ascii=False, indent=2))}</pre></div>'
            '</details>'
        )
    return f'<div class="h3-shot-detail-list">{"".join(blocks)}</div>'


CARDS_CSS = """
.h3-empty { padding: 22px; text-align: center; color: #a7b0c0; border: 1px dashed rgba(255,255,255,.2); border-radius: 14px; font-size: 13px; }
.h3-stats { display: flex; flex-wrap: wrap; gap: 12px; margin: 0 0 16px; }
.h3-stats > div { flex: 1 1 110px; padding: 12px 14px; border-radius: 14px; border: 1px solid rgba(255,255,255,.12); background: rgba(255,255,255,.04); }
.h3-stats b { display: block; font: 700 24px 'Space Grotesk', Inter, sans-serif; color: #f4f5f7; font-variant-numeric: tabular-nums; }
.h3-stats span { font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: #a7b0c0; }
.h3-stats .is-flag { border-color: #f2a18e; } .h3-stats .is-flag b { color: #f2a18e; }
.h3-char-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 14px; }
.h3-char { display: flex; gap: 14px; padding: 16px; border-radius: 16px; border: 1px solid rgba(255,255,255,.12);
  background: linear-gradient(155deg, rgba(30,36,52,.8), rgba(12,15,22,.9)); }
.h3-avatar { flex: 0 0 48px; height: 48px; border-radius: 14px; display: grid; place-items: center; font: 700 20px 'Space Grotesk', sans-serif;
  color: #07101a; background: linear-gradient(135deg, #f0cb88, #5eead4); }
.h3-char-body { min-width: 0; } .h3-char h4 { margin: 0; font-size: 16px; color: #f4f5f7; }
.h3-role { font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: #5eead4; margin: 2px 0 8px; }
.h3-char p, .h3-scene p { margin: 0 0 8px; font-size: 13px; line-height: 1.55; color: #c4ccd8; }
.h3-char details summary { cursor: pointer; font-size: 12px; color: #e6bc73; margin-top: 8px; }
.h3-meta { display: flex; flex-direction: column; gap: 1px; margin: 5px 0; font-size: 12px; }
.h3-meta span { color: #a7b0c0; font-size: 10px; letter-spacing: .08em; text-transform: uppercase; }
.h3-meta b { font-weight: 500; color: #e5e9f1; line-height: 1.45; }
.h3-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
.h3-chip { padding: 3px 9px; border-radius: 999px; font-size: 11px; background: rgba(255,255,255,.07); color: #d7dce8; border: 1px solid rgba(255,255,255,.1); }
.h3-chip.is-char { background: rgba(94,234,212,.12); border-color: rgba(94,234,212,.35); color: #c9f5ec; }
.h3-chip.is-prop { background: rgba(230,188,115,.12); border-color: rgba(230,188,115,.35); color: #f0d19a; }
.h3-chip.is-rule { background: rgba(139,124,255,.14); border-color: rgba(139,124,255,.4); color: #d9d3ff; }
.h3-scene-list { display: flex; flex-direction: column; gap: 16px; }
.h3-scene { padding: 18px; border-radius: 18px; border: 1px solid rgba(255,255,255,.12);
  background: linear-gradient(155deg, rgba(26,31,45,.85), rgba(11,14,20,.92)); box-shadow: 0 14px 36px rgba(0,0,0,.3); }
.h3-scene header { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; }
.h3-scene h4 { margin: 0; flex: 1; font: 700 17px 'Space Grotesk', Inter, sans-serif; color: #f4f5f7; }
.h3-scene-id { padding: 4px 10px; border-radius: 8px; background: #14171f; border: 1px solid rgba(255,255,255,.18); font: 700 12px 'Space Grotesk', sans-serif; color: #5eead4; }
.h3-scene-rt { font: 600 12px ui-monospace, Menlo, monospace; color: #a7b0c0; }
.h3-metas { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 4px 16px; }
.h3-tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 10px; margin-top: 12px; }
.h3-tile { padding: 11px 12px; border-radius: 12px; border: 1px solid rgba(255,255,255,.12); background: rgba(5,7,11,.6); display: flex; flex-direction: column; gap: 5px; }
.h3-tile.is-retake, .h3-tile.is-fail { border-color: #f2a18e; } .h3-tile.is-pass { border-color: rgba(94,234,212,.4); }
.h3-tile-top { display: flex; justify-content: space-between; font: 700 12px 'Space Grotesk', sans-serif; color: #f4f5f7; }
.h3-tile-top span { color: #a7b0c0; font-weight: 600; }
.h3-tile-cam { font-size: 11px; color: #5eead4; } .h3-tile-act { font-size: 12px; line-height: 1.45; color: #c4ccd8; flex: 1; }
.h3-tile-foot { display: flex; flex-wrap: wrap; gap: 5px; }
.h3-qa, .h3-dlg, .h3-cont { padding: 2px 8px; border-radius: 6px; font-size: 10px; font-weight: 600; background: rgba(255,255,255,.08); color: #d7dce8; }
.h3-qa.is-pass { background: rgba(45,212,191,.18); color: #9ff0e0; } .h3-qa.is-warn { background: rgba(251,191,36,.16); color: #fcd980; }
.h3-qa.is-retake, .h3-qa.is-fail { background: rgba(242,161,142,.2); color: #ffc4b5; } .h3-dlg { background: rgba(139,124,255,.2); color: #d9d3ff; }
.h3-shot-detail-list { display: flex; flex-direction: column; gap: 8px; }
.h3-shot-detail { border: 1px solid rgba(255,255,255,.12); border-radius: 12px; background: rgba(13,16,23,.8); padding: 0 14px; }
.h3-shot-detail summary { display: flex; align-items: center; gap: 12px; padding: 11px 0; cursor: pointer; color: #f4f5f7; }
.h3-shot-detail summary span:nth-child(2) { flex: 1; min-width: 0; color: #a7b0c0; font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.h3-direction { margin: 10px 0 14px; } .h3-direction span { font-size: 10px; letter-spacing: .08em; text-transform: uppercase; color: #a7b0c0; }
.h3-direction p { margin: 4px 0 0; font-size: 13px; line-height: 1.6; color: #dfe4ee; }
.h3-direction pre { margin: 4px 0 0; padding: 10px; border-radius: 8px; background: #05070d; color: #b9c1d6; font-size: 11px; white-space: pre-wrap; overflow-wrap: anywhere; }
.h3-scene-more { margin-top: 10px; }
.h3-scene-more summary { cursor: pointer; font-size: 12px; font-weight: 600; color: #9fb0c6; }
.h3-scene-more .h3-metas { margin-top: 10px; }
.h3-tiles { grid-template-columns: repeat(3, minmax(0, 1fr)) !important; }
@media (max-width: 700px) { .h3-tiles { grid-template-columns: minmax(0, 1fr) !important; } }
"""
