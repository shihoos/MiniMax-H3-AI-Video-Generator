"""Spatial look for the Film Studio: CSS depth, a 3D scene carousel and small client-side helpers.

Presentation only. All data comes from the existing server-rendered components; if the script never runs,
every scene and control stays visible and usable.
"""

from __future__ import annotations

import html
from typing import Any, Iterable

STARTER_STORIES: tuple[tuple[str, str], ...] = (
    ("Lighthouse storm", "A lighthouse keeper climbs the stairs as a violent storm arrives. Below, a small boat is losing "
     "its fight with the sea. He must relight the failing lamp before the rocks claim the sailor, and face the promise "
     "he broke the last time the light went out."),
    ("Desert signal", "A young radio engineer alone at a desert relay station hears her late father's call sign at "
     "midnight. She follows the signal across the dunes through a sandstorm and finds an old expedition camp that "
     "explains why he never came home."),
    ("Night market", "In a neon night market during the monsoon, a street cook discovers that the quiet child eating at "
     "her stall every evening is being searched for across the city. She has one night to get him home safely."),
)


def scene_orbit(scenes: Iterable[dict[str, Any]], shots: Iterable[dict[str, Any]]) -> str:
    """3D carousel of the plan's scenes plus shot filters. The detailed scene cards follow it."""
    scenes = [s for s in scenes if isinstance(s, dict)]
    if not scenes:
        return ""
    counts: dict[str, int] = {}
    for shot in shots:
        key = str(shot.get("scene_id", "") or "").strip()
        counts[key] = counts.get(key, 0) + 1
    step = 360 / max(len(scenes), 8)
    cards = []
    for index, scene in enumerate(scenes):
        sid = str(scene.get("scene_id", "") or "").strip()
        title = str(scene.get("title") or scene.get("location") or sid).strip()
        sub = " · ".join(str(scene.get(k) or "").strip() for k in ("time_of_day", "weather", "mood") if scene.get(k))
        cards.append(
            f'<button type="button" class="h3-orb art-{index % 4}" data-scene="{html.escape(sid)}" data-index="{index}" '
            f'style="--i:{index}"><span class="h3-orb-art" aria-hidden="true"></span><span class="h3-orb-cap">'
            f'<b>{html.escape(title)}</b><small>{html.escape(sid)} · {counts.get(sid, 0)} shots · {html.escape(sub)}</small>'
            "</span></button>"
        )
    return (
        f'<div class="h3-orbit" style="--step:{step}deg;--cur:0" data-count="{len(scenes)}">'
        f'<div class="h3-orbit-stage"><div class="h3-orbit-ring">{"".join(cards)}</div></div>'
        '<div class="h3-orbit-nav">'
        '<button type="button" data-orbit="-1" aria-label="Previous scene">‹</button>'
        '<button type="button" data-orbit="all">Show all scenes</button>'
        '<button type="button" data-orbit="1" aria-label="Next scene">›</button></div>'
        '<div class="h3-filters" role="group" aria-label="Filter shots">'
        '<button type="button" data-filter="all" class="on">All shots</button>'
        '<button type="button" data-filter="review">Need review</button>'
        '<button type="button" data-filter="dialogue">With dialogue</button></div></div>'
    )


SPATIAL_JS = """() => {
  document.documentElement.classList.add('dark'); document.body.classList.add('dark');
  if (window.__h3Spatial) return; window.__h3Spatial = true;

  const scope = (orbit) => orbit.parentElement;
  function paint(orbit) {
    const n = +orbit.dataset.count, cur = +orbit.style.getPropertyValue('--cur') || 0;
    const active = ((cur % n) + n) % n;
    const orbs = orbit.querySelectorAll('.h3-orb');
    orbs.forEach((o, i) => o.classList.toggle('front', i === active));
    const id = orbs[active] && orbs[active].dataset.scene;
    const filtering = scope(orbit).dataset.filter && scope(orbit).dataset.filter !== 'all';
    const showAll = orbit.dataset.all === '1' || filtering;
    scope(orbit).querySelectorAll('.h3-scene').forEach((s) => {
      const tag = s.querySelector('.h3-scene-id');
      s.style.display = showAll || (tag && tag.textContent.trim() === id) ? '' : 'none';
    });
  }
  function turn(orbit, delta) {
    orbit.style.setProperty('--cur', (+orbit.style.getPropertyValue('--cur') || 0) + delta);
    orbit.dataset.all = '0'; paint(orbit);
  }
  function filter(orbit, kind) {
    const root = scope(orbit); root.dataset.filter = kind;
    orbit.querySelectorAll('[data-filter]').forEach((b) => b.classList.toggle('on', b.dataset.filter === kind));
    paint(orbit);
    root.querySelectorAll('.h3-scene').forEach((scene) => {
      let visible = 0;
      scene.querySelectorAll('.h3-tile').forEach((t) => {
        const ok = kind === 'all'
          || (kind === 'review' && /Retake|QA fail|QA retake/i.test(t.textContent))
          || (kind === 'dialogue' && /dialogue/i.test(t.textContent));
        t.style.display = ok ? '' : 'none'; if (ok) visible += 1;
      });
      if (kind !== 'all') scene.style.display = visible ? '' : 'none';
    });
  }

  document.addEventListener('click', (e) => {
    const orbit = e.target.closest('.h3-orbit');
    if (!orbit) return;
    const orb = e.target.closest('.h3-orb'), nav = e.target.closest('[data-orbit]'), flt = e.target.closest('[data-filter]');
    if (orb) {
      const n = +orbit.dataset.count, cur = +orbit.style.getPropertyValue('--cur') || 0;
      let d = +orb.dataset.index - (((cur % n) + n) % n);
      if (d > n / 2) d -= n; if (d < -n / 2) d += n;
      turn(orbit, d);
    } else if (nav) {
      if (nav.dataset.orbit === 'all') { orbit.dataset.all = orbit.dataset.all === '1' ? '0' : '1'; paint(orbit); }
      else turn(orbit, +nav.dataset.orbit);
    } else if (flt) filter(orbit, flt.dataset.filter);
  });
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, textarea, select, [contenteditable="true"]')) return;
    const orbit = document.querySelector('.h3-orbit');
    if (!orbit || !orbit.offsetParent) return;
    if (e.key === 'ArrowLeft') turn(orbit, -1);
    if (e.key === 'ArrowRight') turn(orbit, 1);
  });
  let startX = null, startOrbit = null;
  document.addEventListener('pointerdown', (e) => {
    const stage = e.target.closest('.h3-orbit-stage');
    if (stage) { startX = e.clientX; startOrbit = stage.parentElement; }
  });
  document.addEventListener('pointerup', (e) => {
    if (startX !== null && Math.abs(e.clientX - startX) > 60) turn(startOrbit, e.clientX < startX ? 1 : -1);
    startX = null;
  });

  // Gentle parallax on the glass panels.
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
    document.addEventListener('pointermove', (e) => {
      const s = document.documentElement.style;
      s.setProperty('--mx', (e.clientX / innerWidth - 0.5).toFixed(3));
      s.setProperty('--my', (e.clientY / innerHeight - 0.5).toFixed(3));
    }, { passive: true });
  }

  // Each mode's story survives a reload separately (this browser only).
  const drafts = [['.h3-story-editor textarea', 'h3-story-draft'], ['.h3-groq-story textarea', 'h3-groq-story-draft']];
  document.addEventListener('input', (e) => {
    for (const [selector, key] of drafts) {
      if (e.target.matches && e.target.matches(selector)) { try { localStorage.setItem(key, e.target.value); } catch (_) {} }
    }
  });
  const restored = new Set();
  let wasRendering = false;
  function sync() {
    for (const [selector, key] of drafts) {
      const box = document.querySelector(selector);
      if (!box || restored.has(key)) continue;
      restored.add(key);
      try {
        const saved = localStorage.getItem(key);
        if (saved && !box.value.trim()) { box.value = saved; box.dispatchEvent(new Event('input', { bubbles: true })); }
      } catch (_) {}
    }
    document.querySelectorAll('.h3-orbit').forEach((o) => { if (!o.dataset.ready) { o.dataset.ready = '1'; paint(o); } });
    const head = document.querySelector('.h3-dock-text strong');
    if (head) {
      const text = head.textContent;
      if (text === 'Film complete' && wasRendering) {
        document.title = 'Film ready - H3 Studio';
        if (window.Notification && Notification.permission === 'granted') new Notification('Your film is ready');
      }
      wasRendering = text === 'Rendering' || text === 'Queued';
    }
  }
  new MutationObserver(sync).observe(document.body, { childList: true, subtree: true });
  document.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b && /Approve & Generate/i.test(b.textContent) && window.Notification && Notification.permission === 'default') {
      Notification.requestPermission();
    }
  });
  sync();
}"""


SPATIAL_CSS = """
/* ================= Spatial skin (loaded last) ================= */
:root { --mx: 0; --my: 0; }
body, gradio-app { background: #04050a !important; }
.gradio-container { background: transparent !important; }
gradio-app:before { content: ""; position: fixed; inset: -20%; z-index: 0; pointer-events: none; filter: blur(30px);
  background: radial-gradient(40% 30% at 30% 30%, rgba(90,80,255,.26), transparent 70%),
    radial-gradient(34% 28% at 74% 55%, rgba(0,190,200,.17), transparent 70%),
    radial-gradient(30% 22% at 55% 14%, rgba(255,120,80,.13), transparent 70%);
  animation: h3-drift 18s ease-in-out infinite alternate; }
gradio-app:after { content: ""; position: fixed; left: -50%; width: 200%; bottom: 0; height: 42%; z-index: 0; pointer-events: none;
  transform: perspective(520px) rotateX(66deg); transform-origin: 50% 100%;
  background-image: linear-gradient(rgba(140,160,255,.26) 1px, transparent 1px), linear-gradient(90deg, rgba(140,160,255,.26) 1px, transparent 1px);
  background-size: 70px 70px; -webkit-mask: linear-gradient(transparent, #000 80%); mask: linear-gradient(transparent, #000 80%); }
.gradio-container { position: relative; z-index: 1; }
@keyframes h3-drift { to { transform: translate(4%, -3%) scale(1.08); } }
.h3-shell { padding-bottom: 130px !important; }
.footer, footer { opacity: .5; }

/* floating step dock */
.h3-tabs > .tab-wrapper { position: fixed !important; left: 50%; bottom: 18px; transform: translateX(-50%); z-index: 60;
  width: max-content !important; max-width: calc(100vw - 20px); height: auto !important; padding: 7px !important; margin: 0 !important;
  border-radius: 999px; border: 1px solid rgba(255,255,255,.16); background: rgba(18,21,36,.86);
  backdrop-filter: blur(22px); box-shadow: 0 24px 60px rgba(0,0,0,.6), inset 0 1px rgba(255,255,255,.16); }
.h3-tabs .tab-container { height: auto !important; gap: 4px; border: 0 !important; }
.h3-tabs .tab-container:after { display: none !important; }
.h3-tabs .tab-container button { height: 44px !important; min-height: 44px !important; padding: 0 22px !important; border-radius: 999px !important;
  color: #b4bbd4 !important; font-weight: 600 !important; border: 0 !important; background: transparent !important; white-space: nowrap; }
.h3-tabs .tab-container button.selected { background: #fff !important; color: #07080f !important; }
.h3-tabs .tab-container button.selected:after { display: none !important; }
.h3-tabs .overflow-dropdown { bottom: 56px !important; top: auto !important; background: #12152a !important; }

/* headlines */
.h3-section-kicker, .h3-section-title, .h3-section-copy { text-align: center; }
.h3-section-title p, .h3-section-title { font-size: clamp(28px, 4vw, 50px) !important; font-weight: 700 !important; letter-spacing: -.025em !important;
  line-height: 1.12 !important; color: #f4f5fb !important; }
.h3-section-copy p { color: #9aa1bd !important; }

/* glass */
.h3-card, .h3-result-card, .h3-launch, .h3-dock { border-radius: 24px !important; border: 1px solid rgba(255,255,255,.14) !important;
  background: linear-gradient(160deg, rgba(40,46,74,.66), rgba(14,17,30,.74)) !important;
  backdrop-filter: blur(22px) saturate(140%); box-shadow: 0 34px 70px -32px rgba(0,0,0,.8), inset 0 1px rgba(255,255,255,.14) !important; }
.h3-story-card, .h3-source-card { transform: perspective(1600px) rotateY(calc(var(--mx) * 2.4deg)) rotateX(calc(var(--my) * -2deg));
  transition: transform .2s ease-out; }
.h3-story-card:focus-within, .h3-source-card:focus-within { transform: none; }
.h3-primary, .h3-shell button.primary { background: #fff !important; color: #07080f !important; border: 0 !important;
  border-radius: 999px !important; box-shadow: 0 0 40px rgba(160,190,255,.38) !important; }
.h3-shell button.secondary { border-radius: 999px !important; }

/* story source: three large, clearly boxed choices */
.h3-mode-picker { padding: 0 !important; border: 0 !important; background: transparent !important; }
.h3-mode-picker [data-testid="block-info"] { display: block; margin: 0 auto 12px; text-align: center; letter-spacing: .16em; font-size: 12px !important; color: #aab2d2 !important; }
.h3-mode-picker .wrap { display: grid !important; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px !important; }
.h3-mode-picker label { position: relative; display: flex !important; align-items: flex-start !important; gap: 12px; min-height: 108px; padding: 20px 20px 16px !important;
  border-radius: 20px !important; border: 2px solid rgba(170,182,255,.38) !important; cursor: pointer;
  background: linear-gradient(165deg, rgba(58,66,112,.72), rgba(20,24,44,.86)) !important; box-shadow: 0 18px 36px -20px #000;
  transition: transform .2s, border-color .2s, box-shadow .2s; }
.h3-mode-picker label:hover { transform: translateY(-4px); border-color: #aab6ff !important; }
.h3-mode-picker label.selected, .h3-mode-picker label:has(input:checked) { border-color: #fff !important;
  background: linear-gradient(165deg, rgba(123,108,255,.60), rgba(20,100,110,.55)) !important; box-shadow: 0 0 44px rgba(130,140,255,.55) !important; }
.h3-mode-picker input[type="radio"] { width: 20px !important; height: 20px !important; flex: none; appearance: none; border-radius: 50%;
  border: 2px solid #dfe3ff !important; background: transparent !important; box-shadow: none !important; }
.h3-mode-picker input[type="radio"]:checked { background: radial-gradient(circle, #fff 0 45%, transparent 52%) !important; }
.h3-mode-picker label span { font-size: 16px !important; font-weight: 700; color: #fff !important; line-height: 1.35; margin: 0 !important; }
.h3-mode-picker label span:after { display: block; margin-top: 6px; font-size: 12.5px; font-weight: 450; color: #c6ccea; }
.h3-mode-picker label:nth-of-type(1) span:after { content: "Your finished story, directed privately on this machine."; }
.h3-mode-picker label:nth-of-type(2) span:after { content: "One prompt gives you the story and the finished preview."; }
.h3-mode-picker label:nth-of-type(3) span:after { content: "Paste a ready 12-scene production plan."; }
.h3-starters { justify-content: center !important; gap: 10px !important; flex-wrap: wrap; align-items: center; }
.h3-starters button { flex: 0 0 auto !important; min-width: 0 !important; }

/* 3D scene carousel */
.h3-orbit-stage { position: relative; height: 320px; perspective: 1400px; overflow: hidden; touch-action: pan-y; cursor: grab; }
.h3-orbit-ring { position: absolute; left: 50%; top: 46%; transform-style: preserve-3d;
  transform: translateZ(-640px) rotateY(calc(var(--cur) * var(--step) * -1)); transition: transform .8s cubic-bezier(.2,.8,.2,1); }
.h3-orb { position: absolute; width: 330px; height: 230px; left: -165px; top: -115px; padding: 0 !important; overflow: hidden; text-align: left;
  border-radius: 22px !important; border: 1px solid rgba(255,255,255,.2) !important; backface-visibility: hidden; cursor: pointer;
  transform: rotateY(calc(var(--i) * var(--step))) translateZ(640px); filter: brightness(.45) saturate(.75); transition: filter .5s, box-shadow .5s; }
.h3-orb.front { filter: none; box-shadow: 0 30px 80px -18px rgba(110,130,255,.7); }
.h3-orb-art { position: absolute; inset: 0; }
.h3-orb-art:before { content: ""; position: absolute; right: 24%; top: 24%; width: 60px; height: 60px; border-radius: 50%;
  background: radial-gradient(circle, #fff1cc 0 18%, rgba(255,196,120,.5) 36%, transparent 70%); }
.h3-orb-art:after { content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 48%; background: rgba(5,8,22,.62);
  clip-path: polygon(0 45%, 18% 24%, 34% 52%, 52% 18%, 70% 46%, 86% 30%, 100% 50%, 100% 100%, 0 100%); }
.art-0 .h3-orb-art { background: linear-gradient(180deg, #0b1b3a, #d96c4a 70%, #ffd08a); }
.art-1 .h3-orb-art { background: linear-gradient(180deg, #141034, #6a3f8f 65%, #f09a7a); }
.art-2 .h3-orb-art { background: linear-gradient(180deg, #04101f, #1d4f6e 65%, #8fd0d8); }
.art-3 .h3-orb-art { background: linear-gradient(180deg, #1a0f24, #a23b4e 65%, #ffb067); }
.h3-orb-cap { position: absolute; left: 0; right: 0; bottom: 0; padding: 36px 16px 14px; background: linear-gradient(transparent, rgba(3,4,10,.95)); }
.h3-orb-cap b { display: block; font-size: 18px; color: #fff; } .h3-orb-cap small { color: #c2c9e8; font-size: 11.5px; }
.h3-orbit-nav, .h3-filters { display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; margin: 6px 0; }
.h3-orbit-nav button, .h3-filters button { min-height: 40px !important; padding: 0 18px !important; border-radius: 999px !important;
  border: 1px solid rgba(255,255,255,.22) !important; background: rgba(255,255,255,.06) !important; color: #e4e8fb !important; cursor: pointer; }
.h3-filters button.on { background: #fff !important; color: #07080f !important; }

/* render: curved wall of shots */
.h3-field3d { perspective: 1100px; }
.h3-field-plane { transform: rotateY(calc(var(--mx) * 8deg)) rotateX(calc(8deg - var(--my) * 6deg)) !important; transform-style: preserve-3d; }
.h3-fcol { transform-style: preserve-3d; }
.h3-fcol:nth-child(1), .h3-fcol:nth-child(12) { transform: translateZ(70px) rotateY(0deg); }
.h3-fcol:nth-child(2), .h3-fcol:nth-child(11) { transform: translateZ(48px); }
.h3-fcol:nth-child(3), .h3-fcol:nth-child(10) { transform: translateZ(30px); }
.h3-fcol:nth-child(4), .h3-fcol:nth-child(9) { transform: translateZ(15px); }
.h3-fcol:nth-child(5), .h3-fcol:nth-child(8) { transform: translateZ(5px); }
.h3-fcol:nth-child(-n+3) { rotate: y 14deg; } .h3-fcol:nth-child(n+10) { rotate: y -14deg; }
.h3-cell { aspect-ratio: 1.1; border-radius: 11px; }
.h3-dock-pct { font-size: 30px !important; }

@media (max-width: 800px) {
  .h3-mode-picker .wrap { grid-template-columns: 1fr; }
  .h3-mode-picker label { min-height: 0; }
  .h3-orbit-stage { height: 270px; }
  .h3-orb { width: 250px; height: 180px; left: -125px; top: -90px; }
  .h3-tabs .tab-container button { padding: 0 12px !important; }
  .h3-story-card, .h3-source-card { transform: none; }
}
@media (prefers-reduced-motion: reduce) {
  gradio-app:before { animation: none; }
  .h3-orbit-ring { transition: none; }
  .h3-story-card, .h3-source-card { transform: none; }
}
"""

SPATIAL_CSS += """
.block.h3-mode-picker, .h3-mode-picker.block { background: transparent !important; border: 0 !important; box-shadow: none !important; overflow: visible !important; }
.form:has(> .h3-mode-picker) { background: transparent !important; border: 0 !important; box-shadow: none !important; overflow: visible !important; }
.h3-orbit-nav button, .h3-filters button { margin: 0 !important; height: 40px; }
.h3-filters { margin-bottom: 14px; }
@media (max-width: 800px) {
  .h3-tabs > .tab-wrapper { width: calc(100vw - 8px) !important; max-width: calc(100vw - 8px); bottom: 8px; padding: 5px !important; }
  .h3-tabs .tab-container { gap: 0 !important; justify-content: space-around; }
  .h3-tabs .tab-container button { padding: 0 3px !important; font-size: 11px !important; letter-spacing: -.01em; }
}
"""

SPATIAL_CSS += """
.h3-story-card .cm-editor { min-height: 300px; }
.h3-story-card .cm-gutters, .h3-story-card .cm-content { min-height: 300px !important; }
"""
