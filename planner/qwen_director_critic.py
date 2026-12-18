from __future__ import annotations

import re

import json

from planner.config import DIRECTOR_N_CTX, director_critic_enabled
from planner.entity_resolver import EntityResolver
from planner.qwen_director_runtime import _with_faulthandler_watchdog


class QwenDirectorCriticMixin:
    @_with_faulthandler_watchdog
    def _reconcile_critique(self, critique: dict, plan: dict) -> dict:
        """Make the critic's verdict self-consistent and add deterministic checks the 14B critic misses.

        Trace evidence: the critic returned score 10 for a plan with a sign spoken as dialogue and
        contradictory lighting, and score 1 / status "review" with ZERO findings elsewhere. An
        unexplained score is not actionable, so the verdict is derived from findings that can be pointed to.
        """
        if not isinstance(critique, dict):
            return critique
        findings = [str(f).strip() for f in (critique.get("findings") or []) if str(f).strip()]
        model_findings = list(findings)
        shot_findings = [
            f for f in (critique.get("shot_findings") or [])
            if isinstance(f, dict) and str(f.get("finding", "")).strip()
        ]
        model_shot_findings = list(shot_findings)

        shots = [s for s in (plan.get("shots") or []) if isinstance(s, dict)]
        by_scene: dict[str, list[dict]] = {}
        for shot in shots:
            by_scene.setdefault(str(shot.get("scene_id", "") or ""), []).append(shot)
        seen_dialogue: dict[str, str] = {}
        for shot in shots:
            sid = str(shot.get("shot_id", "") or "")
            for event in shot.get("dialogue_events") or []:
                if not isinstance(event, dict):
                    continue
                key = self._normalize_dialogue_text(event.get("text", ""))
                if key and key in seen_dialogue and not event.get("continues_from_previous_shot"):
                    shot_findings.append({"shot_id": sid, "severity": "warning",
                                          "finding": f"Dialogue line repeats {seen_dialogue[key]}."})
                elif key:
                    seen_dialogue[key] = sid
        for scene_id, group in by_scene.items():
            lights = {str(s.get("lighting", "") or "").strip().lower() for s in group}
            lights.discard("")
            if len(lights) > 1:
                shot_findings.append({"shot_id": str(group[0].get("shot_id", "") or scene_id), "severity": "warning",
                                      "finding": f"Scene {scene_id} changes lighting between shots."})
            places = {str(s.get("location", "") or "").strip().lower() for s in group}
            places.discard("")
            if len(places) > 1:
                shot_findings.append({"shot_id": str(group[0].get("shot_id", "") or scene_id), "severity": "warning",
                                      "finding": f"Scene {scene_id} changes location between shots."})
            pairs = [(str(s.get("camera_shot", "")).strip().lower(), str(s.get("camera_movement", "")).strip().lower()) for s in group]
            if len(pairs) > 1 and len(set(pairs)) == 1:
                shot_findings.append({"shot_id": str(group[0].get("shot_id", "") or scene_id), "severity": "warning",
                                      "finding": f"Scene {scene_id} repeats the same framing and movement."})

        def _is_case_only_roster_false_positive(finding: str) -> bool:
            lowered = str(finding or "").casefold()
            if "roster" not in lowered or not re.search(r"\b(mismatch|different|missing|not in)\b", lowered):
                return False
            quoted = re.findall(r"['\"]([^'\"]{1,80})['\"]", str(finding or ""))
            if len(quoted) < 2:
                return False
            return EntityResolver.normalize(quoted[0]) == EntityResolver.normalize(quoted[1])

        def _is_cross_scene_coverage_false_positive(finding: str) -> bool:
            lowered = str(finding or "").casefold()
            if not re.search(r"\b(framing|action|distinct|similar|repeat|repeated|coverage)\b", lowered):
                return False
            scene_ids = re.findall(r"\b(scene_\d+)_shot_\d+\b", lowered)
            return len(scene_ids) >= 2 and len(set(scene_ids)) > 1

        def _is_unsupported_finding(finding: str) -> bool:
            return _is_case_only_roster_false_positive(finding) or _is_cross_scene_coverage_false_positive(finding)

        story_evidence = str(plan.get("story", "") or "")
        story_paragraphs = [
            part.strip() for part in re.split(r"\n\s*\n+", story_evidence) if part.strip()
        ]
        scene_by_id = {
            str(scene.get("scene_id", "") or "").strip(): scene
            for scene in (plan.get("scenes", []) or []) if isinstance(scene, dict)
        }

        def _scene_number(scene_id: str) -> int | None:
            match = re.search(r"(\d+)$", str(scene_id or "").strip())
            return int(match.group(1)) if match else None

        def _story_for_scene_numbers(numbers: set[int]) -> str:
            if not numbers:
                return story_evidence
            selected = [
                story_paragraphs[number - 1]
                for number in sorted(numbers)
                if 1 <= number <= len(story_paragraphs)
            ]
            # If the source is not paragraph-aligned with scene IDs, do not silently
            # discard the evidence; retain the full text and let the quote/target checks decide.
            return "\n\n".join(selected) if selected else story_evidence

        def _normalized_evidence(value: str) -> str:
            return re.sub(r"\s+", " ", str(value or "")).strip().casefold()

        def _quoted_spans(finding: str) -> list[tuple[str, str]]:
            spans = []
            pattern = r"""[“"]([^”"]{8,})[”"]|[‘']([^’']{8,})[’']"""
            for match in re.finditer(pattern, str(finding or "")):
                span = str(match.group(1) or match.group(2) or "").strip()
                if len(span.split()) < 2:
                    continue
                clause_start = max(
                    str(finding or "").rfind(";", 0, match.start()),
                    str(finding or "").rfind(".", 0, match.start()),
                    str(finding or "").rfind("\n", 0, match.start()),
                ) + 1
                prefix = str(finding or "")[clause_start:match.start()]
                role = "target" if re.search(
                    r"\b(?:current|plan/current|plan-side|existing)\b",
                    prefix, re.I,
                ) else "story"
                spans.append((span, role))
            return spans

        def _finding_has_source_quote(finding: str, *, shot_id: str = "") -> bool:
            spans = _quoted_spans(finding)
            if not spans:
                return False
            shot = next((item for item in shots if str(item.get("shot_id", "") or "").strip() == shot_id), None)
            target_parts = []
            relevant_story = story_evidence
            if shot is not None:
                shot_scene_id = str(shot.get("scene_id", "") or "").strip()
                shot_scene_number = _scene_number(shot_scene_id)
                relevant_story = _story_for_scene_numbers({shot_scene_number} if shot_scene_number else set())
                target_parts.extend(str(shot.get(field, "") or "") for field in (
                    "action", "visual_prompt", "location", "lighting", "color_temperature", "mood",
                ))
                target_parts.extend(str(value) for value in (shot.get("characters", []) or []))
                target_parts.extend(
                    str(event.get("text", "") or "") for event in (shot.get("dialogue_events", []) or [])
                    if isinstance(event, dict)
                )
                scene = scene_by_id.get(str(shot.get("scene_id", "") or "").strip())
                if scene:
                    target_parts.extend(str(scene.get(field, "") or "") for field in (
                        "description", "scene_objective", "location",
                    ))
                    target_parts.extend(str(value) for value in (scene.get("characters", []) or []))
            else:
                # Scope a scene-level finding to the named scene; a quote copied from a
                # different scene must not validate a false omission/mismatch claim.
                scene_numbers = {
                    int(value) for value in re.findall(r"\bscene[_\s-]*0*(\d+)\b", str(finding or ""), re.I)
                }
                if scene_numbers:
                    relevant_story = _story_for_scene_numbers(scene_numbers)
                all_scenes = [
                    scene for scene in (plan.get("scenes", []) or []) if isinstance(scene, dict)
                ]
                if scene_numbers:
                    target_scenes = []
                    for scene in all_scenes:
                        scene_match = re.search(r"(\d+)$", str(scene.get("scene_id", "")))
                        if scene_match and int(scene_match.group(1)) in scene_numbers:
                            target_scenes.append(scene)
                else:
                    target_scenes = all_scenes
                target_scene_ids = {str(scene.get("scene_id", "") or "").strip() for scene in target_scenes}
                target_parts.extend(
                    str(scene.get(field, "") or "")
                    for scene in target_scenes
                    for field in ("description", "scene_objective", "location")
                )
                target_parts.extend(
                    str(shot_item.get(field, "") or "")
                    for shot_item in shots
                    if (
                        str(shot_item.get("scene_id", "") or "").strip() in target_scene_ids
                        if scene_numbers else True
                    )
                    for field in ("action", "visual_prompt", "location")
                )
            normalized_story = _normalized_evidence(relevant_story)
            normalized_targets = [_normalized_evidence(part) for part in target_parts if part]
            story_hit = any(
                _normalized_evidence(span) in normalized_story
                for span, role in spans if role == "story"
            )
            target_hit = any(
                _normalized_evidence(span) in target
                for span, role in spans if role == "target"
                for target in normalized_targets
            )
            needs_both_sides = bool(re.search(
                r"\b(?:omits?|omitted|missing|absent|not present|not in|does not|doesn't|never|"
                r"contradicts?|inconsistent|inconsistency|mismatch(?:ed)?|differs?|conflict(?:s|ing)?|"
                r"invented|unsupported|not grounded|not supported|unfaithful)\b",
                str(finding or ""), re.I,
            ))
            # The critic's own contract says a mismatch needs evidence from both sides.
            # A story quote alone must not be used to support a false claim that the story omits it.
            if needs_both_sides:
                return story_hit and target_hit
            return story_hit or target_hit

        def _roster_claim_is_supported(finding: str, shot_id: str = "") -> bool:
            lowered = str(finding or "").casefold()
            if not any(marker in lowered for marker in (
                "roster", "characters list", "shot characters", "scene characters",
                "character list", "character binding", "visible character",
            )):
                return True
            identifiers = [shot_id] if shot_id else re.findall(r"scene_\d+_shot_\d+", str(finding or ""), re.I)
            if not identifiers:
                return False
            by_id = {str(item.get("shot_id", "") or "").strip(): item for item in shots}
            roster_values = plan.get("roster", plan.get("characters", [])) or []
            alias_to_canonical = {}
            for character in roster_values:
                if not isinstance(character, dict):
                    continue
                canonical = EntityResolver.normalize(str(character.get("name", "")) or str(character.get("character_id", "")))
                if not canonical:
                    continue
                alias_to_canonical[canonical] = canonical
                cid = str(character.get("character_id", "") or "").strip()
                if cid:
                    alias_to_canonical[cid] = canonical
                    alias_to_canonical[EntityResolver.normalize(cid)] = canonical
                for alias in (character.get("aliases", []) or []) + (character.get("semantic_aliases", []) or []):
                    alias_key = EntityResolver.normalize(str(alias))
                    if alias_key:
                        alias_to_canonical[alias_key] = canonical
            normalize_name = lambda value: alias_to_canonical.get(
                EntityResolver.normalize(str(value)),
                EntityResolver.normalize(str(value)),
            )
            def normalize_names(values):
                names = set()
                for value in values or []:
                    surfaces = [value.get("name", ""), *(value.get("aliases", []) or [])] if isinstance(value, dict) else [value]
                    names.update(normalize_name(surface) for surface in surfaces if str(surface).strip())
                return names
            roster = normalize_names(roster_values)
            for identifier in identifiers:
                shot = by_id.get(identifier)
                scene = scene_by_id.get(str((shot or {}).get("scene_id", "") or "").strip())
                if not shot or not scene:
                    continue
                shot_names = normalize_names(shot.get("characters", []))
                scene_names = normalize_names(scene.get("characters", []))
                if shot_names - scene_names or scene_names - roster:
                    return True
                # Roster membership is checked from explicit structured arrays only;
                # never infer physical presence from action prose.
                if scene_names - shot_names:
                    return True
            return False

        valid_shot_ids = {
            str(item.get("shot_id", "") or "").strip() for item in shots
            if str(item.get("shot_id", "") or "").strip()
        }
        verified_model_shot_findings = [
            item for item in model_shot_findings
            if str(item.get("shot_id", "") or "").strip() in valid_shot_ids
            and not _is_unsupported_finding(str(item.get("finding", "") or ""))
            and _roster_claim_is_supported(str(item.get("finding", "") or ""), str(item.get("shot_id", "") or "").strip())
            and _finding_has_source_quote(
                str(item.get("finding", "") or ""),
                shot_id=str(item.get("shot_id", "") or "").strip(),
            )
        ]
        shot_ids_with_findings = {
            str(item.get("shot_id", "") or "").strip() for item in verified_model_shot_findings
        }
        verified_findings = [
            item for item in model_findings
            if not _is_unsupported_finding(item)
            and _finding_has_source_quote(item)
            and _roster_claim_is_supported(item)
            and not any(identifier in item for identifier in shot_ids_with_findings)
        ]
        filtered_finding_count = (
            len(model_findings) + len(model_shot_findings)
            - len(verified_findings) - len(verified_model_shot_findings)
        )
        # Keep only exact-source-backed model findings. Deterministic checks added above remain
        # because they are generated from plan fields directly, not unsupported model claims.
        deterministic_shot_findings = shot_findings[len(model_shot_findings):]
        findings = verified_findings
        shot_findings = verified_model_shot_findings + deterministic_shot_findings
        if filtered_finding_count:
            print(
                f"[DIRECTOR] critic post-filter removed {filtered_finding_count} finding(s) without a valid exact source quote or target id",
                flush=True,
            )

        # Reject no-op and out-of-vocabulary camera patches before the orchestrator
        # sees them. Valid aliases are canonicalized; unknown labels are not applied.
        from planner.qwen_director_prompts import (
            CAMERA_MOVEMENT_OPTIONS, CAMERA_SHOT_OPTIONS,
            normalize_camera_movement, normalize_camera_shot,
        )
        shot_by_id = {str(item.get("shot_id", "") or "").strip(): item for item in shots
                       if str(item.get("shot_id", "") or "").strip()}
        patchable_fields = {
            "action", "camera_shot", "camera_movement", "lens_and_depth_of_field",
            "composition_notes", "mood", "visual_prompt", "overall_soundscape", "non_diegetic_music",
        }
        patchable_shot_ids = {
            str(item.get("shot_id", "") or "").strip() for item in verified_model_shot_findings
            if str(item.get("shot_id", "") or "").strip()
        }
        filtered_patches = []
        for patch_item in critique.get("shot_patches", []) or []:
            if not isinstance(patch_item, dict):
                continue
            shot_id = str(patch_item.get("shot_id", "") or "").strip()
            current_shot = shot_by_id.get(shot_id)
            patch = patch_item.get("patch", {})
            if current_shot is None or shot_id not in patchable_shot_ids or not isinstance(patch, dict):
                continue
            changed = {}
            for field, raw_value in patch.items():
                if field not in patchable_fields or not isinstance(raw_value, str) or not raw_value.strip():
                    continue
                value = raw_value.strip()
                if field == "camera_shot":
                    value, status = normalize_camera_shot(value)
                    if status == "fallback" or value not in CAMERA_SHOT_OPTIONS:
                        continue
                elif field == "camera_movement":
                    value, status = normalize_camera_movement(value)
                    if status == "fallback" or value not in CAMERA_MOVEMENT_OPTIONS:
                        continue
                if value != str(current_shot.get(field, "") or "").strip():
                    changed[field] = value
            if changed:
                filtered_patches.append({"shot_id": shot_id, "patch": changed})
        critique["shot_patches"] = filtered_patches

        critique["shot_findings"] = shot_findings
        has_findings = bool(findings or shot_findings)
        try:
            score = float(critique.get("overall_score", 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        if not has_findings:
            # Never manufacture a score. An unexplained low critic score is itself an actionable
            # defect in the critic output, so surface that inconsistency without rewriting the score.
            if 0.0 < score < 8.0:
                findings.append(
                    f"Critic returned a low overall score ({score:g}) without an actionable finding."
                )
                critique["findings"] = findings
                critique["status"] = "review"
            else:
                critique["status"] = "pass"
        else:
            critique["status"] = "review"
            ceiling = max(1.0, 10.0 - 1.5 * len(shot_findings) - len(findings))
            critique["overall_score"] = round(min(score or ceiling, ceiling), 1)
        critique["findings"] = findings
        return critique

    def critique_plan(self, *, mode: str, user_input: str, plan: dict) -> dict | None:
        """Run the mandatory read-only cinematic critique with bounded scene-window fallback.

        The full unabridged story is always the primary evidence. If it cannot fit the
        context or a response is truncated/incomplete, adjacent scene windows are
        audited separately. Every window must explicitly confirm its assigned scene and
        shot IDs; a merged critique is accepted only when the deterministic coverage
        manifest proves every scene and shot was reviewed. Any failure is fatal.
        """
        if not director_critic_enabled():
            raise RuntimeError(
                "Director critique is mandatory production verification, but the runtime feature is disabled."
            )
        system_prompt = """
    You audit a film production plan against its story. Check each item and report only defects you
    can point to.

    EVIDENCE RULES
    - Every finding must include short verbatim evidence. For a story/shot mismatch, format both sides explicitly:
      `story/source: "<exact story words>"; plan/current: "<exact action or visual_prompt words>"`.
      Quote the field that is actually wrong; do not attribute visual_prompt wording to action or vice versa.
      For action distinctness, quote both complete action fragments and identify both shot_ids. If exact support is unavailable, omit it.
    - Compare character names case-insensitively for identity after trimming whitespace. Capitalization alone
      is not a roster defect; preserve canonical roster spelling in any patch.
    - A person mentioned only as a radio/intercom/recording voice is not necessarily visible in the shot.
      Do not report the remote speaker as missing from the visible-character list unless the story places them there.
    - Do not claim an event or object transition is absent when the story states it explicitly. Read the whole
      relevant sentence before reporting a continuity defect.

    CHECKS
    1. ROSTER: compare the structured `roster`, scene `character_ids`/`characters`, and shot `character_ids`/`characters`
       arrays directly. character_ids are authoritative identity keys; display names are presentation only.
       A scene character may appear in only the shots where they are visible; do not require every scene character in every shot.
       A remote/off-screen speaker is not a visible character. Never report a roster mismatch unless the actual arrays show it.
    2. FIDELITY: each shot `action` and `visual_prompt` must depict events that happen in the story
       for that scene. Report invented events, objects, or people.
    3. MATCH: `visual_prompt` must describe the same moment as `action`. Report contradictions.
    4. CONTINUITY: check lighting, location, and who is present between consecutive shots, AND track
       story-established key objects across the full story. Once a character pockets, hands over, drops,
       breaks, seals, or destroys an object, later shots must respect that state unless an intervening
       event explains the change. Do not show an object back at an earlier location after it was moved.
    5. FRAMING: shots of one scene must not repeat the same camera_shot and camera_movement.
    6. ACTION DISTINCTNESS: paired shots in one scene must use complementary actions, not two
       paraphrases of the same observable action. Same character, goal or recovery sequence is not a duplicate:
       assessing an injury, treating it and helping the person stand are distinct state-changing beats. Report only
       when the same physical action is repeated; identify both shot_ids and quote both action fields. A patch may refine the later shot only by selecting another
       reaction, evidence detail, or state change already supported by the story/scene; never invent an event.

    COVERAGE CONTRACT
    - `critique_assignment` names the exact scene_ids and shot_ids assigned to this critique window.
    - `coverage.scene_ids` must equal the assigned scene_ids and `coverage.shot_ids` must equal the assigned shot_ids.
      Never omit an assigned item or claim an item assigned to another window.
    - An incomplete or mismatched coverage object is an invalid critique.

    OUTPUT RULES
    - overall_score is 1 (unusable) to 10 (no defects).
    - status is "review" if there is at least one finding, otherwise "pass".
    - Use `findings` for story/scene-level defects and `shot_findings` for shot-specific defects; never duplicate
      one shot defect in both arrays. Merge repeats of the same defect into ONE finding. Keep each finding concise.
      Never return a patch identical to the current field.
    - Every finding names a shot_id or scene_id and states one actionable defect concisely; include only the short evidence quote needed to prove it.
    - Add a shot_patch only for a defect in checks 2, 3, 5, or 6. Patch only `action`, `camera_shot`,
      `camera_movement`, `lens_and_depth_of_field`, `composition_notes`, `mood`, `visual_prompt`,
      `overall_soundscape`, or `non_diegetic_music`, using the same style and length. Never patch
      ids, characters, timing, lighting, color_temperature, or continuity. If no concrete defect exists,
      return empty arrays.
    """.strip()

        def _slim_shot(shot: dict) -> dict:
            return {
                "shot_id": str(shot.get("shot_id", "") or ""),
                "scene_id": str(shot.get("scene_id", "") or ""),
                "character_ids": list(shot.get("character_ids", []) or []),
                "camera_shot": str(shot.get("camera_shot", "") or ""),
                "camera_movement": str(shot.get("camera_movement", "") or ""),
                "lighting": str(shot.get("lighting", "") or ""),
                "color_temperature": str(shot.get("color_temperature", "") or ""),
                "location": str(shot.get("location", "") or ""),
                "mood": str(shot.get("mood", "") or ""),
                "characters": shot.get("characters", []) or [],
                "visual_prompt": str(shot.get("visual_prompt", "") or "")[:180],
                "action": str(shot.get("action", "") or "")[:180],
                "dialogue_events": [
                    {"speaker_id": str(event.get("speaker_id", "") or ""),
                     "speaker": str(event.get("speaker", "") or ""),
                     "text": str(event.get("text", "") or "")[:100]}
                    for event in (shot.get("dialogue_events", []) or [])
                    if isinstance(event, dict)
                ][:1],
            }

        def _slim_scene(scene: dict) -> dict:
            return {
                "scene_id": str(scene.get("scene_id", "") or ""),
                "title": str(scene.get("title", "") or ""),
                "description": str(scene.get("description", "") or "")[:160],
                "scene_objective": str(scene.get("scene_objective", "") or "")[:100],
                "location": str(scene.get("location", "") or ""),
                "character_ids": list(scene.get("character_ids", []) or []),
                "characters": scene.get("characters", []) or [],
            }

        scenes = [scene for scene in (plan.get("scenes", []) or []) if isinstance(scene, dict)]
        shots = [shot for shot in (plan.get("shots", []) or []) if isinstance(shot, dict)]
        if not scenes or not shots:
            raise RuntimeError("Director critique requires canonical scenes and shots.")
        scene_order = {
            str(scene.get("scene_id", "") or "").strip(): index
            for index, scene in enumerate(scenes)
            if str(scene.get("scene_id", "") or "").strip()
        }
        shots_by_scene: dict[str, list[dict]] = {}
        for shot in shots:
            shots_by_scene.setdefault(str(shot.get("scene_id", "") or "").strip(), []).append(shot)
        story_text = str(plan.get("story", user_input) or "")
        story_paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", story_text) if part.strip()]

        roster = []
        for character in (plan.get("characters", []) or []):
            if not isinstance(character, dict):
                continue
            name = str(character.get("name", "") or "").strip()
            cid = str(character.get("character_id", "") or "").strip()
            if name or cid:
                roster.append({"character_id": cid, "name": name})

        def _story_for_scene_ids(scene_ids: list[str]) -> str:
            if len(story_paragraphs) == len(scenes):
                selected = []
                for scene_id in scene_ids:
                    index = scene_order.get(scene_id)
                    if index is not None:
                        selected.append(story_paragraphs[index])
                if selected:
                    return "\n\n".join(selected)
            return story_text

        def _critic_schema(expected_scene_ids: list[str], expected_shot_ids: list[str]) -> dict:
            from planner.qwen_director_prompts import CAMERA_MOVEMENT_OPTIONS, CAMERA_SHOT_OPTIONS
            def coverage_array(values: list[str]) -> dict:
                item = {"type": "string"}
                if values:
                    item["enum"] = list(values)
                return {
                    "type": "array",
                    "minItems": len(values),
                    "maxItems": len(values),
                    "items": item,
                }
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "coverage": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "scene_ids": coverage_array(expected_scene_ids),
                            "shot_ids": coverage_array(expected_shot_ids),
                        },
                        "required": ["scene_ids", "shot_ids"],
                    },
                    "overall_score": {"type": "number"},
                    "status": {"type": "string", "enum": ["pass", "review"]},
                    "findings": {"type": "array", "items": {"type": "string"}},
                    "shot_findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "shot_id": {"type": "string"},
                                "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                                "finding": {"type": "string"},
                            },
                            "required": ["shot_id", "severity", "finding"],
                        },
                    },
                    "recommended_focus": {"type": "array", "items": {"type": "string"}},
                    "shot_patches": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "shot_id": {"type": "string"},
                                "patch": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        "action": {"type": "string"},
                                        "camera_shot": {"type": "string", "enum": list(CAMERA_SHOT_OPTIONS)},
                                        "camera_movement": {"type": "string", "enum": list(CAMERA_MOVEMENT_OPTIONS)},
                                        "lens_and_depth_of_field": {"type": "string"},
                                        "composition_notes": {"type": "string"},
                                        "mood": {"type": "string"},
                                        "visual_prompt": {"type": "string"},
                                        "overall_soundscape": {"type": "string"},
                                        "non_diegetic_music": {"type": "string"},
                                    },
                                },
                            },
                            "required": ["shot_id", "patch"],
                        },
                    },
                },
                "required": ["coverage", "overall_score", "status", "findings", "shot_findings", "recommended_focus", "shot_patches"],
            }

        def _validate_coverage(result: dict, expected_scene_ids: list[str], expected_shot_ids: list[str]) -> None:
            coverage = result.get("coverage") if isinstance(result, dict) else None
            if not isinstance(coverage, dict):
                raise RuntimeError("critic response is missing its mandatory coverage manifest")
            raw_scenes = coverage.get("scene_ids")
            raw_shots = coverage.get("shot_ids")
            if not isinstance(raw_scenes, list) or not isinstance(raw_shots, list):
                raise RuntimeError("critic coverage manifest has an invalid shape")
            if sorted(str(v) for v in raw_scenes) != sorted(expected_scene_ids):
                raise RuntimeError(
                    f"critic coverage scene_ids {raw_scenes!r} do not equal assigned {expected_scene_ids!r}"
                )
            if sorted(str(v) for v in raw_shots) != sorted(expected_shot_ids):
                raise RuntimeError(
                    f"critic coverage shot_ids {raw_shots!r} do not equal assigned {expected_shot_ids!r}"
                )

        windows: list[dict] = []

        def _run_window(scene_ids: list[str], part_number: int, parts_total: int) -> dict:
            scene_ids = [sid for sid in scene_ids if sid in scene_order]
            window_shots = [
                shot for scene_id in scene_ids for shot in shots_by_scene.get(scene_id, [])
            ]
            expected_shot_ids = [str(shot.get("shot_id", "") or "").strip() for shot in window_shots]
            compact = {
                "mode": mode,
                "story": _story_for_scene_ids(scene_ids),
                "roster": roster,
                "critique_assignment": {
                    "part": part_number,
                    "parts": parts_total,
                    "scene_ids": scene_ids,
                    "shot_ids": expected_shot_ids,
                },
                "scenes": [_slim_scene(scene) for scene in scenes if str(scene.get("scene_id", "") or "").strip() in set(scene_ids)],
                "shots": [_slim_shot(shot) for shot in window_shots],
            }
            payload_text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
            prompt_tokens, available_completion = self._available_output_tokens(
                system_prompt, payload_text, minimum_completion=700, enable_thinking=False,
            )
            critic_completion = min(1400, int(available_completion))
            if critic_completion < 700:
                raise RuntimeError(
                    "Director critic window cannot fit its assigned scenes plus minimum safe completion "
                    f"in the {int(DIRECTOR_N_CTX)}-token context (prompt={prompt_tokens}, available={available_completion})."
                )
            print(
                f"[DIRECTOR] critic_context part={part_number}/{parts_total} scenes={scene_ids} "
                f"story_chars={len(compact['story'])} prompt_tokens={prompt_tokens} completion={critic_completion}; "
                "story preserved without truncation",
                flush=True,
            )
            result = self._chat_json(
                system_prompt,
                payload_text,
                minimum_completion=300,
                temperature=0.10,
                top_p=0.75,
                call_name="director_critique" if parts_total == 1 else f"director_critique_part_{part_number}_of_{parts_total}",
                max_completion=critic_completion,
                json_mode=True,
                disable_thinking=True,
                response_schema=_critic_schema(scene_ids, expected_shot_ids),
                seed=self._stage_seed(
                    mode,
                    "production_critique" if parts_total == 1 else f"production_critique_{part_number}",
                ),
            )
            if not isinstance(result, dict):
                raise RuntimeError("Director critic did not return a JSON object.")
            _validate_coverage(result, scene_ids, expected_shot_ids)
            windows.append({
                "part": part_number,
                "parts": parts_total,
                "scene_ids": list(scene_ids),
                "shot_ids": list(expected_shot_ids),
                "mode": "full" if parts_total == 1 else "scene_window",
            })
            return result

        all_scene_ids = [str(scene.get("scene_id", "") or "").strip() for scene in scenes if str(scene.get("scene_id", "") or "").strip()]
        part_counter = [0]

        def _run_bounded(scene_ids: list[str], parts_total: int) -> list[dict]:
            part_counter[0] += 1
            part_number = part_counter[0]
            try:
                return [_run_window(scene_ids, part_number, parts_total)]
            except Exception as exc:
                if len(scene_ids) <= 1:
                    raise RuntimeError(
                        "Director critique failed closed for scene "
                        f"{scene_ids[0] if scene_ids else 'unknown'}: {type(exc).__name__}: {exc}"
                    ) from exc
                middle = len(scene_ids) // 2
                left = scene_ids[:middle]
                right = scene_ids[middle:]
                print(
                    f"[DIRECTOR] critic window fallback scenes={len(scene_ids)} -> "
                    f"{len(left)}+{len(right)} reason={type(exc).__name__}: {str(exc)[:160]}",
                    flush=True,
                )
                return _run_bounded(left, parts_total + 1) + _run_bounded(right, parts_total + 1)

        try:
            parts = _run_bounded(all_scene_ids, 1)
            merged = {
                "overall_score": min(float(part.get("overall_score", 0) or 0) for part in parts),
                "status": "review" if any(str(part.get("status", "")) == "review" for part in parts) else "pass",
                "findings": [],
                "shot_findings": [],
                "recommended_focus": [],
                "shot_patches": [],
            }
            for part in parts:
                merged["findings"].extend(str(item) for item in (part.get("findings", []) or []) if str(item).strip())
                merged["shot_findings"].extend(
                    dict(item) for item in (part.get("shot_findings", []) or []) if isinstance(item, dict)
                )
                merged["recommended_focus"].extend(str(item) for item in (part.get("recommended_focus", []) or []) if str(item).strip())
                merged["shot_patches"].extend(
                    dict(item) for item in (part.get("shot_patches", []) or []) if isinstance(item, dict)
                )
            covered_scenes = sorted({sid for window in windows for sid in window["scene_ids"]})
            covered_shots = sorted({sid for window in windows for sid in window["shot_ids"]})
            expected_all_shots = sorted(str(shot.get("shot_id", "") or "").strip() for shot in shots if str(shot.get("shot_id", "") or "").strip())
            if covered_scenes != sorted(all_scene_ids) or covered_shots != expected_all_shots:
                raise RuntimeError(
                    "Director critique coverage manifest is incomplete: "
                    f"scenes={len(covered_scenes)}/{len(all_scene_ids)} shots={len(covered_shots)}/{len(expected_all_shots)}"
                )
            merged["critique_coverage"] = {
                "coverage_verified": True,
                "scene_ids": covered_scenes,
                "shot_ids": covered_shots,
                "windows": list(windows),
            }
            return self._reconcile_critique(merged, plan)
        finally:
            self._print_qwen_summary("FINAL")
