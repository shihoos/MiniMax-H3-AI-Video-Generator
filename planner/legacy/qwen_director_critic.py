from __future__ import annotations
from planner.text_ops import split_paragraphs

import json

from planner.config import DIRECTOR_N_CTX, director_critic_enabled
from planner.qwen_director_runtime import _with_faulthandler_watchdog

CRITIC_QUALITY_DIMENSIONS = (
    "identity_continuity",
    "lifecycle",
    "visual_presence",
    "object_custody",
    "story_fidelity",
    "setup_payoff",
)
FINDING_SOURCE_QWEN = "qwen_semantic"
FINDING_SOURCE_STRUCTURAL = "deterministic_structural"
CRITIC_FINDING_CODES = (
    "ROSTER_IDENTITY",
    "STORY_FIDELITY",
    "VISUAL_MATCH",
    "SUBJECT_VISIBILITY_CONFLICT",
    "CONTINUITY",
    "FRAMING_DIVERSITY",
    "ACTION_REDUNDANCY",
    "DIALOGUE_MISMATCH",
    "SETUP_PAYOFF",
    "OTHER",
    "CRITIC_SELF_INCONSISTENCY",
)


class QwenDirectorCriticMixin:
    @_with_faulthandler_watchdog
    def _reconcile_critique(self, critique: dict, plan: dict) -> dict:
        """Validate critic findings structurally; never overrule Qwen's semantic judgement.

        Qwen returns typed findings with stable scene/shot IDs and explicit story/plan
        evidence. Python checks only that IDs exist and quotations are real substrings.
        It does not parse finding prose with regexes or decide that a finding is a
        semantic false positive.
        """
        if not isinstance(critique, dict):
            return critique
        shots = [s for s in (plan.get("shots") or []) if isinstance(s, dict)]
        scenes = [sc for sc in (plan.get("scenes") or []) if isinstance(sc, dict)]
        valid_scene_ids = {
            str(scene.get("scene_id", "") or "").strip()
            for scene in scenes if str(scene.get("scene_id", "") or "").strip()
        }
        valid_shot_ids = {
            str(shot.get("shot_id", "") or "").strip()
            for shot in shots if str(shot.get("shot_id", "") or "").strip()
        }
        story_text = str(plan.get("story", "") or "")
        plan_evidence_text = json.dumps(
            {
                "characters": plan.get("characters", []) or [],
                "scenes": scenes,
                "shots": shots,
            },
            ensure_ascii=False,
            sort_keys=True,
        )

        def _norm(value: str) -> str:
            return " ".join(str(value or "").split()).casefold()

        def _contains(haystack: str, needle: str) -> bool:
            key = _norm(needle)
            return bool(key and key in _norm(haystack))

        def _validate_typed_finding(raw, *, shot_scoped: bool = False):
            # Untyped prose findings have no stable IDs or verifiable evidence and
            # are rejected; Qwen must use the typed finding schema.
            if not isinstance(raw, dict):
                return None
            code = str(raw.get("finding_code", "OTHER") or "OTHER").strip()
            if code not in CRITIC_FINDING_CODES:
                return None
            severity = str(raw.get("severity", "warning") or "warning").strip().lower()
            if severity not in {"info", "warning", "critical"}:
                severity = "warning"
            scene_ids = [str(v).strip() for v in (raw.get("scene_ids", []) or []) if str(v or "").strip()]
            shot_ids = [str(v).strip() for v in (raw.get("shot_ids", []) or []) if str(v or "").strip()]
            if shot_scoped:
                shot_id = str(raw.get("shot_id", "") or "").strip()
                if not shot_id or shot_id not in valid_shot_ids:
                    return None
                if shot_id not in shot_ids:
                    shot_ids = [shot_id, *shot_ids]
            if any(sid not in valid_scene_ids for sid in scene_ids):
                return None
            if any(sid not in valid_shot_ids for sid in shot_ids):
                return None
            story_evidence = str(raw.get("story_evidence", "") or "").strip()
            plan_evidence = str(raw.get("plan_evidence", "") or "").strip()
            if story_evidence and not _contains(story_text, story_evidence):
                return None
            if plan_evidence and not _contains(plan_evidence_text, plan_evidence):
                return None
            explanation = str(raw.get("explanation", raw.get("finding", "")) or "").strip()
            if not explanation:
                return None
            result = {
                "finding_code": code,
                "severity": severity,
                "scene_ids": scene_ids,
                "shot_ids": shot_ids,
                "story_evidence": story_evidence,
                "plan_evidence": plan_evidence,
                "explanation": explanation,
                "source": FINDING_SOURCE_QWEN,
            }
            if shot_scoped:
                result["shot_id"] = str(raw.get("shot_id", "") or "").strip()
                result["finding"] = str(raw.get("finding", explanation) or explanation)
            return result

        raw_findings = critique.get("findings") or []
        raw_shot_findings = critique.get("shot_findings") or []
        verified_findings = []
        verified_shot_findings = []
        dropped_count = 0
        for item in raw_findings if isinstance(raw_findings, list) else []:
            normalized = _validate_typed_finding(item, shot_scoped=False)
            if normalized is None:
                dropped_count += 1
            else:
                verified_findings.append(normalized)
        for item in raw_shot_findings if isinstance(raw_shot_findings, list) else []:
            normalized = _validate_typed_finding(item, shot_scoped=True)
            if normalized is None:
                dropped_count += 1
            else:
                verified_shot_findings.append(normalized)

        # Semantic redundancy, action importance, repeated dialogue and deliberate
        # lighting/location changes are evaluated by Qwen's typed critique only.
        # Python validates finding IDs/evidence and mechanical contracts elsewhere;
        # it does not manufacture semantic continuity findings from text equality.
        deterministic_shot_findings: list[dict] = []
        shot_findings = verified_shot_findings + deterministic_shot_findings
        if dropped_count:
            print(
                f"[DIRECTOR] critic structural validation removed {dropped_count} finding(s) with unknown IDs or invented quotations",
                flush=True,
            )

        # Validate patches against typed findings; patches are allowed only for shot-specific
        # findings and known patchable fields. No prose-based false-positive overrides.
        from planner.legacy.qwen_director_prompts import (
            CAMERA_MOVEMENT_OPTIONS, CAMERA_SHOT_OPTIONS,
            normalize_camera_movement, normalize_camera_shot,
        )
        shot_by_id = {str(item.get("shot_id", "") or "").strip(): item for item in shots
                       if str(item.get("shot_id", "") or "").strip()}
        scene_by_id = {
            str(item.get("scene_id", "") or "").strip(): item for item in scenes
            if str(item.get("scene_id", "") or "").strip()
        }
        roster_ids = {
            str(item.get("character_id", "") or "").strip()
            for item in (plan.get("characters", []) or [])
            if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
        }
        patchable_fields = {
            "action", "camera_shot", "camera_movement", "lens_and_depth_of_field",
            "composition_notes", "mood", "visual_prompt", "overall_soundscape", "non_diegetic_music",
            "continuity_notes",
        }
        patchable_list_fields = {"action_character_ids", "character_ids", "continuity_character_ids", "continuity_environment_refs"}
        patchable_state_fields = {"continuity_start_state", "continuity_end_state"}
        referenced_patch_shots = {
            sid
            for item in [*verified_findings, *verified_shot_findings]
            for sid in (item.get("shot_ids", []) or [])
            if sid in valid_shot_ids
        }
        filtered_patches = []
        for patch_item in critique.get("shot_patches", []) or []:
            if not isinstance(patch_item, dict):
                continue
            shot_id = str(patch_item.get("shot_id", "") or "").strip()
            current_shot = shot_by_id.get(shot_id)
            patch = patch_item.get("patch", {})
            if current_shot is None or shot_id not in referenced_patch_shots or not isinstance(patch, dict):
                continue
            scene_id = str(current_shot.get("scene_id", "") or "").strip()
            scene = scene_by_id.get(scene_id, {})
            scene_presence = scene.get("character_ids") if isinstance(scene, dict) and "character_ids" in scene else None
            scene_presence_ids = {
                str(v).strip() for v in (scene_presence or []) if str(v or "").strip()
            } if isinstance(scene_presence, list) else None
            changed = {}
            provided_lists = {}
            for field, raw_value in patch.items():
                if field in patchable_fields:
                    if not isinstance(raw_value, str) or not raw_value.strip():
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
                elif field in patchable_list_fields:
                    if not isinstance(raw_value, list) or not all(isinstance(v, str) and v.strip() for v in raw_value):
                        continue
                    value = [v.strip() for v in raw_value]
                    if len(set(value)) != len(value):
                        continue
                    if field in {"character_ids", "action_character_ids"}:
                        if roster_ids and any(cid not in roster_ids for cid in value):
                            continue
                        if scene_presence_ids is not None and any(cid not in scene_presence_ids for cid in value):
                            continue
                    if field in {"continuity_character_ids"}:
                        if roster_ids and any(cid not in roster_ids for cid in value):
                            continue
                    current_list = [str(v).strip() for v in (current_shot.get(field, []) or []) if str(v).strip()]
                    provided_lists[field] = value
                    if value != current_list:
                        changed[field] = value
                elif field in patchable_state_fields:
                    if not isinstance(raw_value, dict):
                        continue
                    allowed_state_keys = {
                        "location", "lighting", "environment", "props", "camera_side",
                        "state_description", "environment_state_description", "character_ids",
                    }
                    if not set(raw_value).issubset(allowed_state_keys):
                        continue
                    normalized_state = {}
                    valid_state = True
                    for state_key, state_value in raw_value.items():
                        if state_key == "props":
                            if not isinstance(state_value, list) or not all(isinstance(v, str) and v.strip() for v in state_value):
                                valid_state = False
                                break
                            normalized_state[state_key] = [v.strip() for v in state_value]
                        elif state_key == "character_ids":
                            if not isinstance(state_value, list) or not all(isinstance(v, str) and v.strip() for v in state_value):
                                valid_state = False
                                break
                            normalized_state[state_key] = [v.strip() for v in state_value]
                        else:
                            if not isinstance(state_value, str):
                                valid_state = False
                                break
                            normalized_state[state_key] = state_value.strip()
                    if not valid_state:
                        continue
                    if normalized_state != (current_shot.get(field, {}) or {}):
                        changed[field] = normalized_state
            if changed:
                for field, value in provided_lists.items():
                    if field not in changed and field in {"character_ids", "action_character_ids"}:
                        changed[field] = value
            if not changed:
                continue
            current_character_ids = list(current_shot.get("character_ids", []) or [])
            current_action_ids = current_shot.get("action_character_ids")
            if current_action_ids is None and current_character_ids:
                current_action_ids = list(current_character_ids)
            final_character_ids = [str(v) for v in changed.get("character_ids", current_character_ids)]
            final_action_ids = [str(v) for v in changed.get("action_character_ids", current_action_ids or [])]
            if set(final_character_ids) != set(final_action_ids):
                # The visual-subject contract must remain consistent after the patch.
                continue
            final_character_set = set(final_character_ids)
            final_continuity_notes = str(changed.get("continuity_notes", current_shot.get("continuity_notes", "") or "")).strip()
            final_continuity_char_ids = list(changed.get(
                "continuity_character_ids",
                current_shot.get("continuity_character_ids", []) or [],
            ))
            final_env_refs = list(changed.get(
                "continuity_environment_refs",
                current_shot.get("continuity_environment_refs", []) or [],
            ))
            if final_continuity_notes:
                continuity_chars_ok = bool(final_continuity_char_ids) and set(final_continuity_char_ids).issubset(final_character_set)
                environment_typed = not final_continuity_char_ids and bool(final_env_refs)
                if not (continuity_chars_ok or environment_typed):
                    continue
            invalid_continuity = False
            for state_field in patchable_state_fields:
                if state_field not in changed:
                    continue
                state_value = changed[state_field]
                state_character_ids = state_value.get("character_ids", []) or []
                if state_character_ids:
                    if roster_ids and any(cid not in roster_ids for cid in state_character_ids):
                        invalid_continuity = True
                        break
                    if not set(state_character_ids).issubset(final_character_set):
                        invalid_continuity = True
                        break
                state_description = str(state_value.get("state_description", "") or "").strip()
                if state_description and not (state_character_ids and set(state_character_ids).issubset(final_character_set)):
                    invalid_continuity = True
                    break
            if invalid_continuity:
                continue
            filtered_patches.append({"shot_id": shot_id, "patch": changed})
        critique["shot_patches"] = filtered_patches
        findings = verified_findings
        critique["shot_findings"] = shot_findings
        has_findings = bool(findings or shot_findings)
        try:
            score = float(critique.get("overall_score", 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        if not has_findings:
            if 0.0 < score < 8.0:
                findings.append({
                    "finding_code": "CRITIC_SELF_INCONSISTENCY",
                    "severity": "warning",
                    "scene_ids": [], "shot_ids": [],
                    "story_evidence": "", "plan_evidence": "",
                    "explanation": f"Critic returned a low overall score ({score:g}) without an actionable finding.",
                    "source": FINDING_SOURCE_STRUCTURAL,
                })
                critique["findings"] = findings
                critique["status"] = "review"
            else:
                critique["status"] = "pass"
        else:
            critique["status"] = "review"
            ceiling = max(1.0, 10.0 - 1.5 * len(shot_findings) - len(findings))
            critique["overall_score"] = round(min(score or ceiling, ceiling), 1)
        critique["findings"] = findings
        critique["finding_sources"] = {
            "qwen_semantic": len(verified_findings) + len(verified_shot_findings),
            "deterministic_structural": len(deterministic_shot_findings) + (
                1 if any(item.get("finding_code") == "CRITIC_SELF_INCONSISTENCY" for item in findings) else 0
            ),
        }
        return critique

    def verify_corrected_shots(
        self,
        *,
        mode: str,
        user_input: str,
        plan: dict,
        shot_ids: list[str],
    ) -> dict:
        """One bounded semantic verification pass over corrected shots only."""
        if not isinstance(plan, dict) or not isinstance(shot_ids, list) or not shot_ids:
            raise RuntimeError("Post-patch semantic verification requires affected shot IDs.")
        wanted = {str(sid).strip() for sid in shot_ids if str(sid).strip()}
        scenes = [scene for scene in (plan.get("scenes", []) or []) if isinstance(scene, dict)]
        shots = [shot for shot in (plan.get("shots", []) or []) if isinstance(shot, dict)]
        affected_shots = [shot for shot in shots if str(shot.get("shot_id", "") or "").strip() in wanted]
        affected_scene_ids = {
            str(shot.get("scene_id", "") or "").strip() for shot in affected_shots
            if str(shot.get("scene_id", "") or "").strip()
        }
        affected_scenes = [
            scene for scene in scenes
            if str(scene.get("scene_id", "") or "").strip() in affected_scene_ids
        ]
        if not affected_shots or not affected_scenes:
            raise RuntimeError("Post-patch semantic verification could not locate corrected shots/scenes.")
        verification_plan = dict(plan)
        verification_plan["scenes"] = affected_scenes
        verification_plan["shots"] = affected_shots
        verification_plan["_critique_verification_pass"] = True
        result = self.critique_plan(mode=mode, user_input=user_input, plan=verification_plan)
        if not isinstance(result, dict):
            raise RuntimeError("Post-patch semantic verification returned no critique.")
        return result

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
    You audit a film production plan against its story. Report only defects you can prove from the
    supplied story, roster, scenes, shots and dialogue.

    TYPED OUTPUT
    - `findings` items are typed objects: finding_code, severity, scene_ids, shot_ids, story_evidence,
      plan_evidence, explanation. `shot_findings` items are typed objects: shot_id, finding_code,
      severity, story_evidence, plan_evidence, finding.
    - Use ONLY supplied scene_id/shot_id values. `story_evidence` must be an exact verbatim substring of
      the supplied story; `plan_evidence` must be an exact substring of a supplied plan field. Empty evidence
      is allowed only for structural framing/continuity findings that have no story quotation.
    - Python verifies IDs and quotations only. You own all semantic judgements, including whether an action
      is repeated, whether a line is a false roster claim, or whether framing/action coverage is meaningful.

    CHECKS
    1. ROSTER / LIMIT: character_ids and action_character_ids are authoritative stable identities; character
       names are display only. A shot may show only character IDs present in its scene's Qwen-authored
       character_ids; an empty shot is valid only for environment/object detail or remote-audio-only coverage.
       A remote/off-screen speaker is not automatically visible. Report only concrete contradictions.
    1a. VISUAL SUBJECT CONSISTENCY (MANDATORY): For every shot explicitly compare `action`, `visual_prompt`,
       `detailed_description`, `retention_analysis`, `continuity_notes`, `continuity_start_state`/
       `continuity_end_state` (including state_description), dialogue instructions and the complete rendered Context-IR prompt
       (`context_ir_input`) against `character_ids` and `action_character_ids`.
       Report SUBJECT_VISIBILITY_CONFLICT whenever action/prompt/continuity/instruction text describes a CAST
       character or a character action/visible body while `character_ids`/`action_character_ids` is empty or
       omits that character; whenever `action_character_ids` does not equal `character_ids`; whenever a
       character-specific continuity state is applied to a shot whose visible character_ids exclude that
       character; or whenever an in-person dialogue line does not explicitly mark an off-camera speaker as
       invisible when the speaker_id is absent from visible character_ids.
       For EVERY SUBJECT_VISIBILITY_CONFLICT finding you MUST include a shot_patch that corrects
       action/visual_prompt/action_character_ids (and character_ids only when an authorized scene character
       is legitimately made visible). Either rewrite action and visual_prompt to strictly environment/object
       detail with action_character_ids=[], or make the described character explicitly authorized in BOTH
       character_ids and action_character_ids. Never leave a SUBJECT_VISIBILITY_CONFLICT uncorrected.
    2. FIDELITY / SETUP-PAYOFF: scenes and shots must depict the story events and consequences for their scene.
    3. VISUAL MATCH: visual_prompt must describe the same moment as action.
    4. CONTINUITY / OBJECT CUSTODY / LIFECYCLE: lighting, location, visible presence, character fate and tracked
       object state must remain consistent across shots and story chronology.
    5. FRAMING DIVERSITY: shots of one scene must not repeat the same camera_shot and camera_movement pair.
    6. ACTION REDUNDANCY: report ACTION_REDUNDANCY only when two shots repeat the same observable beat. Do not
       call a continuation or consequence a duplicate. Quote both actions in plan_evidence and list both shot_ids.
    7. DIALOGUE: dialogue is restored from exact source spans; report mismatch only with exact evidence.

    COVERAGE CONTRACT
    - `critique_assignment` names the exact scene_ids, shot_ids and quality_dimensions for this window.
    - `coverage.scene_ids`, `coverage.shot_ids` and `coverage.quality_dimensions` must exactly equal the
      assignment. Incomplete or mismatched coverage is invalid and fails closed.

    SCORING AND PATCHES
    - overall_score is 1 (unusable) to 10 (no defects). status is "review" iff any typed finding exists.
    - Add a shot_patch only for a typed finding referencing that shot_id. Patch only action, visual_prompt,
      action_character_ids, character_ids, continuity_notes, continuity_character_ids,
      continuity_environment_refs, continuity_start_state, continuity_end_state, camera_shot,
      camera_movement, lens_and_depth_of_field, composition_notes, mood, overall_soundscape, or
      non_diegetic_music.
    - character_ids and action_character_ids may be changed only together, using stable IDs authorized in
      the shot's scene presence. `characters` is display-only and is derived by Python from stable IDs;
      never patch `characters` independently. Do not patch scene_id, shot_id, timing, lighting,
      color_temperature or production fields.
    - Continuity patches must be typed: character-specific continuity_notes require non-empty
      continuity_character_ids that are a subset of the shot's visible character_ids; character-specific
      continuity state_description requires non-empty state character_ids that are a subset of visible
      character_ids. Environment/object continuity uses environment_state_description and/or explicit
      continuity_environment_refs. Never leave untyped character prose in continuity_notes or
      state_description for an empty-character shot.
      Never return an identical patch. Return empty arrays when no concrete defect exists.
    """.strip()

        def _rendered_context_ir(shot: dict) -> str:
            existing = shot.get("h3_context_ir")
            if isinstance(existing, dict) and str(existing.get("context_ir_input", "") or "").strip():
                return str(existing.get("context_ir_input", "") or "")
            if str(shot.get("context_ir_input", "") or "").strip():
                return str(shot.get("context_ir_input", "") or "")
            try:
                from pipeline.context_ir import H3ContextIRCompiler
                compiled = H3ContextIRCompiler().compile(plan, shot)
                return str(compiled.get("context_ir_input", "") or "")
            except Exception as exc:
                return f"<context-ir unavailable: {type(exc).__name__}: {exc}>"

        def _slim_shot(shot: dict) -> dict:
            rendered = _rendered_context_ir(shot)
            dialogue_events = []
            for event in (shot.get("dialogue_events", []) or []):
                if not isinstance(event, dict):
                    continue
                dialogue_events.append({
                    "speaker_id": str(event.get("speaker_id", "") or ""),
                    "speaker": str(event.get("speaker", "") or ""),
                    "text": str(event.get("text", "") or ""),
                    "delivery": str(event.get("delivery", "in_person") or "in_person"),
                    "continues_from_previous_shot": bool(event.get("continues_from_previous_shot", False)),
                    "continues_to_next_shot": bool(event.get("continues_to_next_shot", False)),
                    "start_seconds": event.get("start_seconds"),
                    "end_seconds": event.get("end_seconds"),
                })
            return {
                "shot_id": str(shot.get("shot_id", "") or ""),
                "scene_id": str(shot.get("scene_id", "") or ""),
                "character_ids": list(shot.get("character_ids", []) or []),
                "action_character_ids": list(shot.get("action_character_ids", []) or []),
                "characters": list(shot.get("characters", []) or []),
                "camera_shot": str(shot.get("camera_shot", "") or ""),
                "camera_movement": str(shot.get("camera_movement", "") or ""),
                "lens_and_depth_of_field": str(shot.get("lens_and_depth_of_field", "") or ""),
                "composition_notes": str(shot.get("composition_notes", "") or ""),
                "lighting": str(shot.get("lighting", "") or ""),
                "color_temperature": str(shot.get("color_temperature", "") or ""),
                "location": str(shot.get("location", "") or ""),
                "mood": str(shot.get("mood", "") or ""),
                "visual_prompt": str(shot.get("visual_prompt", "") or ""),
                "action": str(shot.get("action", "") or ""),
                "retention_analysis": str(shot.get("retention_analysis", "") or ""),
                "detailed_description": str(shot.get("detailed_description", "") or ""),
                "continuity_notes": str(shot.get("continuity_notes", "") or ""),
                "continuity_start_state": json.loads(json.dumps(shot.get("continuity_start_state", {}) or {})),
                "continuity_end_state": json.loads(json.dumps(shot.get("continuity_end_state", {}) or {})),
                "negative_prompt": str(shot.get("negative_prompt", "") or ""),
                "overall_soundscape": str(shot.get("overall_soundscape", "") or ""),
                "non_diegetic_music": str(shot.get("non_diegetic_music", "") or ""),
                "speech_text": str(shot.get("speech_text", "") or ""),
                "speaking_characters": list(shot.get("speaking_characters", []) or []),
                "context_ir_instruction": str(shot.get("context_ir_instruction", "") or ""),
                "h3_prompt": str(shot.get("h3_prompt", "") or ""),
                "rendered_context_ir": rendered,
                "context_ir_input": rendered,
                "dialogue_events": dialogue_events,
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
        story_paragraphs = split_paragraphs(story_text)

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
            from planner.legacy.qwen_director_prompts import CAMERA_MOVEMENT_OPTIONS, CAMERA_SHOT_OPTIONS
            def id_item(values: list[str]) -> dict:
                item = {"type": "string"}
                if values:
                    item["enum"] = list(values)
                return item

            def coverage_array(values: list[str]) -> dict:
                item = id_item(values)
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
                            "quality_dimensions": {
                                "type": "array",
                                "minItems": len(CRITIC_QUALITY_DIMENSIONS),
                                "maxItems": len(CRITIC_QUALITY_DIMENSIONS),
                                "items": {"type": "string", "enum": list(CRITIC_QUALITY_DIMENSIONS)},
                            },
                        },
                        "required": ["scene_ids", "shot_ids", "quality_dimensions"],
                    },
                    "overall_score": {"type": "number"},
                    "status": {"type": "string", "enum": ["pass", "review"]},
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "finding_code": {"type": "string", "enum": list(CRITIC_FINDING_CODES)},
                                "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                                "scene_ids": {"type": "array", "items": id_item(expected_scene_ids)},
                                "shot_ids": {"type": "array", "items": id_item(expected_shot_ids)},
                                "story_evidence": {"type": "string"},
                                "plan_evidence": {"type": "string"},
                                "explanation": {"type": "string", "minLength": 1},
                            },
                            "required": [
                                "finding_code", "severity", "scene_ids", "shot_ids",
                                "story_evidence", "plan_evidence", "explanation",
                            ],
                        },
                    },
                    "shot_findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "shot_id": id_item(expected_shot_ids),
                                "finding_code": {"type": "string", "enum": list(CRITIC_FINDING_CODES)},
                                "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                                "story_evidence": {"type": "string"},
                                "plan_evidence": {"type": "string"},
                                "finding": {"type": "string", "minLength": 1},
                            },
                            "required": [
                                "shot_id", "finding_code", "severity", "story_evidence",
                                "plan_evidence", "finding",
                            ],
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
                                        "character_ids": {"type": "array", "items": {"type": "string"}},
                                        "action_character_ids": {"type": "array", "items": {"type": "string"}},
                                        "continuity_notes": {"type": "string"},
                                        "continuity_character_ids": {"type": "array", "items": {"type": "string"}},
                                        "continuity_environment_refs": {"type": "array", "items": {"type": "string"}},
                                        "continuity_start_state": {
                                            "type": "object",
                                            "properties": {
                                                "location": {"type": "string"},
                                                "lighting": {"type": "string"},
                                                "environment": {"type": "string"},
                                                "props": {"type": "array", "items": {"type": "string"}},
                                                "camera_side": {"type": "string"},
                                                "state_description": {"type": "string"},
                                                "environment_state_description": {"type": "string"},
                                                "character_ids": {"type": "array", "items": {"type": "string"}},
                                            },
                                            "additionalProperties": False,
                                        },
                                        "continuity_end_state": {
                                            "type": "object",
                                            "properties": {
                                                "location": {"type": "string"},
                                                "lighting": {"type": "string"},
                                                "environment": {"type": "string"},
                                                "props": {"type": "array", "items": {"type": "string"}},
                                                "camera_side": {"type": "string"},
                                                "state_description": {"type": "string"},
                                                "environment_state_description": {"type": "string"},
                                                "character_ids": {"type": "array", "items": {"type": "string"}},
                                            },
                                            "additionalProperties": False,
                                        },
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
            raw_dimensions = coverage.get("quality_dimensions")
            if (
                not isinstance(raw_scenes, list)
                or not isinstance(raw_shots, list)
                or not isinstance(raw_dimensions, list)
            ):
                raise RuntimeError("critic coverage manifest has an invalid shape")
            if sorted(str(v) for v in raw_scenes) != sorted(expected_scene_ids):
                raise RuntimeError(
                    f"critic coverage scene_ids {raw_scenes!r} do not equal assigned {expected_scene_ids!r}"
                )
            if sorted(str(v) for v in raw_shots) != sorted(expected_shot_ids):
                raise RuntimeError(
                    f"critic coverage shot_ids {raw_shots!r} do not equal assigned {expected_shot_ids!r}"
                )
            if sorted(str(v) for v in raw_dimensions) != sorted(CRITIC_QUALITY_DIMENSIONS):
                raise RuntimeError(
                    f"critic coverage quality_dimensions {raw_dimensions!r} do not equal required "
                    f"{list(CRITIC_QUALITY_DIMENSIONS)!r}"
                )

        windows: list[dict] = []
        retry_index = max(0, int(getattr(self, "_critique_retry_attempt", 0) or 0))
        verification_suffix = "_verification" if bool(plan.get("_critique_verification_pass")) else ""
        attempt_suffix = verification_suffix if verification_suffix else (
            "" if retry_index == 0 else f"_retry{retry_index + 1}"
        )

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
                    "quality_dimensions": list(CRITIC_QUALITY_DIMENSIONS),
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
                call_name=(
                    ("director_critique" if parts_total == 1 else f"director_critique_part_{part_number}_of_{parts_total}")
                    + attempt_suffix
                ),
                max_completion=critic_completion,
                json_mode=True,
                disable_thinking=True,
                response_schema=_critic_schema(scene_ids, expected_shot_ids),
                seed=self._stage_seed(
                    mode,
                    ("production_critique" if parts_total == 1 else f"production_critique_{part_number}") + attempt_suffix,
                ),
            )
            if not isinstance(result, dict):
                raise RuntimeError("Director critic did not return a JSON object.")
            _validate_coverage(result, scene_ids, expected_shot_ids)
            window_scene_set = set(scene_ids)
            window_shot_set = set(expected_shot_ids)
            for finding in result.get("findings", []) or []:
                if isinstance(finding, dict):
                    if any(sid not in window_scene_set for sid in (finding.get("scene_ids", []) or [])):
                        raise RuntimeError("critic finding references a scene_id outside its assigned window")
                    if any(sid not in window_shot_set for sid in (finding.get("shot_ids", []) or [])):
                        raise RuntimeError("critic finding references a shot_id outside its assigned window")
            for finding in result.get("shot_findings", []) or []:
                if isinstance(finding, dict) and str(finding.get("shot_id", "") or "").strip() not in window_shot_set:
                    raise RuntimeError("critic shot finding references a shot_id outside its assigned window")
            windows.append({
                "part": part_number,
                "parts": parts_total,
                "scene_ids": list(scene_ids),
                "shot_ids": list(expected_shot_ids),
                "quality_dimensions": list(CRITIC_QUALITY_DIMENSIONS),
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
                merged["findings"].extend(
                    dict(item) if isinstance(item, dict) else str(item)
                    for item in (part.get("findings", []) or [])
                    if (isinstance(item, dict) and item) or str(item).strip()
                )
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
                "quality_dimensions": list(CRITIC_QUALITY_DIMENSIONS),
                "windows": list(windows),
            }
            return self._reconcile_critique(merged, plan)
        finally:
            self._print_qwen_summary("FINAL")
