from __future__ import annotations

from copy import deepcopy
import json
import re

from planner.cinematic_compiler import CinematicCompiler
from planner.config import (
    AI_STORY_MODE,
    DIRECTOR_N_CTX,
    DIRECTOR_SHOT_STORY_CONTEXT_CHARS,
    EXPAND_USER_STORY_MODE,
    H3_FPS,
    H3_FRAMES_PER_SHOT,
    PRESERVE_USER_STORY_MODE,
)
from planner.story_contracts import ensure_cinematic_coverage, validate_cinematic_coverage


class QwenDirectorShotMixin:
    def _run_shot_pipeline(
        self,
        *,
        mode: str,
        user_input: str,
        base_plan: dict,
        story: str,
        characters: list[dict],
        character_names: set[str],
        scenes: list[dict],
        visual_language: dict,
        director_plan: dict,
        prior_shots: list[dict],
        checkpoint_store,
        checkpoint_session_id: str | None,
    ) -> list[dict]:
        completed_scene_ids = []
        prior_by_scene = {}

        for shot in prior_shots:
            if not isinstance(shot, dict):
                continue

            sid = str(
                shot.get("scene_id", "") or ""
            ).strip()

            if sid:
                prior_by_scene.setdefault(
                    sid,
                    [],
                ).append(shot)

        for scene in scenes:
            sid = str(
                scene.get("scene_id", "") or ""
            ).strip()

            if len(prior_by_scene.get(sid, [])) >= self.SHOTS_PER_SCENE:
                completed_scene_ids.append(sid)

        if checkpoint_store and checkpoint_session_id:
            self._save_checkpoint(
                checkpoint_store,
                checkpoint_session_id,
                self._checkpoint_state(
                    checkpoint_session_id,
                    mode,
                    user_input,
                    base_plan,
                    director_plan,
                    "running",
                    "shots",
                    completed_scene_ids,
                    completed_scene_ids[-1]
                    if completed_scene_ids
                    else "",
                    checkpoint_store=checkpoint_store,
                ),
            )

        print(f"[DIRECTOR] roster={len(characters)} scenes={len(scenes)}; scene count locked before shot batches", flush=True)

        # ----------------------------------------------------
        # PASS 2: cinematography
        #
        # Fresh scenes are planned in bounded creative batches of up to four (preflight may shrink).
        # Qwen supplies only
        # creative shot direction; deterministic compilation/rebinding
        # supplies all production identity and technical fields.
        # ----------------------------------------------------

        all_shots: list[dict] = []
        shot_temperature, shot_top_p = self._shot_sampling()

        scene_id = ""

        try:

            scene_index = 0

            while scene_index < len(scenes):

                scene = scenes[
                    scene_index
                ]

                scene_id = str(
                    scene.get(
                        "scene_id",
                        "",
                    )
                    or ""
                ).strip()

                existing_scene_shots = [
                    deepcopy(item)
                    for item
                    in prior_by_scene.get(
                        scene_id,
                        [],
                    )[: self.SHOTS_PER_SCENE]
                    if isinstance(
                        item,
                        dict,
                    )
                ]

                # Resumed scene: never regenerate completed work.
                if len(existing_scene_shots) >= self.SHOTS_PER_SCENE:

                    existing_scene_shots = (
                        existing_scene_shots[
                            : self.SHOTS_PER_SCENE
                        ]
                    )

                    all_shots.extend(
                        existing_scene_shots
                    )

                    scene_index += 1
                    continue

                # Build the largest safe batch of fresh adjacent scenes.
                # A partially completed/resumed scene is deterministic-only:
                # its existing shots are preserved and any shortage is filled
                # later from the canonical base plan. Fresh scenes receive
                # exactly one creative Qwen batch call.
                if existing_scene_shots:
                    batch_scenes = [scene]
                else:
                    max_count = min(
                        self.MAX_SHOT_BATCH_SCENES,
                        len(scenes) - scene_index,
                    )

                    batch_scenes = []
                    for offset in range(max_count):
                        candidate_scene = scenes[scene_index + offset]
                        candidate_id = str(
                            candidate_scene.get("scene_id", "") or ""
                        ).strip()

                        # Do not cross a checkpoint/resume boundary.
                        if prior_by_scene.get(candidate_id):
                            break

                        batch_scenes.append(candidate_scene)

                    if not batch_scenes:
                        batch_scenes = [scene]

                batch_number = int(getattr(self, "_shot_batch_number", 0) or 0) + 1
                self._shot_batch_number = batch_number
                batch_scene_numbers = [
                    str(item.get("scene_id", "") or "").strip()
                    for item in batch_scenes
                ]
                self._emit_progress(
                    "Shot planning",
                    f"batch {batch_number} · {', '.join(batch_scene_numbers)}",
                )

                generated_by_scene: dict[str, list[dict]] = {}

                # ------------------------------------------------
                # CREATIVE SHOT PASS
                # ------------------------------------------------
                # One fresh batch call for up to four adjacent scenes when exact
                # context preflight fits. No per-scene retry or missing-shot recovery.
                if existing_scene_shots:
                    generated_by_scene[scene_id] = list(
                        existing_scene_shots
                    )[: self.SHOTS_PER_SCENE]

                else:
                    # Fit the largest candidate batch first. If it does not fit,
                    # compact only the global story recap in stages; the per-scene
                    # descriptions, dialogue whitelist, canonical cast, and local
                    # continuity evidence remain intact. Shrink the batch only
                    # when the compact recap still cannot fit.
                    batch_context_fits = False
                    batch_user = ""
                    prompt_tokens = 0
                    desired_completion = 0
                    chosen_context_chars = None
                    while True:
                        base_user = self._shot_director_batch_user(
                            story,
                            characters,
                            batch_scenes,
                            visual_language,
                        )
                        desired_completion = self._shot_batch_completion_budget(
                            len(batch_scenes)
                        )
                        prompt_limit = int(DIRECTOR_N_CTX) - 128 - desired_completion
                        try:
                            base_payload = json.loads(base_user)
                        except (TypeError, json.JSONDecodeError):
                            base_payload = None

                        context_caps = (
                            self._shot_batch_story_context_capacities(
                                DIRECTOR_SHOT_STORY_CONTEXT_CHARS
                            )
                            if base_payload is not None
                            else [DIRECTOR_SHOT_STORY_CONTEXT_CHARS]
                        )
                        candidate_users = []
                        seen_candidate_users = set()
                        for context_chars in context_caps:
                            if base_payload is not None:
                                candidate_payload = dict(base_payload)
                                if context_chars != DIRECTOR_SHOT_STORY_CONTEXT_CHARS:
                                    candidate_payload["story_context"] = self._compact_story_context(
                                        story, context_chars
                                    )
                                candidate_user = json.dumps(
                                    candidate_payload,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                            else:
                                candidate_user = base_user
                            if candidate_user not in seen_candidate_users:
                                candidate_users.append((candidate_user, context_chars))
                                seen_candidate_users.add(candidate_user)

                        fitted_user = None
                        fitted_tokens = None
                        fitted_chars = None
                        for candidate_user, candidate_chars in candidate_users:
                            candidate_tokens = self._count_tokens(
                                self._shot_director_batch_system()
                                + "\n\n"
                                + candidate_user
                            )
                            if candidate_tokens <= prompt_limit:
                                fitted_user = candidate_user
                                fitted_tokens = candidate_tokens
                                fitted_chars = candidate_chars
                                break

                        if fitted_user is not None:
                            batch_user = fitted_user
                            prompt_tokens = int(fitted_tokens)
                            chosen_context_chars = fitted_chars
                            batch_context_fits = True
                            if (
                                len(batch_scenes) > 1
                                and chosen_context_chars is not None
                                and chosen_context_chars < DIRECTOR_SHOT_STORY_CONTEXT_CHARS
                            ):
                                print(
                                    "[DIRECTOR] compacted global story recap for shot batch "
                                    f"scenes={len(batch_scenes)} chars={chosen_context_chars}/"
                                    f"{DIRECTOR_SHOT_STORY_CONTEXT_CHARS} prompt_tokens={prompt_tokens} "
                                    f"limit={prompt_limit}; scene evidence/dialogue preserved",
                                    flush=True,
                                )
                            break

                        if len(batch_scenes) == 1:
                            break
                        batch_scenes = batch_scenes[:-1]

                    batch_ids = [
                        str(
                            item.get("scene_id", "") or ""
                        ).strip()
                        for item in batch_scenes
                    ]

                    batch_response = None
                    batch_dialogue_index: dict[str, dict[str, dict]] = {}
                    if not batch_context_fits:
                        self._record_recovery(
                            "shot_batch_context_budget_fallback",
                            "Even a single-scene prompt exceeded the context budget after "
                            "global-story recap compaction; used deterministic shot fallback.",
                        )
                    else:
                        batch_dialogue_index = self._shot_batch_dialogue_index(
                            batch_user
                        )
                        try:
                            batch_response = self._chat_json(
                                self._shot_director_batch_system(),
                                batch_user,
                                minimum_completion=320,
                                temperature=shot_temperature,
                                top_p=shot_top_p,
                                call_name=(
                                    "shot_batch:"
                                    + "_".join(batch_ids)
                                ),
                                max_completion=self._shot_batch_completion_budget(
                                    len(batch_scenes)
                                ),
                                json_mode=True,
                                disable_thinking=True,
                                response_schema=self._shot_batch_json_schema(
                                    scene_count=len(batch_scenes),
                                    dialogue_ids_by_scene={
                                        scene_id: list(source_index.keys())
                                        for scene_id, source_index in batch_dialogue_index.items()
                                    },
                                ),
                            )
                        except RuntimeError as batch_error:
                            self._record_recovery(
                                "shot_batch_deterministic_fallback",
                                str(batch_error),
                            )

                    # Model/runtime failure is the only recovery boundary here. Parsing,
                    # sanitization and invariant errors are intentionally outside the catch so
                    # programmer defects cannot be misclassified as an ordinary Qwen fallback.
                    if batch_response is not None:
                        scene_metadata_map = self._normalize_batch_scene_metadata_response(
                            batch_response
                        )
                        for target_scene in batch_scenes:
                            target_id = str(target_scene.get("scene_id", "") or "").strip()
                            self._apply_scene_metadata(
                                target_scene, scene_metadata_map.get(target_id, {})
                            )

                        batch_map = self._normalize_batch_shot_response(
                            batch_response
                        )

                        for target_scene in batch_scenes:
                            target_id = str(
                                target_scene.get("scene_id", "") or ""
                            ).strip()

                            referenced_shots = self._expand_shot_batch_dialogue_references(
                                batch_map.get(target_id, []),
                                batch_dialogue_index.get(target_id, {}),
                            )
                            candidate = self._sanitize_shots(
                                referenced_shots,
                                target_scene,
                                character_names,
                                character_payloads=characters,
                            )

                            if candidate:
                                generated_by_scene[target_id] = candidate[
                                    : self.SHOTS_PER_SCENE
                                ]

                # The deterministic repair pass after the loop owns missing
                # shots. Never launch another Qwen request here.
                # PERSIST THIS BATCH
                # ------------------------------------------------
                batch_added = []

                for target_scene in batch_scenes:

                    target_id = str(
                        target_scene.get(
                            "scene_id",
                            "",
                        )
                        or ""
                    ).strip()

                    scene_shots = list(
                        generated_by_scene.get(
                            target_id,
                            [],
                        )
                    )

                    # Missing shots are intentionally not regenerated with Qwen.
                    # The deterministic repair pass below fills them from base_plan.
                    if (
                        target_id == scene_id
                        and existing_scene_shots
                    ):

                        if not scene_shots:
                            scene_shots = existing_scene_shots

                        elif len(existing_scene_shots) == 1:
                            scene_shots = [
                                existing_scene_shots[0],
                                scene_shots[0],
                            ]

                    scene_shots = scene_shots[
                        : self.SHOTS_PER_SCENE
                    ]

                    batch_added.extend(
                        scene_shots
                    )

                    if len(scene_shots) >= self.SHOTS_PER_SCENE:
                        if target_id not in completed_scene_ids:
                            completed_scene_ids.append(
                                target_id
                            )

                all_shots.extend(
                    batch_added
                )

                if batch_added:

                    director_plan["shots"] = deepcopy(
                        all_shots
                    )

                    last_scene_id = str(
                        batch_scenes[-1].get(
                            "scene_id",
                            "",
                        )
                        or ""
                    ).strip()

                    self._save_checkpoint(
                        checkpoint_store,
                        checkpoint_session_id,
                        self._checkpoint_state(
                            checkpoint_session_id or "",
                            mode,
                            user_input,
                            base_plan,
                            director_plan,
                            "running",
                            "shots",
                            completed_scene_ids,
                            last_scene_id,
                            checkpoint_store=checkpoint_store,
                        ),
                    )

                scene_index += len(
                    batch_scenes
                )

        except Exception as exc:

            director_plan["shots"] = deepcopy(
                all_shots
            )

            self._save_checkpoint(
                checkpoint_store,
                checkpoint_session_id,
                self._checkpoint_state(
                    checkpoint_session_id or "",
                    mode,
                    user_input,
                    base_plan,
                    director_plan,
                    "failed",
                    "shots",
                    completed_scene_ids,
                    scene_id,
                    str(exc),
                    checkpoint_store=checkpoint_store,
                ),
            )

            raise

        # Deterministic shot fallback: if Qwen failed to provide enough
        # creative shots for a scene, reuse only the corresponding canonical
        # base-plan shots. This keeps the production structurally complete
        # without inventing entities or making another model call.
        base_shots_by_scene: dict[str, list[dict]] = {}

        for base_shot in (
            base_plan.get("shots", [])
            or []
        ):
            if not isinstance(base_shot, dict):
                continue

            sid = str(
                base_shot.get("scene_id", "") or ""
            ).strip()

            if sid:
                base_shots_by_scene.setdefault(
                    sid,
                    [],
                ).append(
                    deepcopy(base_shot)
                )

        shots_by_scene: dict[str, list[dict]] = {}

        for shot in all_shots:
            if not isinstance(shot, dict):
                continue

            sid = str(
                shot.get("scene_id", "") or ""
            ).strip()

            if sid:
                shots_by_scene.setdefault(
                    sid,
                    [],
                ).append(shot)

        repaired_shots: list[dict] = []

        for scene in scenes:
            sid = str(
                scene.get("scene_id", "") or ""
            ).strip()

            current = list(
                shots_by_scene.get(sid, [])
            )[: self.SHOTS_PER_SCENE]

            if len(current) < self.SHOTS_PER_SCENE:
                for fallback in base_shots_by_scene.get(sid, []):
                    if len(current) >= self.SHOTS_PER_SCENE:
                        break

                    candidate = deepcopy(fallback)

                    # Never let fallback structural identity conflict with
                    # the canonical scene.
                    candidate["scene_id"] = sid

                    existing_ids = {
                        str(
                            item.get("shot_id", "")
                        ).strip()
                        for item in current
                        if isinstance(item, dict)
                    }

                    candidate_id = str(
                        candidate.get("shot_id", "")
                    ).strip()

                    if candidate_id in existing_ids:
                        continue

                    current.append(candidate)

            # Final safety gate: deterministic fallback shots must traverse
            # the same sanitizer as Qwen-generated shots before compilation.
            # This prevents missing cinematography fields from reaching the
            # strict CinematicCompiler validator.
            current = self._sanitize_shots(
                current,
                scene,
                character_names,
            )[: self.SHOTS_PER_SCENE]

            if len(current) < self.SHOTS_PER_SCENE:
                # H3_STORY1300_GROUNDED_SHOT_FALLBACK: finish missing shot slots locally;
                # never issue another Qwen request. Keep actions grounded in this scene.
                scene_text_parts = [
                    scene.get("description", ""),
                    scene.get("scene_objective", ""),
                    scene.get("obligatory_moment", ""),
                    scene.get("story_summary", ""),
                ]
                scene_text = re.sub(r"\s+", " ", " ".join(
                    str(value or "").strip() for value in scene_text_parts if str(value or "").strip()
                )).strip()
                action_parts = [
                    part.strip() for part in re.split(r"(?<=[.!?])\s+", scene_text) if part.strip()
                ]
                if not action_parts and scene_text:
                    action_parts = [scene_text]
                if not action_parts:
                    action_parts = ["The established scene state remains visible without introducing a new event."]

                source_dialogue = scene.get("source_dialogue", [])
                if not isinstance(source_dialogue, list):
                    source_dialogue = []
                clean_dialogue = [
                    item for item in source_dialogue
                    if isinstance(item, dict)
                    and str(item.get("speaker", "") or "").strip()
                    and str(item.get("text", "") or "").strip()
                ]
                while len(current) < self.SHOTS_PER_SCENE:
                    fallback_index = len(current)
                    action = action_parts[min(fallback_index, len(action_parts) - 1)]
                    action = re.sub(r"\s+", " ", action).strip()[:500]
                    assigned_dialogue = [
                        item for item_index, item in enumerate(clean_dialogue)
                        if item_index % self.SHOTS_PER_SCENE == fallback_index
                    ]
                    visible_characters = list(dict.fromkeys(
                        str(item.get("speaker", "") or "").strip()
                        for item in assigned_dialogue
                        if str(item.get("delivery", "in_person") or "in_person").strip().lower() != "remote"
                        and str(item.get("speaker", "") or "").strip().lower() in character_names
                    ))
                    candidate = {
                        "scene_id": sid,
                        "shot_id": f"{sid}_shot_fallback_{fallback_index + 1}",
                        "duration_seconds": float(H3_FRAMES_PER_SHOT) / float(H3_FPS),
                        "characters": visible_characters,
                        "action": action,
                        "camera_shot": ("wide", "medium", "close-up")[fallback_index % 3],
                        "camera_movement": "static",
                        "lens_and_depth_of_field": "normal lens, moderate depth of field",
                        "composition_notes": "Clear subject separation and readable spatial depth.",
                        "mood": str(scene.get("mood", "") or "grounded").strip(),
                        "visual_prompt": (scene_text or action) + " The visible action stays consistent with the established scene and its motivated lighting.",
                        "dialogue_events": [
                            {
                                "speaker": str(item.get("speaker", "")).strip(),
                                "text": str(item.get("text", "")).strip(),
                                "delivery": str(item.get("delivery", "in_person") or "in_person").strip().lower(),
                                "continues_from_previous_shot": False,
                                "continues_to_next_shot": False,
                            }
                            for item in assigned_dialogue
                        ],
                    }
                    sanitized = self._sanitize_shots([candidate], scene, character_names, character_payloads=characters)
                    if not sanitized:
                        break
                    current.append(sanitized[0])
                    fallback_index += 1
                if len(current) >= self.SHOTS_PER_SCENE:
                    self._record_recovery(
                        "scene_shots_restored_from_grounded_fallback",
                        f"scene={sid} count={len(current)} expected={self.SHOTS_PER_SCENE}",
                    )
                else:
                    self._record_recovery(
                        "shot_field_sanitization_incomplete",
                        f"scene={sid} count={len(current)} expected={self.SHOTS_PER_SCENE}",
                    )

            # Complementary coverage is an enforced camera contract, not a movement quota.
            # It may adjust framing metadata only; it never rewrites events, dialogue, or characters.
            current, camera_adjustments = ensure_cinematic_coverage(current, sid)
            for adjustment in camera_adjustments:
                self._record_recovery("cinematic_coverage_framing_normalized", adjustment)
            if len(current) != self.SHOTS_PER_SCENE:
                raise RuntimeError(
                    f"Cinematic coverage contract failed for {sid}: expected {self.SHOTS_PER_SCENE} shots, got {len(current)}."
                )
            camera_issues = validate_cinematic_coverage(current, sid)
            framing_errors = [issue for issue in camera_issues if "distinct framing" in issue]
            if framing_errors:
                raise RuntimeError("Cinematic coverage contract failed: " + "; ".join(framing_errors))
            for issue in camera_issues:
                self._record_recovery("cinematic_coverage_warning", issue)
            repaired_shots.extend(current)

        all_shots = repaired_shots

        # Scene-level coherence: one paragraph == one scene in one place under one
        # lighting setup. Qwen is free to vary framing, lens and movement between the
        # shots of a scene, but not to teleport the location or flip the light source.
        self._enforce_scene_coherence(
            scenes,
            all_shots,
            characters,
        )

        # No Qwen-shot failure is fatal here: the deterministic compiler
        # completes production fields while preserving every valid creative
        # shot Qwen produced.
        # Canonicalize scene/shot IDs before the final dialogue-boundary pass.
        # This ordering is deliberate: the boundary pass groups shots by the
        # final canonical scene IDs, so temporary or legacy scene IDs cannot
        # cause dialogue continuation to leak across scene boundaries.
        self._normalize_ids(
            scenes,
            all_shots,
        )

        # Canonicalize continuation flags before semantic speaker filtering.
        # The pass is exact-identity aware (stable character_id, canonical name or
        # explicit Qwen alias only); no partial-name alias is ever inferred.
        # Speaker changes are never allowed to inherit continuation.
        # A second final pass is performed after filtering below because dialogue
        # normalization may remove boundary events.
        self._normalize_dialogue_continuations(
            scenes,
            all_shots,
            characters,
        )

        # Canonicalize and semantically filter dialogue BEFORE compilation so
        # CinematicCompiler can never embed invalid speech into h3_prompt.
        self._normalize_dialogue_speakers(
            story,
            scenes,
            all_shots,
            characters,
        )

        final_dialogue_count = sum(
            len(shot.get("dialogue_events", []) or [])
            for shot in all_shots
            if isinstance(shot, dict)
        )
        if self._semantic_spoken_dialogue and final_dialogue_count == 0:
            if mode == EXPAND_USER_STORY_MODE:
                recovery_code = "expand_semantic_dialogue_empty"
            elif mode == PRESERVE_USER_STORY_MODE:
                recovery_code = "preserve_semantic_dialogue_empty"
            else:
                recovery_code = "ai_story_semantic_dialogue_empty"
            self._record_recovery(
                recovery_code,
                "Semantic extraction returned spoken dialogue, but no dialogue events survived deterministic reconciliation.",
            )
        elif (
            mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE)
            and not self._semantic_spoken_dialogue
            and self._story_has_explicit_dialogue_surface(story)
        ):
            if mode == EXPAND_USER_STORY_MODE:
                recovery_code = "expand_semantic_dialogue_empty"
            else:
                recovery_code = "ai_story_semantic_dialogue_empty"
            self._record_recovery(
                recovery_code,
                "Story contains explicit dialogue surface, but the single semantic extraction returned no spoken dialogue items.",
            )

        # Dialogue speaker normalization may remove or replace events. That can
        # change which event is actually at a shot boundary, so continuation
        # flags must be canonicalized again against the FINAL dialogue event
        # lists before the timeline scheduler sees the plan. Without this second
        # pass, a removed boundary event can leave stale continuation metadata
        # on either side of a shot boundary.
        self._normalize_dialogue_continuations(
            scenes,
            all_shots,
            characters,
        )

        # Enforce the same H3 dialogue feasibility contract used downstream by
        # DialogueTimeline before the creative plan leaves the Director. This
        # pass never rewrites spoken text or invents dialogue; it only performs
        # deterministic, scene-local redistribution when two adjacent shots can
        # legally carry the existing dialogue in a different partition. A final
        # continuation-aware split is allowed only for an explicitly continuing
        # final event, preserving the original spoken text exactly in order.
        self._normalize_dialogue_h3_feasibility(
            scenes,
            all_shots,
            characters,
        )

        self._validate_dialogue_speaker_contract(
            all_shots,
            characters,
        )

        all_shots = CinematicCompiler(
            character_names=character_names,
            characters=characters,
        ).compile_all(
            scenes,
            all_shots,
        )

        fallback_shot_count = sum(
            1
            for shot in all_shots
            if "_shot_fallback_" in str(shot.get("shot_id", ""))
        )
        print(
            "[DIRECTOR] creative shot coverage: "
            f"{len(all_shots) - fallback_shot_count}/{len(all_shots)} Qwen-generated",
            flush=True,
        )
        if fallback_shot_count:
            self._record_recovery(
                "shot_fallback_templates_used",
                f"count={fallback_shot_count}",
            )

        for scene in scenes:

            scene["shot_ids"] = [
                shot["shot_id"]
                for shot in all_shots
                if shot.get("scene_id") == scene.get("scene_id")
            ]

        self._validate_shot_character_contract(
            all_shots,
            characters,
        )
        self._validate_dialogue_speaker_contract(
            all_shots,
            characters,
        )

        self._validate_production_quality(
            mode=mode,
            story=story,
            scenes=scenes,
            shots=all_shots,
            characters=characters,
        )

        return all_shots
