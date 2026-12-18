from __future__ import annotations

import json
import re

from planner.entity_resolver import EntityResolver


class QwenDirectorDialogueMixin:
    @staticmethod
    def _refresh_dialogue_summary(shot: dict) -> None:
        events = [
            event
            for event in (shot.get("dialogue_events", []) or [])
            if isinstance(event, dict)
        ]
        shot["dialogue_events"] = events
        shot["speaking_characters"] = list(dict.fromkeys(
            str(event.get("speaker", "") or "").strip()
            for event in events
            if str(event.get("speaker", "") or "").strip()
        ))
        shot["speech_text"] = " ".join(
            str(event.get("text", "") or "").strip()
            for event in events
            if str(event.get("text", "") or "").strip()
        )

    @staticmethod
    def _dialogue_scene_fits_h3(
        scene_shots: list[dict],
        characters: list[dict],
    ) -> tuple[bool, str]:
        """Check dialogue feasibility using the exact downstream scheduler."""
        trial_plan = {"shots": deepcopy(scene_shots)}
        try:
            with redirect_stdout(io.StringIO()):
                DialogueTimeline(
                    [dict(character) for character in characters if isinstance(character, dict)]
                ).apply_to_plan(trial_plan)
        except ValueError as exc:
            detail = str(exc)
            # Treat only scheduler errors that specifically mean the dialogue
            # cannot fit the H3 timing contract as a failed feasibility trial.
            # Other ValueErrors (empty dialogue, invalid speaker binding,
            # continuation mismatch, overlap, etc.) are real source/contract
            # defects and must propagate instead of being misclassified as a
            # candidate partition that simply does not fit.
            feasibility_markers = (
                "maximum H3 runtime",
                "maximum schedulable H3 runtime",
                "maximum legal duration",
                "H3-effective shot boundary",
                "dialogue does not fit shot duration",
                "dialogue timing exceeds",
                "dialogue exceeds H3-effective shot duration",
            )
            if any(marker in detail for marker in feasibility_markers):
                return False, detail
            raise
        return True, ""

    def _normalize_dialogue_h3_feasibility(
        self,
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Make generated dialogue satisfy the exact H3 timing contract.

        Dialogue is a semantic contract, while H3 duration is a hard production
        contract. This pass therefore searches only over existing dialogue events
        and existing shot boundaries. It never invents, truncates, paraphrases, or
        reorders spoken content, and it never creates or removes creative shots.

        The search is scene-global rather than greedy pairwise: every candidate
        repartition is validated against the exact downstream ``DialogueTimeline``
        for the complete scene. Candidates are ordered by boundary movement so the
        first successful solution is the smallest deterministic change to Qwen's
        original editorial partition. Only when no intact-event repartition works
        is an explicitly continuing final event eligible for a whitespace split.
        """
        if not shots:
            return

        shots_by_scene: dict[str, list[dict]] = {}
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            scene_id = str(shot.get("scene_id", "") or "").strip()
            if scene_id:
                shots_by_scene.setdefault(scene_id, []).append(shot)

        scene_lookup = {
            str(scene.get("scene_id", "") or "").strip(): scene
            for scene in scenes
            if isinstance(scene, dict) and str(scene.get("scene_id", "") or "").strip()
        }

        for scene_id, scene_shots in shots_by_scene.items():
            if len(scene_shots) < 2:
                continue

            for item in scene_shots:
                self._refresh_dialogue_summary(item)

            fits, detail = self._dialogue_scene_fits_h3(scene_shots, characters)
            if fits:
                continue

            original_events: list[dict] = []
            original_boundaries: list[int] = []
            running = 0
            for shot in scene_shots[:-1]:
                events = [
                    dict(event)
                    for event in (shot.get("dialogue_events", []) or [])
                    if isinstance(event, dict)
                ]
                original_events.extend(events)
                running += len(events)
                original_boundaries.append(running)
            original_events.extend(
                dict(event)
                for event in (scene_shots[-1].get("dialogue_events", []) or [])
                if isinstance(event, dict)
            )

            if not original_events:
                # The scheduler rejected the scene despite there being no dialogue
                # events. That is not a repartition problem and must propagate.
                raise RuntimeError(
                    "Director dialogue feasibility failed for a dialogue-free scene: "
                    f"scene={scene_id} detail={detail or 'unknown scheduler failure'}"
                )

            shot_count = len(scene_shots)
            event_count = len(original_events)

            # Keep the exact scene-global partition search bounded. The current
            # production contract uses two shots per scene; this guard prevents a
            # future shot-count/configuration change from turning the recursive
            # enumeration into an unbounded combinatorial search.
            if shot_count > 4 or event_count > 12:
                raise RuntimeError(
                    "Dialogue H3 feasibility search exceeds the bounded partition "
                    f"contract: scene={scene_id} shots={shot_count} events={event_count}."
                )

            # Enumerate all monotonic cuts through the original ordered event list.
            # For the project's normal 2-shot scenes this is simply every possible
            # cut. More generally this is an exact scene-global search over all
            # event-to-shot partitions, with no duplicated timing model.
            partition_candidates: list[tuple[int, tuple[int, ...]]] = []

            def _enumerate_cuts(
                boundary_index: int,
                previous_cut: int,
                cuts: list[int],
            ) -> None:
                if boundary_index == shot_count - 1:
                    cost = sum(
                        abs(cut - original)
                        for cut, original in zip(cuts, original_boundaries)
                    )
                    partition_candidates.append((cost, tuple(cuts)))
                    return
                for cut in range(previous_cut, event_count + 1):
                    cuts.append(cut)
                    _enumerate_cuts(boundary_index + 1, cut, cuts)
                    cuts.pop()

            _enumerate_cuts(0, 0, [])
            partition_candidates.sort(key=lambda item: (item[0], item[1]))

            repaired = False
            failure_detail = detail
            original_counts = [
                len(shot.get("dialogue_events", []) or [])
                for shot in scene_shots
            ]

            for _, cuts in partition_candidates:
                candidate_shots = deepcopy(scene_shots)
                starts = [0, *cuts]
                ends = [*cuts, event_count]

                for index, (start, end) in enumerate(zip(starts, ends)):
                    candidate_shots[index]["dialogue_events"] = deepcopy(
                        original_events[start:end]
                    )

                for item in candidate_shots:
                    self._refresh_dialogue_summary(item)

                temp_scene = deepcopy(
                    scene_lookup.get(scene_id, {"scene_id": scene_id})
                )
                self._normalize_dialogue_continuations(
                    [temp_scene],
                    candidate_shots,
                    characters,
                )
                for item in candidate_shots:
                    self._refresh_dialogue_summary(item)

                fits, candidate_detail = self._dialogue_scene_fits_h3(
                    candidate_shots,
                    characters,
                )
                if not fits:
                    failure_detail = candidate_detail or failure_detail
                    continue

                for index, shot in enumerate(scene_shots):
                    shot["dialogue_events"] = deepcopy(
                        candidate_shots[index]["dialogue_events"]
                    )
                    self._refresh_dialogue_summary(shot)

                self._normalize_dialogue_continuations(
                    [scene_lookup.get(scene_id, {"scene_id": scene_id})],
                    scene_shots,
                    characters,
                )
                for item in scene_shots:
                    self._refresh_dialogue_summary(item)

                final_counts = [
                    len(shot.get("dialogue_events", []) or [])
                    for shot in scene_shots
                ]
                self._record_recovery(
                    "dialogue_h3_repartition",
                    f"scene={scene_id} original_counts={original_counts} "
                    f"final_counts={final_counts} cuts={cuts}",
                )
                repaired = True
                break

            if repaired:
                # Revalidate the final mutated scene using the exact downstream
                # scheduler. This is an explicit invariant, not merely a property
                # inferred from the candidate that happened to succeed.
                final_fits, final_detail = self._dialogue_scene_fits_h3(
                    scene_shots,
                    characters,
                )
                if not final_fits:
                    raise RuntimeError(
                        "Director dialogue repair produced a scene that no longer "
                        "satisfies the H3 timing contract: "
                        f"scene={scene_id} detail={final_detail or failure_detail}"
                    )
                continue

            # Last resort: split only an explicitly continuing event. Search all
            # eligible continuation events in scene order and all whitespace cuts,
            # while still requiring the COMPLETE scene to pass the real scheduler.
            flattened_positions: list[tuple[int, int, dict]] = []
            for shot_index, shot in enumerate(scene_shots):
                for event_index, event in enumerate(
                    shot.get("dialogue_events", []) or []
                ):
                    if isinstance(event, dict):
                        flattened_positions.append((shot_index, event_index, event))

            for source_shot_index, source_event_index, source_event in flattened_positions:
                if not bool(source_event.get("continues_to_next_shot", False)):
                    continue
                source_text = str(source_event.get("text", "") or "")
                if not source_text.strip():
                    continue
                if any(
                    source_event.get(key) not in (None, "")
                    for key in (
                        "expected_duration_seconds",
                        "duration_seconds",
                        "expected_duration_ms",
                    )
                ):
                    continue

                split_positions = [
                    index
                    for index, char in enumerate(source_text)
                    if char == " " and 0 < index < len(source_text) - 1
                ]

                for split_index in reversed(split_positions):
                    first_text = source_text[:split_index]
                    second_text = source_text[split_index + 1:]
                    if not first_text.strip() or not second_text.strip():
                        continue

                    first_part = dict(source_event)
                    second_part = dict(source_event)
                    first_part["text"] = first_text
                    second_part["text"] = second_text
                    second_part["continues_from_previous_shot"] = True
                    second_part["continues_to_next_shot"] = False

                    candidate_shots = deepcopy(scene_shots)
                    source_events = candidate_shots[source_shot_index].get(
                        "dialogue_events", []
                    ) or []
                    candidate_shots[source_shot_index]["dialogue_events"] = (
                        deepcopy(source_events[:source_event_index])
                        + [first_part]
                        + deepcopy(source_events[source_event_index + 1:])
                    )

                    # The split must cross an existing adjacent shot boundary. A
                    # continuation event is therefore only eligible when its source
                    # shot has a real next shot in the same scene.
                    if source_shot_index + 1 >= shot_count:
                        continue
                    target_events = candidate_shots[source_shot_index + 1].get(
                        "dialogue_events", []
                    ) or []
                    candidate_shots[source_shot_index + 1]["dialogue_events"] = (
                        [second_part] + deepcopy(target_events)
                    )

                    for item in candidate_shots:
                        self._refresh_dialogue_summary(item)
                    temp_scene = deepcopy(
                        scene_lookup.get(scene_id, {"scene_id": scene_id})
                    )
                    self._normalize_dialogue_continuations(
                        [temp_scene],
                        candidate_shots,
                        characters,
                    )
                    for item in candidate_shots:
                        self._refresh_dialogue_summary(item)

                    fits, candidate_detail = self._dialogue_scene_fits_h3(
                        candidate_shots,
                        characters,
                    )
                    if not fits:
                        failure_detail = candidate_detail or failure_detail
                        continue

                    for index, shot in enumerate(scene_shots):
                        shot["dialogue_events"] = deepcopy(
                            candidate_shots[index]["dialogue_events"]
                        )
                        self._refresh_dialogue_summary(shot)
                    self._normalize_dialogue_continuations(
                        [scene_lookup.get(scene_id, {"scene_id": scene_id})],
                        scene_shots,
                        characters,
                    )
                    for item in scene_shots:
                        self._refresh_dialogue_summary(item)

                    final_fits, final_detail = self._dialogue_scene_fits_h3(
                        scene_shots,
                        characters,
                    )
                    if not final_fits:
                        raise RuntimeError(
                            "Director dialogue continuation split produced a scene "
                            "that no longer satisfies the H3 timing contract: "
                            f"scene={scene_id} detail={final_detail or failure_detail}"
                        )

                    self._record_recovery(
                        "dialogue_h3_continuation_split",
                        f"scene={scene_id} shot={scene_shots[source_shot_index].get('shot_id','')} "
                        f"source_chars={len(source_text)} split_at={split_index}",
                    )
                    repaired = True
                    break

                if repaired:
                    break

            if not repaired:
                raise RuntimeError(
                    "Director dialogue cannot satisfy the H3 timing contract without "
                    "dropping, truncating, or reordering spoken content: "
                    f"scene={scene_id} detail={failure_detail or 'no legal scene-global repartition found'}"
                )

    def _normalize_dialogue_continuations(
        self,
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict] | None = None,
    ) -> None:
        """Canonicalize dialogue continuation flags against canonical speakers.

        Speaker/entity normalization can remove or canonicalize dialogue events.
        This pass therefore runs both before and after semantic speaker filtering.
        A continuation edge is valid only when the final speaker of the previous
        shot and the first speaker of the current shot resolve to the same
        canonical character. A speaker change always starts a new dialogue turn.
        """
        alias_map = EntityResolver.build_character_alias_map(characters or [])

        def _speaker_key(event: dict) -> str:
            raw = str(
                event.get("speaker_id") or event.get("speaker", event.get("speaker_name", "")) or ""
            ).strip()
            normalized = EntityResolver.normalize(raw)
            return alias_map.get(normalized, normalized)
        shots_by_scene_order: dict[str, list[dict]] = {}
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            scene_id = str(shot.get("scene_id", "") or "").strip()
            if scene_id:
                shots_by_scene_order.setdefault(scene_id, []).append(shot)

        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "") or "").strip()
            scene_shots = shots_by_scene_order.get(scene_id, [])
            previous_events: list[dict] | None = None

            for position, shot in enumerate(scene_shots):
                events = shot.get("dialogue_events", [])
                if not isinstance(events, list):
                    events = []
                    shot["dialogue_events"] = events

                events[:] = [event for event in events if isinstance(event, dict)]

                if not events:
                    if previous_events:
                        previous_events[-1]["continues_to_next_shot"] = False
                    previous_events = None
                    continue

                for event in events:
                    event["continues_from_previous_shot"] = bool(
                        event.get("continues_from_previous_shot", False)
                    )
                    event["continues_to_next_shot"] = bool(
                        event.get("continues_to_next_shot", False)
                    )

                if position == 0 or previous_events is None:
                    events[0]["continues_from_previous_shot"] = False
                else:
                    previous_flag = bool(
                        previous_events[-1].get("continues_to_next_shot", False)
                    )
                    current_flag = bool(
                        events[0].get("continues_from_previous_shot", False)
                    )
                    continuation_requested = previous_flag or current_flag
                    same_speaker = (
                        bool(_speaker_key(previous_events[-1]))
                        and bool(_speaker_key(events[0]))
                        and _speaker_key(previous_events[-1]) == _speaker_key(events[0])
                    )
                    continuation = continuation_requested and same_speaker
                    if continuation_requested and not same_speaker:
                        self._record_recovery(
                            "dialogue_continuation_speaker_boundary_reset",
                            (
                                f"previous={_speaker_key(previous_events[-1])!r} "
                                f"current={_speaker_key(events[0])!r}"
                            ),
                        )
                    previous_events[-1]["continues_to_next_shot"] = continuation
                    events[0]["continues_from_previous_shot"] = continuation

                for event in events[1:]:
                    event["continues_from_previous_shot"] = False

                # Only the final surviving event in a shot may carry the
                # continuation-to-next-shot flag. Clear any stale flags on
                # earlier events before storing the shot as the boundary state.
                for event in events[:-1]:
                    event["continues_to_next_shot"] = False

                previous_events = events

            # A scene boundary is a hard semantic boundary for dialogue. The
            # final event of the final shot in this scene can never continue
            # into another scene, even if Qwen emitted a stale continuation
            # flag or an earlier reconciliation left one behind.
            if previous_events:
                for event in previous_events:
                    event["continues_to_next_shot"] = False

    @staticmethod
    def _normalize_dialogue_text(value: str, keep_case: bool = False) -> str:
        cleaned = re.sub(r"\s+", " ", str(value or "").strip().strip('"“”‘’'))
        if keep_case:
            # Display/source text must preserve the user's exact apostrophe, dash and
            # punctuation choices; only the comparison key is normalized elsewhere.
            return cleaned
        return cleaned.replace("’", "'").replace("‘", "'").replace("—", "-").replace("–", "-").lower()

    @staticmethod
    def _dialogue_anchor_key(value: str) -> str:
        """Canonical comparison key; source text is preserved separately."""
        text = str(value or "").replace("’", "'").replace("‘", "'").replace("…", "...").casefold()
        return " ".join(re.findall(r"[\w]+(?:'[\w]+)*", text, flags=re.UNICODE))

    @staticmethod
    def _story_has_explicit_dialogue_surface(story: str) -> bool:
        """Return whether prose has evidence of an actually attributed speech line.

        Quoted signs, labels, notes, and document text are not a spoken-dialogue surface.
        This remains an advisory predicate, not a dialogue extractor.
        """
        text = str(story or "")
        if not text.strip():
            return False
        quote_pattern = re.compile(
            r'"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’|(?<!\w)\'([^\'\n]+)\'(?!\w)',
            flags=re.UNICODE,
        )
        speech_attribution = re.compile(
            r"\b(?:said|asks?|asked|repl(?:y|ied)|whisper(?:s|ed)|shout(?:s|ed)|"
            r"mutter(?:s|ed)|answer(?:s|ed)|warn(?:s|ed)|tell(?:s|t)|"
            r"cr(?:y|ies|ied)|yell(?:s|ed)|bark(?:s|ed))\b",
            flags=re.IGNORECASE,
        )
        for match in quote_pattern.finditer(text):
            if not any(str(value or "").strip() for value in match.groups()):
                continue
            before = text[max(0, match.start() - 110):match.start()]
            after = text[match.end():min(len(text), match.end() + 110)]
            local = before + " " + after
            if speech_attribution.search(local):
                return True
        label_pattern = re.compile(
            r"(?m)^\s*([A-Z][A-Za-z0-9.'’\-]*(?:\s+[A-Z][A-Za-z0-9.'’\-]*){0,4})\s*(?::|—|–)\s*([^\n]+?)\s*$"
        )
        return any(str(match.group(2) or "").strip() for match in label_pattern.finditer(text))

    @classmethod
    def _extract_story_spoken_segments(
        cls,
        story: str,
        semantic_spoken_dialogue: list[dict] | None = None,
        allowed_speakers: set[str] | list[str] | None = None,
        speaker_aliases: dict[str, str] | None = None,
    ) -> list[dict]:
        """Build source dialogue spans from Qwen's semantic extraction.

        Qwen owns the semantic decisions (spoken vs written, speaker, delivery).
        Python only locates each attributed utterance in the source text for exact
        offset binding and canonical alias spelling. No regex speech-verb,
        physical-presence, remote-channel, remembered, or written-text classifier
        overrides Qwen.
        """
        text = str(story or "")
        segments: list[dict] = []

        allowed_surface_map = {
            EntityResolver.normalize(str(value)): str(value).strip()
            for value in (allowed_speakers or [])
            if str(value or "").strip()
        }
        display_alias_map: dict[str, str] = {}
        for key, value in (speaker_aliases or {}).items():
            raw_key = EntityResolver.normalize(str(key))
            raw_value = str(value or "").strip()
            if not raw_key or not raw_value:
                continue
            canonical = EntityResolver.normalize(raw_value)
            display = (
                allowed_surface_map.get(canonical)
                or allowed_surface_map.get(raw_key)
                or raw_value
            )
            display_alias_map[raw_key] = display
            display_alias_map[EntityResolver.normalize(display)] = display

        def canonicalize_speaker(surface: str) -> str:
            normalized = EntityResolver.normalize(surface)
            if normalized in allowed_surface_map:
                return allowed_surface_map[normalized]
            if normalized in display_alias_map:
                return display_alias_map[normalized]
            return str(surface or "").strip()

        quote_pattern = re.compile(
            r'"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’|(?<!\w)\'([^\'\n]+)\'(?!\w)',
            flags=re.UNICODE,
        )
        label_pattern = re.compile(
            r"(?m)^\s*([A-Z][A-Za-z0-9.'’\-]*(?:\s+[A-Z][A-Za-z0-9.'’\-]*){0,4})\s*(?::|—|–)\s*([^\n]+?)\s*$"
        )
        inventory_spans: list[tuple[int, int, str]] = []
        for match in quote_pattern.finditer(text):
            value = next((part for part in match.groups() if part is not None), "")
            inventory_spans.append((match.start(), match.end(), value.strip()))
        for match in label_pattern.finditer(text):
            inventory_spans.append((match.start(2), match.end(2), match.group(2).strip()))
        inventory_spans.sort(key=lambda span: (span[0], -(span[1] - span[0])))
        deduped_spans: list[tuple[int, int, str]] = []
        occupied = -1
        for span in inventory_spans:
            if span[0] < occupied:
                continue
            occupied = span[1]
            deduped_spans.append(span)

        def find_span(item: dict, key: str) -> tuple[int, int, str] | None:
            # Exact source offsets supplied by the semantic extractor win.
            for start_key, end_key in (("source_start", "source_end"), ("start", "end")):
                try:
                    start = int(item.get(start_key))
                    end = int(item.get(end_key))
                except (TypeError, ValueError):
                    continue
                if 0 <= start < end <= len(text):
                    span_text = text[start:end]
                    if not key or cls._dialogue_anchor_key(span_text) == key or key in cls._dialogue_anchor_key(span_text):
                        return start, end, span_text
            try:
                quote_id = int(item.get("quote_id"))
            except (TypeError, ValueError):
                quote_id = None
            if quote_id is not None and 1 <= quote_id <= len(deduped_spans):
                start, end, value = deduped_spans[quote_id - 1]
                if cls._dialogue_anchor_key(value) == key or key in cls._dialogue_anchor_key(value):
                    return start, end, value
            matching_spans = [span for span in deduped_spans if cls._dialogue_anchor_key(span[2]) == key]
            if matching_spans:
                start, end, value = matching_spans[0]
                return start, end, value
            display = str(item.get("text", "") or "").strip()
            if display:
                word_pattern = r"\s+".join(re.escape(part) for part in display.split())
                match = re.search(word_pattern, text, re.IGNORECASE)
                if match:
                    return match.start(), match.end(), match.group(0)
            return None

        semantic_items = [item for item in (semantic_spoken_dialogue or []) if isinstance(item, dict)]
        if semantic_items:
            for item in semantic_items:
                speaker = str(item.get("speaker", "") or "").strip()
                display = str(item.get("text", "") or "").strip()
                if not speaker or not display:
                    continue
                key = cls._dialogue_anchor_key(display)
                span = find_span(item, key)
                if span is None:
                    # Keep Qwen's semantic dialogue even without an exact source span;
                    # it may have paraphrased a source line after a revision.
                    start = end = -1
                    source_display = display
                else:
                    start, end, source_display = span
                canonical_speaker = canonicalize_speaker(speaker)
                delivery = str(item.get("delivery", "in_person") or "in_person").strip() or "in_person"
                segments.append({
                    "text": key or cls._dialogue_anchor_key(source_display),
                    "display": source_display,
                    "source_speakers": {canonical_speaker},
                    "speaker_id": str(item.get("speaker_id", "") or "").strip(),
                    "start": start,
                    "end": end,
                    "semantic": True,
                    "delivery": delivery,
                    "quote_id": item.get("quote_id"),
                })
            segments.sort(key=lambda item: (item.get("start", -1) < 0, item.get("start", 0), item.get("end", 0)))
            return segments

        # Legacy compatibility without a semantic payload: explicit screenplay
        # `Name: line` labels only. No regex delivery or attribution inference.
        label_pattern = re.compile(
            r"(?m)^\s*([A-Z][A-Za-z0-9.'’\-]*(?:\s+[A-Z][A-Za-z0-9.'’\-]*){0,4})\s*(?::|—|–)\s*([^\n]+?)\s*$"
        )
        for match in label_pattern.finditer(text):
            speaker = canonicalize_speaker(match.group(1).strip())
            display = cls._normalize_dialogue_text(match.group(2), keep_case=True).rstrip(",;: ").strip()
            key = cls._dialogue_anchor_key(display)
            if not key or len(re.findall(r"[A-Za-z]", display)) < 2:
                continue
            segments.append({
                "text": key,
                "display": display,
                "source_speakers": {speaker},
                "start": match.start(2),
                "end": match.end(2),
                "semantic": False,
                "delivery": "in_person",
            })
        return segments


    def _normalize_dialogue_speakers(
        self,
        story: str,
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Canonicalize Qwen-attributed dialogue without semantic overrides.

        Every Qwen-supplied shot dialogue event is retained. Speaker strings are
        canonicalized only through the approved roster/alias map; unrostered and
        remote/system speakers keep Qwen's exact label and delivery. A shot event
        whose text is a Qwen semantic span belonging to a different source scene is
        relocated to that scene. Omitted semantic spans are attached exactly once in
        their source scene without rewriting action or visual prompts.
        """
        allowed_names = [
            str(value.get("name", "")).strip()
            for value in characters
            if isinstance(value, dict) and str(value.get("name", "")).strip()
        ]
        alias_map = EntityResolver.character_display_alias_map(characters)
        speaker_identity = EntityResolver.character_identity_index(characters)
        id_by_key = {
            key: str(item.get("character_id", "") or "").strip()
            for key, item in speaker_identity.get("by_key", {}).items()
            if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
        }

        def resolve_speaker_id(value: str, speaker: str = "") -> str:
            raw_key = EntityResolver.normalize(value)
            if raw_key and raw_key in id_by_key:
                return id_by_key[raw_key]
            if speaker:
                resolved_speaker = resolve_speaker(speaker)
                return id_by_key.get(EntityResolver.normalize(resolved_speaker), "")
            return ""

        def resolve_speaker(value: str) -> str:
            raw = str(value or "").strip()
            if not raw:
                return raw
            resolved = EntityResolver.resolve_character_name(raw, characters, alias_map=alias_map)
            if resolved:
                return resolved
            return raw

        spoken_segments = self._extract_story_spoken_segments(
            story,
            getattr(self, "_semantic_spoken_dialogue", None),
            allowed_speakers=allowed_names,
            speaker_aliases=EntityResolver.build_character_alias_map(characters),
        )
        story_paragraphs = [part for part in re.split(r"\n\s*\n+", str(story or "")) if part.strip()]

        def scene_for_offset(position: int) -> str | None:
            if 0 <= position < len(str(story or "")) and len(story_paragraphs) == len(scenes):
                paragraph_index = len(re.findall(r"\n\s*\n+", str(story)[:position]))
                if 0 <= paragraph_index < len(scenes):
                    scene = scenes[paragraph_index]
                    if isinstance(scene, dict):
                        return str(scene.get("scene_id", "") or "").strip() or None
            return None

        def scene_for_text(display: str) -> str | None:
            key = self._dialogue_anchor_key(display)
            if not key:
                return None
            candidates = [
                str(scene.get("scene_id", "") or "").strip()
                for scene in (scenes or [])
                if isinstance(scene, dict)
                and key in self._dialogue_anchor_key(
                    str(scene.get("description", "") or scene.get("story_summary", "") or "")
                )
            ]
            return candidates[0] if len(candidates) == 1 else None

        def segment_scene_id(segment: dict) -> str | None:
            position = segment.get("start", -1)
            try:
                position = int(position) if position is not None else -1
            except (TypeError, ValueError):
                position = -1
            return scene_for_offset(position) or scene_for_text(str(segment.get("display", "") or ""))

        segment_scene_by_key: dict[str, set[str]] = {}
        segment_delivery_by_key: dict[str, str] = {}
        for segment in spoken_segments:
            key = self._dialogue_anchor_key(str(segment.get("display", "") or segment.get("text", "") or ""))
            scene_id = segment_scene_id(segment)
            if key and scene_id:
                segment_scene_by_key.setdefault(key, set()).add(scene_id)
            if key:
                delivery = str(segment.get("delivery", "in_person") or "in_person").strip() or "in_person"
                segment_delivery_by_key.setdefault(key, delivery)

        shots_by_scene: dict[str, list[dict]] = {}
        for shot in shots:
            if isinstance(shot, dict):
                shots_by_scene.setdefault(str(shot.get("scene_id", "") or "").strip(), []).append(shot)

        def append_event_to_scene(scene_id: str, event: dict) -> bool:
            scene_shots = shots_by_scene.get(scene_id or "", [])
            if not scene_shots:
                return False
            target = min(scene_shots, key=lambda item: len(item.get("dialogue_events", []) or []))
            target_events = target.get("dialogue_events", [])
            if not isinstance(target_events, list):
                target_events = []
            target_events.append(event)
            target["dialogue_events"] = target_events
            self._refresh_dialogue_summary(target)
            return True

        present_pairs: set[tuple[str, str]] = set()
        moved_count = 0
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            shot_id = str(shot.get("shot_id", "") or "").strip()
            shot_scene_id = str(shot.get("scene_id", "") or "").strip()
            raw_events = shot.get("dialogue_events", [])
            events = raw_events if isinstance(raw_events, list) else []
            repaired_events: list[dict] = []
            for event in events:
                if not isinstance(event, dict):
                    continue
                speaker = str(event.get("speaker", "") or "").strip()
                text = str(event.get("text", "") or "").strip()
                if not speaker or not text:
                    continue
                repaired = dict(event)
                raw_speaker_id = str(event.get("speaker_id", "") or "").strip()
                if raw_speaker_id:
                    bound = EntityResolver.resolve_character_item(raw_speaker_id, characters)
                    if isinstance(bound, dict):
                        canonical = str(bound.get("name", "") or "").strip()
                        repaired["speaker_id"] = str(bound.get("character_id", "") or "").strip()
                    else:
                        canonical = resolve_speaker(speaker)
                else:
                    canonical = resolve_speaker(speaker)
                    bound_id = resolve_speaker_id("", canonical)
                    if bound_id:
                        repaired["speaker_id"] = bound_id
                if canonical != speaker:
                    self._record_recovery(
                        "dialogue_speaker_canonicalized",
                        f"shot={shot_id} speaker={speaker!r} -> {canonical!r}",
                    )
                repaired["speaker"] = canonical
                repaired["text"] = text
                repaired.setdefault("continues_from_previous_shot", False)
                repaired.setdefault("continues_to_next_shot", False)
                key = self._dialogue_anchor_key(text)
                if "delivery" in repaired:
                    delivery = str(repaired.get("delivery", "") or "").strip()
                    if delivery:
                        repaired["delivery"] = delivery
                    else:
                        repaired.pop("delivery", None)
                if not repaired.get("delivery") and key in segment_delivery_by_key:
                    repaired["delivery"] = segment_delivery_by_key[key]
                expected_scenes = segment_scene_by_key.get(key, set())
                if expected_scenes and shot_scene_id not in expected_scenes and len(expected_scenes) == 1:
                    target_scene = next(iter(expected_scenes))
                    if append_event_to_scene(target_scene, repaired):
                        present_pairs.add((target_scene, key))
                        moved_count += 1
                        continue
                present_pairs.add((shot_scene_id, key))
                repaired_events.append(repaired)
            shot["dialogue_events"] = repaired_events
            self._refresh_dialogue_summary(shot)

        # Restore source dialogue spans omitted by the shot stage, exactly once per
        # source scene. Only Qwen's semantic spans are used; no regex reclassification.
        restored_count = 0
        for segment in spoken_segments:
            display = str(segment.get("display", "") or segment.get("text", "") or "").strip()
            key = self._dialogue_anchor_key(display)
            if not key:
                continue
            expected_scene = segment_scene_id(segment)
            if expected_scene and (expected_scene, key) in present_pairs:
                continue
            if not expected_scene:
                if any(pair_key == key for _sid, pair_key in present_pairs):
                    continue
            source_speakers = list(segment.get("source_speakers", set()) or set())
            canonical_speaker = resolve_speaker(source_speakers[0] if source_speakers else "")
            if not canonical_speaker:
                continue
            restored_speaker_id = resolve_speaker_id(
                str(segment.get("speaker_id", "") or ""), canonical_speaker
            )
            restored_event = {
                "speaker": canonical_speaker,
                **({"speaker_id": restored_speaker_id} if restored_speaker_id else {}),
                "text": display,
                "continues_from_previous_shot": False,
                "continues_to_next_shot": False,
            }
            delivery = str(segment.get("delivery", "in_person") or "in_person").strip()
            if delivery and delivery != "in_person":
                restored_event["delivery"] = delivery
            if not append_event_to_scene(expected_scene or "", restored_event):
                continue
            present_pairs.add((expected_scene or "", key))
            restored_count += 1

        if restored_count or moved_count:
            print(
                f"[DIRECTOR] dialogue source binding restored={restored_count} relocated={moved_count} "
                "from Qwen semantic spans; no extra Qwen call",
                flush=True,
            )

        for shot in shots:
            if isinstance(shot, dict):
                self._refresh_dialogue_summary(shot)

    def _validate_dialogue_speaker_contract(
        self,
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Pure structural consistency validation of shot dialogue events.

        Speaker membership, delivery and visibility are Qwen semantic decisions;
        Python checks only that the dialogue/summary fields are internally
        consistent and that no empty event is emitted.
        """
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            shot_id = str(shot.get("shot_id", "")).strip()
            events = shot.get("dialogue_events", [])
            if not isinstance(events, list):
                raise RuntimeError(f"Shot {shot_id} dialogue_events must be a list.")
            expected_speakers = []
            for event in events:
                if not isinstance(event, dict):
                    raise RuntimeError(f"Shot {shot_id} contains a non-object dialogue event.")
                speaker = str(event.get("speaker", "") or "").strip()
                text = str(event.get("text", "") or "").strip()
                if not speaker or not text:
                    raise RuntimeError(f"Shot {shot_id} contains an empty dialogue speaker/text.")
                expected_speakers.append(speaker)
            actual_speakers = [
                str(name).strip()
                for name in (shot.get("speaking_characters", []) or [])
                if str(name).strip()
            ]
            if actual_speakers != list(dict.fromkeys(expected_speakers)):
                raise RuntimeError(
                    f"Shot {shot_id} speaking_characters is inconsistent with dialogue_events."
                )
            expected_speech_text = " ".join(
                str(event.get("text", "")).strip()
                for event in events
                if str(event.get("text", "")).strip()
            )
            if str(shot.get("speech_text", "") or "").strip() != expected_speech_text:
                raise RuntimeError(
                    f"Shot {shot_id} speech_text is inconsistent with dialogue_events."
                )

    @staticmethod
    def _shot_batch_dialogue_index(
        user_payload: str,
    ) -> dict[str, dict[str, dict]]:
        """Index the exact, scene-local dialogue whitelist used by a shot batch."""
        try:
            payload = json.loads(str(user_payload or ""))
        except (TypeError, json.JSONDecodeError):
            return {}
        scenes = payload.get("scenes", []) if isinstance(payload, dict) else []
        if not isinstance(scenes, list):
            return {}
        result: dict[str, dict[str, dict]] = {}
        seen_ids: set[str] = set()
        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "") or "").strip()
            if not scene_id:
                continue
            local: dict[str, dict] = {}
            entries = scene.get("source_dialogue", [])
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    dialogue_id = str(entry.get("dialogue_id", "") or "").strip()
                    speaker = str(entry.get("speaker", "") or "").strip()
                    text = str(entry.get("text", "") or "").strip()
                    if not dialogue_id or not speaker or not text:
                        continue
                    if dialogue_id in seen_ids:
                        raise ValueError(f"Duplicate source dialogue ID {dialogue_id!r} in shot batch.")
                    delivery = str(entry.get("delivery", "in_person") or "in_person").strip()
                    local[dialogue_id] = {"speaker": speaker, "text": text, "delivery": delivery or "in_person"}
                    seen_ids.add(dialogue_id)
            result[scene_id] = local
        return result

    def _h3_balance_scene_dialogue(self, shots, source_dialogue_index):
        """Assign every whitelisted source utterance exactly once, repairing duplicate/omitted IDs locally.

        In-person lines are assigned only to shots showing their speaker (the speaker is bound
        visibly when necessary because source delivery establishes physical presence). Remote
        lines remain audio-only and prefer a shot with a visible listener. No text is rewritten.
        """
        out = [dict(s) if isinstance(s, dict) else s for s in (shots or [])]
        if not isinstance(source_dialogue_index, dict) or not source_dialogue_index:
            return out
        groups: dict[str, list[int]] = {}
        for idx, shot in enumerate(out):
            if not isinstance(shot, dict):
                continue
            scene = str(shot.get("scene_id", "") or "").strip()
            if not scene:
                shot_id = str(shot.get("shot_id", "") or "").strip()
                match = re.match(r"(scene_\d+)_shot_", shot_id)
                scene = match.group(1) if match else ""
            if scene:
                groups.setdefault(scene, []).append(idx)

        def _record(kind: str, detail: str) -> None:
            callback = getattr(self, "_record_recovery", None)
            if callable(callback):
                callback(kind, detail)

        def _ordered_ids(index: dict[str, dict]) -> list[str]:
            def key(value: str):
                match = re.search(r"_d(\d+)$", value)
                return (int(match.group(1)), value) if match else (10**9, value)
            return sorted(index, key=key)

        for scene, indexes in groups.items():
            if not indexes:
                continue
            local_index = {
                str(key): value for key, value in source_dialogue_index.items()
                if str(key).startswith(scene + "_d") and isinstance(value, dict)
                and str(value.get("speaker", "") or "").strip()
                and str(value.get("text", "") or "").strip()
            }
            if not local_index:
                continue
            scene_shots = [out[i] for i in indexes]
            ids = _ordered_ids(local_index)
            in_person_speakers = {
                str(item.get("speaker", "") or "").strip().casefold()
                for item in local_index.values()
                if str(item.get("delivery", "in_person") or "in_person").strip().lower() != "remote"
            }
            remote_only_speakers = {
                str(item.get("speaker", "") or "").strip().casefold()
                for item in local_index.values()
                if str(item.get("delivery", "in_person") or "in_person").strip().lower() == "remote"
            } - in_person_speakers
            # Remote-only sources are audio, never physical shot bindings. Strip model
            # hallucinations before distributing the authoritative source dialogue IDs.
            for shot in scene_shots:
                if remote_only_speakers:
                    shot["characters"] = [
                        str(value).strip() for value in (shot.get("characters") or [])
                        if str(value).strip().casefold() not in remote_only_speakers
                    ]
                    if isinstance(shot.get("speaking_characters"), list):
                        shot["speaking_characters"] = [
                            str(value).strip() for value in shot["speaking_characters"]
                            if str(value).strip().casefold() not in remote_only_speakers
                        ]
            current_assignments: dict[str, int] = {}
            seen: set[str] = set()
            duplicate_ids: set[str] = set()
            foreign_ids: set[str] = set()
            for local_pos, shot in enumerate(scene_shots):
                events = shot.get("dialogue_events") or []
                if not isinstance(events, list):
                    continue
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    did = str(event.get("source_dialogue_id", "") or "").strip()
                    if not did:
                        continue
                    if did not in local_index:
                        foreign_ids.add(did)
                        continue
                    if did in seen:
                        duplicate_ids.add(did)
                        continue
                    seen.add(did)
                    current_assignments[did] = local_pos

            loads = [0.0 for _ in scene_shots]
            assigned: list[list[str]] = [[] for _ in scene_shots]
            used_slots: set[int] = set()
            for did in ids:
                item = local_index[did]
                speaker = str(item.get("speaker", "") or "").strip()
                delivery = str(item.get("delivery", "in_person") or "in_person").strip().lower()
                remote = delivery == "remote"
                text = str(item.get("text", "") or "")
                duration = max(0.5, len(re.findall(r"\b[\w'’-]+\b", text)) / 2.35)
                candidates = []
                for slot, shot in enumerate(scene_shots):
                    visible = [str(v).strip() for v in (shot.get("characters") or []) if str(v).strip()]
                    visible_norm = {v.casefold() for v in visible}
                    is_visible = speaker.casefold() in visible_norm
                    # A remote source is never made visible; an in-person speaker must be.
                    if not remote and visible and not is_visible:
                        # It is safe to add the physically present speaker to the shot because
                        # the source dialogue classifier has already marked this utterance in-person.
                        pass
                    same_model_slot = current_assignments.get(did) == slot
                    # For normal one/two-line scenes, prefer distinct shots. When source scenes
                    # contain more lines than shots, share the least-loaded shot deterministically.
                    distinct_penalty = 1 if (len(ids) <= len(scene_shots) and slot in used_slots) else 0
                    listener_bonus = 0 if (remote and visible) else 1 if remote else 0
                    visibility_penalty = 0 if (remote or is_visible) else 1
                    score = (
                        distinct_penalty,
                        visibility_penalty,
                        loads[slot],
                        0 if same_model_slot else 1,
                        listener_bonus,
                        slot,
                    )
                    candidates.append((score, slot, is_visible))
                _, chosen, is_visible = min(candidates, key=lambda x: x[0])
                shot = scene_shots[chosen]
                visible = [str(v).strip() for v in (shot.get("characters") or []) if str(v).strip()]
                if not remote and not any(v.casefold() == speaker.casefold() for v in visible):
                    visible.append(speaker)
                    shot["characters"] = list(dict.fromkeys(visible))
                assigned[chosen].append(did)
                loads[chosen] += duration
                used_slots.add(chosen)

            for shot, assigned_ids in zip(scene_shots, assigned):
                shot["dialogue_events"] = [{"source_dialogue_id": did} for did in assigned_ids]
            final_ids = [
                str(event.get("source_dialogue_id", "") or "").strip()
                for shot in scene_shots for event in (shot.get("dialogue_events") or [])
                if isinstance(event, dict)
            ]
            if len(final_ids) != len(set(final_ids)) or set(final_ids) != set(ids):
                raise RuntimeError(
                    f"Dialogue assignment contract failed for {scene}: every source ID must appear exactly once."
                )
            # A remote-only speaker must not remain in any visible shot binding.
            for shot in scene_shots:
                visible = {str(v).strip().casefold() for v in (shot.get("characters") or [])}
                leak = visible & remote_only_speakers
                if leak:
                    raise RuntimeError(
                        f"Remote-only dialogue speaker leaked into visible bindings for {scene}: {sorted(leak)}"
                    )
            if duplicate_ids:
                _record("duplicate_shot_dialogue_reference_rebalanced", f"scene={scene} ids={','.join(sorted(duplicate_ids))}")
            if foreign_ids:
                _record("foreign_shot_dialogue_reference_dropped", f"scene={scene} ids={','.join(sorted(foreign_ids))}")
            missing_ids = set(ids) - seen
            if missing_ids:
                _record("omitted_source_dialogue_restored", f"scene={scene} ids={','.join(sorted(missing_ids))}")
            final_assignments = {
                did: slot for slot, slot_ids in enumerate(assigned) for did in slot_ids
            }
            if len(ids) > 1 and final_assignments != current_assignments:
                _record("source_dialogue_rebalanced", f"scene={scene} lines={len(ids)} shots={len(scene_shots)} exactly_once=true")
        return out

    def _expand_shot_batch_dialogue_references(
        self,
        shots: list[dict],
        source_dialogue_index: dict[str, dict],
    ) -> list[dict]:
        """Restore compact dialogue-ID references to exact source text and speakers.

        One source ID may be assigned to at most one shot in its scene. Legacy
        speaker/text events are retained only for backwards compatibility and are
        still subjected to the normal source-anchor reconciliation pipeline.
        """
        # Rebalance eligible in-person lines before expanding IDs to source text.
        # This is deterministic, scene-local, preserves source order and never calls a model.
        shots = self._h3_balance_scene_dialogue(shots, source_dialogue_index)
        expanded_shots: list[dict] = []
        used_ids: set[str] = set()
        for raw_shot in shots or []:
            if not isinstance(raw_shot, dict):
                continue
            shot = dict(raw_shot)
            raw_events = shot.get("dialogue_events", [])
            if not isinstance(raw_events, list):
                raw_events = []
            expanded_events = []
            for raw_event in raw_events:
                if not isinstance(raw_event, dict):
                    continue
                dialogue_id = str(raw_event.get("source_dialogue_id", "") or "").strip()
                if not dialogue_id:
                    # Backwards compatibility with older cached/nonconforming responses;
                    # the later source-anchor reconciler remains authoritative.
                    if str(raw_event.get("speaker", "") or "").strip() and str(raw_event.get("text", "") or "").strip():
                        expanded_events.append(dict(raw_event))
                    continue
                source = source_dialogue_index.get(dialogue_id)
                if source is None:
                    self._record_recovery(
                        "unknown_shot_dialogue_reference",
                        f"shot={shot.get('shot_id', '')!r} id={dialogue_id!r}; source-scene whitelist enforced",
                    )
                    continue
                if dialogue_id in used_ids:
                    self._record_recovery(
                        "duplicate_shot_dialogue_reference",
                        f"shot={shot.get('shot_id', '')!r} id={dialogue_id!r}; repeated reference dropped",
                    )
                    continue
                used_ids.add(dialogue_id)
                expanded_events.append({
                    **({"speaker_id": str(source.get("speaker_id", "") or "").strip()} if str(source.get("speaker_id", "") or "").strip() else {}),
                    "speaker": str(source["speaker"]),
                    "text": str(source["text"]),
                    "delivery": str(source.get("delivery", "in_person") or "in_person"),
                    "continues_from_previous_shot": False,
                    "continues_to_next_shot": False,
                })
            shot["dialogue_events"] = expanded_events
            expanded_shots.append(shot)
        return expanded_shots
