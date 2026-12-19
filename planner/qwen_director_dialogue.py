from __future__ import annotations
from planner.config import AI_STORY_MODE
from planner.text_ops import (
    ascii_letter_count, collapse_ws, count_paragraph_separators, dialogue_key,
    find_quote_spans, find_screenplay_label_spans, scene_id_from_shot_id,
    split_paragraphs, trailing_dialogue_number, word_count,
)

import io
import json
from contextlib import redirect_stdout
from copy import deepcopy

from planner.entity_resolver import EntityResolver
from pipeline.dialogue_timeline import DialogueTimeline


class ShotDialogueAssignmentError(RuntimeError):
    """Raised when Qwen's dialogue-to-shot assignment is incomplete or invalid."""

    def __init__(self, message: str, *, scene_id: str = "", issues: list[dict] | None = None):
        super().__init__(message)
        self.scene_id = str(scene_id or "")
        self.issues = list(issues or [])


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
        source_dialogue_by_scene: dict[str, list[dict]] | None = None,
    ) -> None:
        """Validate Qwen's dialogue-to-shot assignments against H3 timing.

        Python never silently redistributes or splits dialogue events between
        shots. If Qwen's assignment cannot fit the H3 timing contract, one bounded
        Qwen assignment-repair request is issued for that scene; if it still does
        not fit, the run fails closed.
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
            for scene in (scenes or [])
            if isinstance(scene, dict) and str(scene.get("scene_id", "") or "").strip()
        }
        mode = str(getattr(self, "_story_mode", "") or AI_STORY_MODE)
        for scene_id, scene_shots in shots_by_scene.items():
            for item in scene_shots:
                self._refresh_dialogue_summary(item)
            fits, detail = self._dialogue_scene_fits_h3(scene_shots, characters)
            if fits:
                continue
            source_entries = (source_dialogue_by_scene or {}).get(scene_id)
            if not source_entries:
                raise RuntimeError(
                    "Director dialogue timing failed closed without a Qwen dialogue assignment repair source: "
                    f"scene={scene_id} detail={detail}"
                )
            if isinstance(source_entries, dict):
                source_entries = [
                    {"dialogue_id": did, **dict(entry)}
                    for did, entry in source_entries.items() if isinstance(entry, dict)
                ]
            if not source_entries:
                raise RuntimeError(
                    f"Director dialogue timing failed closed for scene {scene_id}: no source dialogue entries."
                )
            self._record_recovery(
                "dialogue_assignment_repair_requested",
                f"scene={scene_id} reason={detail[:240]}",
            )
            repaired_raw = self._repair_scene_dialogue_assignments(
                mode=mode,
                scene=scene_lookup.get(scene_id, {"scene_id": scene_id}),
                shots=scene_shots,
                source_entries=source_entries,
                reason=detail,
            )
            local_index = {
                str(entry.get("dialogue_id", "") or "").strip(): {
                    "speaker": str(entry.get("speaker", "") or "").strip(),
                    "speaker_id": str(entry.get("speaker_id", "") or "").strip(),
                    "text": str(entry.get("text", "") or "").strip(),
                    "delivery": str(entry.get("delivery", "in_person") or "in_person").strip(),
                }
                for entry in source_entries
                if isinstance(entry, dict)
            }
            expanded = self._expand_shot_batch_dialogue_references(repaired_raw, local_index)
            by_id = {
                str(shot.get("shot_id", "") or "").strip(): shot
                for shot in expanded if isinstance(shot, dict)
            }
            for item in scene_shots:
                replacement = by_id.get(str(item.get("shot_id", "") or "").strip())
                if replacement is None:
                    raise RuntimeError(f"Dialogue assignment repair omitted shot {item.get('shot_id')!r}.")
                item["dialogue_events"] = list(replacement.get("dialogue_events", []) or [])
                self._refresh_dialogue_summary(item)
            self._normalize_dialogue_continuations(
                [scene_lookup.get(scene_id, {"scene_id": scene_id})],
                scene_shots,
                characters,
            )
            for item in scene_shots:
                self._refresh_dialogue_summary(item)
            fits_after, detail_after = self._dialogue_scene_fits_h3(scene_shots, characters)
            if not fits_after:
                raise RuntimeError(
                    "Director dialogue assignment repair could not satisfy the H3 timing contract; "
                    f"scene={scene_id} detail={detail_after}"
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
        cleaned = collapse_ws(str(value or "").strip().strip('"“”‘’'))
        if keep_case:
            # Display/source text must preserve the user's exact apostrophe, dash and
            # punctuation choices; only the comparison key is normalized elsewhere.
            return cleaned
        return cleaned.replace("’", "'").replace("‘", "'").replace("—", "-").replace("–", "-").lower()

    @staticmethod
    def _dialogue_anchor_key(value: str) -> str:
        """Canonical comparison key; source text is preserved separately."""
        text = str(value or "").replace("’", "'").replace("‘", "'").replace("…", "...").casefold()
        return dialogue_key(text)

    @staticmethod
    def _story_has_explicit_dialogue_surface(story: str) -> bool:
        """Advisory structural check for quoted/label syntax only.

        Qwen's extraction owns speech-vs-writing and speaker-attribution semantics.
        Python does not detect speech verbs or infer attribution.
        """
        text = str(story or "")
        if not text.strip():
            return False
        return bool(find_quote_spans(text) or find_screenplay_label_spans(text))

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

        inventory_spans: list[tuple[int, int, str]] = []
        for span in find_quote_spans(text):
            inventory_spans.append((span["full_start"], span["full_end"], span["content"].strip()))
        for span in find_screenplay_label_spans(text):
            inventory_spans.append((span["content_start"], span["content_end"], span["content"].strip()))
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
                    if key and cls._dialogue_anchor_key(span_text) == key:
                        return start, end, span_text
            try:
                quote_id = int(item.get("quote_id"))
            except (TypeError, ValueError):
                quote_id = None
            if quote_id is not None and 1 <= quote_id <= len(deduped_spans):
                start, end, value = deduped_spans[quote_id - 1]
                if key and cls._dialogue_anchor_key(value) == key:
                    return start, end, value
            matching_spans = [span for span in deduped_spans if cls._dialogue_anchor_key(span[2]) == key]
            if matching_spans:
                start, end, value = matching_spans[0]
                return start, end, value
            display = str(item.get("text", "") or "").strip()
            return None

        semantic_items = [item for item in (semantic_spoken_dialogue or []) if isinstance(item, dict)]
        if semantic_items:
            for item in semantic_items:
                speaker = str(item.get("speaker", "") or "").strip()
                display = str(item.get("text", "") or "").strip()
                speaker_id = str(item.get("speaker_id", "") or "").strip()
                if not speaker or not display or not speaker_id:
                    # Missing stable speaker IDs or unanchored text never become verified dialogue.
                    continue
                key = cls._dialogue_anchor_key(display)
                span = find_span(item, key)
                if span is None:
                    # Unverified semantic dialogue is rejected from production; it may not
                    # survive as an unanchored line after source verification.
                    continue
                start, end, source_display = span
                canonical_speaker = canonicalize_speaker(speaker)
                delivery = str(item.get("delivery", "in_person") or "in_person").strip() or "in_person"
                segments.append({
                    "text": key or cls._dialogue_anchor_key(source_display),
                    "display": source_display,
                    "source_speakers": {canonical_speaker},
                    "speaker_id": speaker_id,
                    "start": start,
                    "end": end,
                    "semantic": True,
                    "delivery": delivery,
                    "quote_id": item.get("quote_id"),
                })
            segments.sort(key=lambda item: (item.get("start", -1) < 0, item.get("start", 0), item.get("end", 0)))
            return segments

        # Without Qwen semantic dialogue, no Python label-pattern extractor creates
        # speaker-name-only verified dialogue.
        return []

    def _normalize_dialogue_speakers(
        self,
        story: str,
        scenes: list[dict],
        shots: list[dict],
        characters: list[dict],
    ) -> None:
        """Validate stable speaker references and canonicalize display names only.

        Qwen owns dialogue-to-shot assignments and speaker identities. Python never
        moves dialogue between shots, never restores omitted lines into a shot, and
        never synthesizes a speaker_id from a display name.
        """
        roster_by_id = {
            EntityResolver.normalize(item.get("character_id")): item
            for item in (characters or [])
            if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
        }
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            shot_id = str(shot.get("shot_id", "") or "").strip()
            repaired_events: list[dict] = []
            for event in (shot.get("dialogue_events", []) or []):
                if not isinstance(event, dict):
                    continue
                speaker = str(event.get("speaker", "") or "").strip()
                text = str(event.get("text", "") or "").strip()
                if not speaker or not text:
                    continue
                speaker_id = str(event.get("speaker_id", "") or "").strip()
                if not speaker_id:
                    raise RuntimeError(
                        f"Shot {shot_id} dialogue event is missing its stable Qwen speaker_id."
                    )
                roster_item = roster_by_id.get(EntityResolver.normalize(speaker_id))
                if isinstance(roster_item, dict):
                    canonical = str(roster_item.get("name", "") or "").strip() or speaker
                    # If the display surface names another CAST identity, fail closed.
                    resolved_display = EntityResolver.resolve_character_item(speaker, characters)
                    if isinstance(resolved_display, dict):
                        resolved_id = str(resolved_display.get("character_id", "") or "").strip()
                        if resolved_id != speaker_id:
                            raise RuntimeError(
                                f"Shot {shot_id} speaker {speaker!r} conflicts with stable speaker_id {speaker_id!r}."
                            )
                    repaired = dict(event)
                    repaired["speaker_id"] = speaker_id
                    repaired["speaker"] = canonical
                else:
                    # Non-CAST/remote/system identity: keep Qwen's stable speaker_id and
                    # exact display spelling; never convert display name into an ID.
                    repaired = dict(event)
                    repaired["speaker_id"] = speaker_id
                    repaired["speaker"] = speaker
                repaired["text"] = text
                repaired.setdefault("continues_from_previous_shot", False)
                repaired.setdefault("continues_to_next_shot", False)
                repaired_events.append(repaired)
            shot["dialogue_events"] = repaired_events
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
                speaker_id = str(event.get("speaker_id", "") or "").strip()
                if not speaker or not text:
                    raise RuntimeError(f"Shot {shot_id} contains an empty dialogue speaker/text.")
                if not speaker_id:
                    raise RuntimeError(f"Shot {shot_id} dialogue event is missing stable speaker_id.")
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
                    speaker_id = str(entry.get("speaker_id", "") or "").strip()
                    if not speaker_id:
                        raise ValueError(
                            f"Source dialogue {dialogue_id!r} is missing its stable Qwen speaker_id."
                        )
                    local[dialogue_id] = {
                        "speaker": speaker,
                        "speaker_id": speaker_id,
                        "text": text,
                        "delivery": delivery or "in_person",
                    }
                    seen_ids.add(dialogue_id)
            result[scene_id] = local
        return result

    def _h3_balance_scene_dialogue(self, shots, source_dialogue_index):
        """Validate and preserve Qwen's dialogue-to-shot assignments unchanged.

        No scoring, redistribution, omission repair, or split is performed here.
        Invalid assignments raise ShotDialogueAssignmentError for bounded Qwen repair.
        """
        out = [dict(s) if isinstance(s, dict) else s for s in (shots or [])]
        if not isinstance(source_dialogue_index, dict) or not source_dialogue_index:
            return out
        scene_ids = []
        for shot in out:
            if not isinstance(shot, dict):
                continue
            scene = str(shot.get("scene_id", "") or "").strip() or scene_id_from_shot_id(shot.get("shot_id", ""))
            if scene and scene not in scene_ids:
                scene_ids.append(scene)
        scene_id = scene_ids[0] if len(scene_ids) == 1 else ""
        issues: list[dict] = []
        seen: set[str] = set()
        for shot in out:
            if not isinstance(shot, dict):
                continue
            for event in (shot.get("dialogue_events", []) or []):
                if not isinstance(event, dict):
                    continue
                dialogue_id = str(event.get("source_dialogue_id", "") or "").strip()
                if not dialogue_id:
                    continue
                if dialogue_id not in source_dialogue_index:
                    issues.append({"reason": "unknown_dialogue_id", "dialogue_id": dialogue_id})
                    continue
                if dialogue_id in seen:
                    issues.append({"reason": "duplicate_dialogue_id", "dialogue_id": dialogue_id})
                    continue
                seen.add(dialogue_id)
        missing = sorted(set(source_dialogue_index) - seen)
        for dialogue_id in missing:
            issues.append({"reason": "missing_dialogue_id", "dialogue_id": dialogue_id})
        if issues:
            raise ShotDialogueAssignmentError(
                f"Qwen dialogue-to-shot assignment is invalid for scene {scene_id or 'unknown'}: {issues!r}",
                scene_id=scene_id, issues=issues,
            )
        return out

    def _expand_shot_batch_dialogue_references(
        self,
        shots: list[dict],
        source_dialogue_index: dict[str, dict],
    ) -> list[dict]:
        """Restore Qwen's exact dialogue-ID references without reassigning shots."""
        working = [dict(item) if isinstance(item, dict) else item for item in (shots or [])]
        for raw_shot in working:
            if not isinstance(raw_shot, dict):
                continue
            events = raw_shot.get("dialogue_events")
            if not isinstance(events, list):
                continue
            kept = []
            for event in events:
                if not isinstance(event, dict):
                    continue
                if not str(event.get("source_dialogue_id", "") or "").strip():
                    if str(event.get("speaker", "") or "").strip() or str(event.get("text", "") or "").strip():
                        self._record_recovery(
                            "unanchored_shot_dialogue_rejected",
                            f"shot={raw_shot.get('shot_id', '')!r}; dialogue event without source_dialogue_id rejected",
                        )
                    continue
                kept.append(event)
            raw_shot["dialogue_events"] = kept
        working = self._h3_balance_scene_dialogue(working, source_dialogue_index)
        expanded_shots: list[dict] = []
        used_ids: set[str] = set()
        for raw_shot in working:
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
                    self._record_recovery(
                        "unanchored_shot_dialogue_rejected",
                        f"shot={shot.get('shot_id', '')!r}; dialogue event without source_dialogue_id rejected",
                    )
                    continue
                source = source_dialogue_index.get(dialogue_id)
                if source is None:
                    raise ShotDialogueAssignmentError(
                        f"Shot {shot.get('shot_id')!r} references unknown dialogue ID {dialogue_id!r}.",
                        issues=[{"reason": "unknown_dialogue_id", "dialogue_id": dialogue_id}],
                    )
                if dialogue_id in used_ids:
                    raise ShotDialogueAssignmentError(
                        f"Dialogue ID {dialogue_id!r} was assigned more than once.",
                        issues=[{"reason": "duplicate_dialogue_id", "dialogue_id": dialogue_id}],
                    )
                speaker_id = str(source.get("speaker_id", "") or "").strip()
                if not speaker_id:
                    raise RuntimeError(
                        f"Source dialogue {dialogue_id!r} is missing its stable Qwen speaker_id."
                    )
                used_ids.add(dialogue_id)
                expanded_events.append({
                    "source_dialogue_id": dialogue_id,
                    "speaker_id": speaker_id,
                    "speaker": str(source["speaker"]),
                    "text": str(source["text"]),
                    "delivery": str(source.get("delivery", "in_person") or "in_person"),
                    "continues_from_previous_shot": False,
                    "continues_to_next_shot": False,
                })
            shot["dialogue_events"] = expanded_events
            expanded_shots.append(shot)
        if set(source_dialogue_index) - used_ids:
            missing_ids = sorted(set(source_dialogue_index) - used_ids)
            scene_id = ""
            for shot in expanded_shots:
                if isinstance(shot, dict):
                    scene_id = str(shot.get("scene_id", "") or "").strip() or scene_id_from_shot_id(shot.get("shot_id", ""))
                    if scene_id:
                        break
            raise ShotDialogueAssignmentError(
                f"Dialogue IDs were omitted from shot assignments: {missing_ids}",
                scene_id=scene_id,
                issues=[{"reason": "missing_dialogue_id", "dialogue_id": did} for did in missing_ids],
            )
        return expanded_shots

    def _repair_scene_dialogue_assignments(
        self,
        *,
        mode: str,
        scene: dict,
        shots: list[dict],
        source_entries: list[dict],
        reason: str,
    ) -> list[dict]:
        """One bounded Qwen correction request for a scene's dialogue assignments."""
        scene_id = str(scene.get("scene_id", "") or "").strip()
        clean_entries = []
        for entry in source_entries or []:
            if not isinstance(entry, dict):
                continue
            dialogue_id = str(entry.get("dialogue_id", "") or entry.get("source_dialogue_id", "") or "").strip()
            speaker = str(entry.get("speaker", "") or "").strip()
            speaker_id = str(entry.get("speaker_id", "") or "").strip()
            text = str(entry.get("text", "") or "").strip()
            if not dialogue_id or not speaker or not speaker_id or not text:
                raise RuntimeError("Dialogue assignment repair requires complete source dialogue IDs, speaker IDs, and text.")
            clean_entries.append({
                "dialogue_id": dialogue_id,
                "speaker_id": speaker_id,
                "speaker": speaker,
                "text": text,
                "delivery": str(entry.get("delivery", "in_person") or "in_person").strip(),
            })
        if not clean_entries:
            return [dict(item) for item in shots]
        shot_ids = [str(item.get("shot_id", "") or "").strip() for item in shots if isinstance(item, dict)]
        if not shot_ids or len(shot_ids) != len(shots):
            raise RuntimeError("Dialogue assignment repair requires canonical shot IDs.")
        shot_numbers = list(range(1, len(shot_ids) + 1))
        dialogue_ids = [entry["dialogue_id"] for entry in clean_entries]
        schema = {
            "type": "object",
            "properties": {
                "dialogue_assignments": {
                    "type": "object",
                    "properties": {
                        dialogue_id: {"type": "integer", "enum": shot_numbers}
                        for dialogue_id in dialogue_ids
                    },
                    "required": dialogue_ids,
                    "additionalProperties": False,
                },
            },
            "required": ["dialogue_assignments"],
            "additionalProperties": False,
        }
        payload = {
            "scene_id": scene_id,
            "reason": reason,
            "rules": [
                "Assign every source dialogue_id to exactly one shot_number.",
                "Preserve every supplied dialogue_id exactly once; never omit, duplicate, or invent IDs.",
                "Respect H3 shot timing and keep dialogue in its assigned shot; an audible speaker need not be visible.",
            ],
            "shots": [
                {
                    "shot_number": number,
                    "shot_id": shot_ids[number - 1],
                    "character_ids": list(shots[number - 1].get("character_ids", []) or []),
                    "action": str(shots[number - 1].get("action", "") or "")[:260],
                    "visual_prompt": str(shots[number - 1].get("visual_prompt", "") or "")[:260],
                    "duration_seconds": shots[number - 1].get("duration_seconds", 5.2),
                }
                for number in shot_numbers
            ],
            "source_dialogue": clean_entries,
        }
        result = self._chat_json(
            "Repair dialogue-to-shot assignments for MiniMax H3. Return JSON only. Preserve every dialogue ID exactly once; do not reassign visibility or invent speakers.",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            minimum_completion=120,
            temperature=0.10,
            top_p=0.70,
            call_name=f"dialogue_assignment_repair:{scene_id}",
            max_completion=600,
            json_mode=True,
            disable_thinking=True,
            response_schema={"type": "json_schema", "json_schema": {"name": "dialogue_assignment_repair", "strict": True, "schema": schema}},
            seed=self._stage_seed(mode, "dialogue_assignment_repair"),
        )
        assignments = result.get("dialogue_assignments") if isinstance(result, dict) else None
        if not isinstance(assignments, dict) or set(assignments) != set(dialogue_ids):
            raise RuntimeError("Qwen dialogue assignment repair returned an incomplete or unexpected ID set.")
        by_shot: dict[int, list[str]] = {number: [] for number in shot_numbers}
        for dialogue_id in dialogue_ids:
            value = assignments.get(dialogue_id)
            if isinstance(value, bool):
                raise RuntimeError(f"Qwen dialogue assignment repair returned invalid shot number for {dialogue_id!r}.")
            try:
                shot_number = int(value)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Qwen dialogue assignment repair returned invalid shot number for {dialogue_id!r}.") from exc
            if shot_number not in by_shot:
                raise RuntimeError(f"Qwen dialogue assignment repair returned out-of-range shot number {shot_number!r}.")
            by_shot[shot_number].append(dialogue_id)
        repaired = []
        for index, shot in enumerate(shots, start=1):
            revised = dict(shot)
            revised["dialogue_events"] = [
                {"source_dialogue_id": dialogue_id}
                for dialogue_id in by_shot[index]
            ]
            repaired.append(revised)
        return repaired
