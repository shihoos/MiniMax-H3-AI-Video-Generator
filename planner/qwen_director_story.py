from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from planner.config import AI_STORY_MODE, STORY_PLAN_BEAT_MIN_WORDS, DIRECTOR_STORY_MAX_TOKENS, DIRECTOR_STORY_PLAN_MAX_TOKENS, DIRECTOR_STORY_PLAN_THINKING_BUDGET, DIRECTOR_STORY_SCENES, DIRECTOR_STORY_THINKING_TEMPERATURE, DIRECTOR_STORY_THINKING_TOP_P, DIRECTOR_STORY_WRITER_MAX_TOKENS, DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS, EXPAND_USER_STORY_MODE, STORY_ACCEPT_MIN_WORDS, STORY_ARCHITECT_REVISION_RETRIES, STORY_AUTHOR_REVISION_RETRIES, STORY_SCENE_HARD_FLOOR_WORDS, STORY_TARGET_WORDS, STORY_WORDS_PER_SCENE, STORY_WRITER_WORDS_PER_SCENE
from planner.entity_resolver import EntityResolver
from planner.story_blueprint_schema import PLOT_FIELD_LABELS, blueprint_response_format, parse_blueprint_json
from planner.story_contracts import CONTRACTS_REVISION, StoryPlan, _fields_and_beats, audit_story_against_blueprint, build_plan, parse_cast, parse_scene_state, split_contract_findings, structural_finding, advisory_finding, validate_blueprint_state_contract
from planner.story_semantic_audit import format_story_audit_feedback, story_audit_schema, story_audit_system_prompt, validate_entity_assessments, validate_story_audit_result


def _story_audit_required() -> bool:
    """H3_DIRECTOR_STORY_AUDIT_REQUIRED: unset, empty, 0, false, no or off keep the audit advisory; anything else makes it strict."""
    return str(os.environ.get("H3_DIRECTOR_STORY_AUDIT_REQUIRED", "") or "").strip().casefold() not in {"", "0", "false", "no", "off"}


class QwenDirectorStoryMixin:
    def _validate_story_output_contracts(
        self,
        mode: str,
        user_input: str,
        story: str,
        source_character_names: list[str] | None = None,
        *,
        strict: bool = True,
    ) -> str:
        """Validate the current story without rewriting its topology.

        Raw model output is authoritative. Each strict validation attempt checks the current
        completion without rewriting it. A hard rejection may trigger the one conditional
        Author revision in the outer generation wrapper; this validator itself makes no calls,
        repairs, or paragraph reshaping.
        Paragraph topology is validated after explicit scene markers are normalized.
        """
        working = self._normalize_story(story)
        errors: list[str] = []
        # Prevent a warning from one draft leaking into a later resume/checkpoint.
        self._last_story_contract_warnings = []

        try:
            self._validate_mode_output(mode, user_input, working)
        except RuntimeError as exc:
            errors.append(str(exc))

        if errors:
            detail = " | ".join(errors)
            if strict:
                self._last_story_quality_errors = list(dict.fromkeys(errors))
                self._last_story_contract_warnings = []
                raise RuntimeError(detail)
            # Non-strict callers retain a complete diagnostic record; no warning text
            # is emitted to notebook/telemetry stdout.
            self._last_story_contract_warnings = list(dict.fromkeys(errors))
        return working

    @staticmethod
    def _validate_generated_story_cast_size(mode: str, characters: list[dict]) -> None:
        """Validate that a cast exists without imposing a numeric cast-size quota."""
        if mode not in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
            return
        names = []
        seen = set()
        for item in characters or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "") or "").strip()
            key = EntityResolver.normalize(name)
            if name and key and key not in seen:
                names.append(name)
                seen.add(key)
        if not names:
            # Qwen owns cast membership, including an empty cast when the story has no characters.
            return

    def _validate_expand_story_cast(
        self,
        source_story: str,
        generated_story: str,
        source_character_names: list[str] | None = None,
    ) -> None:
        """Compatibility check: established source anchors must survive Expand.

        New character identity is intentionally NOT restricted here. Qwen semantic
        extraction owns the final cast; this helper only checks source-anchor continuity.
        """
        required = [
            str(name).strip()
            for name in (source_character_names or [])
            if str(name).strip()
        ]
        if not required:
            return
        planner = self._planner()
        missing = [
            name
            for name in required
            if planner.identity_presence(generated_story, name) == "absent"
        ]
        if missing:
            raise RuntimeError(
                "Expand Story omitted established source character(s): "
                + ", ".join(missing)
            )

    # ------------------------------------------------------------------
    # Story generation: bounded Architect + Author, with hard-gate-only revisions
    # ------------------------------------------------------------------
    def _trim_to_last_sentence(self, text: str) -> str:
        """Cut a draft back to its last complete sentence; return empty if none exists."""
        value = str(text or "").replace("\r\n", "\n").strip()
        matches = list(re.finditer(r"[.!?][\"'\u2019\u201d\u00bb)\]]*(?=\s|$)", value))
        if not matches:
            return ""
        value = value[: matches[-1].end()].strip()
        return value

    @staticmethod
    def _trim_repeated_terminal_sentence(story: str) -> tuple[str, bool]:
        """Remove only an exact duplicate of the final sentence in its final paragraph.

        This is a narrow deterministic safeguard for the observed duplicated ending. It
        performs no semantic rewrite, does not remove repeated phrases elsewhere, and
        never triggers a second model call. Ambiguous or quoted boundaries fail closed.
        """
        value = str(story or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", value) if part.strip()]
        if not paragraphs:
            return value, False
        paragraph = paragraphs[-1]

        # Split only at sentence punctuation outside balanced straight/curly quotes.
        closing_for = {"“": "”", "‘": "’"}
        quote_stack: list[str] = []
        spans: list[str] = []
        start = 0
        for index, char in enumerate(paragraph):
            if char in closing_for:
                quote_stack.append(closing_for[char])
                continue
            if char in {"\"", "'", "”", "’"}:
                if char == "'" and index > 0 and index + 1 < len(paragraph):
                    if paragraph[index - 1].isalnum() and paragraph[index + 1].isalnum():
                        continue
                if quote_stack and char == quote_stack[-1]:
                    quote_stack.pop()
                elif not quote_stack and char in {"\"", "'"}:
                    previous = paragraph[index - 1] if index else " "
                    following = paragraph[index + 1] if index + 1 < len(paragraph) else " "
                    if (previous.isspace() or previous in "([{—–:;") and not following.isspace():
                        quote_stack.append(char)
                continue
            if char not in ".!?" or quote_stack:
                continue
            if index + 1 < len(paragraph) and paragraph[index + 1].isspace():
                span = paragraph[start:index + 1].strip()
                if span:
                    spans.append(span)
                cursor = index + 1
                while cursor < len(paragraph) and paragraph[cursor].isspace():
                    cursor += 1
                start = cursor
        tail = paragraph[start:].strip()
        if tail:
            spans.append(tail)
        if len(spans) < 2:
            return value, False

        def normalized(sentence: str) -> str:
            # Ignore only whitespace and capitalization; punctuation/content must match.
            return re.sub(r"\s+", " ", sentence.strip()).casefold()

        final_key = normalized(spans[-1])
        if len(final_key.split()) < 5 or not any(normalized(item) == final_key for item in spans[:-1]):
            return value, False

        # Remove the final sentence from the final paragraph only; preserve every
        # other sentence and all other paragraphs verbatim.
        cut = paragraph.rfind(spans[-1])
        if cut < 0:
            return value, False
        updated_paragraph = paragraph[:cut].rstrip()
        if not updated_paragraph:
            return value, False
        paragraphs[-1] = updated_paragraph
        return "\n\n".join(paragraphs), True


    class _BlueprintRejected(RuntimeError):
        """A returned Architect plan failed a hard contract; retain the candidate for a targeted revision."""

        def __init__(self, message: str, blueprint: "StoryPlan | None" = None) -> None:
            super().__init__(message)
            self.blueprint = blueprint

    @staticmethod
    def _prepare_blueprint_json_data(raw: str):
        """Decode Architect JSON without Python-side semantic entity classification.

        Qwen's required entity_registry is the semantic source of truth. Older/replayed plans
        without it receive an empty registry; build_plan preserves every structured reference
        as unresolved rather than inferring a class from the name or deleting the entity.
        """
        data = parse_blueprint_json(raw)
        if data is None:
            return None
        if not isinstance(data.get("entity_registry"), list):
            data["entity_registry"] = []
            print(
                "[QWEN] entity_registry_missing=true; entity references will be preserved as unresolved; "
                "Python will not infer entity classes from names",
                flush=True,
            )
        return data

    @staticmethod
    def _build_plan(
        data: dict, total: int | None = None, diagnostic_sink=None,
    ) -> StoryPlan:
        """Build the canonical plan; verbose diagnostics are handed to a file sink, never printed inline."""
        dropped: list[str] = []
        event_diagnostics: list[str] = []
        try:
            plan = build_plan(
                data,
                int(total or DIRECTOR_STORY_SCENES),
                STORY_PLAN_BEAT_MIN_WORDS,
                dropped,
                event_diagnostics,
            )
        finally:
            if event_diagnostics and callable(diagnostic_sink):
                diagnostic_sink(list(event_diagnostics))
        if dropped:
            print(
                f"[QWEN] story_architecture cast_not_on_screen_removed_count={len(dropped)} "
                "details=story_run_diagnostics.json",
                flush=True,
            )
        return plan

    @staticmethod
    def _entity_diagnostic_counts(items: list[str]) -> dict[str, int]:
        counts = {
            "total": len(items), "evidence_unverified": 0,
            "classification_needs_review": 0, "unresolved_entities": 0,
            "unresolved_actors": 0, "other": 0,
        }
        review_entities = set()
        for item in items:
            text = str(item)
            if text.startswith(("ENTITY_EVIDENCE_UNVERIFIED:", "ENTITY_CLASSIFICATION_UNVERIFIED:")):
                counts["evidence_unverified"] += 1
            elif text.startswith((
                "ENTITY_CLASSIFICATION_NEEDS_REVIEW:", "ENTITY_CLASS_PRESENCE_CONFLICT:",
                "ENTITY_CLASS_CAST_CONFLICT:", "ENTITY_CLASS_EMBODIMENT_CONFLICT:",
                "ENTITY_CLASS_REVIEW_CONFLICT:",
            )):
                match = re.match(r"^[^:]+:\s*['\"](.+)['\"]\s+(?:is\b|registry=)", text)
                review_entities.add(match.group(1) if match else text)
            elif text.startswith(("ENTITY_EVENT_ENTITY_UNRESOLVED:", "ENTITY_REFERENCE_UNRESOLVED:")):
                counts["unresolved_entities"] += 1
            elif text.startswith("ENTITY_ACTOR_UNRESOLVED:"):
                counts["unresolved_actors"] += 1
            else:
                counts["other"] += 1
        counts["classification_needs_review"] = len(review_entities)
        return counts

    def _record_entity_reference_diagnostics(self, stage: str, items: list[str]) -> None:
        """Persist full entity/reference diagnostics in the run trace; emit one compact stdout line."""
        clean_items = [str(item) for item in (items or []) if str(item).strip()]
        snapshot = {
            "stage": str(stage or "architect"),
            "count": len(clean_items),
            "counts": self._entity_diagnostic_counts(clean_items),
            "items": clean_items,
        }
        stages = list(getattr(self, "_entity_reference_diagnostic_stages", []) or [])
        stages = [item for item in stages if str(item.get("stage", "")) != snapshot["stage"]]
        stages.append(snapshot)
        self._entity_reference_diagnostic_stages = stages
        trace_dir = getattr(self, "_trace_dir", None)
        if trace_dir is None:
            root = Path(getattr(self, "project_root", None) or Path.cwd()) / "diagnostics" / "entity_reference"
            safe_run = re.sub(r"[^A-Za-z0-9_-]+", "_", str(getattr(self, "_story_run_id", "run_unknown")))
            trace_dir = root / (safe_run or "run_unknown")
        trace_dir = Path(trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
        aggregate = {
            "schema": 1,
            "run_id": str(getattr(self, "_story_run_id", "") or "run_unknown"),
            "mode": str(getattr(self, "_story_mode", "") or "unknown"),
            "stages": stages,
            "summary": {
                key: sum(int(item.get("counts", {}).get(key, 0) or 0) for item in stages)
                for key in ("total", "evidence_unverified", "classification_needs_review", "unresolved_entities", "unresolved_actors", "other")
            },
        }
        json_path = trace_dir / "entity_reference_diagnostics.json"
        text_path = trace_dir / "entity_reference_diagnostics.txt"
        text_lines = [
            "ENTITY / REFERENCE DIAGNOSTICS",
            f"run_id: {aggregate['run_id']}", f"mode: {aggregate['mode']}",
            "summary: " + json.dumps(aggregate["summary"], sort_keys=True),
        ]
        for item in stages:
            text_lines.extend(["", f"[STAGE {item['stage']} — {item['count']} items]"])
            text_lines.extend(f"- {value}" for value in item["items"])
        for path, payload in ((json_path, json.dumps(aggregate, indent=2, ensure_ascii=False)), (text_path, "\n".join(text_lines) + "\n")):
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
        self._last_entity_reference_diagnostic_paths = {"json": str(json_path), "text": str(text_path)}
        counts = snapshot["counts"]
        print(
            f"[QWEN] entity_diagnostics stage={snapshot['stage']} items={counts['total']} "
            f"unverified_evidence={counts['evidence_unverified']} needs_review={counts['classification_needs_review']} "
            f"unresolved_entities={counts['unresolved_entities']} unresolved_actors={counts['unresolved_actors']} "
            "details=entity_reference_diagnostics.txt",
            flush=True,
        )

    def _build_plan_for_run(self, data: dict, total: int | None = None, *, stage: str = "architect") -> StoryPlan:
        return self._build_plan(
            data, total,
            diagnostic_sink=lambda items: self._record_entity_reference_diagnostics(stage, items),
        )

    @staticmethod
    def _plan_from_raw(raw: str) -> StoryPlan:
        data = QwenDirectorStoryMixin._prepare_blueprint_json_data(raw)
        if data is None:
            preview = " / ".join(str(raw or "").strip().splitlines()[:3])[:360]
            raise RuntimeError(f"Story Architect did not return the required JSON plan. Output started with: {preview!r}")
        return QwenDirectorStoryMixin._build_plan(data)

    @staticmethod
    def _revision_feedback(problems: list[str], subject: str, *, previous_plan_context: str = "") -> str:
        """A compact revision note: the findings to fix, then the output rule."""
        cleaned: list[str] = []
        for item in problems:
            value = re.sub(r"\s+", " ", str(item or "")).strip()
            value = re.sub(r"^(?:AI|Expand) Story generation failed validation:\s*", "", value)
            for part in re.split(r"\s+\|\s+", value):
                if part and part not in cleaned:
                    cleaned.append(part[:240])
        if not cleaned:
            return ""
        feedback = f"\n\nREVISION: the previous {subject} failed these checks:\n" + "\n".join(f"- {item}" for item in cleaned[:10])
        if previous_plan_context:
            feedback += "\n\n" + previous_plan_context
            feedback += (
                "\nREVISION OUTPUT RULE: return the complete required JSON object, but copy the locked CAST and all "
                "unaffected values exactly. Change only the named fields in the affected scenes. Do not change a "
                "character's kind/role/identity, do not delete a cast member, do not renumber/reorder scenes, and do "
                "not move the climax earlier."
            )
        feedback += f"\nReturn the complete revised {subject} in the required JSON schema only."
        return feedback

    _PATCH_SCENE_FIELDS = ("purpose", "event", "exit_location", "on_screen_present", "exit_present", "next_cause")



    def _generate_story_blueprint(
        self,
        mode: str,
        user_input: str,
        *,
        source_character_names: list[str] | None = None,
    ) -> str:
        """One primary Architect pass; at most one structured patch after a returned plan fails a hard gate."""
        self._architect_needs_review = []
        self._author_needs_review = []
        for attempt in range(int(STORY_ARCHITECT_REVISION_RETRIES) + 1):
            try:
                return self._generate_story_blueprint_attempt(
                    mode, user_input, source_character_names=source_character_names,
                )
            except self._BlueprintRejected as rejection:
                base_data = getattr(self, "_last_blueprint_data", None)
                if attempt >= int(STORY_ARCHITECT_REVISION_RETRIES) or not isinstance(base_data, dict):
                    raise
                problems = list(getattr(self, "_last_story_quality_errors", None) or []) or [str(rejection)]
                if isinstance(getattr(self, "_qwen_telemetry", None), dict):
                    self._qwen_telemetry["architect_revision_cycles"] = int(
                        self._qwen_telemetry.get("architect_revision_cycles", 0) or 0
                    ) + 1
                affected = self._patch_affected_scenes(problems, base_data)
                plot_fields = self._patch_affected_plot_fields(problems)
                has_map = any("SETUP_PAYOFF_MAP" in str(p) for p in problems)
                revision_mode = "_and_".join(
                    part for part in (
                        "scene" if affected else "", "field" if plot_fields else "",
                    ) if part
                ) or "map"
                print(
                    f"[QWEN] story_architecture revision={attempt + 1}/{int(STORY_ARCHITECT_REVISION_RETRIES)} "
                    f"reason_count={len(problems)} mode={revision_mode}{'_map' if has_map and revision_mode != 'map' else ''}_patch "
                    f"scenes={affected} fields={plot_fields}",
                    flush=True,
                )
                return self._patch_story_blueprint(
                    mode, user_input, base_data, problems,
                    source_character_names=source_character_names,
                )
        raise RuntimeError("Story Architect produced no plan.")  # unreachable; keeps the type checker honest

    def _generate_story_blueprint_attempt(
        self,
        mode: str,
        user_input: str,
        *,
        source_character_names: list[str] | None = None,
    ) -> str:
        """Create one compact 12-scene plan with a hard Qwen reasoning-token budget."""
        from planner.qwen_director_runtime import StoryTruncated

        call_name = (
            "ai_story_architecture_pass"
            if mode == AI_STORY_MODE
            else "expand_story_architecture_pass"
        )
        try:
            (Path(getattr(self, "project_root", None) or Path.cwd()) / "story_architect_last_failure.txt").unlink(missing_ok=True)
        except OSError:
            pass
        structured = True  # the plan is canonical JSON; there is no free-text fallback
        system_prompt = self._story_blueprint_system(mode, structured=structured)
        user_prompt = self._story_blueprint_user(
            mode,
            user_input,
            source_character_names=source_character_names,
        )
        self._emit_progress("Architect", "initial 12-scene blueprint")
        print(
            f"[QWEN] story_architecture=bounded thinking_budget={DIRECTOR_STORY_PLAN_THINKING_BUDGET} "
            f"max_tokens={DIRECTOR_STORY_PLAN_MAX_TOKENS} "
            f"scenes={DIRECTOR_STORY_SCENES} output={'json_schema' if structured else 'text'} "
            f"revise_on_rejection={bool(STORY_ARCHITECT_REVISION_RETRIES)}",
            flush=True,
        )
        try:
            raw = self._chat_text(
                system_prompt,
                user_prompt,
                minimum_completion=400,
                temperature=float(DIRECTOR_STORY_THINKING_TEMPERATURE),
                top_p=float(DIRECTOR_STORY_THINKING_TOP_P),
                call_name=call_name,
                max_completion=min(
                    int(DIRECTOR_STORY_PLAN_MAX_TOKENS),
                    int(DIRECTOR_STORY_MAX_TOKENS),
                ),
                seed=self._stage_seed(mode, "architect"),
                creative=False,
                thinking_token_budget=int(DIRECTOR_STORY_PLAN_THINKING_BUDGET),
                response_format=blueprint_response_format(DIRECTOR_STORY_SCENES) if structured else None,
            )
        except StoryTruncated as exc:
            # Accept a complete 12-beat plan salvaged from a capped response; never
            # make another planning request. Incomplete plans fail explicitly.
            raw = str(exc.partial or "")
            try:
                blueprint = self._plan_from_raw(raw)
                self._validate_story_blueprint_contract(
                    mode,
                    blueprint,
                    user_input,
                    source_character_names=source_character_names,
                )
                return blueprint
            except RuntimeError as plan_error:
                reason = (
                    f"{call_name} hit its token ceiling and the partial output was not a complete "
                    f"{DIRECTOR_STORY_SCENES}-scene blueprint. This infrastructure/truncation failure "
                    f"is not eligible for a content revision. Underlying validation: {plan_error}"
                )
                self._last_story_quality_errors = [reason]
                try:
                    (Path(getattr(self, "project_root", None) or Path.cwd()) / "story_architect_last_failure.txt").write_text(
                        f"{reason}\n\n----- raw Architect output -----\n{raw}\n", encoding="utf-8"
                    )
                except OSError:
                    pass
                self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_validation", reason=reason)
                raise RuntimeError(reason) from plan_error
        blueprint: StoryPlan | None = None
        plan_data = self._prepare_blueprint_json_data(raw)
        self._last_blueprint_data = plan_data if structured else None
        try:
            if plan_data is None:
                blueprint = self._plan_from_raw(raw)  # raises the clear "no JSON plan" error
            else:
                blueprint = self._build_plan_for_run(plan_data, stage="architect_initial")
                declared = str(plan_data.get("protagonist") or "").strip()
                if declared and not blueprint.protagonist:
                    note = f"PROTAGONIST {declared!r} is not a CAST member; the continuity summary uses the first person present"
                    print(f"[DIRECTOR] needs_review {note}", flush=True)
                    self._architect_needs_review = list(dict.fromkeys([*getattr(self, "_architect_needs_review", []), note]))
            self._validate_story_blueprint_contract(
                mode,
                blueprint,
                user_input,
                source_character_names=source_character_names,
            )
        except RuntimeError as rejection:
            # Failure only: keep the exact Architect output and a complete trace report.
            # This also covers normalization errors that occur before the contract validator runs.
            if not getattr(self, "_last_story_quality_errors", None):
                self._last_story_quality_errors = [str(rejection)]
            try:
                (Path(getattr(self, "project_root", None) or Path.cwd()) / "story_architect_last_failure.txt").write_text(
                    f"{rejection}\n\n----- raw Architect output -----\n{raw}\n", encoding="utf-8"
                )
            except OSError:
                pass
            self._save_story_run_diagnostics(
                status="failed", stage="ai_story_architect_validation", reason=str(rejection),
            )
            raise self._BlueprintRejected(str(rejection), blueprint=blueprint) from rejection
        return blueprint

    def _stage_seed(self, mode: str, stage: str) -> int:
        """Deterministic per-stage sampling seed derived from the run root (Expand uses a fixed root)."""
        from planner.qwen_director_runtime import DIRECTOR_VLLM_SEED


        # Expand uses a fixed root seed, but every stage derives a distinct seed from it.
        run_seed = int(getattr(self, "_run_seed", None) or DIRECTOR_VLLM_SEED)
        digest = hashlib.sha256(f"{run_seed}:{mode}:{stage}".encode()).digest()
        seed = (int.from_bytes(digest[:4], "big") & 0x7FFFFFFF) or 1
        self._stage_seeds = {**getattr(self, "_stage_seeds", {}), stage: seed}
        return seed

    def _validate_story_blueprint_contract(
        self,
        mode: str,
        blueprint: StoryPlan,
        source_story: str,
        *,
        source_character_names: list[str] | None = None,
    ) -> None:
        """Fail before the long Author pass when the causal plan is incomplete or self-contradictory."""
        self._last_story_blueprint_warnings = []
        self._last_story_contract_warnings = []
        self._last_story_quality_errors = []
        self._last_story_quality_warnings = []
        self._last_story_cleanup_events = []
        self._last_story_word_counts = {}
        self._last_story_scene_word_counts = {}
        project_root = Path(getattr(self, "project_root", None) or Path.cwd())
        stale_artifacts = [project_root / "story_author_last_failed.txt"]
        trace_dir = getattr(self, "_trace_dir", None)
        if trace_dir is not None:
            stale_artifacts.append(Path(trace_dir) / "story_author_last_failed.txt")
        for stale_artifact in stale_artifacts:
            try:
                stale_artifact.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            (project_root / "story_architect_last_failure.txt").unlink(missing_ok=True)
        except OSError:
            pass
        fields, beats, cast_line = _fields_and_beats(blueprint)
        fields = {name: value for name, value in fields.items() if name in {label for label, _key in PLOT_FIELD_LABELS}}

        required = (
            "LOGLINE", "PROTAGONIST_GOAL", "OPPOSITION", "PRESSURE",
            "STORY_ENGINE", "REVERSAL", "CLIMAX_CHOICE", "RESOLUTION",
            "RELATIONSHIPS", "NAMED_ENTITIES", "KEY_OBJECTS",
        )
        errors: list[str] = []
        missing = [name for name in required if not fields.get(name)]
        if missing:
            errors.append(structural_finding(
                "missing plot architecture fields: " + ", ".join(missing),
                code="missing_plot_fields", fields=missing,
            ))
        if len(beats) != DIRECTOR_STORY_SCENES or set(beats) != set(range(1, DIRECTOR_STORY_SCENES + 1)):
            errors.append(structural_finding(
                f"expected exactly {DIRECTOR_STORY_SCENES} unique scene beats",
                code="scene_topology",
            ))
        else:
            normalized = [re.sub(r"[^a-z0-9]+", " ", beats[i].text.casefold()).strip() for i in range(1, DIRECTOR_STORY_SCENES + 1)]
            for index in range(1, len(normalized)):
                a, b = normalized[index - 1], normalized[index]
                if a and b and a == b:
                    errors.append(structural_finding(
                        f"scene {index + 1:02d} repeats the preceding scene beat",
                        code="duplicate_scene", scenes=(index + 1,),
                    ))
            event_texts = [parse_scene_state(beats[i]).get("EVENT", "") for i in range(1, DIRECTOR_STORY_SCENES + 1)]
            for index in range(1, len(event_texts)):
                normalize_event = lambda value: re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()
                left, right = normalize_event(event_texts[index - 1]), normalize_event(event_texts[index])
                if left and right and left == right:
                    message = f"scene {index + 1:02d} repeats the preceding scene beat"
                    if not any(str(item) == message for item in errors):
                        errors.append(structural_finding(
                            message, code="duplicate_scene", scenes=(index + 1,),
                        ))

        cast_names = self._blueprint_cast_names(blueprint)
        if mode == EXPAND_USER_STORY_MODE:
            known = set()
            for name in cast_names:
                known.add(EntityResolver.normalize(name))
                known.add(EntityResolver.normalize(EntityResolver.strip_honorific(name)))
            missing_sources = [
                name for name in (source_character_names or [])
                if EntityResolver.normalize(name) not in known
                and EntityResolver.normalize(EntityResolver.strip_honorific(name)) not in known
            ]
            if missing_sources:
                errors.append(structural_finding(
                    "Architect dropped source character(s): " + ", ".join(missing_sources),
                    code="dropped_source_character",
                ))
        errors.extend(validate_blueprint_state_contract(blueprint, DIRECTOR_STORY_SCENES))
        errors, soft_findings = split_contract_findings(errors)
        if soft_findings:
            self._last_story_blueprint_warnings = list(dict.fromkeys(soft_findings))
        if errors:
            self._last_story_quality_errors = list(dict.fromkeys(errors))
            reason = (
                f"Story Architect rejected before prose generation [contracts {CONTRACTS_REVISION}]: "
                + "; ".join(str(item) for item in self._last_story_quality_errors[:16])
                + "."
            )
            self._save_story_run_diagnostics(
                status="failed", stage="ai_story_architect_validation", reason=reason,
            )
            raise RuntimeError(reason)
        self._last_story_quality_errors = []
        self._save_story_run_diagnostics(status="passed", stage="ai_story_architect_validation")

    def _generate_story_once(
        self,
        mode: str,
        user_input: str,
        story_system: str,
        story_user: str,
        *,
        temperature: float,
        top_p: float,
        source_character_names: list[str],
        story_blueprint: StoryPlan | None = None,
    ) -> tuple[str, bool]:
        """Run one primary Author pass, with one conditional hard-gate revision and draft preservation."""
        self._last_story_raw_output = ""
        self._last_story_draft = ""
        self._last_story_quality_errors = []
        self._last_story_quality_warnings = []
        self._last_story_contract_warnings = []
        self._last_story_cleanup_events = []
        self._last_story_word_counts = {}
        self._last_story_scene_word_counts = {}
        for previous_failure in (
            Path(getattr(self, "project_root", Path.cwd())) / "story_author_last_failed.txt",
            (Path(getattr(self, "_trace_dir")) / "story_author_last_failed.txt") if getattr(self, "_trace_dir", None) else None,
            Path(getattr(self, "project_root", Path.cwd())) / "story_author_first_failed.txt",
        ):
            if previous_failure is not None:
                try:
                    previous_failure.unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            result = self._run_author_with_one_revision(
                mode,
                user_input,
                story_system,
                story_user,
                temperature=temperature,
                top_p=top_p,
                source_character_names=source_character_names,
                story_blueprint=story_blueprint,
            )
            self._save_story_run_diagnostics(
                status="passed", stage="ai_story_author_validation" if mode == AI_STORY_MODE else "expand_story_author_validation",
                word_count=len(re.findall(r"\b[\w'’-]+\b", result[0] or "")),
            )
            return result
        except Exception as exc:
            if not getattr(self, "_last_story_quality_errors", None):
                self._last_story_quality_errors = [str(exc)]
            raw_text = str(getattr(self, "_last_story_raw_output", "") or "")
            processed_text = str(getattr(self, "_last_story_draft", "") or "")
            if raw_text or processed_text:
                self._save_failed_story_draft(
                    raw_text,
                    raw_story=raw_text,
                    processed_story=processed_text,
                    reason=f"{type(exc).__name__}: {exc}",
                    word_count=len(re.findall(r"\b[\w'’-]+\b", processed_text or raw_text)),
                    stage="author_post_generation_rejection",
                )
            self._save_story_run_diagnostics(
                status="failed", stage="ai_story_author_validation" if mode == AI_STORY_MODE else "expand_story_author_validation",
                reason=f"{type(exc).__name__}: {exc}",
                word_count=len(re.findall(r"\b[\w'’-]+\b", processed_text or raw_text)),
            )
            raise

    def _is_structural_story_finding(self, finding) -> bool:
        if hasattr(finding, "hard"):
            code = str(getattr(finding, "code", "") or "")
            if code == "semantic_audit":
                return _story_audit_required()
            return bool(getattr(finding, "hard"))
        text = str(finding)
        if "SEMANTIC_AUDIT [" in text:
            return _story_audit_required()
        return True

    @staticmethod
    def _author_revision_eligible(problems) -> bool:
        for problem in problems:
            code = str(getattr(problem, "code", "") or "")
            if code in {"cast_continuity", "repeated_dialogue", "semantic_audit"}:
                return True
            text = str(problem)
            if (
                ("CAST continuity:" in text
                 and ("disappears from planned scenes" in text or "never appears in the story" in text))
                or "substantial dialogue is repeated across scenes" in text
                or "SEMANTIC_AUDIT [" in text
            ):
                return True
        return False

    def _run_author_with_one_revision(self, mode, user_input, story_system, story_user, **kwargs):
        """One primary Author pass; allow one revision only for the existing qualifying quality/continuity findings.

        Under-minimum word count by itself is a hard rejection, not a revision trigger. The first-pass prompt
        and ordinary completion budget are responsible for producing sufficient prose. Infrastructure failures (HTTP
        errors, a hit token ceiling, no draft at all) are never retried, because a revision would not change them.
        """
        from planner.qwen_director_runtime import StoryTruncated

        # Never let stale state from an earlier run turn an infrastructure/format failure into a content revision.
        self._last_story_draft = ""
        self._last_story_raw_output = ""
        self._last_story_quality_errors = []
        self._last_story_quality_warnings = []
        self._author_revision_spent = False
        self._author_needs_review = []
        try:
            return self._generate_story_once_impl(mode, user_input, story_system, story_user, **kwargs)
        except RuntimeError as first:
            draft = str(getattr(self, "_last_story_draft", "") or "").strip()
            problems = list(getattr(self, "_last_story_quality_errors", None) or []) or [str(first)]
            revision_eligible = self._author_revision_eligible(problems)
            if (
                int(STORY_AUTHOR_REVISION_RETRIES) < 1
                or not draft
                or not revision_eligible
                or isinstance(first, StoryTruncated)
                or "vLLM request failed" in str(first)
            ):
                raise
            self._save_failed_story_draft(
                str(getattr(self, "_last_story_raw_output", "") or draft),
                raw_story=str(getattr(self, "_last_story_raw_output", "") or draft),
                processed_story=draft,
                reason=f"first draft rejected, one revision follows: {first}",
                word_count=len(re.findall(r"\b[\w'’-]+\b", draft)),
                stage="author_first_draft_rejected",
            )
            # The revision's own rejection overwrites story_author_last_failed.txt; keep the first draft too.
            try:
                first_copy = Path(getattr(self, "project_root", Path.cwd())) / "story_author_last_failed.txt"
                if first_copy.exists():
                    shutil.copyfile(first_copy, first_copy.with_name("story_author_first_failed.txt"))
            except OSError:
                pass
            if isinstance(getattr(self, "_qwen_telemetry", None), dict):
                self._qwen_telemetry["author_revision_cycles"] = int(
                    self._qwen_telemetry.get("author_revision_cycles", 0) or 0
                ) + 1
            self._emit_progress("Author", "conditional quality revision 1/1")
            locked_prefix = ""
            revision_user = ""
            continuation = self._story_continuation_plan(draft, problems, base_user=story_user)
            if continuation:
                revision_user, locked_prefix = continuation
                print(
                    "[QWEN] story_author revision=1/1 mode=continue_second_half "
                    f"locked_scenes={DIRECTOR_STORY_SCENES // 2}; first half kept verbatim, no repair call",
                    flush=True,
                )
            else:
                revision_user = self._story_expansion_user(draft, base_user=story_user)
            if continuation:
                pass
            elif revision_user:
                # Rebuild from the validated Architect plan. Do not lock the revision to a defective draft's
                # duplicated/unfinished events; use the failed prose only to target thin or repeated scenes.
                print("[QWEN] story_author revision=1/1 mode=rebuild_from_validated_architecture", flush=True)
            elif (scene_plan := self._story_scene_patch_plan(draft, problems, base_user=story_user)):
                revision_user, patch_scenes = scene_plan
                kwargs = {**kwargs, "scene_patch": {"draft": draft, "scenes": patch_scenes}}
                print(
                    f"[QWEN] story_author revision=1/1 mode=rewrite_flagged_scenes scenes={patch_scenes}; "
                    "all other scenes kept verbatim, no repair call",
                    flush=True,
                )
            else:
                revision_user = story_user + self._revision_feedback(problems, "story")
                revision_user = revision_user.replace("Return the complete revised story in the required JSON schema only.", "")
                found = [int(m) for m in re.findall(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\]", draft)]
                if found and found != list(range(1, DIRECTOR_STORY_SCENES + 1)):
                    spent = len(re.findall(r"\b[\w'’-]+\b", draft)) // max(1, len(found))
                    per_scene = int(STORY_WORDS_PER_SCENE)
                    revision_user += (
                        f"\nPACING: the previous draft contained only {len(found)} complete scene markers and averaged "
                        f"about {spent} words per scene. Return all {DIRECTOR_STORY_SCENES} scenes at about "
                        f"{per_scene} words each, with a complete final resolution."
                    )
                prev_words = len(re.findall(r"\b[\w'’-]+\b", draft))
                revision_user += (
                    f"\nLENGTH GUARD: the previous draft had {prev_words} words. Fix ONLY the findings above; keep every "
                    f"other scene's events and detail, and do not shorten or summarize. The corrected story must again "
                    f"have all {DIRECTOR_STORY_SCENES} scenes at about {int(STORY_WORDS_PER_SCENE)} words each and at least "
                    f"{int(STORY_ACCEPT_MIN_WORDS) + 100} words in total. Do not mention any wife, husband, child, parent "
                    f"or other relative unless the Architect's RELATIONSHIPS field lists it, and do not let a character who "
                    f"has died act or speak after their death scene."
                )
                print(f"[QWEN] story_author revision=1/1 mode=rewrite reason_count={len(problems)}", flush=True)
            self._last_story_raw_output = ""
            self._last_story_draft = ""
            self._last_story_quality_errors = []
            self._last_story_quality_warnings = []
            self._author_needs_review = []
            self._last_story_scene_word_counts = {}
            if locked_prefix:
                kwargs = {**kwargs, "locked_prefix": locked_prefix}
            self._author_revision_spent = True
            return self._generate_story_once_impl(
                mode, user_input, story_system, revision_user, **kwargs,
            )

    @staticmethod
    def _splice_scene_patch(draft: str, model_text: str, scenes: list[int]) -> str:
        """Re-attach every approved scene of the first draft verbatim and take only the requested scenes from the model."""
        marker = re.compile(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\][ \t]*(?:\n|[ \t]+|$)")
        old = [re.sub(r"^\s*\[\[SCENE_\d{2}\]\]\s*", "", part.strip()) for part in re.split(r"\n\s*\n+", str(draft or "")) if part.strip()]
        wanted = sorted(set(int(n) for n in scenes))
        hits = list(marker.finditer(model_text))
        found = [int(m.group(1)) for m in hits]
        if len(old) != int(DIRECTOR_STORY_SCENES) or found != wanted:
            raise ValueError(
                f"Scene revision must contain exactly scene markers {wanted} (found {found}). "
                "The approved scenes were not changed and nothing was repaired locally."
            )
        new_text: dict[int, str] = {}
        for index, hit in enumerate(hits):
            end = hits[index + 1].start() if index + 1 < len(hits) else len(model_text)
            body = re.sub(r"\s*\n\s*", " ", model_text[hit.end():end].strip())
            if not body:
                raise ValueError(f"Scene revision returned an empty SCENE_{found[index]:02d}.")
            new_text[found[index]] = body
        return "\n\n".join(
            f"[[SCENE_{number:02d}]] {new_text.get(number, old[number - 1])}"
            for number in range(1, int(DIRECTOR_STORY_SCENES) + 1)
        )

    @staticmethod
    def _story_scene_patch_plan(draft: str, problems: list[str], *, base_user: str) -> tuple[str, list[int]] | None:
        """Plan an Author revision that rewrites only the scenes the hard gate named (one request, local splice).

        A full re-ask makes Qwen summarize: the last run shrank from 1,660 to 1,036 words and died on the 1,400 floor.
        Returns (revision_user, scene_numbers) or None when any finding cannot be tied to specific scenes.
        """
        if not base_user.strip():
            return None
        paragraphs = [
            re.sub(r"^\s*\[\[SCENE_\d{2}\]\]\s*", "", part.strip())
            for part in re.split(r"\n\s*\n+", str(draft or "")) if part.strip()
        ]
        total = int(DIRECTOR_STORY_SCENES)
        if len(paragraphs) != total:
            return None
        targets: set[int] = set()
        for problem in problems:
            text = str(problem)
            found = False
            semantic = re.search(r"SEMANTIC_AUDIT \[[A-Z_]+\] scene\s+0*(\d+)", text)
            if semantic:
                scope_match = re.search(r"Repair scope:\s*(scene|adjacent_scenes|whole_story)", text, re.I)
                scope = scope_match.group(1).casefold() if scope_match else "whole_story"
                if scope == "whole_story":
                    return None
                scene_number = int(semantic.group(1))
                if scope == "adjacent_scenes":
                    targets.update({scene_number - 1, scene_number, scene_number + 1})
                else:
                    targets.add(scene_number)
                found = True
            if found:
                continue
            for pattern in (
                r"Author (?:payoff|plant) in scene\s+0*(\d+)",
                r"^Scene\s+0*(\d+)\s+does not (?:show|enact)",
                r"scene\s+0*(\d+)\s+climax choice",
                r"scene\s+0*(\d+)\s+does not enact",
            ):
                match = re.search(pattern, text, re.I)
                if match:
                    targets.add(int(match.group(1)))
                    found = True
                    break
            if found:
                continue
            term = re.search(r"unseeded[^:]*(?:relationship|relative)[^:]*:\s*([A-Za-z' -]+?)\s*$", text, re.I)
            if term:
                word = term.group(1).strip().split()[-1]
                hit = [i for i, para in enumerate(paragraphs, 1) if re.search(rf"\b{re.escape(word)}s?\b", para, re.I)]
                if not hit:
                    return None
                targets.update(hit)
                continue
            cast = re.search(r"CAST continuity: '[^']+' disappears from planned scenes? ([\d,\- and]+?) and reappears in scene\s+0*(\d+)", text, re.I)
            if cast:
                span = [int(v) for v in re.findall(r"\d+", cast.group(1))]
                hit = list(range(min(span), max(span) + 1)) if span else []
                if not hit or len(hit) > 3:
                    return None
                targets.update(hit)
                continue
            dead = re.search(r"dead character '([^']+)' physically acts/speaks after scene\s+0*(\d+)", text, re.I)
            if dead:
                names = [n for n in re.split(r"\s+", dead.group(1)) if len(n) >= 3]
                after = int(dead.group(2))
                hit = [
                    i for i, para in enumerate(paragraphs, 1)
                    if i > after and any(re.search(rf"\b{re.escape(n)}\b", para) for n in names)
                ]
                if not hit:
                    return None
                targets.update(hit)
                continue
            return None
        targets = {n for n in targets if 1 <= n <= total}
        if not targets or len(targets) > 5:
            return None
        order = sorted(targets)
        findings = "\n".join("- " + " ".join(str(p).split())[:300] for p in problems)
        current = []
        for n in order:
            current.append(f"CURRENT SCENE {n:02d} ({len(paragraphs[n - 1].split())} words):\n{paragraphs[n - 1]}")
        context = []
        for n in order:
            if n > 1 and (n - 1) not in targets:
                context.append(f"Scene {n - 1:02d} ends: ...{' '.join(paragraphs[n - 2].split()[-45:])}")
            if n < total and (n + 1) not in targets:
                context.append(f"Scene {n + 1:02d} begins: {' '.join(paragraphs[n].split()[:45])}...")
        wanted_words = max(int(STORY_WORDS_PER_SCENE), max(len(paragraphs[n - 1].split()) for n in order))
        wanted_words = min(wanted_words, int(STORY_WRITER_WORDS_PER_SCENE))
        revision_user = (
            base_user.rstrip()
            + "\n\nAUTHOR SCENE REVISION — THIS OVERRIDES THE EARLIER INSTRUCTION TO WRITE ALL "
            + f"{total} BLOCKS. The draft is approved except for the scenes named below; every other scene is kept "
            + "word for word by the application. These hard checks failed:\n"
            + findings
            + "\n\nREWRITE ONLY SCENE " + ", ".join(f"{n:02d}" for n in order) + ".\n\n"
            + "\n\n".join(current)
            + ("\n\nCONTEXT (do not rewrite):\n" + "\n".join(context) if context else "")
            + f"\n\nFor each rewritten scene follow the VALIDATED PLOT ARCHITECTURE for that scene. Show the named "
            + "character physically doing the required action inside the scene itself, with its visible consequence "
            + "(an intention or a later claim does not count). Keep what already works in the current text. "
            + f"Write about {wanted_words} words per scene (firm ceiling {int(STORY_WRITER_WORDS_PER_SCENE)}), one "
            + "paragraph each. Do not mention a wife, husband, child, parent or other relative unless the "
            + "architecture's RELATIONSHIPS lists it, and never let a dead character act or speak after their "
            + "death scene. Return ONLY the rewritten scene blocks, each starting with its [[SCENE_NN]] marker, in order."
        )
        return revision_user, order

    @staticmethod
    def _splice_locked_prefix(locked_text: str, model_text: str) -> str:
        """Combine locked scenes with the model's continuation, guaranteeing the locked scenes are untouched.

        The model must return exactly the continuation markers. If it ignores the instruction and returns
        every scene, its versions of the locked scenes are discarded; only the continuation scenes are kept.
        """
        marker = re.compile(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\][ \t]*(?:\n|[ \t]+|$)")
        total = int(DIRECTOR_STORY_SCENES)
        locked_count = len(marker.findall(locked_text))
        wanted = list(range(locked_count + 1, total + 1))
        found = [int(m.group(1)) for m in marker.finditer(model_text)]
        if found == list(range(1, total + 1)):
            cut = list(marker.finditer(model_text))[locked_count].start()
            model_text = model_text[cut:]
        elif found != wanted:
            raise ValueError(
                f"Continuation must contain exactly scene markers {wanted[0]:02d}-{wanted[-1]:02d} "
                f"(found {found}). The locked scenes were not changed and nothing was repaired locally."
            )
        return locked_text.strip() + "\n\n" + model_text.lstrip()

    @staticmethod
    def _story_continuation_plan(
        draft: str, problems: list[str], *, base_user: str, force: bool = False,
    ) -> tuple[str, str] | None:
        """Plan a revision that keeps a healthy first half and rewrites only the collapsed second half.

        Observed failure: a single non-thinking completion degrades in its second half (copied scenes,
        looping countdowns, 75-word endings). Re-asking for all twelve scenes repeats the same collapse.
        This still costs exactly one model request: the revision writes only scenes 07-12, with scenes
        01-06 supplied verbatim as locked context, and the first half is re-attached locally.
        Returns (revision_user, locked_prefix) or None when a full rebuild is the safer choice.
        """
        if not base_user.strip():
            return None
        # Only length/duplication failures are safe to carry a locked first half through.
        if not force and (not problems or not all(
            re.search(r"below the (?:configured )?minimum|minimum accepted length|near-duplicate", str(p), re.I)
            for p in problems
        )):
            return None
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", str(draft or "")) if part.strip()]
        total_scenes = int(DIRECTOR_STORY_SCENES)
        if len(paragraphs) != total_scenes or total_scenes < 4:
            return None
        split = total_scenes // 2
        counts = [len(re.findall(r"\b[\w'’-]+\b", part)) for part in paragraphs]
        if min(counts[:split]) < max(70, int(STORY_SCENE_HARD_FLOOR_WORDS)):
            return None
        norm = [re.sub(r"[^a-z0-9]+", " ", part.casefold()).strip() for part in paragraphs]
        for left in range(split):
            for right in range(left + 1, split):
                if SequenceMatcher(None, norm[left], norm[right]).ratio() >= 0.90:
                    return None
        locked_words = sum(counts[:split])
        remaining = total_scenes - split
        # Ask for the configured allocation, kept close to the locked half's own pace (so the tail is not
        # starved) and large enough to clear the floor with margin for under-delivery. The writer soft
        # maximum caps the request; it is not a mandatory per-scene target.
        head_avg = locked_words / split
        per_scene = max(int(STORY_WORDS_PER_SCENE), int(0.85 * head_avg + 0.999))
        needed = int(STORY_ACCEPT_MIN_WORDS) + 250 - locked_words
        per_scene = max(per_scene, -(-needed // remaining))
        per_scene = min(per_scene, max(int(STORY_WRITER_WORDS_PER_SCENE), -(-needed // remaining)))
        locked_blocks = "\n\n".join(
            f"[[SCENE_{index:02d}]] {text}" for index, text in enumerate(paragraphs[:split], 1)
        )
        last_marker = f"[[SCENE_{total_scenes:02d}]]"
        revision_user = (
            base_user.rstrip()
            + "\n\nAUTHOR CONTINUATION — THIS OVERRIDES THE EARLIER INSTRUCTION TO WRITE ALL "
            + f"{total_scenes} BLOCKS. Scenes 01-{split:02d} below are approved and locked; do not repeat, "
            + "summarize or rewrite them. The previous draft's second half failed (too short, copied scenes or "
            + "looping beats).\n\nLOCKED SCENES:\n"
            + locked_blocks
            + f"\n\nWrite ONLY [[SCENE_{split + 1:02d}]] through {last_marker} ({remaining} blocks). Continue "
            + f"directly from the final situation of Scene {split:02d} and follow the VALIDATED PLOT ARCHITECTURE "
            + f"for scenes {split + 1:02d}-{total_scenes:02d} as the authority for events, order, locations, object "
            + f"states, climax and resolution. Write about {per_scene} words per scene "
            + f"(up to {int(STORY_WRITER_WORDS_PER_SCENE)} when a scene needs more room). Every scene dramatizes its "
            + "own planned event with new action, evidence and consequence; never reuse a sentence, action, "
            + "countdown reading or setup from any earlier scene, and keep any timer, count or damage state "
            + f"moving in one consistent direction. Give Scenes {total_scenes - 4:02d}-{total_scenes:02d} the same "
            + f"depth as the locked scenes and finish the full resolution and aftermath in {last_marker}. Do not add "
            + "characters outside the validated CAST. Return only the "
            + f"{remaining} scene blocks, each starting with its [[SCENE_NN]] marker."
        )
        return revision_user, locked_blocks

    @staticmethod
    def _story_expansion_user(draft: str, *, base_user: str = "") -> str:
        """Build one targeted revision from the validated architecture, not from defective prose."""
        source = str(draft or "").strip()
        marker_matches = list(re.finditer(r"(?im)^[ \t]*\[\[SCENE_(\d{2})\]\][ \t]*(?:\n|$)", source))
        markers = [int(match.group(1)) for match in marker_matches]
        if markers:
            if markers != list(range(1, DIRECTOR_STORY_SCENES + 1)):
                return ""
            paragraphs = [
                source[match.end():(marker_matches[index + 1].start() if index + 1 < len(marker_matches) else len(source))].strip()
                for index, match in enumerate(marker_matches)
            ]
        else:
            paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", source) if part.strip()]
        if len(paragraphs) != DIRECTOR_STORY_SCENES or not base_user.strip():
            return ""
        counts = [len(re.findall(r"\b[\w'’-]+\b", part)) for part in paragraphs]
        normalized = [re.sub(r"[^a-z0-9]+", " ", part.casefold()).strip() for part in paragraphs]
        duplicate_pairs = []
        for left in range(len(normalized)):
            for right in range(left + 1, len(normalized)):
                if min(counts[left], counts[right]) < 45:
                    continue
                similarity = SequenceMatcher(None, normalized[left], normalized[right]).ratio()
                if similarity >= 0.90:
                    duplicate_pairs.append((left + 1, right + 1, similarity))
        if (sum(counts) >= STORY_ACCEPT_MIN_WORDS
                and min(counts) >= STORY_SCENE_HARD_FLOOR_WORDS
                and not duplicate_pairs):
            return ""
        thin = [f"Scene {i:02d}: {count} words" for i, count in enumerate(counts, 1) if count < 115]
        listing = "; ".join(f"{i:02d}={count}" for i, count in enumerate(counts, 1))
        duplicates = (
            "; ".join(f"Scenes {a:02d} and {b:02d} are near-duplicates ({ratio:.0%} similarity)"
                       for a, b, ratio in duplicate_pairs)
            if duplicate_pairs else "none detected"
        )
        thin_text = "; ".join(thin) if thin else "none"
        return (
            base_user.rstrip()
            + "\n\nAUTHOR REVISION — REBUILD FROM THE VALIDATED ARCHITECTURE. The previous prose draft failed its "
            + f"length/scene-depth contract: {sum(counts)} words after normalization; the required floor is "
            + f"{STORY_ACCEPT_MIN_WORDS}. Scene lengths (01-12): {listing}. Underdeveloped scenes: {thin_text}. "
            + f"Repeated-scene check: {duplicates}.\n"
            + f"Return a complete new version of all {DIRECTOR_STORY_SCENES} scenes using the VALIDATED PLOT ARCHITECTURE "
            + "above as the authority for cast, events, scene order, locations, key objects, climax, and resolution. "
            + f"Target {STORY_TARGET_WORDS} words overall, roughly {STORY_WORDS_PER_SCENE} per scene on average "
            + f"(up to {STORY_WRITER_WORDS_PER_SCENE} when a scene needs more room); never fall "
            + f"below {STORY_ACCEPT_MIN_WORDS} words overall. Give every scene enough room for its full event and handoff; "
            + "prioritize the underdeveloped scenes and rewrite any repeated scene as its own distinct planned event. "
            + "Do not pad, duplicate paragraphs, repeat the same unresolved action, or compress Scenes 08-12. Preserve "
            + "every Architect-approved cast member and give each visible character a concrete action or reaction in "
            + "their listed scenes. Do not add new characters beyond the validated CAST. Keep the source's defining "
            + "facts and outcome. Return only the twelve scene markers and finished prose."
        )

    def _author_write_part(
        self, system: str, user: str, *, mode: str, call_name: str, failure_prefix: str, budget: int,
        min_tokens: int, temperature: float, top_p: float,
    ) -> tuple[str, str]:
        """One non-thinking Author request. Returns (usable text, text as generated)."""
        from planner.qwen_director_runtime import StoryTruncated

        try:
            raw = self._chat_text(
                system,
                user,
                minimum_completion=350,
                minimum_output_tokens=min_tokens,
                temperature=temperature,
                top_p=top_p,
                call_name=call_name,
                max_completion=budget,
                disable_thinking=True,
                seed=self._stage_seed(mode, "author_revision" if getattr(self, "_author_revision_spent", False) else "author"),
                creative=True,
            )
        except StoryTruncated as exc:
            # A token-capped response is an infrastructure/output-completeness failure, not a returned
            # story-quality draft. Preserve it for diagnosis but never salvage it into a draft or spend
            # the one conditional quality revision on it.
            original = str(exc.partial or "")
            self._last_story_raw_output = original
            self._last_story_draft = ""
            reason = f"{failure_prefix}Author completion hit its {budget}-token ceiling before a complete story was returned. The conditional quality revision is reserved for genuine cast-continuity, repeated substantial dialogue, or unshown decisive-payoff failures; truncation is not eligible."
            self._last_story_quality_errors = [reason]
            try:
                self._save_failed_story_draft(
                    original, raw_story=original, processed_story="", reason=reason,
                    word_count=len(re.findall(r"\b[\w'’-]+\b", original)), stage="author_truncated_output",
                )
            except Exception:
                pass
            raise StoryTruncated(reason, partial=original) from exc
        return str(raw or ""), str(raw or "")

    def _audit_story_semantics(self, story: str, story_blueprint: StoryPlan, source_story: str = "") -> list[str]:
        """One batched Qwen semantic audit, grounded against the canonical plan and exact evidence."""
        if not isinstance(story_blueprint, StoryPlan):
            self._last_story_semantic_audit = {
                "status": "skipped", "findings": [], "rejected_findings": ["no canonical StoryPlan supplied"],
            }
            return []
        # Unit-level contract tests may exercise the local validator without loading vLLM.
        # Production generate() checks the model session before reaching this stage.
        if getattr(self, "_vllm_session", None) is None:
            self._last_story_semantic_audit = {
                "status": "skipped", "findings": [], "rejected_findings": ["Qwen runtime is not loaded in this test context"],
                "plan_fingerprint": story_blueprint.fingerprint,
            }
            return []
        plan_data = story_blueprint.to_dict()
        payload = {
            "source_premise": self._compact_story_context(str(source_story or ""), max_chars=3000),
            "canonical_story_plan": plan_data,
            "completed_story": str(story or ""),
        }
        user_payload = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        result = self._chat_json(
            story_audit_system_prompt(),
            user_payload,
            minimum_completion=512,
            temperature=0.10,
            top_p=0.70,
            call_name="story_semantic_audit",
            max_completion=1600,
            json_mode=True,
            disable_thinking=True,
            response_schema=story_audit_schema(DIRECTOR_STORY_SCENES),
            seed=self._stage_seed(
                self._story_mode,
                "story_semantic_audit_revision" if getattr(self, "_author_revision_spent", False)
                else "story_semantic_audit",
            ),
        )
        findings, rejected = validate_story_audit_result(
            result, story, plan_data, DIRECTOR_STORY_SCENES,
        )
        entity_assessments, entity_review_notes = validate_entity_assessments(
            result, story, plan_data, DIRECTOR_STORY_SCENES,
        )
        feedback = format_story_audit_feedback(findings)
        raw_verdict = str(result.get("verdict", "review") if isinstance(result, dict) else "review")
        audit_status = "review" if findings else (
            "pass" if raw_verdict == "pass" and not rejected else "unverified_findings"
        )
        self._last_story_semantic_audit = {
            "status": audit_status,
            "verdict": raw_verdict,
            "findings": findings,
            "rejected_findings": rejected,
            "verified_finding_count": len(findings),
            "blocking_finding_count": len(feedback),
            "entity_assessments": entity_assessments,
            "entity_review_notes": entity_review_notes,
            "entity_assessment_count": len(entity_assessments),
            "entity_review_count": sum(
                1 for item in entity_assessments
                if item.get("classification_status") != "confirmed" or item.get("classification_conflict")
            ),
            "plan_fingerprint": story_blueprint.fingerprint,
        }
        if entity_review_notes:
            self._last_story_quality_warnings.extend(
                f"Entity classification review: {note}" for note in entity_review_notes
            )
        print(
            f"[QWEN] story_semantic_audit status={self._last_story_semantic_audit['status']} "
            f"verified_findings={len(findings)} blocking={len(feedback)} rejected_unverified={len(rejected)} "
            f"entity_assessments={len(entity_assessments)} entity_review="
            f"{self._last_story_semantic_audit['entity_review_count']}",
            flush=True,
        )
        return [
            advisory_finding(item, code="semantic_audit")
            for item in feedback
        ]

    def _generate_story_once_impl(
        self,
        mode: str,
        user_input: str,
        story_system: str,
        story_user: str,
        *,
        temperature: float,
        top_p: float,
        source_character_names: list[str],
        story_blueprint: StoryPlan | None = None,
        locked_prefix: str = "",
        scene_patch: dict | None = None,
    ) -> tuple[str, bool]:
        """Write one complete story completion in non-thinking mode from the causal blueprint.

        The outer wrapper may issue one conditional revision only after this returned draft
        fails a hard contract. Each invocation of this method is exactly one completion; it
        never retries internally. Paragraph topology is normalized deterministically.
        """
        call_name = (
            "ai_story_text_pass"
            if mode == AI_STORY_MODE
            else "expand_story_text_pass"
        )
        failure_prefix = (
            "AI Story generation failed validation: "
            if mode == AI_STORY_MODE
            else "Expand Story generation failed validation: "
        )
        # Preserve the configured Author min_tokens value exactly. It remains 0;
        # first-pass length is addressed by the prompt and normal completion budget.
        story_min_output_tokens = int(DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS)
        story_budget = min(
            int(DIRECTOR_STORY_MAX_TOKENS),
            int(DIRECTOR_STORY_WRITER_MAX_TOKENS),
        )
        temperature = float(temperature)
        top_p = float(top_p)
        print(
            f"[QWEN] story_writer=nonthinking max_tokens={story_budget} temperature={temperature:.2f} "
            f"top_p={top_p:.2f} min_tokens={story_min_output_tokens} "
            f"request_mode=single_completion author_revision_limit={STORY_AUTHOR_REVISION_RETRIES} "
            "revision=conditional_on_returned_draft_rejection infrastructure_retries=0 repairs=0",
            flush=True,
        )
        part_kwargs = dict(
            mode=mode, call_name=call_name, failure_prefix=failure_prefix, budget=story_budget,
            min_tokens=story_min_output_tokens, temperature=temperature, top_p=top_p,
        )
        self._emit_progress(
            "Author",
            "conditional quality revision" if "AUTHOR REVISION" in str(story_user or "") else "writing 12 scene blocks",
        )
        raw, original = self._author_write_part(story_system, story_user, **part_kwargs)
        self._last_story_raw_output = original

        locked_text = str(locked_prefix or "").strip()
        if locked_text:
            self._last_story_raw_output = locked_text + "\n\n" + str(original or "")
        raw = self._strip_story_markdown_emphasis(raw)
        raw, cleanup_reason = self._strip_story_nonprose_tail(raw)
        if cleanup_reason:
            self._last_story_cleanup_events.append(cleanup_reason)
            print(f"[QWEN] story_cleanup={cleanup_reason}", flush=True)
        if locked_text:
            # Continuation revision: accept ONLY the continuation scenes from the model and re-attach the
            # approved first half verbatim, locally (no model call).
            try:
                raw = self._splice_locked_prefix(locked_text, str(raw or ""))
            except ValueError as exc:
                self._last_story_draft = str(raw or "")
                raise RuntimeError(failure_prefix + str(exc)) from exc
        if scene_patch:
            # Scene revision: accept ONLY the rewritten scenes from the model; every other scene of the first draft
            # is re-attached verbatim, locally (no model call). A rejected scene cannot shrink the whole story.
            try:
                raw = self._splice_scene_patch(str(scene_patch.get("draft") or ""), str(raw or ""), list(scene_patch.get("scenes") or []))
            except ValueError as exc:
                self._last_story_draft = str(raw or "")
                raise RuntimeError(failure_prefix + str(exc)) from exc
        self._last_story_draft = str(raw or "")
        try:
            raw = self._coerce_story_to_scene_paragraphs(raw)
        except ValueError as exc:
            raise RuntimeError(failure_prefix + str(exc)) from exc
        if not str(raw or "").strip():
            raise RuntimeError(failure_prefix + "Qwen returned an empty story after non-prose cleanup.")
        initial_blocks, initial_block_error = self._story_scene_blocks_for_validation(raw)
        self._last_story_draft = str(raw or "")
        if initial_block_error:
            raise RuntimeError(failure_prefix + initial_block_error)
        self._last_story_draft = raw

        # Log output length before cleanup. The acceptance floor is checked after cleanup,
        # so harmless deterministic cleanup cannot leave a too-short story marked successful.
        usable_words = len(re.findall(r"\b[\w'’-]+\b", raw))
        self._last_story_word_counts["after_raw_prose_normalization"] = usable_words
        self._last_story_scene_word_counts = {
            f"scene_{index:02d}": len(re.findall(r"\b[\w'’-]+\b", paragraph))
            for index, paragraph in enumerate(initial_blocks, 1) if paragraph.strip()
        }
        print(
            f"[QWEN] story_length words={usable_words} "
            f"target_guidance={STORY_TARGET_WORDS} "
            f"average_scene_guidance={STORY_WORDS_PER_SCENE} "
            f"scene_firm_cap={STORY_WRITER_WORDS_PER_SCENE}",
            flush=True,
        )
        # One paragraph per configured scene is enforced before quality checks. The
        # scene marker parser above never manufactures missing beats from prose.
        candidate = str(raw or "").strip()

        self._last_story_contract_warnings = []
        try:
            candidate = self._validate_story_output_contracts(
                mode,
                user_input,
                candidate,
                source_character_names=source_character_names,
                strict=True,
            )
            self._last_story_draft = str(candidate or "")
        except RuntimeError:
            raise

        # Never accept a dangling generation tail; retain only complete sentence boundaries.
        candidate, removed_duplicate_ending = self._trim_repeated_terminal_sentence(candidate)
        if removed_duplicate_ending:
            self._last_story_cleanup_events.append("removed exact duplicate terminal sentence")
            print("[QWEN] story_cleanup=removed_exact_duplicate_terminal_sentence", flush=True)

        self._last_story_draft = str(candidate or "")
        word_count = len(re.findall(r"\b[\w'’-]+\b", candidate))
        self._last_story_word_counts["after_cleanup"] = word_count
        print(f"[QWEN] story_length_after_cleanup words={word_count}", flush=True)
        if candidate and not self._ends_cleanly(candidate):
            trimmed = self._trim_to_last_sentence(candidate)
            if not trimmed:
                raise RuntimeError(
                    failure_prefix + "The cleaned story ends mid-sentence and cannot be safely trimmed "
                    "without a safe complete-sentence boundary. No local retry or repair was attempted; "
                    "the outer Author revision policy may issue one conditional revision."
                )
            candidate = trimmed
            self._last_story_draft = str(candidate or "")
            word_count = len(re.findall(r"\b[\w'’-]+\b", candidate))
        final_blocks, final_block_error = self._story_scene_blocks_for_validation(candidate)
        if final_block_error:
            raise RuntimeError(failure_prefix + final_block_error)
        self._last_story_scene_word_counts = {
            f"scene_{index:02d}": len(re.findall(r"\b[\w'’-]+\b", paragraph))
            for index, paragraph in enumerate(final_blocks, 1) if paragraph.strip()
        }
        if word_count < self._story_min_words:
            reason = (
                f"Final story has {word_count} words, below the configured minimum of "
                f"{self._story_min_words}. Under-minimum word count alone is not Author-revision-eligible; "
                "the existing conditional revision remains reserved for its configured quality/continuity findings."
            )
            self._last_story_quality_errors = [reason]
            raise RuntimeError(failure_prefix + reason)
        if len(final_blocks) != DIRECTOR_STORY_SCENES:
            raise RuntimeError(
                failure_prefix
                + f"Final story topology must contain exactly {DIRECTOR_STORY_SCENES} scene blocks "
                f"(got {len(final_blocks)}). No local paragraph reshaping was attempted; "
                "the outer Author revision policy may issue one conditional revision."
            )
        # Run the completion contract again after deterministic quote/stock cleanup.
        # It is local validation only; no repair request is ever sent.
        self._validate_story_completion_contract(mode, candidate)
        blocking = self._story_hard_quality_errors(candidate, story_blueprint, user_input)
        audit_ran = False
        if not blocking and story_blueprint is not None and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
            try:
                blocking.extend(self._audit_story_semantics(candidate, story_blueprint, user_input))
                audit_ran = True
            except Exception as audit_exc:
                self._last_story_semantic_audit = {
                    "status": "unavailable",
                    "findings": [],
                    "rejected_findings": [f"{type(audit_exc).__name__}: {audit_exc}"],
                    "plan_fingerprint": story_blueprint.fingerprint,
                }
                if _story_audit_required():
                    raise RuntimeError(
                        "Required Qwen semantic story audit could not complete (H3_DIRECTOR_STORY_AUDIT_REQUIRED=1): "
                        f"{type(audit_exc).__name__}: {audit_exc}"
                    ) from audit_exc
                note = "Qwen semantic story audit unavailable; story was not semantically verified."
                self._last_story_quality_warnings.append(note)
                self._author_needs_review = list(dict.fromkeys([
                    *(getattr(self, "_author_needs_review", []) or []), note,
                ]))
        if audit_ran:
            audit = getattr(self, "_last_story_semantic_audit", {}) or {}
            audit_status = str(audit.get("status", "") or "")
            if audit_status in {"review", "unverified_findings"}:
                note = (
                    "Qwen semantic story audit found evidence-grounded issues; review the recorded findings."
                    if audit_status == "review" else
                    "Qwen semantic story audit returned findings that failed validation; story was not semantically verified."
                )
                if audit_status == "unverified_findings" and _story_audit_required():
                    raise RuntimeError(failure_prefix + note + " (H3_DIRECTOR_STORY_AUDIT_REQUIRED=1)")
                self._last_story_quality_warnings.append(note)
                self._author_needs_review = list(dict.fromkeys([
                    *(getattr(self, "_author_needs_review", []) or []), note,
                    *(str(item) for item in audit.get("rejected_findings", []) if str(item).strip()),
                ]))
        self._last_story_quality_errors = list(blocking)
        if blocking and not any(self._is_structural_story_finding(b) for b in blocking) and (
            getattr(self, "_author_revision_spent", False)
            or int(STORY_AUTHOR_REVISION_RETRIES) < 1
            or not self._author_revision_eligible(blocking)
        ):
            print(
                f"[QWEN] story_author needs_review unresolved_findings={len(blocking)} "
                "(non-structural; the one revision is spent or not applicable, the story is kept and findings are recorded)",
                flush=True,
            )
            for item in blocking:
                print(f"[QWEN]   unresolved: {item[:220]}", flush=True)
            self._author_needs_review = list(dict.fromkeys([*getattr(self, "_author_needs_review", []), *blocking]))
            self._last_story_quality_warnings = list(dict.fromkeys([
                *(getattr(self, "_last_story_quality_warnings", []) or []), *blocking,
            ]))
            self._last_story_quality_errors = []
            blocking = []
        if blocking:
            raise RuntimeError(
                failure_prefix + "hard story-quality gate rejected the single Author draft: "
                + "; ".join(blocking[:12])
                + ". No local repair was attempted; the outer Author revision policy may issue one conditional revision."
            )
        return candidate, True

    def _story_hard_quality_errors(
        self,
        story: str,
        story_blueprint: StoryPlan | None,
        source_story: str = "",
    ) -> list[str]:
        """Deterministic hard gates for duplication, dialogue fit and grounding."""
        paragraphs, block_error = self._story_scene_blocks_for_validation(story)
        errors: list[str] = []
        advisories: list[str] = []
        if block_error:
            return [structural_finding(str(block_error), code="scene_topology")]

        scene_norms = [re.sub(r"[^a-z0-9]+", " ", p.casefold()).strip() for p in paragraphs]
        scene_counts = [len(re.findall(r"\b[\w'’-]+\b", p)) for p in paragraphs]
        for left in range(len(scene_norms)):
            for right in range(left + 1, len(scene_norms)):
                if min(scene_counts[left], scene_counts[right]) < 60:
                    continue
                similarity = SequenceMatcher(None, scene_norms[left], scene_norms[right]).ratio()
                if similarity >= 0.90:
                    errors.append(structural_finding(
                        f"scenes {left + 1:02d} and {right + 1:02d} are near-duplicate scene blocks "
                        f"({similarity:.0%} similarity); each scene must dramatize its own planned event",
                        code="duplicate_scene", scenes=(left + 1, right + 1),
                    ))

        quote_pattern_for_repetition = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
        quoted_lines = []
        for scene_index, paragraph in enumerate(paragraphs, 1):
            for match in quote_pattern_for_repetition.finditer(paragraph):
                quote = next((group for group in match.groups() if group is not None), "")
                tokens = re.findall(r"[a-z0-9']+", quote.casefold())
                if len(tokens) >= 5:
                    quoted_lines.append((scene_index, " ".join(tokens)))
        repeated_dialogue_pairs = set()
        for i, (left_scene, left_quote) in enumerate(quoted_lines):
            for right_scene, right_quote in quoted_lines[i + 1:]:
                if left_scene == right_scene:
                    continue
                if SequenceMatcher(None, left_quote, right_quote).ratio() >= 0.92:
                    repeated_dialogue_pairs.add((left_scene, right_scene))
        for left_scene, right_scene in sorted(repeated_dialogue_pairs):
            errors.append(advisory_finding(
                f"substantial dialogue is repeated across scenes {left_scene:02d} and {right_scene:02d}; "
                "each warning or instruction must advance or change rather than repeat",
                code="repeated_dialogue", scenes=(left_scene, right_scene),
            ))

        quote_pattern = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
        for scene_index, paragraph in enumerate(paragraphs, 1):
            quotes = [next((g for g in match.groups() if g is not None), "") for match in quote_pattern.finditer(paragraph)]
            if len(quotes) > 2:
                errors.append(structural_finding(
                    f"scene {scene_index:02d} has {len(quotes)} spoken quote pairs (maximum 2)",
                    code="dialogue_limit", scenes=(scene_index,),
                ))
            if any(len(re.findall(r"[\w'’-]+", quote)) > 9 for quote in quotes):
                errors.append(structural_finding(
                    f"scene {scene_index:02d} contains a spoken line longer than 9 words",
                    code="dialogue_limit", scenes=(scene_index,),
                ))

        if story_blueprint is not None:
            prose_findings = audit_story_against_blueprint(
                story, story_blueprint, source_story, DIRECTOR_STORY_SCENES
            )
            prose_fatal, prose_soft = split_contract_findings(prose_findings)
            errors.extend(prose_fatal)
            advisories = list(prose_soft) + advisories

        cast = parse_cast(story_blueprint) if story_blueprint is not None else []
        for item in cast:
            name = str(item.get("name", "") or "").strip()
            planned = sorted({int(v) for v in (item.get("scenes", []) or []) if str(v).isdigit()})
            surfaces = list(self._name_surfaces(name)) + [
                str(alias).strip() for alias in (item.get("aliases", []) or []) if str(alias).strip()
            ]
            surfaces = list(dict.fromkeys(surface for surface in surfaces if len(surface) >= 2))
            if not planned:
                continue
            appearances = [
                scene_number for scene_number in planned
                if 1 <= scene_number <= len(paragraphs)
                and any(
                    re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", paragraphs[scene_number - 1], re.I)
                    for surface in surfaces
                )
            ]
            if not appearances:
                errors.append(advisory_finding(
                    f"CAST continuity: planned on-screen character {name!r} never appears in the story under any "
                    "canonical, first-name or declared alias form",
                    code="cast_continuity", scenes=tuple(planned),
                ))
                continue

        if advisories:
            self._last_story_contract_warnings = list(dict.fromkeys(advisories))
        if advisories:
            existing = list(getattr(self, "_last_story_quality_warnings", []) or [])
            self._last_story_quality_warnings = list(dict.fromkeys([*existing, *advisories]))
        return list(dict.fromkeys(errors))
