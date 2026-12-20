from __future__ import annotations
from planner.text_ops import (
    collapse_ws, find_quote_spans, greedy_token_count, identifier_slug, normalize_ascii_phrase,
    split_paragraphs, trim_to_last_sentence, word_count as count_words, word_tokens,
)

import hashlib
import json
from pathlib import Path

from planner.config import (
    AI_STORY_MODE, STORY_PLAN_BEAT_MIN_WORDS, DIRECTOR_STORY_MAX_TOKENS,
    DIRECTOR_STORY_PLAN_MAX_TOKENS, DIRECTOR_STORY_PLAN_THINKING_BUDGET,
    DIRECTOR_STORY_SCENES, DIRECTOR_STORY_THINKING_TEMPERATURE,
    DIRECTOR_STORY_THINKING_TOP_P, DIRECTOR_STORY_WRITER_MAX_TOKENS,
    DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS, EXPAND_USER_STORY_MODE,
    STORY_ARCHITECT_REVISION_RETRIES, STORY_AUTHOR_REVISION_RETRIES,
    STORY_TARGET_WORDS, STORY_WORDS_PER_SCENE, STORY_WRITER_WORDS_PER_SCENE,
)
from planner.entity_resolver import EntityResolver
from planner.story_blueprint_schema import PLOT_FIELD_LABELS, blueprint_response_format, parse_blueprint_json
from planner.story_contracts import CONTRACTS_REVISION, StoryPlan, _fields_and_beats, audit_story_against_blueprint, build_plan, parse_cast, parse_scene_state, split_contract_findings, structural_finding, advisory_finding, validate_blueprint_state_contract, validate_source_fact_ledger, story_scene_blocks
from planner.story_semantic_audit import format_story_audit_feedback, story_audit_schema, story_audit_system_prompt, validate_entity_assessments, validate_story_audit_result, validate_story_audit_coverage
from planner.qwen_director_runtime import (
    InvalidModelJsonError, OutputSchemaInvalidError, OutputTruncatedError, QwenJsonTruncated,
    RequestSchemaInvalidError, RequestTimeoutError, SemanticAuditIncompleteError,
    SemanticContractRejectedError, StoryTruncated, TransportError,
)


def _story_audit_required() -> bool:
    """The Qwen semantic audit is a mandatory production quality gate."""
    return True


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
        completion without rewriting it. A hard rejection fails that Author call; this validator
        itself makes no calls, repairs, or paragraph reshaping.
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
        *,
        story_blueprint: StoryPlan | None = None,
    ) -> None:
        """Validate Expand Story source anchors from the typed Qwen CAST ledger, never prose heuristics."""
        required = [
            str(name).strip()
            for name in (source_character_names or [])
            if str(name).strip()
        ]
        if not required or story_blueprint is None:
            return
        known: set[str] = set()
        for member in parse_cast(story_blueprint):
            for surface in [member.get("character_id"), member.get("name"), *(member.get("aliases", []) or [])]:
                key = EntityResolver.normalize(surface)
                if key:
                    known.add(key)
        missing = [
            name for name in required
            if EntityResolver.normalize(name) not in known
        ]
        if missing:
            raise RuntimeError(
                "Expand Story dropped established source character(s) from the Qwen-authored CAST: "
                + ", ".join(missing)
            )

    # ------------------------------------------------------------------
    # Story generation: bounded Architect + Author, with hard-gate-only revisions
    # ------------------------------------------------------------------
    def _trim_to_last_sentence(self, text: str) -> str:
        """Cut a draft back to its last complete sentence; return empty if none exists."""
        return trim_to_last_sentence(text)

    @staticmethod
    def _detect_repeated_terminal_sentence(story: str) -> bool:
        """Detect only an exact duplicate of the final sentence in its final paragraph.

        Detection is reported to the quality/semantic-audit layer. Python never edits
        Author prose or removes an intentional repeated closing sentence.
        """
        value = str(story or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        paragraphs = split_paragraphs(value)
        if not paragraphs:
            return False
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
            return False

        def normalized(sentence: str) -> str:
            # Ignore only whitespace and capitalization; punctuation/content must match.
            return collapse_ws(sentence).casefold()

        final_key = normalized(spans[-1])
        return bool(len(final_key.split()) >= 5 and any(normalized(item) == final_key for item in spans[:-1]))

    @staticmethod
    def _trim_repeated_terminal_sentence(story: str) -> tuple[str, bool]:
        """Compatibility no-op: preserve Author prose verbatim.

        Repeated final-sentence detection is reported separately to the quality and
        semantic-audit layers; Python never removes Author sentences.
        """
        return story, False

    class _BlueprintRejected(SemanticContractRejectedError):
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
                review_name = text
                if ":" in text:
                    remainder = text.split(":", 1)[1].lstrip()
                    if remainder[:1] in {"'", '"'}:
                        quote_char = remainder[0]
                        cursor = 1
                        while cursor < len(remainder):
                            if remainder[cursor] == quote_char:
                                after = remainder[cursor + 1:].lstrip()
                                if after.startswith("registry=") or after.startswith("is ") or after == "is":
                                    review_name = remainder[1:cursor]
                                    break
                            cursor += 1
                review_entities.add(review_name)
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
            safe_run = identifier_slug(str(getattr(self, "_story_run_id", "run_unknown")), strip_chars="_")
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
    def _partial_blueprint_scene_count(raw: str) -> int:
        """Count complete scene objects in a truncated JSON prefix (diagnostic only)."""
        text = str(raw or "")
        marker = text.find('"scenes"')
        if marker < 0:
            return 0
        array_start = text.find("[", marker)
        if array_start < 0:
            return 0
        depth = 0
        in_string = False
        escaped = False
        completed = 0
        for char in text[array_start:]:
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0:
                        completed += 1
            elif char == "]" and depth == 0:
                break
        return completed

    @staticmethod
    def _plan_from_raw(raw: str) -> StoryPlan:
        data = QwenDirectorStoryMixin._prepare_blueprint_json_data(raw)
        if data is None:
            preview = " / ".join(str(raw or "").strip().splitlines()[:3])[:360]
            raise RuntimeError(f"Story Architect did not return the required JSON plan. Output started with: {preview!r}")
        return QwenDirectorStoryMixin._build_plan(data)


    _PATCH_SCENE_FIELDS = ("purpose", "event", "exit_location", "on_screen_character_ids", "exit_present_ids", "next_cause")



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
                response_format=(
                    blueprint_response_format(
                        DIRECTOR_STORY_SCENES,
                        include_source_fact_ledger=(mode == EXPAND_USER_STORY_MODE),
                    )
                    if structured else None
                ),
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
                ceiling = min(
                    int(DIRECTOR_STORY_PLAN_MAX_TOKENS),
                    int(DIRECTOR_STORY_MAX_TOKENS),
                )
                completed_scenes = self._partial_blueprint_scene_count(raw)
                reason = (
                    f"{call_name} hit its token ceiling (finish_reason=length; "
                    f"completion_limit={ceiling} tokens; output_chars={len(raw)}; "
                    f"completed_scenes={completed_scenes}/{DIRECTOR_STORY_SCENES}) before a complete "
                    f"{DIRECTOR_STORY_SCENES}-scene blueprint was returned. This infrastructure/truncation "
                    f"failure is not eligible for a content revision. Partial JSON/validation detail: {plan_error}"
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
        except (
            InvalidModelJsonError, OutputSchemaInvalidError, OutputTruncatedError,
            QwenJsonTruncated, StoryTruncated, RequestSchemaInvalidError,
            TransportError, RequestTimeoutError,
        ):
            raise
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
        # Narrative redundancy / duplicate scene judgement is owned by Qwen's
        # semantic audit and typed critique. Python validates only structural
        # topology, IDs, evidence and mechanical production constraints here.

        if mode == EXPAND_USER_STORY_MODE:
            known = set()
            for member in parse_cast(blueprint):
                for surface in [member.get("character_id"), member.get("name"), *(member.get("aliases", []) or [])]:
                    key = EntityResolver.normalize(surface)
                    if key:
                        known.add(key)
            missing_sources = [
                name for name in (source_character_names or [])
                if EntityResolver.normalize(name) not in known
            ]
            if missing_sources:
                errors.append(structural_finding(
                    "Architect dropped source character(s): " + ", ".join(missing_sources),
                    code="dropped_source_character",
                ))
        errors.extend(validate_blueprint_state_contract(blueprint, DIRECTOR_STORY_SCENES))
        if mode == EXPAND_USER_STORY_MODE and str(source_story or "").strip():
            errors.extend(validate_source_fact_ledger(blueprint, source_story or ""))
        try:
            from planner.rust_contract_core import validate_story_contract
            rust_result = validate_story_contract(blueprint)
            self._last_rust_contract_core = {
                "backend": rust_result.get("backend"),
                "rust_available": bool(rust_result.get("rust_available")),
                "finding_count": len(rust_result.get("findings", []) or []),
            }
            if rust_result.get("backend") == "rust":
                for row in rust_result.get("findings", []) or []:
                    if not isinstance(row, dict):
                        continue
                    errors.append(structural_finding(
                        str(row.get("message", "Rust story contract finding")),
                        code=str(row.get("code", "story_contract")),
                        scenes=tuple(row.get("scenes", ()) or ()),
                        fields=tuple(row.get("fields", ()) or ()),
                        characters=tuple(row.get("characters", ()) or ()),
                        entity_ids=tuple(row.get("entities", ()) or ()),
                    ))
        except RuntimeError as rust_exc:
            self._last_rust_contract_core = {
                "backend": "rust_error", "rust_available": False, "error": str(rust_exc),
            }
            errors.append(structural_finding(
                f"Rust story_contract_core validation required but failed: {rust_exc}",
                code="story_contract_core",
            ))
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
            raise SemanticContractRejectedError(reason)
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
        """Run the single primary Author pass and preserve a rejected draft for diagnosis."""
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
                word_count=count_words(result[0] or ""),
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
                    word_count=count_words(processed_text or raw_text),
                    stage="author_post_generation_rejection",
                )
            self._save_story_run_diagnostics(
                status="failed", stage="ai_story_author_validation" if mode == AI_STORY_MODE else "expand_story_author_validation",
                reason=f"{type(exc).__name__}: {exc}",
                word_count=count_words(processed_text or raw_text),
            )
            raise

    def _is_structural_story_finding(self, finding) -> bool:
        if hasattr(finding, "hard"):
            return bool(getattr(finding, "hard"))
        return True


    def _run_author_with_one_revision(self, mode, user_input, story_system, story_user, **kwargs):
        """Single Author request only; Author prose revisions are disabled by contract."""
        self._last_story_draft = ""
        self._last_story_raw_output = ""
        self._last_story_quality_errors = []
        self._last_story_quality_warnings = []
        self._author_revision_spent = False
        self._author_needs_review = []
        return self._generate_story_once_impl(mode, user_input, story_system, story_user, **kwargs)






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
                seed=self._stage_seed(mode, "author"),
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
                    word_count=count_words(original), stage="author_truncated_output",
                )
            except Exception:
                pass
            raise StoryTruncated(reason, partial=original) from exc
        return str(raw or ""), str(raw or "")

    def _audit_story_semantics(self, story: str, story_blueprint: StoryPlan, source_story: str = "") -> list[str]:
        """Mandatory evidence-grounded Qwen semantic audit with explicit coverage.

        The full-story audit is attempted first. If the structured response is truncated,
        bounded scene parts are audited separately and merged only when every part reports
        complete scene/character/state-event/setup-payoff coverage. Unavailability,
        truncation or incomplete coverage fails closed; the story cannot be reported as
        semantically verified.
        """
        from planner.qwen_director_runtime import QwenJsonTruncated, StoryTruncated

        if not isinstance(story_blueprint, StoryPlan):
            self._last_story_semantic_audit = {
                "status": "unavailable",
                "verification_status": "UNVERIFIED",
                "findings": [],
                "rejected_findings": ["no canonical StoryPlan supplied"],
                "coverage_verified": False,
            }
            raise SemanticAuditIncompleteError("Qwen semantic story audit requires a canonical StoryPlan.")
        if getattr(self, "_vllm_session", None) is None:
            self._last_story_semantic_audit = {
                "status": "unavailable",
                "verification_status": "UNVERIFIED",
                "findings": [],
                "rejected_findings": ["Qwen runtime is not loaded in this test context"],
                "coverage_verified": False,
                "plan_fingerprint": story_blueprint.fingerprint,
            }
            raise SemanticAuditIncompleteError("Qwen semantic story audit requires the loaded Qwen runtime.")
        plan_data = story_blueprint.to_dict()
        paragraphs, boundary_errors = story_scene_blocks(story, DIRECTOR_STORY_SCENES)
        if boundary_errors:
            raise SemanticAuditIncompleteError("Qwen semantic story audit could not map story scene blocks: " + "; ".join(boundary_errors))
        cast_records_data = [item for item in (plan_data.get("cast", []) or []) if isinstance(item, dict)]
        state_events_data = [item for item in (plan_data.get("state_events", []) or []) if isinstance(item, dict)]
        pair_records_data = [item for item in (plan_data.get("setup_payoff_map", []) or []) if isinstance(item, dict)]
        registry_records_data = [item for item in (plan_data.get("entity_registry", []) or []) if isinstance(item, dict)]
        all_cast_ids = [str(item.get("character_id", "") or "").strip() for item in cast_records_data if str(item.get("character_id", "") or "").strip()]
        all_entity_ids = [str(item.get("entity_id", "") or "").strip() for item in registry_records_data if str(item.get("entity_id", "") or "").strip()]

        # Use only Qwen's explicit registry entity_id -> CAST character_id cross-reference.
        # Never reconstruct audit identity links from names, aliases or display strings.
        cast_id_set = set(all_cast_ids)
        registry_id_by_cast_id: dict[str, set[str]] = {}
        for record in registry_records_data:
            entity_id = str(record.get("entity_id", "") or "").strip()
            linked_cid = str(record.get("character_id", "") or "").strip()
            if not entity_id or not linked_cid or linked_cid not in cast_id_set:
                continue
            registry_id_by_cast_id.setdefault(entity_id, set()).add(linked_cid)

        def assignment_for(assigned: list[int]) -> dict:
            assigned_set = set(assigned)
            assigned_events = [
                event for event in state_events_data
                if int(event.get("scene", 0) or 0) in assigned_set
            ]
            event_ids = [
                str(event.get("state_event_id", "") or "").strip()
                for event in assigned_events
            ]
            pair_ids = [
                str(pair.get("pair_id", "") or "").strip()
                for pair in pair_records_data
                if int(pair.get("plant_scene", 0) or 0) in assigned_set
                or int(pair.get("payoff_scene", 0) or 0) in assigned_set
            ]
            if any(not value for value in event_ids):
                raise SemanticAuditIncompleteError("Canonical StoryPlan state_events require stable state_event_id values for audit coverage.")
            if any(not value for value in pair_ids):
                raise SemanticAuditIncompleteError("Canonical StoryPlan setup_payoff_map entries require stable pair_id values for audit coverage.")
            assigned_event_entity_ids: set[str] = set()
            assigned_event_actor_ids: set[str] = set()
            for event in assigned_events:
                entity_ref = str(event.get("entity_id", "") or "").strip()
                actor_ref = str(event.get("actor_id", "") or "").strip()
                if entity_ref:
                    assigned_event_entity_ids.add(entity_ref)
                if actor_ref:
                    assigned_event_actor_ids.add(actor_ref)
            assigned_event_cast_ids = {
                cid for ref in (assigned_event_actor_ids | assigned_event_entity_ids)
                for cid in registry_id_by_cast_id.get(ref, set())
            }
            assigned_event_cast_ids |= {
                ref for ref in (assigned_event_actor_ids | assigned_event_entity_ids)
                if ref in {str(item.get("character_id", "") or "").strip() for item in cast_records_data}
            }
            character_ids: list[str] = []
            for item in cast_records_data:
                cid = str(item.get("character_id", "") or "").strip()
                if not cid:
                    continue
                scene_numbers = {
                    int(v) for v in (item.get("on_screen_scenes", []) or [])
                    if isinstance(v, int) and not isinstance(v, bool)
                }
                if (
                    scene_numbers & assigned_set
                    or cid in assigned_event_cast_ids
                    or (not scene_numbers and 1 in assigned_set)
                ):
                    character_ids.append(cid)
            # A character with no on-screen scene and no stable event reference still needs coverage in one part.
            if 1 in assigned_set:
                for cid in all_cast_ids:
                    if cid in character_ids:
                        continue
                    item = next(
                        (entry for entry in cast_records_data if str(entry.get("character_id", "") or "").strip() == cid),
                        {},
                    )
                    scene_numbers = {
                        int(v) for v in (item.get("on_screen_scenes", []) or [])
                        if isinstance(v, int) and not isinstance(v, bool)
                    }
                    if not scene_numbers:
                        character_ids.append(cid)
            entity_ids: list[str] = []
            for item in registry_records_data:
                entity_id = str(item.get("entity_id", "") or "").strip()
                if not entity_id:
                    continue
                evidence_scenes = {
                    int(entry.get("scene", 0) or 0)
                    for entry in (item.get("evidence", []) or [])
                    if isinstance(entry, dict)
                }
                if (
                    evidence_scenes & assigned_set
                    or entity_id in assigned_event_entity_ids
                    or entity_id in assigned_event_actor_ids
                    or bool(registry_id_by_cast_id.get(entity_id, set()) & assigned_event_cast_ids)
                ):
                    entity_ids.append(entity_id)
            if 1 in assigned_set:
                for entity_id in all_entity_ids:
                    if entity_id in entity_ids:
                        continue
                    item = next(
                        (entry for entry in registry_records_data if str(entry.get("entity_id", "") or "").strip() == entity_id),
                        {},
                    )
                    evidence_scenes = {
                        int(entry.get("scene", 0) or 0)
                        for entry in (item.get("evidence", []) or [])
                        if isinstance(entry, dict)
                    }
                    if not (evidence_scenes & {int(n) for n in range(1, DIRECTOR_STORY_SCENES + 1)}):
                        entity_ids.append(entity_id)
            return {
                "scene_numbers": sorted(assigned),
                "character_ids": sorted(set(character_ids)),
                "state_event_ids": sorted(set(event_ids)),
                "pair_ids": sorted(set(pair_ids)),
                "entity_ids": sorted(set(entity_ids)),
            }

        def audit_part(assigned_scenes: list[int], part_index: int, parts_total: int):
            assigned = sorted(int(v) for v in assigned_scenes)
            assignment = assignment_for(assigned)
            story_assigned = "\n\n".join(
                f"[[SCENE_{number:02d}]] {paragraphs[number - 1]}" for number in assigned
            )
            payload = {
                "source_premise": self._compact_story_context(str(source_story or ""), max_chars=3000),
                "canonical_story_plan": plan_data,
                "audit_assignment": {
                    "part": part_index,
                    "parts": parts_total,
                    "scenes": assigned,
                    **{key: assignment[key] for key in (
                        "character_ids", "state_event_ids", "pair_ids", "entity_ids",
                    )},
                },
                "completed_story": story_assigned,
            }
            user_payload = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            result = self._chat_json(
                story_audit_system_prompt(),
                user_payload,
                minimum_completion=512,
                temperature=0.10,
                top_p=0.70,
                call_name="story_semantic_audit" if parts_total == 1 else f"story_semantic_audit_part_{part_index}_of_{parts_total}",
                max_completion=2400 if parts_total == 1 else 1600,
                json_mode=True,
                disable_thinking=True,
                response_schema=story_audit_schema(DIRECTOR_STORY_SCENES),
                seed=self._stage_seed(self._story_mode, "story_semantic_audit"),
            )
            findings, rejected = validate_story_audit_result(result, story, plan_data, DIRECTOR_STORY_SCENES)
            in_scope = []
            for finding in findings:
                if int(finding.get("scene_number", 0) or 0) not in assigned:
                    rejected.append(
                        f"finding for scene {finding.get('scene_number')} returned outside assigned scenes {assigned}"
                    )
                else:
                    in_scope.append(finding)
            coverage_ok, coverage_issues, coverage = validate_story_audit_coverage(
                result, plan_data, DIRECTOR_STORY_SCENES, assigned,
                assigned_character_ids=assignment["character_ids"],
                assigned_state_event_ids=assignment["state_event_ids"],
                assigned_pair_ids=assignment["pair_ids"],
                assigned_entity_ids=assignment["entity_ids"],
            )
            if not coverage_ok:
                raise SemanticAuditIncompleteError("Qwen semantic audit coverage invalid: " + "; ".join(coverage_issues))
            entity_assessments, entity_review_notes = validate_entity_assessments(
                result, story, plan_data, DIRECTOR_STORY_SCENES,
                assigned_entity_ids=assignment["entity_ids"],
            )
            for note in entity_review_notes:
                if "assessment rejected" in note:
                    rejected.append(note)
            for assessment in entity_assessments:
                if assessment.get("discovered_material"):
                    rejected.append(
                        f"ENTITY_AUDIT_DISCOVERED_MATERIAL: {assessment.get('entity_id')!r} "
                        f"{assessment.get('canonical_name')!r} requires canonical registry repair or "
                        "a non-material Qwen reclassification"
                    )
                if assessment.get("outside_assignment"):
                    rejected.append(
                        f"ENTITY_AUDIT_OUTSIDE_ASSIGNMENT: {assessment.get('entity_id')!r} "
                        "was assessed outside this part's assignment"
                    )
            raw_verdict = str(result.get("verdict", "review") if isinstance(result, dict) else "review")
            return {
                "findings": in_scope,
                "rejected": rejected,
                "entity_assessments": entity_assessments,
                "entity_review_notes": entity_review_notes,
                "coverage": coverage,
                "verdict": raw_verdict,
            }

        def is_truncation_error(exc: Exception) -> bool:
            if isinstance(exc, (OutputTruncatedError, QwenJsonTruncated, StoryTruncated)):
                return True
            # Only genuine completion-limit evidence may split the audit; schema,
            # JSON, transport, timeout and semantic failures must never be retried as
            # if the model had been truncated.
            text = str(exc).casefold()
            return any(marker in text for marker in (
                "finish_reason=length", "finish reason: length", "hit its token ceiling",
                "hit the completion limit", "token ceiling",
            ))

        part_counter = [0]
        def run_bounded(assigned_scenes: list[int], parts_total: int):
            if assigned_scenes:
                part_counter[0] += 1
                part_index = part_counter[0]
                try:
                    return [audit_part(assigned_scenes, part_index, parts_total)]
                except Exception as exc:
                    if not is_truncation_error(exc) or len(assigned_scenes) <= 1:
                        raise
                    middle = len(assigned_scenes) // 2
                    left = assigned_scenes[:middle]
                    right = assigned_scenes[middle:]
                    return (
                        run_bounded(left, parts_total + 1)
                        + run_bounded(right, parts_total + 1)
                    )
            return []

        if getattr(self, "_vllm_session", None) is None:
            part_counter[0] += 1
        all_scenes = list(range(1, DIRECTOR_STORY_SCENES + 1))
        try:
            parts = run_bounded(all_scenes, 1)
        except Exception as exc:
            self._last_story_semantic_audit = {
                "status": "unavailable",
                "verification_status": "UNVERIFIED",
                "findings": [],
                "rejected_findings": [f"{type(exc).__name__}: {exc}"],
                "coverage_verified": False,
                "plan_fingerprint": story_blueprint.fingerprint,
            }
            raise SemanticAuditIncompleteError(
                f"Required Qwen semantic story audit could not complete: {type(exc).__name__}: {exc}"
            ) from exc

        findings = []
        rejected = []
        assessments = []
        notes = []
        seen_findings = set()
        seen_assessments = set()
        for part in parts:
            rejected.extend(part["rejected"])
            for finding in part["findings"]:
                key = (
                    finding.get("code"), finding.get("scene_number"),
                    finding.get("story_quote"), finding.get("earlier_quote"),
                )
                if key not in seen_findings:
                    seen_findings.add(key)
                    findings.append(finding)
            for assessment in part["entity_assessments"]:
                key = (
                    assessment.get("entity_id"), assessment.get("canonical_name"),
                    assessment.get("scene_number"), assessment.get("story_quote"),
                )
                if key not in seen_assessments:
                    seen_assessments.add(key)
                    assessments.append(assessment)
            for note in part["entity_review_notes"]:
                if note not in notes:
                    notes.append(note)
        from planner.story_semantic_audit import resolve_material_discoveries
        material_resolution = resolve_material_discoveries(assessments)
        if material_resolution["status"] == "rejected":
            material_note = (
                "ENTITY_AUDIT_DISCOVERED_MATERIAL: material discovered entity id(s) "
                + ", ".join(repr(value) for value in material_resolution["entity_ids"])
                + " require canonical registry repair or story rejection; production cannot proceed"
            )
            if material_note not in rejected:
                rejected.append(material_note)
        merged_coverage = {
            "scene_numbers": sorted({n for part in parts for n in part["coverage"]["scene_numbers"]}),
            "character_ids": sorted({c for part in parts for c in part["coverage"]["character_ids"]}),
            "state_event_ids": sorted({i for part in parts for i in part["coverage"]["state_event_ids"]}),
            "pair_ids": sorted({i for part in parts for i in part["coverage"]["pair_ids"]}),
            "entity_ids": sorted({e for part in parts for e in part["coverage"].get("entity_ids", [])}),
        }
        merged_result = {"coverage": merged_coverage}
        coverage_ok, coverage_issues, _coverage = validate_story_audit_coverage(
            merged_result, plan_data, DIRECTOR_STORY_SCENES, all_scenes,
            assigned_character_ids=all_cast_ids,
            assigned_entity_ids=all_entity_ids,
        )
        if not coverage_ok:
            self._last_story_semantic_audit = {
                "status": "unavailable",
                "verification_status": "UNVERIFIED",
                "findings": findings,
                "rejected_findings": rejected + coverage_issues,
                "coverage": merged_coverage,
                "coverage_verified": False,
                "plan_fingerprint": story_blueprint.fingerprint,
            }
            raise SemanticAuditIncompleteError("Qwen semantic audit merged coverage is incomplete: " + "; ".join(coverage_issues))
        feedback = format_story_audit_feedback(findings)
        raw_verdict = "pass" if all(part["verdict"] == "pass" for part in parts) else "review"
        if rejected or material_resolution["status"] == "rejected":
            audit_status = "unverified_findings"
        elif findings:
            audit_status = "review"
        elif raw_verdict == "pass":
            audit_status = "pass"
        else:
            audit_status = "review"
        verification_status = (
            "VERIFIED" if audit_status == "pass"
            else "REJECTED" if audit_status == "review" or audit_status == "unverified_findings"
            else "UNVERIFIED"
        )
        self._last_story_semantic_audit = {
            "status": audit_status,
            "verification_status": verification_status,
            "verdict": raw_verdict,
            "findings": findings,
            "rejected_findings": rejected,
            "coverage": merged_coverage,
            "coverage_verified": True,
            "verified_finding_count": len(findings),
            "blocking_finding_count": len(feedback),
            "entity_assessments": assessments,
            "entity_review_notes": notes,
            "material_discovery_resolution": material_resolution,
            "entity_assessment_count": len(assessments),
            "entity_review_count": sum(
                1 for item in assessments
                if item.get("classification_status") != "confirmed" or item.get("classification_conflict")
            ),
            "plan_fingerprint": story_blueprint.fingerprint,
        }
        if notes:
            self._last_story_quality_warnings.extend(
                f"Entity classification review: {note}" for note in notes
            )
        print(
            f"[QWEN] story_semantic_audit status={self._last_story_semantic_audit['status']} "
            f"verification={self._last_story_semantic_audit['verification_status']} "
            f"verified_findings={len(findings)} blocking={len(feedback)} rejected_unverified={len(rejected)} "
            f"coverage_scenes={len(merged_coverage['scene_numbers'])} entity_assessments={len(assessments)}",
            flush=True,
        )
        if audit_status != "pass":
            detail = "; ".join(str(item) for item in feedback[:8]) or "; ".join(rejected[:8]) or "audit did not verify the story"
            return [structural_finding(
                f"SEMANTIC_AUDIT [{audit_status}]: {detail}",
                code="semantic_audit",
                scenes=tuple(sorted({
                    int(item.get("scene_number", 0) or 0)
                    for item in findings if isinstance(item, dict) and item.get("scene_number")
                })),
                entity_ids=tuple(material_resolution.get("entity_ids", ())),
            )]
        return []

    def _record_diagnostic_audit_incomplete(self, reason: str) -> None:
        """Report incomplete diagnostic semantic coverage without inventing findings or data."""
        audit = dict(getattr(self, "_last_story_semantic_audit", {}) or {})
        audit["findings"] = list(audit.get("findings", []) or [])
        audit["diagnostic_only"] = True
        audit["verification_status"] = "DIAGNOSTIC_ONLY"
        audit["diagnostic_complete"] = False
        audit["status"] = "diagnostic_only_incomplete"
        audit["coverage_verified"] = bool(audit.get("coverage_verified"))
        audit["incomplete_coverage_reason"] = str(reason)
        audit["rejected_findings"] = list(dict.fromkeys([
            *(audit.get("rejected_findings", []) or []),
            str(reason),
        ]))
        self._last_story_semantic_audit = audit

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
            "revision=disabled infrastructure_retries=0 repairs=0",
            flush=True,
        )
        part_kwargs = dict(
            mode=mode, call_name=call_name, failure_prefix=failure_prefix, budget=story_budget,
            min_tokens=story_min_output_tokens, temperature=temperature, top_p=top_p,
        )
        self._emit_progress("Author", "writing 12 scene blocks")
        raw, original = self._author_write_part(story_system, story_user, **part_kwargs)
        self._last_story_raw_output = original

        raw = self._strip_story_markdown_emphasis(raw)
        raw, cleanup_reason = self._strip_story_nonprose_tail(raw)
        if cleanup_reason:
            self._last_story_cleanup_events.append(cleanup_reason)
            print(f"[QWEN] story_cleanup={cleanup_reason}", flush=True)
        self._last_story_draft = str(raw or "")
        try:
            raw = self._coerce_story_to_scene_paragraphs(raw)
        except ValueError as exc:
            if story_blueprint is not None and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
                self._record_diagnostic_audit_incomplete(failure_prefix + str(exc))
            raise SemanticContractRejectedError(failure_prefix + str(exc)) from exc
        if not str(raw or "").strip():
            if story_blueprint is not None and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
                self._record_diagnostic_audit_incomplete(failure_prefix + "Qwen returned an empty story after non-prose cleanup.")
            raise SemanticContractRejectedError(failure_prefix + "Qwen returned an empty story after non-prose cleanup.")
        initial_blocks, initial_block_error = self._story_scene_blocks_for_validation(raw)
        self._last_story_draft = str(raw or "")
        if initial_block_error:
            if story_blueprint is not None and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
                self._record_diagnostic_audit_incomplete(failure_prefix + initial_block_error)
            raise SemanticContractRejectedError(failure_prefix + initial_block_error)
        self._last_story_draft = raw

        # Log output length before cleanup. The acceptance floor is checked after cleanup,
        # so harmless deterministic cleanup cannot leave a too-short story marked successful.
        usable_words = count_words(raw)
        self._last_story_word_counts["after_raw_prose_normalization"] = usable_words
        self._last_story_scene_word_counts = {
            f"scene_{index:02d}": count_words(paragraph)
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
        except RuntimeError as validation_exc:
            self._last_story_draft = str(candidate or "")
            if story_blueprint is not None and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE) and str(candidate or "").strip():
                try:
                    diagnostic_findings = self._audit_story_semantics(candidate, story_blueprint, user_input)
                except Exception as audit_exc:
                    audit = dict(getattr(self, "_last_story_semantic_audit", {}) or {})
                    audit["findings"] = list(audit.get("findings", []) or [])
                    audit["diagnostic_only"] = True
                    audit["verification_status"] = "DIAGNOSTIC_ONLY"
                    audit["diagnostic_complete"] = False
                    audit["coverage_verified"] = bool(audit.get("coverage_verified"))
                    audit["incomplete_coverage_reason"] = f"{type(audit_exc).__name__}: {audit_exc}"
                    audit["rejected_findings"] = list(dict.fromkeys([
                        *(audit.get("rejected_findings", []) or []),
                        f"{type(audit_exc).__name__}: {audit_exc}",
                    ]))
                    self._last_story_semantic_audit = audit
                else:
                    audit = dict(getattr(self, "_last_story_semantic_audit", {}) or {})
                    audit["diagnostic_only"] = True
                    audit["verification_status"] = "DIAGNOSTIC_ONLY"
                    audit["diagnostic_complete"] = bool(audit.get("coverage_verified"))
                    audit["diagnostic_findings"] = list(diagnostic_findings or [])
                    audit["findings"] = list(audit.get("findings", []) or [])
                    if diagnostic_findings and not audit["findings"]:
                        audit["findings"] = [
                            {"code": "semantic_audit", "message": str(item)}
                            if not isinstance(item, dict) else item
                            for item in diagnostic_findings
                        ]
                    self._last_story_semantic_audit = audit
            self._last_story_quality_errors = list(dict.fromkeys([
                *(getattr(self, "_last_story_quality_errors", None) or []),
                str(validation_exc),
            ]))
            raise SemanticContractRejectedError(str(validation_exc)) from validation_exc

        # Preserve the Author's story verbatim. An exact repeated final sentence is
        # reported to the quality/audit layer for Qwen review, never silently edited.
        candidate, _removed_duplicate_ending = self._trim_repeated_terminal_sentence(candidate)
        if self._detect_repeated_terminal_sentence(candidate):
            warning = (
                "Author story repeats its exact final sentence; preserved verbatim for "
                "Qwen semantic-audit and quality review"
            )
            self._last_story_contract_warnings = list(dict.fromkeys([
                *(getattr(self, "_last_story_contract_warnings", None) or []), warning,
            ]))
            self._last_story_quality_warnings = list(dict.fromkeys([
                *(getattr(self, "_last_story_quality_warnings", None) or []), warning,
            ]))
            print("[QWEN] story_audit=repeated_terminal_sentence_detected", flush=True)

        self._last_story_draft = str(candidate or "")
        word_count = count_words(candidate)
        self._last_story_word_counts["after_cleanup"] = word_count
        print(f"[QWEN] story_length_after_cleanup words={word_count}", flush=True)
        if candidate and not self._ends_cleanly(candidate):
            trimmed = self._trim_to_last_sentence(candidate)
            if not trimmed:
                if story_blueprint is not None and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
                    self._record_diagnostic_audit_incomplete(
                        failure_prefix + "The cleaned story ends mid-sentence and cannot be safely trimmed "
                        "without a safe complete-sentence boundary."
                    )
                raise SemanticContractRejectedError(
                    failure_prefix + "The cleaned story ends mid-sentence and cannot be safely trimmed "
                    "without a safe complete-sentence boundary. No local retry or repair was attempted; "
                    "no Author prose revision is performed."
                )
            candidate = trimmed
            self._last_story_draft = str(candidate or "")
            word_count = count_words(candidate)
        final_blocks, final_block_error = self._story_scene_blocks_for_validation(candidate)
        if final_block_error:
            if story_blueprint is not None and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
                self._record_diagnostic_audit_incomplete(failure_prefix + final_block_error)
            raise SemanticContractRejectedError(failure_prefix + final_block_error)
        self._last_story_scene_word_counts = {
            f"scene_{index:02d}": count_words(paragraph)
            for index, paragraph in enumerate(final_blocks, 1) if paragraph.strip()
        }
        structural_errors: list[str] = []
        if word_count < self._story_min_words:
            reason = (
                f"Final story has {word_count} words, below the configured minimum of "
                f"{self._story_min_words}. Under-minimum word count alone is not Author-revision-eligible; "
                "the existing conditional revision remains reserved for its configured quality/continuity findings."
            )
            self._last_story_quality_errors = [reason]
            structural_errors.append(reason)
        if len(final_blocks) != DIRECTOR_STORY_SCENES:
            structural_errors.append(
                failure_prefix
                + f"Final story topology must contain exactly {DIRECTOR_STORY_SCENES} scene blocks "
                f"(got {len(final_blocks)}). No local paragraph reshaping was attempted; "
                "no Author prose revision is performed."
            )
        # Run the completion contract again after deterministic quote/stock cleanup.
        # It is local validation only; no repair request is ever sent.
        try:
            self._validate_story_completion_contract(mode, candidate)
        except RuntimeError as completion_exc:
            structural_errors.append(str(completion_exc))
        blocking = self._story_hard_quality_errors(candidate, story_blueprint, user_input)
        if structural_errors:
            blocking = list(dict.fromkeys([*structural_errors, *blocking]))
        audit_enabled = story_blueprint is not None and mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE)

        if audit_enabled and blocking:
            # Diagnostic semantic audit on structural failure: findings and coverage
            # are recorded as DIAGNOSTIC_ONLY, never accepted as production verification.
            try:
                diagnostic_findings = self._audit_story_semantics(candidate, story_blueprint, user_input)
            except Exception as audit_exc:
                audit = dict(getattr(self, "_last_story_semantic_audit", {}) or {})
                audit["findings"] = list(audit.get("findings", []) or [])
                audit["diagnostic_only"] = True
                audit["verification_status"] = "DIAGNOSTIC_ONLY"
                audit["diagnostic_complete"] = False
                audit["coverage_verified"] = bool(audit.get("coverage_verified"))
                audit["incomplete_coverage_reason"] = f"{type(audit_exc).__name__}: {audit_exc}"
                audit["rejected_findings"] = list(dict.fromkeys([
                    *(audit.get("rejected_findings", []) or []),
                    f"{type(audit_exc).__name__}: {audit_exc}",
                ]))
                self._last_story_semantic_audit = audit
            else:
                audit = dict(getattr(self, "_last_story_semantic_audit", {}) or {})
                audit["diagnostic_only"] = True
                audit["verification_status"] = "DIAGNOSTIC_ONLY"
                audit["diagnostic_complete"] = bool(audit.get("coverage_verified"))
                audit["diagnostic_findings"] = list(diagnostic_findings or [])
                audit["findings"] = list(audit.get("findings", []) or [])
                if diagnostic_findings and not audit["findings"]:
                    audit["findings"] = [
                        {"code": "semantic_audit", "message": str(item)}
                        if not isinstance(item, dict) else item
                        for item in diagnostic_findings
                    ]
                self._last_story_semantic_audit = audit
                blocking = list(dict.fromkeys([*blocking, *diagnostic_findings]))
            self._last_story_quality_errors = list(blocking)
            detail = "; ".join(str(item) for item in blocking[:12])
            if structural_errors:
                raise SemanticContractRejectedError(
                    detail + ". No local repair or Author prose revision is performed. "
                    "The diagnostic semantic audit is DIAGNOSTIC_ONLY and cannot promote a structurally invalid story."
                )
            raise SemanticContractRejectedError(
                failure_prefix + "hard story-quality gate rejected the single Author draft: "
                + detail + ". No local repair or Author prose revision is performed. "
                "The diagnostic semantic audit is DIAGNOSTIC_ONLY."
            )

        if audit_enabled:
            try:
                blocking.extend(self._audit_story_semantics(candidate, story_blueprint, user_input))
            except Exception as audit_exc:
                self._last_story_semantic_audit = {
                    "status": "unavailable",
                    "verification_status": "UNVERIFIED",
                    "findings": [],
                    "rejected_findings": [f"{type(audit_exc).__name__}: {audit_exc}"],
                    "coverage_verified": False,
                    "plan_fingerprint": story_blueprint.fingerprint,
                }
                self._last_story_quality_errors = [str(audit_exc)]
                raise SemanticAuditIncompleteError(
                    f"Required Qwen semantic story audit could not complete: {type(audit_exc).__name__}: {audit_exc}"
                ) from audit_exc
        if audit_enabled:
            audit = getattr(self, "_last_story_semantic_audit", {}) or {}
            if str(audit.get("status", "") or "") != "pass" or not audit.get("coverage_verified"):
                note = (
                    "Qwen semantic story audit did not verify the story: "
                    f"status={audit.get('status')}; rejected={list(audit.get('rejected_findings', []) or [])[:6]}"
                )
                self._last_story_quality_errors = list(blocking) + [note]
                if blocking:
                    raise SemanticContractRejectedError(
                        failure_prefix + "hard story-quality gate rejected the single Author draft: "
                        + "; ".join(str(item) for item in blocking[:12]) + "; " + note
                        + ". No local repair or Author prose revision is performed."
                    )
                if not audit.get("coverage_verified"):
                    raise SemanticAuditIncompleteError(failure_prefix + note)
                raise SemanticContractRejectedError(failure_prefix + note)
        self._last_story_quality_errors = list(blocking)
        if blocking:
            raise SemanticContractRejectedError(
                failure_prefix + "hard story-quality gate rejected the single Author draft: "
                + "; ".join(str(item) for item in blocking[:12])
                + ". No local repair or Author prose revision is performed."
            )
        return candidate, True

    def _story_hard_quality_errors(
        self,
        story: str,
        story_blueprint: StoryPlan | None,
        source_story: str = "",
    ) -> list[str]:
        """Deterministic hard gates for duplication, dialogue fit and grounding."""
        self._last_story_contract_warnings = list(getattr(self, "_last_story_contract_warnings", None) or [])
        paragraphs, block_error = self._story_scene_blocks_for_validation(story)
        errors: list[str] = []
        advisories: list[str] = []
        if block_error:
            return [structural_finding(str(block_error), code="scene_topology")]

        for scene_index, paragraph in enumerate(paragraphs, 1):
            quotes = [
                span["content"] for span in find_quote_spans(paragraph)
                if span["full_start"] < len(paragraph) and paragraph[span["full_start"]] in ('"', '“')
            ]
            if len(quotes) > 2:
                errors.append(structural_finding(
                    f"scene {scene_index:02d} has {len(quotes)} spoken quote pairs (maximum 2)",
                    code="dialogue_limit", scenes=(scene_index,),
                ))
            if any(greedy_token_count(quote) > 9 for quote in quotes):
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

        if advisories:
            self._last_story_contract_warnings = list(dict.fromkeys(advisories))
        if advisories:
            existing = list(getattr(self, "_last_story_quality_warnings", []) or [])
            self._last_story_quality_warnings = list(dict.fromkeys([*existing, *advisories]))
        return list(dict.fromkeys(errors))
