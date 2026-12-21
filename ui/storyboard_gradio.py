from __future__ import annotations

import json
import os
import sys
import threading
import traceback
import uuid
from datetime import datetime
from pathlib import Path

ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )


from pipeline.job_queue import ProductionJobQueue
from pipeline.production_plan_store import ProductionPlanStore
from pipeline.timeline import ProductionTimeline
from pipeline.dialogue_timeline import DialogueTimeline
from pipeline.runtime_diagnostics import RuntimeDiagnostics
from pipeline.production_checkpoint import ProductionCheckpoint
from pipeline.retake_manager import RetakeManager
from ui.shot_view_model import shot_choices, render_shot_card
from planner.config import (
    RUNTIME,
    STORYBOARD_HOST,
    STORYBOARD_PORT,
    storyboard_share_enabled,
)


SESSIONS_ROOT = (
    ROOT
    / "data"
    / "production"
    / "sessions"
)


class ProductionController:

    def __init__(self):

        self._lock = (
            threading.Lock()
        )
        self._job_queue = ProductionJobQueue(
            ROOT / "data" / "production" / "jobs.sqlite3"
        )
        self._plan_store = ProductionPlanStore()
        self._job_queue.recover_stale(max_age_seconds=21600.0)
        self._job_queue.reconcile_plan_states(self._plan_store)
        self._queue_stop = threading.Event()
        self._queue_thread = threading.Thread(
            target=self._queue_worker_loop,
            name="h3-production-queue",
            daemon=True,
        )
        self._queue_thread.start()

    @staticmethod
    def _production_id() -> str:

        return (
            "production_"
            + datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )
            + "_"
            + uuid.uuid4().hex[:12]
        )

    @staticmethod
    def _session_dir(
        production_id: str,
    ) -> Path:

        path = (
            SESSIONS_ROOT
            / production_id
        )

        path.mkdir(
            parents=True,
            exist_ok=True,
        )

        return path

    @staticmethod
    def _save_session_plan(
        plan: dict,
    ) -> tuple[str, Path]:

        production_id = str(
            plan.get(
                "production_id",
                "",
            )
            or ""
        ).strip()

        if not production_id:

            production_id = (
                ProductionController
                ._production_id()
            )

        plan[
            "production_id"
        ] = production_id

        session_dir = (
            ProductionController
            ._session_dir(
                production_id
            )
        )

        plan_path = (
            session_dir
            / "story_preview.json"
        )

        ProductionPlanStore.atomic_save_unlocked(
            plan_path,
            plan,
        )

        return (
            production_id,
            plan_path,
        )

    # ========================================================
    # SAVED DRAFTS
    # ========================================================

    @staticmethod
    def _draft_label(
        plan: dict,
        path: Path,
    ) -> str:

        mode = str(
            plan.get(
                "input_mode",
                "",
            )
            or ""
        )

        mode_labels = {
            "local_qwen": "Local Qwen",
            "groq": "Groq",
            "imported_json": "Imported JSON",
        }

        label = mode_labels.get(
            mode,
            mode,
        )

        production_id = str(
            plan.get(
                "production_id",
                path.parent.name,
            )
        )

        return (
            f"{label} — "
            f"{production_id}"
        )

    @classmethod
    def _saved_drafts(
        cls,
    ) -> list[tuple[str, str]]:

        if not SESSIONS_ROOT.exists():
            return []

        drafts: list[tuple[str, str]] = []

        for session_dir in (
            SESSIONS_ROOT.iterdir()
        ):

            if not session_dir.is_dir():
                continue

            plan_path = (
                session_dir
                / "story_preview.json"
            )

            if not plan_path.is_file():
                continue

            try:

                plan = json.loads(
                    plan_path.read_text(
                        encoding="utf-8"
                    )
                )

            except (
                OSError,
                json.JSONDecodeError,
            ):

                continue

            if not isinstance(
                plan,
                dict,
            ):

                continue

            drafts.append(
                (
                    cls._draft_label(
                        plan,
                        plan_path,
                    ),
                    str(
                        plan_path
                    ),
                )
            )

        drafts.sort(
            key=lambda item: (
                Path(
                    item[1]
                ).stat().st_mtime
            ),
            reverse=True,
        )

        return drafts

    @classmethod
    def _draft_choices(
        cls,
    ) -> list[str]:

        return [
            label
            for label, _ in cls._saved_drafts()
        ]

    @classmethod
    def _draft_path_from_label(
        cls,
        label: str | None,
    ) -> str:

        wanted = str(
            label or ""
        ).strip()

        if not wanted:
            return ""

        for current_label, path in (
            cls._saved_drafts()
        ):

            if current_label == wanted:
                return path

        return ""

    @staticmethod
    def _load_plan(
        plan_path_value: str,
    ) -> tuple[dict, Path]:

        value = str(
            plan_path_value or ""
        ).strip()

        if not value:

            raise RuntimeError(
                "No saved storyboard was selected."
            )

        plan_path = (
            Path(value)
            .resolve()
        )

        try:

            plan_path.relative_to(
                SESSIONS_ROOT.resolve()
            )

        except ValueError as exc:

            raise RuntimeError(
                "Selected storyboard is outside "
                "the managed session directory."
            ) from exc

        if not plan_path.is_file():

            raise FileNotFoundError(
                plan_path
            )

        try:

            plan = json.loads(
                plan_path.read_text(
                    encoding="utf-8"
                )
            )

        except json.JSONDecodeError as exc:

            raise RuntimeError(
                "Saved storyboard is invalid JSON."
            ) from exc

        if not isinstance(
            plan,
            dict,
        ):

            raise RuntimeError(
                "Saved storyboard must be a JSON object."
            )

        return (
            plan,
            plan_path,
        )

    @staticmethod
    def _safe_name(value: str) -> str:
        """Sanitize a string for safe use as a filesystem directory name."""
        text = str(value or "").strip()
        cleaned = "".join(
            char if (char.isalnum() or char in "._-") else "_"
            for char in text
        )
        return cleaned[:96] or "production"

    @staticmethod
    def _render_plan(
        plan: dict,
        plan_path: Path,
    ):

        characters = (
            plan.get(
                "characters",
                [],
            )
            or []
        )

        scenes = (
            plan.get(
                "scenes",
                [],
            )
            or []
        )

        shots = (
            plan.get(
                "shots",
                [],
            )
            or []
        )

        mode = str(
            plan.get(
                "input_mode",
                "",
            )
            or ""
        )

        production_id = str(
            plan.get(
                "production_id",
                plan_path.parent.name,
            )
        )

        character_text = "\n\n".join(
            (
                f"### {character.get('name', '')}\n"
                f"**Role:** {character.get('role', '')}\n\n"
                f"{character.get('description', '')}\n\n"
                f"**Personality:** "
                f"{character.get('personality', '')}\n\n"
                f"**Appearance:** "
                f"{json.dumps(character.get('appearance', {}), ensure_ascii=False)}\n\n"
                f"**Continuity:** "
                f"{', '.join(character.get('continuity_rules', []) or [])}"
            )
            for character
            in characters
        )

        if not character_text:

            character_text = (
                "No named characters are required "
                "for this story."
            )

        scene_text = "\n\n".join(
            (
                f"### {scene.get('scene_id', '')} — "
                f"{scene.get('title', '') or scene.get('location', '')}\n\n"
                f"{scene.get('description', '')}\n\n"
                f"**Location:** {scene.get('location', '')}\n"
                f"**Time:** {scene.get('time_of_day', '')}\n"
                f"**Weather:** {scene.get('weather', '')}\n"
                f"**Atmosphere:** {scene.get('atmosphere', '')}\n"
                f"**Mood:** {scene.get('mood', '')}\n"
                f"**Lighting:** {scene.get('lighting', '')}\n"
                f"**Color Temperature:** "
                f"{scene.get('color_temperature', '')}\n"
                f"**Environment Details:** "
                f"{', '.join(scene.get('environment_details', []) or [])}\n"
                f"**Key Props:** "
                f"{', '.join(scene.get('key_props', []) or [])}\n"
                f"**Characters:** "
                f"{', '.join(scene.get('characters', []) or [])}\n\n"
                f"**Continuity:** "
                f"{scene.get('continuity_notes', '')}"
            )
            for scene
            in scenes
        )

        shot_text = "\n\n".join(
            (
                f"### {shot.get('shot_id', '')}\n"
                f"**Scene:** {shot.get('scene_id', '')}\n"
                f"**Duration:** "
                f"{shot.get('duration_seconds', '')} sec\n"
                f"**Characters:** "
                f"{', '.join(shot.get('characters', []) or [])}\n"
                f"**Camera:** "
                f"{shot.get('camera_shot', '')}\n"
                f"**Movement:** "
                f"{shot.get('camera_movement', '')}\n"
                f"**Lens / DOF:** "
                f"{shot.get('lens_and_depth_of_field', '')}\n"
                f"**Composition:** "
                f"{shot.get('composition_notes', '')}\n"
                f"**Lighting:** "
                f"{shot.get('lighting', '')}\n"
                f"**Color Temperature:** "
                f"{shot.get('color_temperature', '')}\n"
                f"**Mood:** "
                f"{shot.get('mood', '')}\n"
                f"**Action:** "
                f"{shot.get('action', '')}\n\n"
                f"**Visual Direction:** "
                f"{shot.get('detailed_description', '') or shot.get('visual_prompt', '')}\n\n"
                f"**Soundscape:** "
                f"{shot.get('overall_soundscape', '')}\n"
                f"**Music:** "
                f"{shot.get('non_diegetic_music', '')}\n"
                f"**Dialogue:** "
                f"{shot.get('speech_text', '')}\n"
                f"**Continuity:** "
                f"{shot.get('continuity_notes', '')}\n"
                f"**Continuity Mode:** {shot.get('continuity_mode', 'chained')}\n"
                f"**QA:** {json.dumps(shot.get('quality_gate', {}) or {}, ensure_ascii=False)}\n"
                f"**Retake Recommended:** {bool(shot.get('retake_recommended', False))}"
            )
            for shot
            in shots
        )

        visual_language = (
            plan.get(
                "visual_language",
                {},
            )
            or {}
        )

        if visual_language:

            visual_language_text = (
                "\n\n### VISUAL LANGUAGE\n\n"
                f"**Genre / Tone:** "
                f"{visual_language.get('genre_tone', '')}\n\n"
                f"**Color Palette:** "
                f"{visual_language.get('color_palette', '')}\n\n"
                f"**Lighting Philosophy:** "
                f"{visual_language.get('lighting_philosophy', '')}\n\n"
                f"**Camera Philosophy:** "
                f"{visual_language.get('camera_philosophy', '')}\n\n"
                f"**Pacing:** "
                f"{visual_language.get('pacing', '')}"
            )

        else:

            visual_language_text = (
                "\n\n### VISUAL LANGUAGE\n\n"
                "Not available for this storyboard "
                "(director did not run, or this draft "
                "predates the visual language feature)."
            )

        summary = (
            "### STORYBOARD READY\n\n"
            f"**Production ID:** `{production_id}`\n\n"
            f"**Mode:** `{mode}`\n\n"
            f"**Characters:** {len(characters)}\n\n"
            f"**Scenes:** {len(scenes)}\n\n"
            f"**Shots:** {len(shots)}\n\n"
            f"**Production profile:** "
            f"{plan.get('profile', 'base')}\n\n"
            f"**Workflow:** "
            f"{plan.get('workflow_mode', 'auto')}\n\n"
            f"**Upscale:** "
            f"{'enabled' if plan.get('upscale_enabled', False) else 'disabled'}\n\n"
            f"**Delivery:** "
            f"{plan.get('delivery_width', 1280)}×"
            f"{plan.get('delivery_height', 720)} @ "
            f"{plan.get('delivery_fps', 24)} FPS"
            f"{visual_language_text}"
        )
        approval = (
            plan.get(
                "approval",
                {},
            )
            or {}
        )

        status = (
            "READY — review the storyboard, "
            "then approve it."
        )

        if (
            approval.get(
                "status"
            )
            == "completed"
        ):

            status = (
                "### COMPLETE\n"
                "This production has already completed."
            )

        return (
            summary,
            character_text,
            scene_text,
            shot_text,
            status,
            plan.get(
                "final_video"
            ),
            str(
                plan_path
            ),
        )

    # ========================================================
    # GENERATION
    # ========================================================

    def generate_groq_story(self, instruction: str, api_key: str = "") -> str:
        instruction = str(instruction or "").strip()
        if not instruction:
            raise ValueError("Enter a Groq story instruction first.")
        from planner.groq_provider import GroqProvider
        return GroqProvider(api_key=str(api_key or "") or None).generate_story(instruction)

    def resume_production(self, production_id: str):
        production_id = str(production_id or "").strip()
        if not production_id:
            raise RuntimeError("Enter an existing Production ID to resume.")
        store = ProductionCheckpoint(ROOT)
        state = store.load(production_id)
        plan = state.get("production_plan") or {}
        if not isinstance(plan, dict) or not plan.get("shots"):
            raise RuntimeError("Checkpoint contains no saved production plan.")
        from planner.production_schema import PRODUCTION_SCHEMA_VERSION
        version = str(plan.get("production_schema_version") or "")
        if version and version != PRODUCTION_SCHEMA_VERSION:
            raise RuntimeError(f"Incompatible checkpoint schema_version {version!r}; start a new production.")
        plan["production_id"] = production_id
        plan_path = store.session_dir(production_id) / "story_preview.json"
        summary, character_text, scene_text, shot_text, status, final_video, stored_path = self._render_plan(plan, plan_path)
        return (summary, character_text, scene_text, shot_text, status, final_video, stored_path,
                self._draft_choices(), {})

    def retry_finalization(self, production_id: str):
        """Retry a failed production-plan finalization without rerunning Qwen/Groq."""
        production_id = str(production_id or "").strip()
        if not production_id:
            raise RuntimeError("Enter the Production ID whose finalization failed.")
        if not self._lock.acquire(blocking=False):
            return (
                "### BUSY\nAnother production operation is running.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )
        try:
            from pipeline.production_orchestrator import ProductionOrchestrator
            from pipeline.production_checkpoint import ProductionCheckpoint

            orchestrator = ProductionOrchestrator()
            plan = orchestrator.retry_failed_finalization(
                production_id,
                progress_callback=lambda stage, detail="": print(
                    f"[FINALIZATION RETRY] {stage} {detail}".strip(), flush=True
                ),
            )
            store = ProductionCheckpoint(ROOT)
            plan_path = store.session_dir(production_id) / "story_preview.json"
            summary, character_text, scene_text, shot_text, status, final_video, stored_path = (
                self._render_plan(plan, plan_path)
            )
            return (
                summary, character_text, scene_text, shot_text, status, final_video, stored_path,
                self._draft_choices(), plan.get("_qwen_story_metrics", {}) or {},
            )
        except Exception as exc:
            details = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
            visible = str(exc).replace("\n", " ").strip()[:360]
            return (
                f"### FINALIZATION RETRY FAILED\n\n**{type(exc).__name__}:** {visible}",
                "", "", "", f"```text\n{details}\n```", None, "", self._draft_choices(), {},
            )
        finally:
            self._lock.release()

    def generate_storyboard(
        self,
        story: str,
        mode: str,
        progress_callback=None,
        instruction: str = "",
        production_json: str = "",
        api_key: str = "",
    ):

        story = str(
            story or ""
        ).strip()
        mode = str(mode or "local_qwen").strip()
        instruction = str(instruction or "").strip()
        production_json = str(production_json or "").strip()

        if mode not in {"local_qwen", "groq", "imported_json"}:
            return (
                "### ERROR\nUnknown production input mode. Use local_qwen, groq, or imported_json.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )

        if mode == "imported_json" and not production_json:
            return (
                "### ERROR\nPlease paste production JSON.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )
        if mode == "groq" and not story:
            return (
                "### ERROR\nClick Generate Story first, review/edit the story, then convert it.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )
        if mode == "local_qwen" and not story:
            return (
                "### ERROR\nPlease paste a completed story; local Qwen converts it and does not expand premises into stories.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )

        if not self._lock.acquire(
            blocking=False
        ):

            return (
                "### BUSY\nAnother production operation is running.",
                "",
                "",
                "",
                "",
                None,
                "",
                self._draft_choices(),
                {},
            )

        orchestrator = None

        try:

            from pipeline.production_orchestrator import ProductionOrchestrator

            orchestrator = ProductionOrchestrator()

            if mode == "imported_json":
                from planner.production_schema import parse_production_json
                production = parse_production_json(production_json)
                story = production.story
            elif mode == "groq":
                if not story:
                    raise RuntimeError("Generate or paste the Groq story first, review it, then convert it.")
                from planner.groq_provider import GroqProvider
                production = GroqProvider(api_key=str(api_key or "") or None).convert_story(story)
            else:
                from planner.story_director import StoryDirector
                production = StoryDirector().convert_story(
                    story,
                    progress_callback=lambda stage, detail="": progress_callback(stage + (" · " + detail if detail else "")) if callable(progress_callback) else None,
                )

            plan = orchestrator.create_production_plan_from_json(
                production,
                production_id="",
                input_mode=mode,
                workflow_mode="auto",
                profile="turbo",
                progress_callback=lambda stage, detail="": progress_callback(stage + (" · " + detail if detail else "")) if callable(progress_callback) else None,
            )

            scenes = (
                plan.get(
                    "scenes",
                    [],
                )
                or []
            )

            shots = (
                plan.get(
                    "shots",
                    [],
                )
                or []
            )

            if not scenes:

                raise RuntimeError(
                    "Production planner produced no scenes."
                )

            if not shots:

                raise RuntimeError(
                    "Production planner produced no shots."
                )

            plan[
                "profile"
            ] = "turbo"

            plan[
                "upscale_enabled"
            ] = True

            plan[
                "approval"
            ] = {
                "status":
                    "draft",

                "approved_at":
                    None,
            }

            # ProductionOrchestrator already created and checkpointed the
            # canonical production_id. Preserve it so the UI storyboard and
            # director checkpoint refer to the same production session.
            (
                _,
                plan_path,
            ) = self._save_session_plan(
                plan
            )

            (
                summary,
                character_text,
                scene_text,
                shot_text,
                status,
                final_video,
                stored_path,
            ) = self._render_plan(
                plan,
                plan_path,
            )

            choices = (
                self._draft_choices()
            )

            return (
                summary,
                character_text,
                scene_text,
                shot_text,
                status,
                final_video,
                stored_path,
                choices,
                plan.get("_qwen_story_metrics", {}) or {},
            )

        except Exception as exc:

            traceback.print_exc()
            provider_metrics = {}

            details = (
                f"{type(exc).__name__}: {exc}\n\n"
                f"{traceback.format_exc()}"
            )

            # Put the actionable exception in the Studio result card as well as
            # retaining the full traceback in the Production status panel/logs.
            # The old headline-only summary made failures look like an empty UI.
            visible_error = str(exc).strip().replace("\n", " ")
            if len(visible_error) > 360:
                visible_error = visible_error[:357] + "..."
            failure_summary = (
                "### STORYBOARD GENERATION FAILED\n\n"
                f"**{type(exc).__name__}:** {visible_error or 'No error message was provided.'}\n\n"
                "The full traceback is available in the Production status panel and server logs."
            )

            return (
                failure_summary,
                "",
                "",
                "",
                "```text\n"
                + details
                + "\n```",
                None,
                "",
                self._draft_choices(),
                provider_metrics,
            )

        finally:

            self._lock.release()

    def _current_preview_path(self, production_id: str) -> Path | None:
        production_id = str(production_id or "").strip()
        if not production_id:
            return None

        production_root = (
            ROOT / "data" / "production" / self._safe_name(production_id)
        ).resolve()
        pointer = production_root / "previews" / "current_preview.json"

        if not pointer.is_file():
            return None

        try:
            payload = json.loads(pointer.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if not isinstance(payload, dict):
            return None

        raw = str(payload.get("preview_path", "") or "").strip()
        if not raw:
            return None

        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        else:
            path = path.resolve()

        preview_root = (production_root / "previews").resolve()
        try:
            path.relative_to(preview_root)
        except ValueError:
            return None

        return path if path.is_file() else None

    def shot_options(self, plan_path_value: str):
        import gradio as gr

        try:
            plan, _ = self._load_plan(plan_path_value)
            choices = shot_choices(plan)
            return gr.update(choices=choices, value=(choices[0] if choices else None)), (render_shot_card(plan, choices[0]) if choices else "### No shots available")
        except Exception as exc:
            return gr.update(choices=[], value=None), "### ERROR\n" + str(exc)

    def shot_detail(self, plan_path_value: str, shot_id: str):
        try:
            plan, _ = self._load_plan(plan_path_value)
            return render_shot_card(plan, shot_id)
        except Exception as exc:
            return "### ERROR\n" + str(exc)

    def shot_preview(self, plan_path_value: str, shot_id: str):
        try:
            plan, _ = self._load_plan(plan_path_value)
            wanted = str(shot_id or "").strip()
            shot = next((s for s in (plan.get("shots", []) or []) if isinstance(s, dict) and str(s.get("shot_id", "")).strip() == wanted), None)
            if not shot:
                return None, "No shot selected."
            candidates = []
            for key in ("preview_path", "preview_file", "output_video", "video_path", "rendered_video"):
                value = str(shot.get(key, "") or "").strip()
                if value:
                    path = Path(value)
                    if path.is_file():
                        candidates.append(path)
            production_id = str(plan.get("production_id", "")).strip()
            current_preview = self._current_preview_path(production_id)
            if current_preview is not None:
                # The pointer is authoritative for the newest preview. It may
                # belong to another shot, so only use it as a fallback when
                # its path is inside the requested shot directory.
                shot_root = (
                    ROOT / "data" / "production" / production_id
                    / "previews" / self._safe_name(wanted)
                ).resolve()
                try:
                    current_preview.relative_to(shot_root)
                except ValueError:
                    pass
                else:
                    candidates.append(current_preview)
            if not candidates:
                return None, f"No visual preview is available for `{wanted}` yet."
            path = max(candidates, key=lambda item: item.stat().st_mtime)
            return str(path), f"Preview: `{path.name}` · Shot `{wanted}`"
        except Exception as exc:
            return None, "### ERROR\n" + str(exc)

    def shot_retake_defaults(self, plan_path_value: str, shot_id: str):
        try:
            plan, _ = self._load_plan(plan_path_value)
            wanted = str(shot_id or "").strip()
            shot = next((s for s in (plan.get("shots", []) or []) if isinstance(s, dict) and str(s.get("shot_id", "")).strip() == wanted), None)
            if not shot:
                return "", 0.0, 4.0, ""
            duration = max(4.0, min(15.0, float(shot.get("duration_seconds", 4.0) or 4.0)))
            q = shot.get("quality_gate", {}) or {}
            reason = str(q.get("decision_reason") or "Selective quality retake")
            return wanted, 0.0, duration, reason
        except Exception:
            return str(shot_id or ""), 0.0, 4.0, "Selective quality retake"

    # ========================================================
    # PREVIEW
    # ========================================================

    def latest_live_preview(self, plan_path_value: str):
        try:
            plan, _ = self._load_plan(plan_path_value)
            production_id = str(plan.get("production_id", "")).strip()
            path = self._current_preview_path(production_id)
            if path is None:
                return None, "No sampling preview is available yet."
            return str(path), f"Live preview: `{path.parent.name}`"
        except Exception as exc:
            return None, "### ERROR\n" + str(exc)

    def timeline_table(self, plan_path_value: str):
        try:
            plan, _ = self._load_plan(plan_path_value)
            timeline = ProductionTimeline(plan)
            return timeline.table(), f"### TIMELINE\n{len(plan.get('shots', []) or [])} shots · {plan.get('timeline', {}).get('total_duration_seconds', 0):.2f}s total"
        except Exception as exc:
            return [], "### ERROR\n" + str(exc)

    def apply_timeline_edits(self, plan_path_value: str, rows):
        if not self._lock.acquire(blocking=False):
            return [], "### BUSY\nAnother production operation is running; timeline changes were not applied.", str(plan_path_value or "")

        plan_path = Path(plan_path_value).resolve()
        try:
            with self._plan_store.lock(plan_path):
                plan = self._load_plan(str(plan_path))[0]
                job_status = str(plan.get("job_status", "") or "").strip().lower()
                approval_status = str((plan.get("approval", {}) or {}).get("status", "") or "").strip().lower()

                if approval_status == "completed" or job_status == "completed":
                    return [], "### COMPLETE\nTimeline edits are disabled after the production has completed. Create a new render revision to change the final plan.", str(plan_path)
                if job_status in {"queued", "running"}:
                    return [], f"### BUSY\nTimeline edits are disabled while the render job is `{job_status}`.", str(plan_path)

                ProductionTimeline(plan).apply_table(rows)
                DialogueTimeline(plan.get("characters", []) or []).apply_to_plan(plan)
                ProductionTimeline(plan).build()
                ProductionTimeline.validate(plan)
                ProductionPlanStore.atomic_save_unlocked(plan_path, plan)

                production_id = str(plan.get("production_id", "")).strip()
                if production_id:
                    store = ProductionCheckpoint(ROOT)
                    try:
                        state = store.load(production_id)
                        if isinstance(state.get("production_plan"), dict):
                            state["production_plan"] = plan
                            state["plan_sha256"] = store.plan_digest(plan)
                            state["status"] = "ready"
                            state["stage"] = "timeline_edited"
                            state["error"] = ""
                            store.save(production_id, state)
                    except FileNotFoundError:
                        pass

                return ProductionTimeline(plan).table(), "### TIMELINE UPDATED\nChanges are persisted to the production plan and checkpoint.", str(plan_path)
        except Exception as exc:
            return [], "### ERROR\n" + str(exc), str(plan_path_value or "")
        finally:
            self._lock.release()


    def runtime_health(self, plan_path_value: str):
        try:
            plan, _ = self._load_plan(plan_path_value)
            report = RuntimeDiagnostics(ROOT).collect()
            report["production_id"] = plan.get("production_id", "")
            return report, "### RUNTIME HEALTH\nDiagnostics collected."
        except Exception as exc:
            return {}, "### ERROR\n" + str(exc)

    def create_retake_request(self, plan_path_value: str, shot_id: str, start_seconds: float, end_seconds: float, reason: str):
        if not self._lock.acquire(blocking=False):
            return "### BUSY\nAnother production operation is running; retake changes were not applied.", str(plan_path_value or "")

        plan_path = Path(plan_path_value).resolve()
        try:
            with self._plan_store.lock(plan_path):
                plan = self._load_plan(str(plan_path))[0]
                job_status = str(plan.get("job_status", "") or "").strip().lower()
                approval_status = str((plan.get("approval", {}) or {}).get("status", "") or "").strip().lower()
                if approval_status == "completed" or job_status == "completed":
                    return "### COMPLETE\nRetake requests are disabled after the production has completed. Create a new render revision instead.", str(plan_path)
                if job_status in {"queued", "running"}:
                    return f"### BUSY\nRetake requests are disabled while the render job is `{job_status}`.", str(plan_path)

                production_id = str(plan.get("production_id", "")).strip()
                if not production_id:
                    raise RuntimeError("Production ID is missing from the storyboard plan.")

                request_path = RetakeManager(ROOT).request(
                    production_id,
                    shot_id,
                    start_seconds=float(start_seconds or 0.0),
                    end_seconds=float(end_seconds),
                    reason=reason,
                )
                for shot in plan.get("shots", []) or []:
                    if str(shot.get("shot_id", "")) == str(shot_id):
                        shot["retake_requested"] = True
                        shot["retake_start_seconds"] = float(start_seconds or 0.0)
                        shot["retake_end_seconds"] = float(end_seconds)

                ProductionPlanStore.atomic_save_unlocked(plan_path, plan)

                store = ProductionCheckpoint(ROOT)
                try:
                    state = store.load(production_id)
                    if isinstance(state.get("production_plan"), dict):
                        state["production_plan"] = plan
                        state["plan_sha256"] = store.plan_digest(plan)
                        state["status"] = "ready"
                        state["stage"] = "retake_requested"
                        state["error"] = ""
                        store.save(production_id, state)
                except FileNotFoundError:
                    pass

                return f"### RETAKE REQUESTED\n`{request_path}`", str(plan_path)
        except Exception as exc:
            return "### ERROR\n" + str(exc), str(plan_path)
        finally:
            self._lock.release()


    def preview_saved(
        self,
        selected_label: str | None,
    ):

        try:

            path = (
                self._draft_path_from_label(
                    selected_label
                )
            )

            if not path:

                raise RuntimeError(
                    "Select a saved storyboard first."
                )

            (
                plan,
                plan_path,
            ) = self._load_plan(
                path
            )

            return self._render_plan(
                plan,
                plan_path,
            )

        except Exception as exc:

            return (
                "### PREVIEW FAILED\n"
                + str(exc),
                "",
                "",
                "",
                "",
                None,
                "",
            )

    def preview_latest_for_mode(
        self,
        mode: str,
    ):

        drafts = (
            self._saved_drafts()
        )

        for label, path in drafts:

            try:

                plan = json.loads(
                    Path(
                        path
                    ).read_text(
                        encoding="utf-8"
                    )
                )

            except (
                OSError,
                json.JSONDecodeError,
            ):

                continue

            if (
                plan.get(
                    "input_mode"
                )
                == mode
            ):

                return (
                    label,
                    *self._render_plan(
                        plan,
                        Path(path),
                    )
                )

        return (
            None,
            "No saved storyboard exists for this mode.",
            "",
            "",
            "",
            "",
            None,
            "",
        )

    # ========================================================
    # APPROVAL / VIDEO
    # ========================================================

    def approve_and_generate(self, plan_path_value: str):
        """Approve a saved plan and enqueue one persistent render job."""
        if not self._lock.acquire(blocking=False):
            return "### BUSY\nAnother production operation is running.", None, plan_path_value

        plan_path = Path(plan_path_value).resolve()
        try:
            with self._plan_store.lock(plan_path):
                plan = self._load_plan(str(plan_path))[0]
                approval = plan.get("approval", {}) or {}
                job_status = str(plan.get("job_status", "") or "").strip().lower()

                if approval.get("status") == "completed" or job_status == "completed":
                    return "### COMPLETE\nThis production has already completed.", plan.get("final_video"), str(plan_path)
                if job_status in {"queued", "running"}:
                    job_id = str(plan.get("job_id", "") or "").strip()
                    suffix = f" Job ID: `{job_id}`" if job_id else ""
                    return f"### {job_status.upper()}\nThis production already has a `{job_status}` render job.{suffix}", None, str(plan_path)

                production_id = str(plan.get("production_id", plan_path.parent.name)).strip()
                if not production_id:
                    raise RuntimeError("Production ID is missing from the storyboard plan.")

                plan["production_id"] = production_id
                plan["approval"] = {
                    "status": "approved",
                    "approved_at": datetime.now().isoformat(),
                }
                job_id = self._job_queue.submit(
                    production_id,
                    plan_path,
                    {
                        "profile": plan.get("profile", "turbo"),
                        "upscale_enabled": bool(plan.get("upscale_enabled", False)),
                    },
                )
                plan["job_id"] = job_id
                plan["job_status"] = "queued"
                ProductionPlanStore.atomic_save_unlocked(plan_path, plan)

                return (
                    f"### QUEUED\nProduction `{production_id}` has been queued.\n\n"
                    f"Job ID: `{job_id}`\n\n"
                    "You can close the browser; the queue state is persisted on disk.",
                    None,
                    str(plan_path),
                )
        except Exception as exc:
            return "### ERROR\n" + str(exc), None, str(plan_path)
        finally:
            self._lock.release()


    def refresh_job_status(self, plan_path_value: str):
        try:
            plan, plan_path = self._load_plan(plan_path_value)
        except Exception as exc:
            return "### ERROR\n" + str(exc), None, plan_path_value
        job_id = str(plan.get("job_id", "") or "").strip()
        if not job_id:
            return "No persistent render job is attached to this storyboard.", plan.get("final_video"), str(plan_path)
        self._job_queue.reconcile_plan_states(self._plan_store)
        row = self._job_queue.get(job_id)
        if not row:
            return "### ERROR\nPersistent render job was not found.", None, str(plan_path)
        status = str(row.get("status", "unknown"))
        if status == "completed" and row.get("result_json"):
            try:
                result = json.loads(row["result_json"])
                final_video = result.get("final_video")
            except Exception:
                final_video = plan.get("final_video")
            return f"### COMPLETE\nJob `{job_id}` completed.", final_video, str(plan_path)
        if status == "failed":
            return f"### FAILED\n{row.get('error', 'Unknown render failure.')}", None, str(plan_path)
        return f"### {status.upper()}\nJob `{job_id}` is {status}.", plan.get("final_video"), str(plan_path)

    def _queue_worker_loop(self):
        while not self._queue_stop.wait(0.5):
            job = self._job_queue.claim_next()
            if not job:
                continue

            job_id = str(job["job_id"])
            worker_token = str(job.get("worker_token", "") or "")
            heartbeat_stop = threading.Event()
            heartbeat_thread = None
            job_completed = False

            try:
                self._job_queue.reconcile_plan_states(self._plan_store)
                def _heartbeat():
                    while not heartbeat_stop.wait(30.0):
                        if not self._job_queue.heartbeat(job_id, worker_token):
                            break

                heartbeat_thread = threading.Thread(
                    target=_heartbeat,
                    name=f"h3-job-heartbeat-{job_id[:8]}",
                    daemon=True,
                )
                heartbeat_thread.start()

                status_message, final_video, _ = self._execute_approved_plan(
                    str(job["plan_path"])
                )
                if not str(status_message).startswith("### VIDEO GENERATION COMPLETE"):
                    raise RuntimeError(str(status_message))

                with self._lock:
                    with self._plan_store.lock(Path(job["plan_path"])):
                        plan_path = Path(job["plan_path"]).resolve()
                        plan = self._load_plan(str(plan_path))[0]
                        result = {
                            "production_id": plan.get("production_id", job.get("production_id")),
                            "final_video": final_video or plan.get("final_video"),
                        }
                        self._job_queue.complete(
                            job_id,
                            result,
                            worker_token=worker_token,
                        )
                        job_completed = True
                        plan["job_status"] = "completed"
                        ProductionPlanStore.atomic_save_unlocked(plan_path, plan)
                        self._job_queue.reconcile_plan_states(self._plan_store)
            except Exception as exc:
                if not job_completed:
                    try:
                        self._job_queue.fail(
                            job_id,
                            str(exc),
                            worker_token=worker_token,
                        )
                    except Exception:
                        pass

                try:
                    with self._lock:
                        plan_path = Path(job["plan_path"]).resolve()
                        with self._plan_store.lock(plan_path):
                            current = self._job_queue.get(job_id)
                            owns_job = bool(
                                isinstance(current, dict)
                                and current.get("status") in {"running", "failed"}
                                and str(current.get("worker_token") or "") == worker_token
                            )
                            if job_completed or owns_job:
                                plan = self._load_plan(str(plan_path))[0]
                                if not job_completed:
                                    plan["job_status"] = "failed"
                                    plan["job_error"] = str(exc)
                                else:
                                    plan["job_status"] = "completed"
                                ProductionPlanStore.atomic_save_unlocked(plan_path, plan)
                except Exception:
                    pass
            finally:
                heartbeat_stop.set()
                if heartbeat_thread is not None:
                    heartbeat_thread.join(timeout=1.0)


    def _execute_approved_plan(self, plan_path_value: str):
        plan_path = Path(plan_path_value).resolve()
        if not self._lock.acquire(timeout=3600.0):
            return "### ERROR\nLock acquisition timed out after 1 hour.", None, plan_path_value

        runtime_workers = None
        try:
            with self._plan_store.lock(plan_path):
                plan = self._load_plan(str(plan_path))[0]
                scenes = plan.get("scenes", []) or []
                shots = plan.get("shots", []) or []
                if not scenes or not shots:
                    raise RuntimeError("The storyboard is incomplete.")

                approval = plan.get("approval", {}) or {}
                if approval.get("status") == "completed":
                    return "### COMPLETE\nThis production has already completed.", plan.get("final_video"), plan_path_value

                plan["approval"] = {
                    "status": "approved",
                    "approved_at": approval.get("approved_at") or datetime.now().isoformat(),
                }
                ProductionPlanStore.atomic_save_unlocked(plan_path, plan)
                render_plan_sha = ProductionCheckpoint.plan_digest(plan)

            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("No NVIDIA CUDA GPU is available.")

            from execution.h3_runtime import H3Runtime
            from execution.comfy_client import ComfyClient
            from execution.production_runner import ProductionRunner

            gpu_ids = list(range(torch.cuda.device_count()))
            if not gpu_ids:
                raise RuntimeError("No CUDA GPU was detected.")

            # The Director's vLLM server (kept alive for reuse) holds ~82% of both GPUs; free it before rendering.
            from planner.qwen_director_runtime import shutdown_qwen_before_render
            shutdown_qwen_before_render()

            runtime_workers = H3Runtime.launch_workers(ROOT, gpu_ids)
            clients = {}
            for gpu_id, worker in runtime_workers.items():
                runtime_cfg = dict(RUNTIME.get("runtime", {}) or {})
                client = ComfyClient(
                    base_url=worker["url"],
                    timeout=float(runtime_cfg.get("comfyui_request_timeout_seconds", 60)),
                    request_retries=int(runtime_cfg.get("comfyui_request_retries", 3)),
                )
                if not client.health_check():
                    raise RuntimeError(f"ComfyUI worker unavailable: {worker['url']}")
                from kaggle.verify_live_runtime import check_worker
                check_worker(worker["port"])
                clients[gpu_id] = client

            result = ProductionRunner(project_root=ROOT, comfy_clients=clients).run(plan)
            final_video = Path(result["final_video"]).resolve()
            if not final_video.is_file():
                raise RuntimeError(f"Production runner completed but final video was not found:\n{final_video}")
            if final_video.stat().st_size <= 0:
                raise RuntimeError(f"Production runner produced an empty final video:\n{final_video}")

            with self._plan_store.lock(plan_path):
                latest_plan = self._load_plan(str(plan_path))[0]
                if ProductionCheckpoint.plan_digest(latest_plan) != render_plan_sha:
                    raise RuntimeError(
                        "Production plan changed while rendering; final result was not committed "
                        "to prevent a stale-plan overwrite."
                    )
                latest_plan["production_id"] = result["production_id"]
                latest_plan["final_video"] = str(final_video)
                latest_plan["approval"] = {
                    "status": "completed",
                    "approved_at": latest_plan.get("approval", {}).get("approved_at"),
                    "completed_at": datetime.now().isoformat(),
                }
                ProductionPlanStore.atomic_save_unlocked(plan_path, latest_plan)

            return (
                "### VIDEO GENERATION COMPLETE ✅\n\n"
                f"Production: `{result['production_id']}`\n\n"
                f"Final video: `{final_video}`\n\n"
                f"Profile: `{plan.get('profile', 'base')}`\n\n"
                f"Upscale: `{'enabled' if plan.get('upscale_enabled', False) else 'disabled'}`\n\n"
                f"Delivery: {plan.get('delivery_width', 1280)}×{plan.get('delivery_height', 720)} @ {plan.get('delivery_fps', 24)} FPS",
                str(final_video),
                plan_path_value,
            )
        finally:
            if runtime_workers is not None:
                from execution.h3_runtime import H3Runtime
                H3Runtime.stop_workers(runtime_workers)
            self._lock.release()



def build_app(
    controller: ProductionController | None = None,
    initial_story: str | None = None,
    initial_mode: str = "local_qwen",
):
    try:

        import gradio as gr

    except ImportError as exc:

        raise RuntimeError(
            "Gradio is not installed."
        ) from exc

    controller = (
        controller
        or ProductionController()
    )

    def dropdown_update(
        selected_path: str | None = None,
        selected_label: str | None = None,
        preserve_value: str | None = None,
    ):
        choices = (
            controller._draft_choices()
        )

        value = None

        if selected_label:
            if selected_label in choices:
                value = selected_label

        elif selected_path:

            for label, path in (
                controller._saved_drafts()
            ):

                if str(path) == str(
                    selected_path
                ):
                    value = label
                    break

        elif preserve_value:

            if preserve_value in choices:
                value = preserve_value

        return gr.Dropdown(
        choices=choices,
        value=value,
        interactive=True,
        allow_custom_value=False,
        )

    def _mode_visibility_ui(mode_value: str):
        mode_value = str(mode_value or "local_qwen")
        is_groq = mode_value == "groq"
        is_json = mode_value == "imported_json"
        if is_groq:
            story_label = "Editable story · Groq generated or manually revised"
            story_placeholder = "Generate a story with Groq, then edit the complete story here before conversion…"
            help_text = (
                "**GROQ WORKFLOW**\n\n"
                "1. Enter your creative brief.\n"
                "2. Generate the story with Groq.\n"
                "3. Edit the story in the editor.\n"
                "4. Convert the edited story into the canonical production plan."
            )
        elif is_json:
            story_label = "Completed story"
            story_placeholder = "Paste or edit your completed story here…"
            help_text = (
                "**JSON IMPORT**\n\n"
                "Paste the canonical production JSON below. The same production finalizer, "
                "validation and H3 rendering pipeline will be used."
            )
        else:
            story_label = "Editable completed story · Local Qwen"
            story_placeholder = "Paste or write your completed story here. You can edit it before asking local Qwen to convert it into a production plan…"
            help_text = (
                "**LOCAL QWEN WORKFLOW**\n\n"
                "Paste or write your completed story, edit it here, then convert it with your local "
                "Qwen Director. Qwen converts the story; it does not write the story."
            )
        return (
            gr.update(visible=not is_json, label=story_label, placeholder=story_placeholder),
            gr.update(visible=is_groq),
            gr.update(visible=is_groq),
            gr.update(visible=is_groq),
            gr.update(visible=is_json),
            gr.update(value=help_text, visible=True),
        )

    def _stream_generation_ui(
        story_value: str,
        mode_value: str,
        instruction_value: str = "",
        production_json_value: str = "",
        api_key_value: str = "",
    ):
        # Run the existing synchronous controller in a worker thread while
        # the Gradio callback yields heartbeat/status frames. This keeps the
        # browser/proxy connection alive during long Qwen planning without
        # changing the controller's locking/checkpoint behavior.
        result_holder = {}
        error_holder = {}
        progress_state = {"message": "Preparing production plan"}
        done = threading.Event()

        def progress_callback(message: str):
            progress_state["message"] = str(message or "Preparing production plan")

        def progress_frame() -> str:
            """Show the real current Director phase; heartbeat repeats state, never a guessed percentage."""
            message = str(progress_state.get("message", "Preparing production plan") or "Preparing production plan")
            stage, separator, detail = message.partition(" · ")
            if separator:
                return f"### {stage.upper()}\n\n{detail}"
            return f"### DIRECTOR\n\n{message}"

        def worker():
            try:
                result_holder["result"] = controller.generate_storyboard(
                    story_value,
                    mode_value,
                    progress_callback=progress_callback,
                    instruction=instruction_value,
                    production_json=production_json_value,
                    api_key=api_key_value,
                )
            except Exception as exc:  # controller already formats normal failures
                error_holder["error"] = exc
            finally:
                done.set()

        threading.Thread(
            target=worker,
            name="storyboard-generation",
            daemon=True,
        ).start()

        yield (
            progress_frame(),
            "", "", "", "", None, "",
            dropdown_update(preserve_value=None),
            {},
        )

        while not done.wait(2.0):
            yield (
                progress_frame(),
                "", "", "", "", None, "",
                dropdown_update(preserve_value=None),
                {},
            )

        if "error" in error_holder:
            raise error_holder["error"]

        result = list(result_holder["result"])
        stored_path = result[6] if len(result) > 6 else ""
        result[7] = dropdown_update(
            selected_path=stored_path if stored_path else None,
        )
        yield tuple(result)

    generate_storyboard_ui = _stream_generation_ui

    def regenerate_storyboard_ui(
        story_value: str,
        mode_value: str,
        instruction_value: str = "",
        production_json_value: str = "",
        api_key_value: str = "",
    ):
        yield from _stream_generation_ui(
            story_value,
            mode_value,
            instruction_value,
            production_json_value,
            api_key_value,
        )

    def preview_latest_ui(
        mode_value: str,
    ):
        result = (
            controller.preview_latest_for_mode(
                mode_value
            )
        )

        result = list(result)

        selected_label = (
            result[0]
            if result
            else None
        )

        result[0] = (
            dropdown_update(
                selected_label=selected_label
            )
        )

        return tuple(result)

    def refresh_saved_drafts_ui(
        current_value: str | None,
    ):
        return (
            dropdown_update(
                preserve_value=current_value
            )
        )

    css = """
    :root {
      --h3-bg: #080d18;
      --h3-bg-soft: #0d1524;
      --h3-card: rgba(17, 27, 45, .92);
      --h3-card-2: rgba(22, 35, 56, .92);
      --h3-border: rgba(148, 163, 184, .17);
      --h3-border-strong: rgba(125, 211, 252, .34);
      --h3-text: #edf4ff;
      --h3-muted: #94a6bf;
      --h3-cyan: #67e8f9;
      --h3-blue: #60a5fa;
      --h3-violet: #a78bfa;
      --h3-green: #86efac;
    }

    body, .gradio-container {
      background:
        radial-gradient(900px 520px at 10% -10%, rgba(59,130,246,.15), transparent 60%),
        radial-gradient(760px 480px at 95% 0%, rgba(139,92,246,.13), transparent 58%),
        var(--h3-bg) !important;
      color: var(--h3-text) !important;
    }
    .gradio-container { max-width: 1540px !important; margin: 0 auto !important; }
    .gradio-container, .gradio-container * { box-sizing: border-box; }
    .gradio-container p, .gradio-container li { color: #c4d0e1; }
    .gradio-container h1, .gradio-container h2, .gradio-container h3,
    .gradio-container strong, .gradio-container label { color: var(--h3-text) !important; }
    .gradio-container .wrap { min-width: 0; }

    .h3-shell { width: min(100%, 1480px); margin: 0 auto; padding: 22px 24px 52px; gap: 18px !important; }
    .h3-hero {
      position: relative; overflow: hidden; display: flex; align-items: center; justify-content: space-between;
      min-height: 174px; padding: 30px 34px; border-radius: 24px;
      border: 1px solid rgba(125,211,252,.22);
      background: linear-gradient(115deg, rgba(16,30,52,.98), rgba(13,21,38,.96) 58%, rgba(34,25,61,.9));
      box-shadow: 0 22px 65px rgba(0,0,0,.25), inset 0 1px rgba(255,255,255,.04);
    }
    .h3-hero:after {
      content: ""; position: absolute; width: 280px; height: 280px; right: 6%; top: -105px;
      border: 1px solid rgba(103,232,249,.22); border-radius: 50%;
      box-shadow: 0 0 0 24px rgba(103,232,249,.025), 0 0 0 52px rgba(167,139,250,.035), 0 0 90px rgba(96,165,250,.12);
      pointer-events: none;
    }
    .h3-hero-copy { position: relative; z-index: 1; max-width: 820px; }
    .h3-kicker { color: var(--h3-cyan); font-size: 11px; font-weight: 800; letter-spacing: .22em; margin-bottom: 12px; }
    .h3-title { color: #f8fbff; font-size: clamp(30px, 4vw, 43px); line-height: 1.05; letter-spacing: -.04em; font-weight: 800; margin: 0 0 11px; }
    .h3-subtitle { color: #aebed2; font-size: 14px; line-height: 1.65; max-width: 760px; }
    .h3-hero-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
    .h3-hero-pills span { color: #dbeafe; font-size: 11px; font-weight: 700; letter-spacing: .06em; padding: 7px 10px; border: 1px solid rgba(148,163,184,.2); border-radius: 999px; background: rgba(8,15,28,.5); }

    .h3-tabs { gap: 16px !important; }
    .h3-tabs .tab-nav { display: flex; gap: 8px; border-bottom: 1px solid var(--h3-border) !important; padding: 0 2px 9px; }
    .h3-tabs .tab-nav button { border: 1px solid transparent !important; border-radius: 11px !important; color: var(--h3-muted) !important; background: transparent !important; padding: 11px 17px !important; font-weight: 700 !important; transition: .18s ease; }
    .h3-tabs .tab-nav button:hover { color: var(--h3-text) !important; background: rgba(148,163,184,.08) !important; }
    .h3-tabs .tab-nav button.selected { color: #eafaff !important; border-color: rgba(103,232,249,.25) !important; background: linear-gradient(135deg, rgba(8,145,178,.2), rgba(99,102,241,.16)) !important; box-shadow: inset 0 -2px var(--h3-cyan); }

    .h3-section-kicker { color: var(--h3-cyan) !important; font-size: 11px !important; font-weight: 800 !important; letter-spacing: .18em !important; margin: 6px 0 2px !important; }
    .h3-section-title { color: var(--h3-text) !important; font-size: 21px !important; font-weight: 750 !important; letter-spacing: -.02em !important; margin: 0 0 4px !important; }
    .h3-section-copy { color: var(--h3-muted) !important; font-size: 13px !important; margin: 0 0 10px !important; }
    .h3-card {
      min-width: 0; padding: 20px !important; border: 1px solid var(--h3-border) !important; border-radius: 18px !important;
      background: linear-gradient(155deg, rgba(20,31,50,.94), rgba(13,21,36,.96)) !important;
      box-shadow: 0 12px 35px rgba(0,0,0,.14), inset 0 1px rgba(255,255,255,.025);
    }
    .h3-card-accent { border-color: rgba(103,232,249,.24) !important; }
    .h3-card-heading { color: #d8e7fa !important; font-size: 13px !important; font-weight: 800 !important; letter-spacing: .08em !important; text-transform: uppercase; }
    .h3-input-grid { align-items: stretch !important; gap: 16px !important; }
    .h3-story-card, .h3-source-card { height: 100%; }
    .h3-story-editor textarea { min-height: 430px !important; line-height: 1.68 !important; font-size: 14px !important; }
    .h3-json-editor textarea, .h3-json-editor pre { min-height: 350px !important; }
    .h3-mode-picker { padding: 17px 18px 13px !important; border: 1px solid var(--h3-border) !important; border-radius: 16px !important; background: rgba(15,25,42,.86) !important; }
    .h3-mode-picker fieldset { border: 0 !important; }
    .h3-mode-picker .wrap { display: grid !important; grid-template-columns: repeat(3, minmax(0,1fr)) !important; gap: 10px !important; }
    .h3-mode-picker label { min-width: 0; border: 1px solid rgba(148,163,184,.2) !important; border-radius: 12px !important; background: rgba(255,255,255,.025) !important; padding: 13px 14px !important; transition: .18s ease; }
    .h3-mode-picker label:has(input:checked) { border-color: rgba(103,232,249,.55) !important; background: linear-gradient(135deg, rgba(8,145,178,.17), rgba(99,102,241,.14)) !important; box-shadow: 0 0 0 1px rgba(103,232,249,.12), 0 8px 24px rgba(8,145,178,.08); }
    .h3-mode-picker label span { color: #dce8f8 !important; font-size: 13px !important; font-weight: 700 !important; }
    .h3-mode-picker input { accent-color: #67e8f9 !important; }

    .h3-mode-help { padding: 14px 15px !important; border-radius: 12px !important; border: 1px solid rgba(103,232,249,.17) !important; background: rgba(8,145,178,.07) !important; color: #c4d8ec !important; font-size: 13px !important; }
    .h3-mode-help p { margin: 4px 0 !important; }
    .h3-mode-help strong { color: #a5f3fc !important; }
    .h3-field label, .h3-field .label-wrap { color: #bdcce0 !important; font-size: 12px !important; font-weight: 700 !important; }
    .h3-field input, .h3-field textarea, .h3-field select,
    .h3-card input, .h3-card textarea, .h3-card select,
    .h3-shell input, .h3-shell textarea {
      background: rgba(5,11,22,.62) !important; color: #edf4ff !important;
      border: 1px solid rgba(148,163,184,.22) !important; border-radius: 11px !important;
    }
    .h3-shell input:focus, .h3-shell textarea:focus { border-color: rgba(103,232,249,.65) !important; box-shadow: 0 0 0 3px rgba(103,232,249,.10) !important; }
    .h3-shell textarea::placeholder, .h3-shell input::placeholder { color: #71839b !important; }
    .h3-shell button { border-radius: 11px !important; min-height: 43px; font-weight: 700 !important; transition: transform .16s ease, filter .16s ease, border-color .16s ease; }
    .h3-shell button:hover { filter: brightness(1.08); transform: translateY(-1px); }
    .h3-shell button.primary, .h3-primary button, button.h3-primary {
      color: #071321 !important; border: 0 !important;
      background: linear-gradient(110deg, #67e8f9, #60a5fa 58%, #a78bfa) !important;
      box-shadow: 0 9px 24px rgba(59,130,246,.19) !important;
    }
    .h3-shell button.secondary, .h3-secondary button, button.h3-secondary {
      color: #d4e1f2 !important; border: 1px solid rgba(148,163,184,.23) !important; background: rgba(148,163,184,.08) !important;
    }
    .h3-actions { gap: 10px !important; align-items: center !important; }
    .h3-actions button { min-height: 46px !important; }
    .h3-main-actions { padding: 14px; border: 1px solid rgba(103,232,249,.18); border-radius: 16px; background: rgba(13,24,41,.88); }
    .h3-main-actions button { min-height: 52px !important; }
    .h3-status { min-height: 46px; border: 1px solid var(--h3-border); border-radius: 13px; padding: 12px 15px; background: rgba(17,27,45,.72); color: #d5e3f5 !important; }
    .h3-utility-row { align-items: end !important; gap: 12px !important; }
    .h3-draft-card { padding: 14px 16px !important; border: 1px solid var(--h3-border) !important; border-radius: 15px !important; background: rgba(17,27,45,.72) !important; }
    .h3-result-grid { gap: 15px !important; align-items: stretch !important; }
    .h3-result-card { border: 1px solid var(--h3-border) !important; border-radius: 16px !important; padding: 15px !important; background: var(--h3-card) !important; min-width: 0; }
    .h3-shot-inspector { padding: 18px !important; border: 1px solid var(--h3-border) !important; border-radius: 17px !important; background: var(--h3-card) !important; }
    .h3-shot-inspector-hint { padding: 11px 14px; border: 1px dashed rgba(148,163,184,.28); border-radius: 11px; color: var(--h3-muted) !important; font-size: 12px !important; }
    .h3-preview, .h3-video { border: 1px solid var(--h3-border) !important; border-radius: 15px !important; overflow: hidden !important; background: #060a12 !important; }
    .h3-preview img { object-fit: contain !important; }
    .h3-shot-card { border: 1px solid var(--h3-border); border-radius: 15px; padding: 16px; background: var(--h3-card-2); }
    .h3-shot-title { font-size: 1.12rem; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .h3-shot-meta { margin: 10px 0; display: flex; gap: 6px; flex-wrap: wrap; }
    .h3-shot-grid { display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 14px; }
    .h3-shot-grid section { min-width: 0; }
    .h3-shot-grid pre { white-space: pre-wrap; max-height: 260px; overflow: auto; padding: 10px; border-radius: 10px; }
    .h3-badge { display: inline-block; border: 1px solid var(--h3-border); border-radius: 999px; padding: 4px 9px; margin: 2px; font-size: .76rem; color: #c8d8ec; background: rgba(148,163,184,.06); }
    .h3-good { border-color: #3b8f5f; } .h3-warn { border-color: #c48a2b; } .h3-bad { border-color: #bd4a4a; }
    .h3-accordion { border: 1px solid var(--h3-border) !important; border-radius: 14px !important; background: rgba(17,27,45,.70) !important; padding: 4px 12px !important; }
    .h3-accordion summary { color: #dbeafe !important; font-weight: 750 !important; padding: 12px 4px !important; }
    .h3-dataframe { border: 1px solid var(--h3-border) !important; border-radius: 14px !important; overflow: hidden !important; }
    .h3-final-action { border: 1px solid rgba(103,232,249,.3); border-radius: 16px; padding: 14px; background: linear-gradient(120deg, rgba(8,145,178,.10), rgba(99,102,241,.12)); }
    .h3-final-action button { min-height: 54px !important; font-size: 15px !important; }
    .h3-muted-note { color: var(--h3-muted) !important; font-size: 12px !important; }

    @media (max-width: 900px) {
      .h3-shell { padding: 12px 12px 32px; }
      .h3-hero { padding: 24px 20px; min-height: 150px; }
      .h3-hero:after { right: -130px; opacity: .45; }
      .h3-mode-picker .wrap { grid-template-columns: 1fr !important; }
      .h3-story-editor textarea { min-height: 300px !important; }
      .h3-shot-grid { grid-template-columns: 1fr; }
    }
    """

    initial_mode = initial_mode if initial_mode in {"local_qwen", "groq", "imported_json"} else "local_qwen"
    initial_is_groq = initial_mode == "groq"
    initial_is_json = initial_mode == "imported_json"
    if initial_is_groq:
        initial_story_label = "Editable story · Groq generated or manually revised"
        initial_story_placeholder = "Generate a story with Groq, then edit the complete story here before conversion…"
        initial_mode_help = (
            "**GROQ WORKFLOW**\n\n"
            "1. Enter your creative brief.\n"
            "2. Generate the story with Groq.\n"
            "3. Edit the story in the editor.\n"
            "4. Convert the edited story into the canonical production plan."
        )
    elif initial_is_json:
        initial_story_label = "Completed story"
        initial_story_placeholder = "Paste or edit your completed story here…"
        initial_mode_help = (
            "**JSON IMPORT**\n\n"
            "Paste the canonical production JSON below. The same production finalizer, "
            "validation and H3 rendering pipeline will be used."
        )
    else:
        initial_story_label = "Editable completed story · Local Qwen"
        initial_story_placeholder = "Paste or write your completed story here. You can edit it before asking local Qwen to convert it into a production plan…"
        initial_mode_help = (
            "**LOCAL QWEN WORKFLOW**\n\n"
            "Paste or write your completed story, edit it here, then convert it with your local "
            "Qwen Director. Qwen converts the story; it does not write the story."
        )

    try:
        theme = gr.themes.Soft(
            primary_hue="cyan",
            secondary_hue="blue",
            neutral_hue="slate",
            spacing_size="md",
            radius_size="lg",
        )
    except Exception:
        theme = None

    with gr.Blocks(title="MiniMax H3 Film Studio") as demo:
        # Gradio 6 consumes theme/css from launch(); preserve the existing launch contract.
        demo.h3_launch_options = {"theme": theme, "css": css}

        with gr.Column(elem_classes=["h3-shell"]):
            gr.HTML(
                "<header class='h3-hero'>"
                "<div class='h3-hero-copy'>"
                "<div class='h3-kicker'>MINIMAX H3 · AI FILM PRODUCTION</div>"
                "<h1 class='h3-title'>Your story. Directed into film.</h1>"
                "<div class='h3-subtitle'>Build a production plan from a completed story, a Groq-generated draft, or imported production JSON. "
                "Every route shares the same validated production pipeline and H3 renderer.</div>"
                "<div class='h3-hero-pills'><span>3 INPUT PATHS</span><span>CANONICAL PRODUCTION PLAN</span><span>H3 RENDER PIPELINE</span></div>"
                "</div></header>"
            )

            with gr.Tabs(elem_classes=["h3-tabs"]):
                with gr.Tab("Studio", id="studio"):
                    gr.Markdown("01 / STORY WORKSPACE", elem_classes=["h3-section-kicker"])
                    gr.Markdown("Choose how to build your production", elem_classes=["h3-section-title"])
                    gr.Markdown(
                        "Select one input route. The resulting production plan always enters the same validation and H3 pipeline.",
                        elem_classes=["h3-section-copy"],
                    )
                    mode = gr.Radio(
                        choices=[
                            ("01 · Local Qwen — convert my story", "local_qwen"),
                            ("02 · Groq — generate, edit & convert", "groq"),
                            ("03 · Import production JSON", "imported_json"),
                        ],
                        value=initial_mode,
                        label="PRODUCTION INPUT",
                        info=None,
                        elem_classes=["h3-mode-picker"],
                    )

                    with gr.Row(elem_classes=["h3-input-grid"]):
                        with gr.Column(scale=7, elem_classes=["h3-card", "h3-card-accent", "h3-story-card"]):
                            gr.Markdown("STORY EDITOR", elem_classes=["h3-card-heading"])
                            story = gr.Textbox(
                                label=initial_story_label,
                                value=initial_story or "",
                                placeholder=initial_story_placeholder,
                                lines=18,
                                visible=not initial_is_json,
                                elem_classes=["h3-field", "h3-story-editor"],
                            )
                            gr.Markdown(
                                "Your story remains editable before conversion. Keep the narrative, character details and important continuity information in this editor.",
                                elem_classes=["h3-muted-note"],
                            )
                            production_json = gr.Code(
                                label="Canonical production JSON",
                                language="json",
                                lines=16,
                                visible=initial_is_json,
                                elem_classes=["h3-field", "h3-json-editor"],
                            )
                        with gr.Column(scale=5, elem_classes=["h3-card", "h3-source-card"]):
                            gr.Markdown("INPUT SETTINGS", elem_classes=["h3-card-heading"])
                            mode_help = gr.Markdown(
                                initial_mode_help,
                                elem_classes=["h3-mode-help"],
                            )
                            instruction = gr.Textbox(
                                label="Groq story brief",
                                placeholder="Genre, premise, characters, setting, tone, ending…",
                                lines=6,
                                visible=initial_is_groq,
                                elem_classes=["h3-field"],
                            )
                            groq_api_key = gr.Textbox(
                                label="Groq API key · optional, session only",
                                type="password",
                                value="",
                                lines=1,
                                visible=initial_is_groq,
                                elem_classes=["h3-field"],
                            )
                            generate_groq = gr.Button(
                                "Generate story with Groq",
                                variant="primary",
                                visible=initial_is_groq,
                                elem_classes=["h3-primary"],
                            )
                    mode.change(
                        fn=_mode_visibility_ui,
                        inputs=[mode],
                        outputs=[story, instruction, groq_api_key, generate_groq, production_json, mode_help],
                    )

                    with gr.Row(elem_classes=["h3-main-actions", "h3-actions"]):
                        generate = gr.Button("Generate Storyboard · Convert & Validate", variant="primary", scale=3, elem_classes=["h3-primary"])
                        regenerate = gr.Button("Retry conversion", variant="secondary", scale=1, elem_classes=["h3-secondary"])
                    gr.Markdown("The next step creates the canonical production plan. Review the storyboard before approving any H3 rendering.", elem_classes=["h3-muted-note"])

                    with gr.Accordion("Open a saved production or resume a checkpoint", open=False, elem_classes=["h3-accordion"]):
                        resume_id = gr.Textbox(
                            label="Production ID",
                            value="",
                            placeholder="production_YYYYMMDD_…",
                            lines=1,
                            elem_classes=["h3-field"],
                        )
                        saved_draft = gr.Dropdown(
                            choices=controller._draft_choices(),
                            label="Saved storyboard",
                            value=None,
                            interactive=True,
                            allow_custom_value=False,
                            elem_classes=["h3-field"],
                        )
                        with gr.Row(elem_classes=["h3-actions"]):
                            resume_button = gr.Button("Resume saved production", variant="secondary", elem_classes=["h3-secondary"])
                            retry_finalization_button = gr.Button("Retry failed finalization", variant="secondary", elem_classes=["h3-secondary"])
                            refresh = gr.Button("Refresh saved drafts", variant="secondary", elem_classes=["h3-secondary"])
                            preview = gr.Button("Preview selected", variant="secondary", elem_classes=["h3-secondary"])
                            latest = gr.Button("Preview latest for mode", variant="secondary", elem_classes=["h3-secondary"])

                    status = gr.Markdown("Ready when you are. Choose an input mode and build your production storyboard.", elem_classes=["h3-status"])

                    gr.Markdown("02 / STORYBOARD REVIEW", elem_classes=["h3-section-kicker"])
                    gr.Markdown("Review the production plan", elem_classes=["h3-section-title"])
                    gr.Markdown("Inspect the cast, scene progression and shot-level direction before rendering.", elem_classes=["h3-section-copy"])
                    with gr.Row(elem_classes=["h3-result-grid"]):
                        with gr.Column(scale=1, elem_classes=["h3-result-card"]):
                            gr.Markdown("CHARACTER ROSTER", elem_classes=["h3-card-heading"])
                            with gr.Accordion("Characters", open=True, elem_classes=["h3-accordion"]):
                                characters = gr.Markdown()
                        with gr.Column(scale=1, elem_classes=["h3-result-card"]):
                            gr.Markdown("SCENE BREAKDOWN", elem_classes=["h3-card-heading"])
                            with gr.Accordion("Scenes", open=True, elem_classes=["h3-accordion"]):
                                scenes = gr.Markdown()
                    with gr.Accordion("Shots & complete production plan", open=False, elem_classes=["h3-accordion"]):
                        shots = gr.Markdown()
                    with gr.Accordion("Provider diagnostics", open=False, elem_classes=["h3-accordion"]):
                        provider_metrics_panel = gr.JSON(label="Run metrics and actionable findings")

                    gr.Markdown("03 / SHOT INSPECTOR", elem_classes=["h3-section-kicker"])
                    gr.Markdown("Inspect individual shots", elem_classes=["h3-section-title"])
                    with gr.Row(elem_classes=["h3-actions"]):
                        shot_selector = gr.Dropdown(label="Select a shot", choices=[], value=None, interactive=True, scale=4, elem_classes=["h3-field"])
                        shot_refresh = gr.Button("Load shot details", variant="secondary", scale=1, elem_classes=["h3-secondary"])
                    shot_detail = gr.Markdown(
                        "### No shot selected\nChoose a shot to inspect its prompt, references, continuity state and QA findings.",
                        elem_classes=["h3-shot-inspector"],
                    )
                    with gr.Row(elem_classes=["h3-result-grid"]):
                        with gr.Column(scale=2, elem_classes=["h3-result-card"]):
                            shot_visual = gr.Image(label="Selected shot preview", type="filepath", height=390, elem_classes=["h3-preview"])
                            shot_visual_status = gr.Markdown()
                        with gr.Column(scale=1, elem_classes=["h3-result-card"]):
                            gr.Markdown("SHOT ACTIONS", elem_classes=["h3-card-heading"])
                            gr.Markdown("Use the selected shot's duration and QA reason to prepare a focused retake.", elem_classes=["h3-muted-note"])
                            shot_load_retake = gr.Button("Prepare retake from selected shot", variant="primary", elem_classes=["h3-primary"])

                with gr.Tab("Timeline & Preview", id="timeline"):
                    gr.Markdown("TIMING & VISUAL REVIEW", elem_classes=["h3-section-kicker"])
                    gr.Markdown("Timeline and live preview", elem_classes=["h3-section-title"])
                    gr.Markdown("Adjust shot duration and continuity, then inspect the latest sampling preview and final film.", elem_classes=["h3-section-copy"])
                    with gr.Column(elem_classes=["h3-card"]):
                        gr.Markdown("TIMELINE EDITOR", elem_classes=["h3-card-heading"])
                        timeline_table = gr.Dataframe(
                            headers=["Shot", "Scene", "Start (s)", "End (s)", "Duration (s)", "Continuity"],
                            datatype=["str", "str", "number", "number", "number", "str"],
                            value=[], interactive=True, row_count=(1, "dynamic"), column_count=(6, "fixed"),
                            elem_classes=["h3-dataframe"],
                        )
                        with gr.Row(elem_classes=["h3-actions"]):
                            load_timeline = gr.Button("Load timeline", variant="secondary", elem_classes=["h3-secondary"])
                            apply_timeline = gr.Button("Apply timeline edits", variant="primary", elem_classes=["h3-primary"])
                    timeline_status = gr.Markdown(elem_classes=["h3-status"])
                    with gr.Row(elem_classes=["h3-result-grid"]):
                        with gr.Column(scale=1, elem_classes=["h3-card"]):
                            gr.Markdown("LIVE H3 SAMPLING", elem_classes=["h3-card-heading"])
                            gr.Markdown("Optional live sampling preview. It does not replace the ComfyUI rendering backend.", elem_classes=["h3-muted-note"])
                            live_preview = gr.Image(label="Current sampling preview", type="filepath", height=340, elem_classes=["h3-preview"])
                            live_preview_status = gr.Markdown()
                            refresh_live_preview = gr.Button("Refresh live preview", variant="secondary", elem_classes=["h3-secondary"])
                            live_preview_timer = gr.Timer(value=3.0, active=False)
                        with gr.Column(scale=1, elem_classes=["h3-card"]):
                            gr.Markdown("FINAL FILM", elem_classes=["h3-card-heading"])
                            gr.Markdown("The assembled video appears here after production rendering completes.", elem_classes=["h3-muted-note"])
                            final_video = gr.Video(label="Final output", elem_classes=["h3-video"])

                with gr.Tab("Production", id="production"):
                    gr.Markdown("RENDER OPERATIONS", elem_classes=["h3-section-kicker"])
                    gr.Markdown("Production control room", elem_classes=["h3-section-title"])
                    gr.Markdown("Check runtime readiness, manage focused retakes and approve the final H3 render.", elem_classes=["h3-section-copy"])
                    with gr.Row(elem_classes=["h3-result-grid"]):
                        runtime_status_card = gr.Markdown("**Runtime**\n\nPress Check Runtime Health to inspect the configured environment.", elem_classes=["h3-card"])
                        vlm_status_card = gr.Markdown(
                            "**VLM**\n\nConfigured from `H3_VLM_ENABLED`, `H3_VLM_ENDPOINT` and `H3_VLM_MODEL`.",
                            elem_classes=["h3-card"],
                        )
                    with gr.Accordion("Runtime diagnostics", open=False, elem_classes=["h3-accordion"]):
                        runtime_json = gr.JSON()
                        runtime_status = gr.Markdown()
                        runtime_check = gr.Button("Check runtime health", variant="secondary", elem_classes=["h3-secondary"])
                    with gr.Accordion("Selective retake", open=False, elem_classes=["h3-accordion"]):
                        gr.Markdown("Mark only the defective time range. The retake manager persists the request so the renderer can replace that range and reassemble the shot.", elem_classes=["h3-muted-note"])
                        retake_shot_id = gr.Textbox(label="Shot ID", elem_classes=["h3-field"])
                        with gr.Row():
                            retake_start = gr.Number(label="Start (seconds)", value=0.0, minimum=0.0)
                            retake_end = gr.Number(label="End (seconds)", value=4.0, minimum=0.01)
                        retake_reason = gr.Textbox(label="Why should this range be retaken?", lines=3, elem_classes=["h3-field"])
                        request_retake = gr.Button("Create retake request", variant="secondary", elem_classes=["h3-secondary"])
                        retake_status = gr.Markdown()
                    gr.Markdown("FINAL APPROVAL", elem_classes=["h3-section-kicker"])
                    with gr.Row(elem_classes=["h3-final-action", "h3-actions"]):
                        approve = gr.Button("Approve & Generate Video · Final H3 Render", variant="primary", scale=3, elem_classes=["h3-primary"])
                        refresh_job = gr.Button("Refresh job status", variant="secondary", scale=1, elem_classes=["h3-secondary"])
                    result_status = gr.Markdown(elem_classes=["h3-status"])

            session_plan_path = gr.Textbox(value="", visible=False, interactive=False)

            generation_outputs = [status, characters, scenes, shots, result_status, final_video, session_plan_path, saved_draft, provider_metrics_panel]

            generate_groq.click(fn=controller.generate_groq_story, inputs=[instruction, groq_api_key], outputs=[story])
            generate.click(fn=generate_storyboard_ui, inputs=[story, mode, instruction, production_json, groq_api_key], outputs=generation_outputs)
            regenerate.click(fn=regenerate_storyboard_ui, inputs=[story, mode, instruction, production_json, groq_api_key], outputs=generation_outputs)
            resume_button.click(fn=controller.resume_production, inputs=[resume_id], outputs=generation_outputs)
            retry_finalization_button.click(fn=controller.retry_finalization, inputs=[resume_id], outputs=generation_outputs)
            preview.click(fn=controller.preview_saved, inputs=[saved_draft], outputs=[status, characters, scenes, shots, result_status, final_video, session_plan_path])
            latest.click(fn=preview_latest_ui, inputs=[mode], outputs=[saved_draft, status, characters, scenes, shots, result_status, final_video, session_plan_path])
            refresh.click(fn=refresh_saved_drafts_ui, inputs=[saved_draft], outputs=[saved_draft])

            approve.click(fn=controller.approve_and_generate, inputs=[session_plan_path], outputs=[result_status, final_video, session_plan_path])
            refresh_job.click(fn=controller.refresh_job_status, inputs=[session_plan_path], outputs=[result_status, final_video, session_plan_path])
            refresh_live_preview.click(fn=controller.latest_live_preview, inputs=[session_plan_path], outputs=[live_preview, live_preview_status])
            live_preview_timer.tick(fn=controller.latest_live_preview, inputs=[session_plan_path], outputs=[live_preview, live_preview_status])
            load_timeline.click(fn=controller.timeline_table, inputs=[session_plan_path], outputs=[timeline_table, timeline_status])
            load_timeline.click(fn=controller.shot_options, inputs=[session_plan_path], outputs=[shot_selector, shot_detail])
            shot_selector.change(fn=controller.shot_detail, inputs=[session_plan_path, shot_selector], outputs=[shot_detail])
            shot_refresh.click(fn=controller.shot_detail, inputs=[session_plan_path, shot_selector], outputs=[shot_detail])
            shot_selector.change(fn=controller.shot_preview, inputs=[session_plan_path, shot_selector], outputs=[shot_visual, shot_visual_status])
            shot_selector.change(fn=controller.shot_retake_defaults, inputs=[session_plan_path, shot_selector], outputs=[retake_shot_id, retake_start, retake_end, retake_reason])
            shot_load_retake.click(fn=controller.shot_retake_defaults, inputs=[session_plan_path, shot_selector], outputs=[retake_shot_id, retake_start, retake_end, retake_reason])
            apply_timeline.click(fn=controller.apply_timeline_edits, inputs=[session_plan_path, timeline_table], outputs=[timeline_table, timeline_status, session_plan_path])
            runtime_check.click(fn=controller.runtime_health, inputs=[session_plan_path], outputs=[runtime_json, runtime_status])
            request_retake.click(fn=controller.create_retake_request, inputs=[session_plan_path, retake_shot_id, retake_start, retake_end, retake_reason], outputs=[retake_status, session_plan_path])

            def runtime_card_ui(session_groq_key: str = ""):
                try:
                    from ui.storyboard_services import runtime_status_cards
                    report = RuntimeDiagnostics(ROOT).collect()
                    runtime_text, vlm_text = runtime_status_cards(report)
                    server_key = bool((report.get("providers", {}) or {}).get("groq", {}).get("configured"))
                    session_key_provided = bool(str(session_groq_key or "").strip())
                    runtime_text += (
                        f" · Groq key: session={'provided (not yet validated)' if session_key_provided else 'not provided'}, "
                        f"server={'configured' if server_key else 'not configured'}"
                    )
                    return runtime_text, vlm_text
                except Exception as exc:
                    return "**Runtime:** 🔴 diagnostics failed", f"**VLM:** status unavailable — {exc}"

            runtime_check.click(fn=runtime_card_ui, inputs=[groq_api_key], outputs=[runtime_status_card, vlm_status_card])

    return demo


def serve_storyboard_gradio(
    plan_path: Path | None = None,
    wait_for_approval: bool = False,
    initial_story: str | None = None,
    initial_mode: str = "local_qwen",
):

    del plan_path
    del wait_for_approval

    os.environ.setdefault("H3_DIRECTOR_ENABLED", "1")

    controller = (
        ProductionController()
    )

    demo = build_app(
        controller=controller,
        initial_story=initial_story,
        initial_mode=initial_mode,
    )

    auth_user = os.getenv("H3_GRADIO_USERNAME", "").strip()
    auth_password = os.getenv("H3_GRADIO_PASSWORD", "")
    if bool(auth_user) != bool(auth_password):
        raise RuntimeError(
            "Configure both H3_GRADIO_USERNAME and H3_GRADIO_PASSWORD, or leave both empty. "
            "A half-configured Gradio authentication pair is not allowed."
        )
    launch_options = {k: v for k, v in getattr(demo, "h3_launch_options", {}).items() if v}
    if auth_user and auth_password:
        launch_options["auth"] = (auth_user, auth_password)

    try:
        concurrency_limit = int(os.getenv("H3_GRADIO_CONCURRENCY_LIMIT", "1"))
    except ValueError as exc:
        raise RuntimeError("H3_GRADIO_CONCURRENCY_LIMIT must be a positive integer.") from exc
    if not 1 <= concurrency_limit <= 8:
        raise RuntimeError("H3_GRADIO_CONCURRENCY_LIMIT must be between 1 and 8.")
    demo.queue(default_concurrency_limit=concurrency_limit)

    demo.launch(
        server_name=STORYBOARD_HOST,
        server_port=STORYBOARD_PORT,
        share=storyboard_share_enabled(),
        show_error=True,
        **launch_options,
    )

def main():
    serve_storyboard_gradio()


if __name__ == "__main__":
    main()
