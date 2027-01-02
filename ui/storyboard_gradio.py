from __future__ import annotations

import html
import json
import re
import os
import sys
import threading
import time
import traceback
import uuid
from copy import deepcopy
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
from pipeline.reference_manager import (
    ALL_LOCATIONS,
    MAX_IMAGES_PER_CHARACTER,
    MUSIC_PARTS,
    USER_REFS_DIRNAME,
    VOICE_MAX_SECONDS,
    apply_user_references,
    audio_warnings,
    load_library,
    location_key,
    music_tracks,
    photo_warnings,
    remember_reference,
    reuse_references,
    set_library_enabled,
    stamp_look,
    store_user_audio,
    store_user_image,
)
from ui.shot_view_model import shot_choices, render_shot_card
from ui.storyboard_cards import CARDS_CSS, character_cards, scene_cards, shot_detail_list
from ui.spatial import SPATIAL_CSS, SPATIAL_JS, STARTER_STORIES, scene_orbit
from ui.studio_panels import (
    looks_like_instructions,
    STUDIO_CSS,
    gpu_snapshot,
    render_activity,
    production_snapshot,
    render_director_console,
    render_dock,
    render_header,
    estimate_duration,
    record_duration,
    render_shot_field,
)
from planner.model_staging import (
    background_stage_status,
    resolve_launch_path,
    start_background_stage,
)
from planner.config import (
    setting,
    GROQ_MODE,
    IMPORTED_JSON_MODE,
    DIRECTOR_MODEL_PATH,
    DIRECTOR_STAGE_LOCAL,
    DIRECTOR_STAGE_ROOT,
    DIRECTOR_STAGE_THREADS,
    LOCAL_QWEN_MODE,
    director_enabled,
    STORYBOARD_HOST,
    STORYBOARD_PORT,
    storyboard_share_enabled,
    COMFYUI_DIRECTORY,
)


TIMINGS_PATH = ROOT / "data" / "production" / "conversion_timings.json"


def _maybe_start_qwen_staging(mode_value: str) -> None:
    """Copy the Qwen checkpoint to local scratch in the background once Local Qwen is in use."""
    if mode_value != LOCAL_QWEN_MODE or not DIRECTOR_STAGE_LOCAL or not director_enabled():
        return
    try:
        if Path(DIRECTOR_MODEL_PATH).is_dir():
            start_background_stage(DIRECTOR_MODEL_PATH, DIRECTOR_STAGE_ROOT, DIRECTOR_STAGE_THREADS)
    except Exception as exc:
        print(f"[STAGE] could not start background staging: {exc}", flush=True)


def _director_console_html(mode_value: str) -> str:
    """Collect real readiness checks for the Director Console panel."""
    model_found = staged = False
    try:
        model_found = bool(DIRECTOR_MODEL_PATH) and Path(DIRECTOR_MODEL_PATH).is_dir()
        if model_found and DIRECTOR_STAGE_LOCAL:
            staged = resolve_launch_path(Path(DIRECTOR_MODEL_PATH).resolve(), DIRECTOR_STAGE_ROOT)[1] == "staged"
    except OSError:
        pass
    return render_director_console(mode_value, {
        "model_found": model_found,
        "staged": staged,
        "stage": background_stage_status(),
        "groq_key": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "gpus": gpu_snapshot(),
        "estimate": estimate_duration(TIMINGS_PATH, f"conversion:{mode_value}"),
    })


SESSIONS_ROOT = (
    ROOT
    / "data"
    / "production"
    / "sessions"
)


LOCAL_STORY_LABEL = "Completed story · Local Qwen · editable"
LOCAL_STORY_PLACEHOLDER = (
    "Paste or write your completed story here. You can edit it before asking local Qwen to convert it "
    "into a production plan…"
)
GROQ_STORY_LABEL = "Step 3 · Groq's story · written for you, edit it if you like"
GROQ_STORY_PLACEHOLDER = "Leave empty. Groq writes the story here. Do not paste instructions here."
GROQ_HELP = (
    "**GROQ WORKFLOW**\n\n"
    "1. Paste your prompt into the Groq brief.\n"
    "2. Press Write story + production preview. Groq writes the story, cast, scenes, shots and dialogue.\n"
    "3. Review it in the Storyboard tab. It is saved under its story title.\n"
    "4. Only if you edit the story, press Generate Storyboard to rebuild the preview."
)


class ProductionController:

    def __init__(self):

        self._lock = (
            threading.Lock()
        )
        self._render_lock = threading.Lock()
        self._stop_requests: set[str] = set()
        self._active_job_id = ""
        self.render_activity = ""
        self._job_queue = ProductionJobQueue(
            ROOT / "data" / "production" / "jobs.sqlite3"
        )
        self._plan_store = ProductionPlanStore()
        self._job_queue.recover_stale(max_age_seconds=21600.0)
        # One app runs the renders, so a job still "running" at start-up was cut off with the last app.
        self._job_queue.end_jobs(("running",), "Interrupted when the app closed. Press Start to continue.")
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

        title = " ".join(str(plan.get("title", "") or "").split())[:70] or "Untitled story"
        stamp = re.search(r"(\d{8}_\d{6})_([0-9a-f]+)$", production_id)
        if not stamp:
            return f"{title} · {label} · {production_id}"
        saved = datetime.strptime(stamp.group(1), "%Y%m%d_%H%M%S").strftime("%d %b %H:%M")
        return f"{title} · {label} · {saved} · {stamp.group(2)[-6:]}"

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

        character_text = character_cards([c for c in characters if isinstance(c, dict)])
        plan_scenes = [c for c in scenes if isinstance(c, dict)]
        plan_shots = [c for c in shots if isinstance(c, dict)]
        scene_text = scene_orbit(plan_scenes, plan_shots) + scene_cards(plan_scenes, plan_shots)
        shot_text = shot_detail_list([c for c in shots if isinstance(c, dict)])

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

        semantic = plan.get("semantic_review", {}) or {}
        semantic_text = ""
        if semantic:
            semantic_status = str(semantic.get("status", "") or "").upper()
            semantic_findings = semantic.get("findings", []) or []
            semantic_text = (
                f"\n\n**Semantic review:** {semantic_status}"
                f" ({len(semantic_findings)} finding(s))"
            )
            for finding in semantic_findings[:8]:
                if isinstance(finding, dict):
                    semantic_text += f"\n\n- {html.escape(str(finding.get('message') or finding.get('code')))}"
        summary = (
            "### STORYBOARD READY\n\n"
            f"#### {html.escape(' '.join(str(plan.get('title', '') or 'Untitled story').split()))}\n\n"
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
            f"{semantic_text}"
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

    def generate_groq_story(self, instruction: str, api_key: str = "", progress_callback=None) -> str:
        instruction = str(instruction or "").strip()
        if not instruction:
            raise ValueError("The Groq brief (step 1) is empty. Paste your story instructions there, not into the Story box.")
        from planner.groq_provider import GroqProvider
        return GroqProvider(api_key=str(api_key or "") or None).generate_story(
            instruction, progress_callback=progress_callback,
        )

    def test_groq_connection(self, api_key: str = "") -> str:
        """Test Groq authentication without exposing or persisting the supplied key."""
        from planner.groq_provider import GroqAPIError, GroqProvider

        provider = GroqProvider(api_key=str(api_key or "").strip() or None)
        if not provider.available:
            return (
                "### Groq is not configured\n\n"
                "Enter a session-only API key, or configure `GROQ_API_KEY` through "
                "Kaggle Secrets / `.env`. The key is never written to the production files."
            )

        try:
            provider.check_connection()
        except GroqAPIError as exc:
            if exc.status_code == 401:
                return "### Authentication failed\n\nGroq rejected the API key (HTTP 401). Check the key and try again."
            if exc.status_code == 403:
                return "### Access denied\n\nGroq refused access (HTTP 403). Check account/model permissions."
            if exc.status_code == 404:
                return f"### Model unavailable\n\nGroq could not find model `{provider.model}` (HTTP 404). Check `GROQ_MODEL`."
            if exc.status_code == 429:
                return "### Rate limit reached\n\nGroq accepted the endpoint but rate-limited the test. Wait and try again."
            return f"### Groq test failed\n\nThe API returned HTTP {exc.status_code}. Check the provider configuration."
        except Exception as exc:
            # Do not display raw request/provider payloads in the UI. They may
            # contain provider diagnostics that are not appropriate for users.
            return (
                "### Groq connection failed\n\n"
                f"`{type(exc).__name__}` — check internet access, `GROQ_BASE_URL`, "
                "`GROQ_MODEL` and the server log."
            )

        return (
            "### Connected to Groq\n\n"
            f"Authentication and a test completion succeeded for `{provider.model}`. "
            "Your API key was not saved."
        )

    def resume_production(self, production_id: str):
        production_id = str(production_id or "").strip()
        if not production_id:
            return ("### RESUME\nEnter an existing Production ID first.", "", "", "", "", None, "",
                    self._draft_choices(), {})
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
        lock_held: bool = False,
    ):

        story = str(
            story or ""
        ).strip()
        mode = str(mode or LOCAL_QWEN_MODE).strip()
        instruction = str(instruction or "").strip()
        production_json = str(production_json or "").strip()

        if mode not in {LOCAL_QWEN_MODE, GROQ_MODE, IMPORTED_JSON_MODE}:
            return (
                "### ERROR\nUnknown production input mode. Use local_qwen, groq, or imported_json.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )

        if mode == IMPORTED_JSON_MODE and not production_json:
            return (
                "### ERROR\nPlease paste production JSON.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )
        if mode == GROQ_MODE and not story:
            return (
                "### ERROR\nThere is no Groq story yet. Enter a prompt in step 1 and press step 2.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )
        if mode == LOCAL_QWEN_MODE and not story:
            return (
                "### ERROR\nPlease paste a completed story; local Qwen converts it and does not expand premises into stories.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )

        if not lock_held and not self._lock.acquire(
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

            if mode == IMPORTED_JSON_MODE:
                print("[IMPORT] reading your JSON file on this machine; no AI provider is called", flush=True)
                if callable(progress_callback):
                    progress_callback("Validating imported production JSON · parsing canonical plan and checking schema")
                from planner.production_schema import parse_production_json
                production = parse_production_json(production_json)
                story = production.story
            elif mode == GROQ_MODE:
                if looks_like_instructions(story):
                    raise RuntimeError(
                        "The Story box holds writing instructions, not a finished story. Cut them, paste them into "
                        "'Groq brief' (step 1), press 'Write story + production preview'."
                    )
                if not story:
                    raise RuntimeError("There is no Groq story yet. Enter a prompt in step 1 and press step 2.")
                from planner.groq_provider import GroqProvider
                production = GroqProvider(api_key=str(api_key or "") or None).convert_story(
                    story,
                    brief=instruction,
                    progress_callback=lambda stage, detail="": progress_callback(
                        stage + (" · " + detail if detail else "")
                    ) if callable(progress_callback) else None,
                )
            else:
                if looks_like_instructions(story):
                    raise RuntimeError(
                        "The Story box holds writing instructions, not a finished story. Local Qwen only converts a "
                        "finished story. Choose the Groq mode and paste them into 'Groq brief', or paste your story here."
                    )
                from planner.story_director import StoryDirector
                production = StoryDirector().convert_story(
                    story,
                    progress_callback=lambda stage, detail="": progress_callback(stage + (" · " + detail if detail else "")) if callable(progress_callback) else None,
                )

            if callable(progress_callback):
                progress_callback("Compiling production plan · finalizing canonical IDs, timeline and render contracts")

            plan = orchestrator.create_production_plan_from_json(
                production,
                production_id="",
                input_mode=mode,
                workflow_mode="auto",
                profile="turbo",
                upscale_enabled=False,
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

            self._reuse_saved_references(plan, plan_path)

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

            # A caller that already holds the operation lock releases it itself.
            if not lock_held:
                self._lock.release()

    def generate_groq_production(
        self,
        instruction: str,
        api_key: str = "",
        progress_callback=None,
        story_callback=None,
    ):
        """Write the Groq story and build its production preview as one locked operation."""
        if not self._lock.acquire(blocking=False):
            return (
                "### BUSY\nAnother production operation is running.",
                "", "", "", "", None, "", self._draft_choices(), {},
            )
        try:
            def story_progress(stage: str, detail: str = ""):
                if progress_callback:
                    progress_callback(str(stage) + (" · " + str(detail) if detail else ""))

            story = self.generate_groq_story(instruction, api_key, progress_callback=story_progress)
            if story_callback:
                story_callback(story)
            return self.generate_storyboard(
                story, GROQ_MODE, progress_callback=progress_callback,
                instruction=instruction, api_key=api_key, lock_held=True,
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


    TEST_SHOT_LIMIT = 3

    def _persist_reference_plan(self, plan: dict, plan_path: Path) -> None:
        """Save a plan whose references, look or quality changed and keep its checkpoint in step."""
        stamp_look(plan)
        ProductionPlanStore.atomic_save_unlocked(plan_path, plan)
        production_id = str(plan.get("production_id", "")).strip()
        store = ProductionCheckpoint(ROOT)
        try:
            state = store.load(production_id)
        except FileNotFoundError:
            return
        if isinstance(state.get("production_plan"), dict):
            state["production_plan"] = plan
            state["plan_sha256"] = store.plan_digest(plan)
            state["status"] = "ready"
            state["stage"] = "references_updated"
            state["error"] = ""
            store.save(production_id, state)

    def _reuse_saved_references(self, plan: dict, plan_path: Path) -> None:
        """Give a new storyboard the uploads remembered under the same names."""
        try:
            production_id = Path(str(plan.get("production_id", ""))).name
            folder = ProductionCheckpoint(ROOT).root.parent / production_id / USER_REFS_DIRNAME
            with self._plan_store.lock(plan_path):
                candidate = deepcopy(plan)
                attached = reuse_references(ROOT, candidate, folder)
                if not attached:
                    return
                candidate["user_references"]["reused"] = attached
                self._persist_reference_plan(candidate, plan_path)
            plan.clear()
            plan.update(candidate)
        except Exception:
            # A remembered upload must never cost the user a finished storyboard.
            traceback.print_exc()

    def set_reuse_uploads(self, enabled: bool) -> str:
        set_library_enabled(ROOT, enabled)
        return (
            "### SAVED\nNew storyboards will get your uploads back."
            if enabled else "### SAVED\nNew storyboards will start without uploads."
        )

    def reference_gallery(self, plan_path_value: str) -> list:
        """Small copies of the attached pictures, so the right file can be checked by eye."""
        from PIL import Image

        try:
            plan = self._load_plan(plan_path_value)[0]
        except Exception:
            return []
        spec = plan.get("user_references") or {}
        names = {str(c.get("character_id", "")): str(c.get("name", "")) for c in plan.get("characters", []) or []}
        pictures = [
            (path, names.get(cid, cid))
            for cid, entry in (spec.get("characters") or {}).items() for path in entry.get("images") or []
        ]
        pictures += [
            (entry["image"], "All locations" if key == ALL_LOCATIONS else key)
            for key, entry in (spec.get("locations") or {}).items()
        ]
        gallery = []
        for path, caption in pictures:
            if not Path(path).is_file():
                continue
            with Image.open(path) as image:
                thumbnail = image.convert("RGB")
            thumbnail.thumbnail((320, 320))
            gallery.append((thumbnail, caption))
        return gallery

    def queue_test_render(self, plan_path_value: str, shot_ids, quality: str = "turbo") -> str:
        """Queue a short clip of a few shots as its own production; the storyboard is not touched."""
        if not self._lock.acquire(blocking=False):
            return "### BUSY\nAnother production operation is running; nothing was queued."
        try:
            plan, plan_path = self._load_plan(plan_path_value)
            wanted = [str(value) for value in (shot_ids or [])]
            if not 1 <= len(wanted) <= self.TEST_SHOT_LIMIT:
                return f"### ERROR\nChoose 1 to {self.TEST_SHOT_LIMIT} shots."
            if str(plan.get("job_status", "") or "").lower() in {"queued", "running"}:
                return "### BUSY\nThe full render is already queued or running."
            latest = self._latest_job_plan(plan_path, "test_render")
            if latest and str(latest[0].get("job_status", "") or "").lower() in {"queued", "running"}:
                return "### BUSY\nA test render is already queued or running."

            everything = sorted(plan.get("shots", []) or [], key=lambda item: int(item.get("order", 0) or 0))
            unknown = set(wanted) - {str(item.get("shot_id", "")) for item in everything}
            if unknown:
                return f"### ERROR\nUnknown shot: {', '.join(sorted(unknown))}"

            stamp = f"{time.time_ns() // 1_000_000:013d}"
            production_id = f"{str(plan.get('production_id', '')).strip()[:80]}-test-{stamp}"
            test = deepcopy(plan)
            for key in ("job_id", "job_status", "job_error", "job_result", "final_video"):
                test.pop(key, None)
            test["production_id"] = production_id
            selected, previous = [], None
            for item in everything:
                shot_id = str(item.get("shot_id", ""))
                if shot_id in wanted:
                    shot = deepcopy(item)
                    for key in ("retake_requested", "retake_start_seconds", "retake_end_seconds", "retake_reason"):
                        shot.pop(key, None)
                    # Without its real predecessor a shot cannot continue from a previous frame.
                    if previous not in wanted:
                        shot["continuity_mode"] = "independent"
                    selected.append(shot)
                previous = shot_id
            test["shots"] = selected
            self._apply_render_quality(test, quality)
            stamp_look(test)
            ProductionTimeline(test).build()

            folder = ProductionCheckpoint(ROOT).root.parent / production_id
            folder.mkdir(parents=True, exist_ok=True)
            manifest = Path(str(selected[0].get("reference_role_manifest", "") or ""))
            if manifest.is_file():
                # The runner rewrites the manifest, so the test works on its own copy.
                copy = folder / manifest.name
                copy.write_bytes(manifest.read_bytes())
                for shot in selected:
                    shot["reference_role_manifest"] = str(copy)
                test["storyboard_reference_manifest"] = str(copy)

            test["approval"] = {"status": "approved", "approved_at": datetime.now().isoformat()}
            test_path = plan_path.with_name(f"test_render_{stamp}.json")
            with self._plan_store.lock(test_path):
                ProductionPlanStore.atomic_save_unlocked(test_path, test)
                test["job_id"] = self._job_queue.submit(
                    production_id, test_path,
                    {"profile": test.get("profile", "turbo"), "upscale_enabled": bool(test.get("upscale_enabled", False))},
                )
                test["job_status"] = "queued"
                ProductionPlanStore.atomic_save_unlocked(test_path, test)
            return f"### TEST QUEUED\n{len(selected)} shot(s). Press Check test render to see the clip."
        except Exception as exc:
            return "### ERROR\n" + str(exc)
        finally:
            self._lock.release()

    def _latest_job_plan(self, plan_path: Path, prefix: str) -> tuple[dict, Path] | None:
        for path in sorted(plan_path.parent.glob(f"{prefix}_*.json"), reverse=True):
            try:
                return self._load_plan(str(path))[0], path
            except Exception:
                continue
        return None

    def test_render_status(self, plan_path_value: str) -> tuple[str, str | None]:
        return self._job_status(plan_path_value, "test_render", "TEST", "No test render yet for this storyboard.")

    def _job_status(self, plan_path_value: str, prefix: str, title: str, nothing: str) -> tuple[str, str | None]:
        try:
            _, plan_path = self._load_plan(plan_path_value)
        except Exception as exc:
            return "### ERROR\n" + str(exc), None
        latest = self._latest_job_plan(plan_path, prefix)
        if latest is None:
            return nothing, None
        self._job_queue.reconcile_plan_states(self._plan_store)
        test = self._load_plan(str(latest[1]))[0]
        status = str(test.get("job_status", "") or "unknown").lower()
        shots = ", ".join(str(item.get("shot_id", "")) for item in test.get("shots", []) or [])
        message = f"### {title} {status.upper()}"
        if prefix == "test_render":
            message += f"\nShots: {shots}"
        if status == "failed":
            message += f"\n\n{test.get('job_error', '')}"
        video = str(test.get("final_video", "") or "")
        return message, video if status == "completed" and Path(video).is_file() else None

    QUALITY_CHOICES = [("Quality · 20 steps, more detail, much slower", "quality"), ("Turbo · 8 steps, fast", "turbo")]
    STYLE_PRESETS = [
        "2D anime, clean line art, cel shading",
        "Semi-realistic 3D animation, soft global illumination",
        "Photorealistic live-action cinema, natural skin texture",
        "Bold comic-book ink, heavy linework",
        "Hand-painted watercolour animation",
    ]
    UPSCALE_CHOICES = [
        ("1080p AI enhance · redraws fine detail on the GPUs, slow", "ai"),
        ("1080p quick resize · a few minutes, no new detail", "resize"),
    ]

    @staticmethod
    def _apply_render_quality(plan: dict, quality: str) -> None:
        turbo = str(quality).strip().lower() == "turbo"
        plan["profile"] = "turbo" if turbo else "base"
        plan["upscale_enabled"] = False
        for shot in plan.get("shots", []) or []:
            shot["workflow_mode"] = "turbo_ref2va" if turbo else "ref2va"
            if "steps" in shot:
                from planner.config import H3_STEPS, TURBO_STEPS
                shot["steps"] = TURBO_STEPS if turbo else H3_STEPS

    def quality_for(self, plan_path_value: str) -> str:
        """A storyboard that was already sent to render keeps the quality it was sent with."""
        try:
            plan = self._load_plan(plan_path_value)[0]
        except Exception:
            return "quality"
        started = plan.get("job_id") or (plan.get("approval") or {}).get("status") in {"approved", "completed"}
        return "turbo" if started and plan.get("profile") == "turbo" else "quality"

    def look_panel(self, plan_path_value: str) -> tuple[str, list[list[str]]]:
        """The film's art style and one outfit row per character per scene."""
        try:
            plan = self._load_plan(plan_path_value)[0]
        except Exception:
            return "", []
        characters = {str(c.get("character_id", "")): c for c in plan.get("characters", []) or []}
        rows = []
        for scene in plan.get("scenes", []) or []:
            scene_id = str(scene.get("scene_id", ""))
            present = list(scene.get("character_ids", []) or [])
            for shot in plan.get("shots", []) or []:
                if str(shot.get("scene_id", "")) == scene_id:
                    present += list(shot.get("character_ids", []) or [])
            outfits = scene.get("wardrobe") or {}
            for cid in dict.fromkeys(str(value) for value in present):
                if cid not in characters:
                    continue
                name = str(characters[cid].get("name", ""))
                rows.append([scene_id, str(scene.get("location", "")), name,
                             str(outfits.get(cid) or outfits.get(name) or "")])
        return str(plan.get("visual_style", "") or ""), rows

    def save_look(self, plan_path_value: str, style: str, table) -> str:
        """Store the art style and scene outfits on a storyboard that has not been rendered."""
        if not self._lock.acquire(blocking=False):
            return "### BUSY\nAnother production operation is running; nothing was changed."
        try:
            _, plan_path = self._load_plan(plan_path_value)
            with self._plan_store.lock(plan_path):
                plan = self._load_plan(str(plan_path))[0]
                job_status = str(plan.get("job_status", "") or "").strip().lower()
                if job_status in {"queued", "running", "completed"} or (plan.get("approval") or {}).get("status") == "completed":
                    return "### LOCKED\nThe look cannot change once a render is queued or finished."
                if hasattr(table, "to_numpy"):
                    table = table.to_numpy().tolist()
                ids = {str(c.get("name", "")): str(c.get("character_id", "")) for c in plan.get("characters", []) or []}
                outfits: dict[str, dict[str, str]] = {}
                for row in table or []:
                    if len(row) >= 4 and str(row[2]) in ids:
                        text = str(row[3] if row[3] is not None else "").strip()
                        if text and text.lower() != "nan":
                            outfits.setdefault(str(row[0]), {})[ids[str(row[2])]] = text
                for scene in plan.get("scenes", []) or []:
                    chosen = outfits.get(str(scene.get("scene_id", "")))
                    if chosen:
                        scene["wardrobe"] = chosen
                    else:
                        scene.pop("wardrobe", None)
                plan["visual_style"] = str(style or "").strip()
                self._persist_reference_plan(plan, plan_path)
            return "### LOOK SAVED\nIt will be used when you render."
        except Exception as exc:
            return "### ERROR\n" + str(exc)
        finally:
            self._lock.release()

    def queue_upscale(self, plan_path_value: str, mode: str) -> str:
        """Queue a 1080p version of a finished film; the original file is kept."""
        if not self._lock.acquire(blocking=False):
            return "### BUSY\nAnother production operation is running; nothing was queued."
        try:
            plan, plan_path = self._load_plan(plan_path_value)
            if mode not in {value for _, value in self.UPSCALE_CHOICES}:
                return "### ERROR\nChoose an upscale type."
            film = Path(str(plan.get("final_video", "") or ""))
            finished = (plan.get("approval") or {}).get("status") == "completed" or plan.get("job_status") == "completed"
            if not finished or not film.is_file():
                return "### ERROR\nRender the film first; upscaling works on the finished video."
            latest = self._latest_job_plan(plan_path, "upscale")
            if latest and str(latest[0].get("job_status", "") or "").lower() in {"queued", "running"}:
                return "### BUSY\nAn upscale is already queued or running."
            job = deepcopy(plan)
            for key in ("job_id", "job_status", "job_error", "job_result", "final_video"):
                job.pop(key, None)
            stamp = f"{time.time_ns() // 1_000_000:013d}"
            production_id = str(plan.get("production_id", "")).strip()
            output = ProductionCheckpoint(ROOT).root.parent / production_id / "upscaled" / f"final_1080p_{mode}.mp4"
            job["upscale_request"] = {"mode": mode, "source": str(film), "output": str(output)}
            job["approval"] = {"status": "approved", "approved_at": datetime.now().isoformat()}
            job_path = plan_path.with_name(f"upscale_{stamp}.json")
            with self._plan_store.lock(job_path):
                ProductionPlanStore.atomic_save_unlocked(job_path, job)
                job["job_id"] = self._job_queue.submit(production_id, job_path, {"kind": "upscale", "mode": mode})
                job["job_status"] = "queued"
                ProductionPlanStore.atomic_save_unlocked(job_path, job)
            return "### UPSCALE QUEUED\nPress Check upscale to see the result."
        except Exception as exc:
            return "### ERROR\n" + str(exc)
        finally:
            self._lock.release()

    def upscale_status(self, plan_path_value: str) -> tuple[str, str | None]:
        return self._job_status(plan_path_value, "upscale", "UPSCALE", "No upscale yet for this film.")

    def _execute_upscale(self, plan: dict, plan_path: Path) -> tuple[str, str, str]:
        request = plan["upscale_request"]
        output = Path(request["output"])
        if request["mode"] == "resize":
            from execution.assembly_manager import AssemblyManager
            AssemblyManager(output.parent).resize(Path(request["source"]), output)
        else:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("No NVIDIA CUDA GPU is available.")
            from execution.h3_runtime import H3Runtime
            from execution.comfy_client import ComfyClient
            from execution.production_runner import ProductionRunner
            from planner.qwen_director_runtime import shutdown_qwen_before_render
            shutdown_qwen_before_render()
            workers = H3Runtime.launch_workers(ROOT, list(range(torch.cuda.device_count())))
            try:
                clients = {
                    gpu_id: ComfyClient(
                        base_url=worker["url"],
                        timeout=float(setting("runtime.comfyui_request_timeout_seconds")),
                        request_retries=int(setting("runtime.comfyui_request_retries")),
                    )
                    for gpu_id, worker in workers.items()
                }
                ProductionRunner(project_root=ROOT, comfy_clients=clients).upscale_production(plan, output)
            finally:
                H3Runtime.stop_workers(workers)
        return f"### COMPLETE\nUpscaled film: `{output}`", str(output), str(plan_path)

    def reference_panel(self, plan_path_value: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]], str]:
        """Character choices, location choices and what is attached now."""
        try:
            plan = self._load_plan(plan_path_value)[0]
        except Exception:
            return [], [], "Create or load a storyboard first, then attach references here."
        characters = [c for c in plan.get("characters", []) or [] if isinstance(c, dict)]
        places: dict[str, str] = {}
        for item in [*(plan.get("scenes", []) or []), *(plan.get("shots", []) or [])]:
            name = str((item or {}).get("location", "") or "").strip()
            if name:
                places.setdefault(location_key(name), name)
        spec = plan.get("user_references") or {}
        rows = ["| Reference | Source |", "|---|---|"]
        for character in characters:
            entry = (spec.get("characters") or {}).get(str(character.get("character_id", ""))) or {}
            parts = []
            if entry.get("images"):
                outfit = "outfit from photo" if entry.get("keep_outfit") else "outfit from story"
                parts.append(f"{len(entry['images'])} photo(s), {outfit}")
            if entry.get("voice"):
                parts.append("voice sample")
            name = str(character.get("name", "")).replace("|", "/")
            rows.append(f"| {name} | {', '.join(parts) or 'created from the story'} |")
        locations = spec.get("locations") or {}
        for key, name in [(ALL_LOCATIONS, "All other locations"), *places.items()]:
            if key in locations:
                rows.append(f"| {name.replace('|', '/')} | uploaded background |")
        if not locations:
            rows.append("| Backgrounds | created from the story |")
        tracks = music_tracks(plan)
        if tracks:
            level = round(float((spec.get("music") or {}).get("volume", 0.35)) * 100)
            for part, title in MUSIC_PARTS.items():
                if part in tracks:
                    rows.append(f"| Music, {title} | uploaded track at {level}% |")
            if "all" not in tracks:
                rows.append("| Music, other acts | created from the story |")
        else:
            rows.append("| Music | created from the story |")
        if spec.get("reused"):
            names = ", ".join(str(item) for item in spec["reused"]).replace("|", "/")
            rows.append(f"\nRe-attached from your earlier uploads: {names}.")
        return (
            [(str(c.get("name", "")), str(c.get("character_id", ""))) for c in characters],
            [("All locations", ALL_LOCATIONS), *[(name, key) for key, name in places.items()]],
            "\n".join(rows),
        )

    def save_references(
        self,
        plan_path_value: str,
        kind: str,
        target: str = "",
        images=None,
        voice=None,
        keep_outfit: bool = False,
        music=None,
        volume: float = 0.35,
        remove: bool = False,
        part: str = "all",
    ) -> str:
        """Attach or remove uploaded references on a storyboard that has not been rendered."""
        if not self._lock.acquire(blocking=False):
            return "### BUSY\nAnother production operation is running; nothing was changed."
        try:
            _, plan_path = self._load_plan(plan_path_value)
            with self._plan_store.lock(plan_path):
                plan = self._load_plan(str(plan_path))[0]
                job_status = str(plan.get("job_status", "") or "").strip().lower()
                approval_status = str((plan.get("approval", {}) or {}).get("status", "") or "").strip().lower()
                if "completed" in (job_status, approval_status):
                    return "### COMPLETE\nThis production has already been rendered. Build a new storyboard to change references."
                if job_status in {"queued", "running"}:
                    return f"### BUSY\nReferences cannot change while the render job is `{job_status}`."
                production_id = str(plan.get("production_id", "")).strip()
                if not production_id:
                    raise RuntimeError("Production ID is missing from the storyboard plan.")
                folder = ProductionCheckpoint(ROOT).root.parent / Path(production_id).name / USER_REFS_DIRNAME
                spec = dict(plan.get("user_references") or {})
                stamp = uuid.uuid4().hex[:8]
                spec.pop("reused", None)
                warnings: list[str] = []

                if kind == "character":
                    known = {str(c.get("character_id", "")) for c in plan.get("characters", []) or []}
                    if target not in known:
                        raise RuntimeError("Choose a character first.")
                    entries = dict(spec.get("characters") or {})
                    entry = dict(entries.get(target) or {})
                    files = [str(getattr(item, "name", item)) for item in (images or [])]
                    if remove:
                        entry = {}
                    else:
                        if not files and not voice and not entry:
                            raise RuntimeError("Add at least one photo or a voice sample.")
                        if len(files) > MAX_IMAGES_PER_CHARACTER:
                            raise RuntimeError(f"Use at most {MAX_IMAGES_PER_CHARACTER} photos per character.")
                        if files:
                            entry["images"] = [
                                store_user_image(source, folder / f"character_{stamp}_{n}.png")
                                for n, source in enumerate(files, start=1)
                            ]
                            warnings += [
                                f"Photo {n} {note}."
                                for n, path in enumerate(entry["images"], start=1) for note in photo_warnings(path)
                            ]
                        if voice:
                            entry["voice"] = store_user_audio(voice, folder / f"voice_{stamp}.wav", VOICE_MAX_SECONDS)
                            warnings += [f"The voice sample {note}." for note in audio_warnings(entry["voice"], voice=True)]
                        entry["keep_outfit"] = bool(keep_outfit)
                    if entry:
                        entries[target] = entry
                    else:
                        entries.pop(target, None)
                    spec["characters"] = entries
                elif kind == "location":
                    if not target:
                        raise RuntimeError("Choose a location first.")
                    locations = dict(spec.get("locations") or {})
                    if remove:
                        locations.pop(target, None)
                    else:
                        if not images:
                            raise RuntimeError("Add a background picture.")
                        locations[target] = {"image": store_user_image(images, folder / f"background_{stamp}.png")}
                        warnings += [f"The background {note}." for note in photo_warnings(locations[target]["image"])]
                    spec["locations"] = locations
                elif kind == "music":
                    if part not in MUSIC_PARTS:
                        raise RuntimeError("Choose which part of the film the track is for.")
                    tracks = music_tracks(plan)
                    if remove:
                        tracks.pop(part, None)
                    elif music:
                        tracks[part] = store_user_audio(music, folder / f"music_{stamp}.wav")
                        warnings += [f"The track {note}." for note in audio_warnings(tracks[part], voice=False)]
                    elif not tracks:
                        raise RuntimeError("Add a music file.")
                    if tracks:
                        level = (spec.get("music") or {}).get("volume", 0.35) if remove else volume
                        spec["music"] = {"tracks": tracks, "volume": round(float(level), 2)}
                    else:
                        spec.pop("music", None)
                else:
                    raise RuntimeError(f"Unknown reference type: {kind}")

                plan["user_references"] = {key: value for key, value in spec.items() if value}
                apply_user_references(plan)
                self._persist_reference_plan(plan, plan_path)
                try:
                    remember_reference(ROOT, plan, kind, target)
                except Exception as exc:  # the upload itself is already saved
                    warnings.append(f"It could not be remembered for later storyboards: {exc}")
                message = "### REFERENCES SAVED\nThey will be used when you render."
                if warnings:
                    message += "\n\n**Check:** " + " ".join(warnings)
                return message
        except Exception as exc:
            return "### ERROR\n" + str(exc)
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

    def approve_and_generate(self, plan_path_value: str, quality: str = "quality"):
        """Approve a saved plan and enqueue one persistent render job."""
        if not str(plan_path_value or "").strip():
            return "### NOTHING TO RENDER\nCreate or preview a storyboard first.", None, ""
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

                semantic = plan.get("semantic_review", {}) or {}
                semantic_status = str(semantic.get("status", "") or "").strip().lower()
                input_mode_value = str(plan.get("input_mode", "") or "").strip().lower()
                if input_mode_value in {"groq", "local_qwen"}:
                    if semantic_status != "pass":
                        findings = semantic.get("findings", []) or []
                        messages = []
                        for finding in findings[:6]:
                            if isinstance(finding, dict):
                                messages.append(str(finding.get("message") or finding.get("code") or finding))
                            else:
                                messages.append(str(finding))
                        detail = "; ".join(messages) or (
                            "Semantic review has not passed for this generated storyboard."
                        )
                        return (
                            "### BLOCKED\nSemantic review must pass before rendering this generated storyboard.\n\n"
                            f"{detail}",
                            None,
                            str(plan_path),
                        )
                elif semantic_status == "fail":
                    findings = semantic.get("findings", []) or []
                    messages = []
                    for finding in findings[:6]:
                        if isinstance(finding, dict):
                            messages.append(str(finding.get("message") or finding.get("code") or finding))
                        else:
                            messages.append(str(finding))
                    detail = "; ".join(messages) or "Semantic review reported unresolved storyboard issues."
                    return (
                        "### BLOCKED\nSemantic review failed; correct the storyboard before rendering.\n\n"
                        f"{detail}",
                        None,
                        str(plan_path),
                    )

                production_id = str(plan.get("production_id", plan_path.parent.name)).strip()
                if not production_id:
                    raise RuntimeError("Production ID is missing from the storyboard plan.")

                plan["production_id"] = production_id
                self._apply_render_quality(plan, quality)
                plan["approval"] = {
                    "status": "approved",
                    "approved_at": datetime.now().isoformat(),
                }
                self._persist_reference_plan(plan, plan_path)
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
        if status == "failed" and str(row.get("error", "")).startswith(("Stopped by you", "Interrupted")):
            return f"### STOPPED\n{row['error']}", None, str(plan_path)
        if status == "failed":
            return f"### FAILED\n{row.get('error', 'Unknown render failure.')}", None, str(plan_path)
        return f"### {status.upper()}\nJob `{job_id}` is {status}.", plan.get("final_video"), str(plan_path)

    def stop_render(self, plan_path_value: str):
        try:
            plan, plan_path = self._load_plan(plan_path_value)
            job_id = str(plan.get("job_id", "") or "").strip()
            if not job_id:
                return "There is no render to stop.", str(plan_path)
            self._stop_requests.add(job_id)
            self._job_queue.end_jobs(("queued",), "Stopped by you. Press Start to continue.", job_id)
            self._job_queue.reconcile_plan_states(self._plan_store)
            return "### STOPPING\nShutting the render down. Finished shots are kept.", str(plan_path)
        except Exception as exc:
            return "### ERROR\n" + str(exc), plan_path_value

    def _stop_requested(self) -> bool:
        return self._active_job_id in self._stop_requests

    def _queue_worker_loop(self):
        while not self._queue_stop.wait(0.5):
            job = self._job_queue.claim_next()
            if not job:
                continue

            job_id = str(job["job_id"])
            self._active_job_id = job_id
            worker_token = str(job.get("worker_token", "") or "")
            heartbeat_stop = threading.Event()
            heartbeat_thread = None
            job_completed = False

            try:
                self._job_queue.reconcile_plan_states(self._plan_store)
                def _heartbeat(stop=heartbeat_stop, jid=job_id, token=worker_token):
                    while not stop.wait(30.0):
                        if not self._job_queue.heartbeat(jid, token):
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
                if not (
                    str(status_message).startswith("### VIDEO GENERATION COMPLETE")
                    or str(status_message).startswith("### COMPLETE")
                ):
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
                self.render_activity = ""
                heartbeat_stop.set()
                if heartbeat_thread is not None:
                    heartbeat_thread.join(timeout=1.0)


    def _execute_approved_plan(self, plan_path_value: str):
        plan_path = Path(plan_path_value).resolve()
        if not self._render_lock.acquire(timeout=3600.0):
            return "### ERROR\nRender lock acquisition timed out after 1 hour.", None, plan_path_value

        runtime_workers = None
        try:
            with self._plan_store.lock(plan_path):
                plan = self._load_plan(str(plan_path))[0]
                scenes = plan.get("scenes", []) or []
                shots = plan.get("shots", []) or []
                if not scenes or not shots:
                    raise RuntimeError("The storyboard is incomplete.")
                upscaling = bool(plan.get("upscale_request"))

                approval = plan.get("approval", {}) or {}
                if approval.get("status") == "completed":
                    return "### COMPLETE\nThis production has already completed.", plan.get("final_video"), plan_path_value

                plan["approval"] = {
                    "status": "approved",
                    "approved_at": approval.get("approved_at") or datetime.now().isoformat(),
                }
                ProductionPlanStore.atomic_save_unlocked(plan_path, plan)
                render_plan_sha = ProductionCheckpoint.plan_digest(plan)

            if upscaling:
                return self._execute_upscale(plan, plan_path)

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

            stage = dict(setting("runtime.model_stage"))
            if stage["enabled"]:
                from planner.model_staging import stage_model_links
                self.render_activity = "Preparing model files on local disk"
                stage_model_links(
                    ROOT / COMFYUI_DIRECTORY / "models", Path(stage["root"]), int(stage["threads"]),
                    float(stage["keep_free_gib"]), progress=lambda text: setattr(self, "render_activity", text),
                    should_stop=self._stop_requested,
                )
            self.render_activity = (
                "Starting one two-GPU TP2 ComfyUI worker" if H3Runtime.tensor_parallel_enabled()
                else "Starting one ComfyUI worker per GPU"
            )

            runtime_workers = H3Runtime.launch_workers(ROOT, gpu_ids)
            clients = {}
            for gpu_id, worker in runtime_workers.items():
                client = ComfyClient(
                    base_url=worker["url"],
                    timeout=float(setting("runtime.comfyui_request_timeout_seconds")),
                    request_retries=int(setting("runtime.comfyui_request_retries")),
                )
                if not client.health_check():
                    raise RuntimeError(f"ComfyUI worker unavailable: {worker['url']}")
                from kaggle.verify_live_runtime import check_worker
                check_worker(worker["port"], expected_cuda_devices=len(worker["visible_gpu_ids"]))
                client.should_stop = self._stop_requested
                clients[gpu_id] = client

            self.render_activity = "Rendering"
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
            self._render_lock.release()



def build_app(
    controller: ProductionController | None = None,
    initial_story: str | None = None,
    initial_mode: str = LOCAL_QWEN_MODE,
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

    def _mode_visibility_ui(mode_value: str, local_story: str = "", groq_story_value: str = ""):
        mode_value = str(mode_value or LOCAL_QWEN_MODE)
        is_groq = mode_value == GROQ_MODE
        is_json = mode_value == IMPORTED_JSON_MODE
        if is_groq:
            help_text = GROQ_HELP
        elif is_json:
            help_text = (
                "**JSON IMPORT**\n\n"
                "Upload a `.json` file or paste the production JSON below. The same production finalizer, "
                "validation and H3 rendering pipeline will be used."
            )
        else:
            help_text = (
                "**LOCAL QWEN WORKFLOW**\n\n"
                "Paste or write your completed story, edit it here, then convert it with your local "
                "Qwen Director. Qwen converts the story; it does not write the story."
            )
        words = len(str((groq_story_value if is_groq else local_story) or "").split())
        return (
            gr.update(visible=not (is_groq or is_json)),  # Local Qwen story
            gr.update(visible=is_groq),  # Groq story
            gr.update(visible=is_groq),  # Groq brief
            gr.update(visible=is_groq),  # session key
            gr.update(visible=is_groq),  # show/hide key button
            gr.update(visible=is_groq),  # test connection button
            gr.update(visible=is_groq),  # generate story button
            gr.update(visible=is_groq, value="Credentials have not been tested. Use Test connection before generating a story."),  # connection result
            gr.update(visible=is_json),  # imported JSON (upload and paste box)
            gr.update(value=help_text, visible=True),
            gr.update(visible=is_groq),  # Groq credentials heading
            gr.update(visible=is_groq),  # Groq credentials note
            gr.update(value=f"{words} words", visible=not is_json),  # story word count
        )

    def _load_json_file(path):
        """Put an uploaded JSON file into the paste box and say at once whether it can be used."""
        if not path:
            return gr.update(), ""
        try:
            source = Path(path)
            if source.stat().st_size > 5 * 1024 * 1024:
                return gr.update(), "**Not loaded:** the file is larger than 5 MB."
            text = source.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            return gr.update(), f"**Not loaded:** {type(exc).__name__}: this must be a UTF-8 text file."
        try:
            from planner.production_schema import parse_production_json
            plan = parse_production_json(text)
        except Exception as exc:
            return text, f"**Loaded, but it needs fixing:** {str(exc)[:600]}"
        return text, (
            f"**Loaded {source.name}:** {len(plan.scenes)} scenes, {len(plan.shots)} shots. "
            "Press **Generate Storyboard** to use it."
        )

    def _elapsed_label(started_at: float) -> str:
        seconds = max(0, int(time.monotonic() - started_at))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

    def _estimate_markup(started_at: float, state: str, estimate: tuple[float, int] | None) -> str:
        """Honest estimate: median of this machine's previous conversions, or a note that none exist yet."""
        if state != "running":
            return ""
        if not estimate:
            return "<span>NO ESTIMATE YET · FIRST RUN</span>"
        typical, runs = estimate
        left = typical - (time.monotonic() - started_at)
        minutes, seconds = divmod(int(max(left, 0)), 60)
        basis = f"median of last {runs} run{'s' if runs != 1 else ''}"
        if left > 0:
            return f"<span>EST. ~{minutes}:{seconds:02d} LEFT · {basis}</span>"
        return f"<span>TAKING LONGER THAN USUAL · {basis}</span>"

    def _progress_panel_html(message: str, started_at: float, state: str = "running", estimate: tuple[float, int] | None = None) -> str:
        """Render a truthful stage indicator; no synthetic model percentage is shown."""
        raw = str(message or "Preparing production operation")
        stage, separator, detail = raw.partition(" · ")
        if not separator:
            detail = (
                "The operation is running; the provider does not expose token-level streaming for this request."
                if state == "running" else ""
            )
        state = state if state in {"running", "complete", "error"} else "running"
        labels = {"running": "IN PROGRESS", "complete": "COMPLETED", "error": "NEEDS ATTENTION"}
        indicator = (
            '<span class="h3-spinner" aria-hidden="true"></span>' if state == "running"
            else ('<span class="h3-progress-check" aria-hidden="true">✓</span>' if state == "complete"
                  else '<span class="h3-progress-error" aria-hidden="true">!</span>')
        )
        return (
            f'<section class="h3-progress-card is-{state}" role="status" aria-live="polite">'
            f'<div class="h3-progress-icon">{indicator}</div>'
            '<div class="h3-progress-copy">'
            f'<div class="h3-progress-label">{labels[state]}</div>'
            f'<div class="h3-progress-stage">{html.escape(stage)}</div>'
            f'<div class="h3-progress-detail">{html.escape(detail)}</div>'
            '</div>'
            f'<div class="h3-progress-elapsed"><span>ELAPSED</span><strong>{_elapsed_label(started_at)}</strong>{_estimate_markup(started_at, state, estimate)}</div>'
            '</section>'
        )

    def _stream_generation_ui(
        story_value: str,
        mode_value: str,
        instruction_value: str = "",
        production_json_value: str = "",
        api_key_value: str = "",
        groq_story_value: str = "",
        operation=None,
    ):
        if mode_value == GROQ_MODE:
            story_value = groq_story_value
        # Keep the existing synchronous production controller in a worker thread.
        # Heartbeats update a visible spinner and elapsed timer without inventing
        # model-token percentages or changing the underlying runtime architecture.
        result_holder = {}
        error_holder = {}
        source = {GROQ_MODE: "Groq", LOCAL_QWEN_MODE: "Local Qwen", IMPORTED_JSON_MODE: "JSON import (no AI)"}.get(
            mode_value, "Preparing"
        )
        progress_state = {"message": f"{source} · preparing production plan"}
        done = threading.Event()
        started_at = time.monotonic()
        # Story writing plus conversion is timed separately from a conversion-only retry.
        timing_key = f"conversion:{mode_value}" if operation is None else f"story+conversion:{mode_value}"
        estimate = estimate_duration(TIMINGS_PATH, timing_key)
        if mode_value == LOCAL_QWEN_MODE:
            _maybe_start_qwen_staging(mode_value)

        def progress_callback(message: str):
            text = str(message or "Preparing production plan")
            progress_state["message"] = f"{text} · source: {source}"

        def progress_frame() -> str:
            message = str(progress_state.get("message", "Preparing production plan") or "Preparing production plan")
            stage, separator, detail = message.partition(" · ")
            return f"### {stage.upper()}\n\n{detail}" if separator else f"### DIRECTOR\n\n{message}"

        def worker():
            try:
                if operation is not None:
                    result_holder["result"] = operation(progress_callback)
                    return
                result_holder["result"] = controller.generate_storyboard(
                    story_value, mode_value, progress_callback=progress_callback,
                    instruction=instruction_value, production_json=production_json_value, api_key=api_key_value,
                )
            except Exception as exc:
                error_holder["error"] = exc
                error_holder["traceback"] = traceback.format_exc()
            finally:
                done.set()

        threading.Thread(target=worker, name="storyboard-generation", daemon=True).start()

        busy_button = gr.update(value="Processing…", interactive=False)
        idle_generate = gr.update(value="Generate Storyboard · Convert & Validate", interactive=True)
        idle_retry = gr.update(value="Retry conversion", interactive=True)
        busy_groq = gr.update(value="Wait for conversion…", interactive=False)
        idle_groq = gr.update(value="Step 2 · Write story + production preview with Groq", interactive=True)

        yield (
            progress_frame(), "", "", "", "", None, "",
            dropdown_update(preserve_value=None), {},
            _progress_panel_html(progress_state["message"], started_at, "running", estimate),
            busy_button, gr.update(value="Processing…", interactive=False), busy_groq,
            gr.update(interactive=False),
        )

        while not done.wait(1.5):
            yield (
                progress_frame(), "", "", "", "", None, "",
                dropdown_update(preserve_value=None), {},
                _progress_panel_html(progress_state["message"], started_at, "running", estimate),
                busy_button, gr.update(value="Processing…", interactive=False), busy_groq,
                gr.update(interactive=False),
            )

        if "error" in error_holder:
            exc = error_holder["error"]
            detail = f"{type(exc).__name__}: {exc}\n\n{error_holder.get('traceback', '')}"
            result = [
                f"### STORYBOARD GENERATION FAILED\n\n**{type(exc).__name__}:** {html.escape(str(exc)[:360])}",
                "", "", "", f"```text\n{detail}\n```", None, "",
                dropdown_update(preserve_value=None), {},
            ]
        else:
            result = list(result_holder.get("result") or [])
            while len(result) < 9:
                result.append({})
            stored_path = result[6] if len(result) > 6 else ""
            result[7] = dropdown_update(selected_path=stored_path if stored_path else None)

        headline = str(result[0] or "")
        failed = any(token in headline.upper() for token in ("FAILED", "### ERROR", "### BUSY"))
        final_state = "error" if failed else "complete"
        if not failed:
            record_duration(TIMINGS_PATH, timing_key, time.monotonic() - started_at)
        final_message = "Storyboard conversion finished" if not failed else "Storyboard conversion stopped; review the error details"
        yield tuple(result + [
            _progress_panel_html(final_message, started_at, final_state),
            idle_generate, idle_retry, idle_groq,
            gr.update(interactive=True),
        ])

    generate_storyboard_ui = _stream_generation_ui

    def regenerate_storyboard_ui(
        story_value: str,
        mode_value: str,
        instruction_value: str = "",
        production_json_value: str = "",
        api_key_value: str = "",
        groq_story_value: str = "",
    ):
        yield from _stream_generation_ui(
            story_value,
            mode_value,
            instruction_value,
            production_json_value,
            api_key_value,
            groq_story_value,
        )

    def _stream_groq_full_ui(instruction_value: str, api_key_value: str = "", current_story: str = ""):
        """Groq does the whole job from one prompt: story, then production JSON and preview."""
        holder = {}
        started_at = time.monotonic()

        def operation(progress_callback):
            progress_callback("Groq story · preparing provider request")
            return controller.generate_groq_production(
                instruction_value, api_key_value, progress_callback=progress_callback,
                story_callback=lambda text: holder.__setitem__("story", text),
            )

        for frame in _stream_generation_ui(
            "", GROQ_MODE, instruction_value, "", api_key_value, current_story, operation=operation,
        ):
            headline = str(frame[0] or "")
            done = "is-running" not in frame[9]
            story_update, words = gr.update(), gr.update()
            if "story" in holder:
                if not holder.get("shown"):
                    holder["shown"] = True
                    story_update = holder["story"]
                    words = f"{len(holder['story'].split())} words"
                panel = _progress_panel_html(
                    "Groq story written" if done else "Groq story written · now building the production preview",
                    started_at, "complete",
                )
            elif done:
                message = "Another generation or render is running · try again when it finishes"
                if "BUSY" not in headline:
                    message = "Groq story generation failed · see the error details"
                panel = _progress_panel_html(message, started_at, "error")
            else:
                panel = _progress_panel_html("Groq is writing the story", started_at, "running")
            yield (story_update, words, panel, *frame)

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

    # The browser's own paste takes over a minute for a few hundred KB and freezes the tab.
    # Putting large text into the box directly takes well under a second.
    paste_script = """<script>
document.addEventListener("paste", (event) => {
  const box = event.target;
  if (!(box instanceof HTMLTextAreaElement) || !event.clipboardData) return;
  const text = event.clipboardData.getData("text/plain");
  if (text.length < 20000) return;
  event.preventDefault();
  box.setRangeText(text, box.selectionStart, box.selectionEnd, "end");
  box.dispatchEvent(new Event("input", { bubbles: true }));
}, true);
</script>"""

    css = """
    :root {
      --h3-bg: #07080b;
      --h3-bg-soft: #10131a;
      --h3-card: rgba(17, 20, 28, .88);
      --h3-card-2: rgba(22, 26, 36, .92);
      --h3-border: rgba(226, 232, 240, .12);
      --h3-border-strong: rgba(230, 188, 115, .38);
      --h3-text: #f4f5f7;
      --h3-muted: #9aa3b2;
      --h3-cyan: #e6bc73;
      --h3-blue: #93c5fd;
      --h3-violet: #b8a6d9;
      --h3-green: #4ade80;
    }

    /* Natural document scrolling: no fixed-height app shell or wheel-trapping panels. */
    html, body { min-height: 100% !important; height: auto !important; overflow-x: hidden !important; overflow-y: auto !important; }
    body { background: var(--h3-bg) !important; color: var(--h3-text) !important; scroll-behavior: smooth; }
    gradio-app, #root, .gradio-container, .gradio-container main, .gradio-container .contain {
      min-height: 100vh !important; height: auto !important; max-height: none !important;
      overflow: visible !important;
    }
    .gradio-container {
      max-width: 1600px !important; margin: 0 auto !important;
      background:
        radial-gradient(ellipse 70% 34% at 50% -12%, rgba(230,188,115,.10), transparent 72%),
        radial-gradient(ellipse 42% 32% at 94% 10%, rgba(125,211,252,.055), transparent 68%),
        radial-gradient(ellipse 45% 38% at 3% 80%, rgba(184,166,217,.045), transparent 72%),
        var(--h3-bg) !important;
    }
    .gradio-container, .gradio-container * { box-sizing: border-box; }
    .gradio-container p, .gradio-container li { color: #c4ccd8; }
    .gradio-container h1, .gradio-container h2, .gradio-container h3,
    .gradio-container strong, .gradio-container label { color: var(--h3-text) !important; }
    .gradio-container .wrap { min-width: 0; }

    .h3-shell { width: min(100%, 1520px); margin: 0 auto; padding: 18px 24px 64px; gap: 20px !important; }
    .h3-tabs { gap: 18px !important; }
    .h3-tabs .tab-nav { display: flex; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--h3-border) !important; padding: 0 2px 10px; }
    .h3-tabs .tab-nav button {
      border: 1px solid rgba(255,255,255,.075) !important; border-radius: 11px !important;
      color: var(--h3-muted) !important; background: rgba(255,255,255,.025) !important;
      padding: 11px 17px !important; font-weight: 750 !important; transition: .2s ease;
    }
    .h3-tabs .tab-nav button:hover { color: var(--h3-text) !important; background: rgba(255,255,255,.065) !important; border-color: rgba(230,188,115,.25) !important; }
    .h3-tabs .tab-nav button.selected { color: #fff5df !important; border-color: rgba(230,188,115,.38) !important; background: linear-gradient(180deg, rgba(230,188,115,.14), rgba(230,188,115,.045)) !important; box-shadow: inset 0 -2px #e6bc73, 0 6px 20px rgba(0,0,0,.24); }

    .h3-section-kicker { color: var(--h3-cyan) !important; font-size: 10px !important; font-weight: 800 !important; letter-spacing: .18em !important; margin: 6px 0 2px !important; }
    .h3-section-title { color: var(--h3-text) !important; font-size: 22px !important; font-weight: 780 !important; letter-spacing: -.025em !important; margin: 0 0 4px !important; }
    .h3-section-copy { color: var(--h3-muted) !important; font-size: 13px !important; margin: 0 0 12px !important; }
    .h3-card, .h3-result-card {
      position: relative; min-width: 0; padding: 19px !important;
      border: 1px solid var(--h3-border) !important; border-radius: 18px !important;
      background: linear-gradient(155deg, rgba(23,27,36,.92), rgba(12,15,21,.96)) !important;
      box-shadow: 0 18px 46px rgba(0,0,0,.32), inset 0 1px rgba(255,255,255,.075);
      transform-style: preserve-3d; transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
    }
    .h3-card:hover, .h3-result-card:hover {
      transform: perspective(1500px) rotateX(.25deg) rotateY(-.25deg) translateY(-2px);
      border-color: rgba(230,188,115,.22) !important; box-shadow: 0 22px 52px rgba(0,0,0,.38), inset 0 1px rgba(255,255,255,.09);
    }
    .h3-card-accent { border-color: rgba(230,188,115,.26) !important; }
    .h3-card-heading { color: #e9edf4 !important; font-size: 12px !important; font-weight: 800 !important; letter-spacing: .10em !important; text-transform: uppercase; }
    .h3-input-grid { align-items: stretch !important; gap: 16px !important; }
    .h3-story-card, .h3-source-card { height: 100%; }
    .h3-story-editor textarea { min-height: 440px !important; line-height: 1.72 !important; font-size: 14px !important; }
    .h3-json-editor textarea { height: 420px !important; max-height: 420px !important; overflow-y: auto !important;
        font-family: ui-monospace, monospace !important; font-size: 12px !important; line-height: 1.5 !important; }
    .h3-mode-picker { padding: 16px 18px 13px !important; border: 1px solid var(--h3-border) !important; border-radius: 16px !important; background: rgba(13,16,23,.86) !important; }
    .h3-mode-picker fieldset { border: 0 !important; }
    .h3-mode-picker .wrap { display: grid !important; grid-template-columns: repeat(3, minmax(0,1fr)) !important; gap: 10px !important; }
    .h3-mode-picker label { min-width: 0; border: 1px solid rgba(255,255,255,.10) !important; border-radius: 12px !important; background: rgba(255,255,255,.025) !important; padding: 13px 14px !important; transition: .18s ease; }
    .h3-mode-picker label:has(input:checked) { border-color: rgba(230,188,115,.58) !important; background: linear-gradient(135deg, rgba(230,188,115,.15), rgba(147,197,253,.06)) !important; box-shadow: 0 0 0 1px rgba(230,188,115,.12), 0 8px 24px rgba(0,0,0,.18); }
    .h3-mode-picker label span { color: #e5e8ee !important; font-size: 13px !important; font-weight: 700 !important; }
    .h3-mode-picker input { accent-color: #e6bc73 !important; }

    .h3-mode-help { padding: 14px 15px !important; border-radius: 12px !important; border: 1px solid rgba(230,188,115,.18) !important; background: rgba(230,188,115,.055) !important; color: #d7d1c5 !important; font-size: 13px !important; }
    .h3-mode-help p { margin: 4px 0 !important; }
    .h3-mode-help strong { color: #f0d19a !important; }
    .h3-field label, .h3-field .label-wrap { color: #c3cad5 !important; font-size: 12px !important; font-weight: 700 !important; }
    .h3-field input, .h3-field textarea, .h3-field select, .h3-card input, .h3-card textarea, .h3-card select, .h3-shell input, .h3-shell textarea {
      background: rgba(5,7,11,.78) !important; color: #f2f4f7 !important;
      border: 1px solid rgba(255,255,255,.13) !important; border-radius: 11px !important;
    }
    .h3-shell input:focus, .h3-shell textarea:focus { border-color: rgba(230,188,115,.62) !important; box-shadow: 0 0 0 3px rgba(230,188,115,.10) !important; }
    .h3-shell textarea::placeholder, .h3-shell input::placeholder { color: #748091 !important; }
    .h3-shell button { border-radius: 11px !important; min-height: 42px; font-weight: 750 !important; transition: transform .16s ease, filter .16s ease, border-color .16s ease; }
    .h3-shell button:hover { filter: brightness(1.07); transform: translateY(-1px); }
    .h3-shell button.primary, .h3-primary button, button.h3-primary {
      color: #17110a !important; border: 1px solid rgba(255,240,210,.45) !important;
      background: linear-gradient(180deg, #f0cb88, #d9a956) !important;
      box-shadow: 0 9px 24px rgba(230,188,115,.17), inset 0 1px rgba(255,255,255,.45) !important;
    }
    .h3-shell button.secondary, .h3-secondary button, button.h3-secondary {
      color: #e0e5ed !important; border: 1px solid rgba(255,255,255,.13) !important; background: rgba(255,255,255,.055) !important;
    }
    /* Radio choices read as clear selectable cards. */
    .h3-shell label:has(> input[type="radio"]) { border: 1px solid #3a4658 !important; border-radius: 10px !important;
        padding: 10px 16px !important; cursor: pointer; background: #121926 !important; }
    .h3-shell label:has(> input[type="radio"]):hover { border-color: #7c8cff !important; }
    .h3-shell label:has(> input[type="radio"]:checked) { border-color: #8b9bff !important; background: #27315a !important;
        box-shadow: 0 0 0 2px rgba(139, 155, 255, .35); }
    .h3-shell input[type="radio"] { appearance: none !important; width: 18px !important; height: 18px !important;
        border: 2px solid #8794ad !important; border-radius: 50% !important; background: transparent !important; }
    .h3-shell input[type="radio"]:checked { border: 6px solid #8b9bff !important; background: #fff !important; }
    .h3-actions { gap: 10px !important; align-items: center !important; }
    .h3-actions button { min-height: 46px !important; }
    .h3-main-actions { padding: 14px; border: 1px solid rgba(230,188,115,.20); border-radius: 16px; background: rgba(13,16,22,.88); }
    .h3-main-actions button { min-height: 52px !important; }
    .h3-status { min-height: 46px; border: 1px solid var(--h3-border); border-radius: 13px; padding: 12px 15px; background: rgba(17,20,28,.82); color: #dce2eb !important; }
    .h3-utility-row { align-items: end !important; gap: 12px !important; }
    .h3-draft-card { padding: 14px 16px !important; border: 1px solid var(--h3-border) !important; border-radius: 15px !important; background: rgba(17,20,28,.84) !important; }
    .h3-result-grid { gap: 15px !important; align-items: stretch !important; }
    .h3-shot-inspector { padding: 18px !important; border: 1px solid var(--h3-border) !important; border-radius: 17px !important; background: var(--h3-card) !important; }
    .h3-shot-inspector-hint { padding: 11px 14px; border: 1px dashed rgba(255,255,255,.20); border-radius: 11px; color: var(--h3-muted) !important; font-size: 12px !important; }
    .h3-preview, .h3-video { border: 1px solid var(--h3-border) !important; border-radius: 15px !important; overflow: hidden !important; background: #06080c !important; }
    .h3-preview img { object-fit: contain !important; }
    .h3-shot-card { border: 1px solid var(--h3-border); border-radius: 15px; padding: 16px; background: var(--h3-card-2); }
    .h3-shot-title { font-size: 1.12rem; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .h3-shot-meta { margin: 10px 0; display: flex; gap: 6px; flex-wrap: wrap; }
    .h3-shot-grid { display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 14px; }
    .h3-shot-grid section { min-width: 0; }
    .h3-shot-grid pre { white-space: pre-wrap; max-height: 260px; overflow: auto; padding: 10px; border-radius: 10px; }
    .h3-badge { display: inline-block; border: 1px solid var(--h3-border); border-radius: 999px; padding: 4px 9px; margin: 2px; font-size: .76rem; color: #d4dbe5; background: rgba(255,255,255,.045); }
    .h3-good { border-color: #3b8f5f; } .h3-warn { border-color: #c48a2b; } .h3-bad { border-color: #bd4a4a; }
    .h3-accordion { border: 1px solid var(--h3-border) !important; border-radius: 14px !important; background: rgba(17,20,28,.78) !important; padding: 4px 12px !important; }
    .h3-accordion summary { color: #e6eaf0 !important; font-weight: 750 !important; padding: 12px 4px !important; }
    .h3-dataframe { border: 1px solid var(--h3-border) !important; border-radius: 14px !important; overflow: hidden !important; }
    .h3-final-action { border: 1px solid rgba(230,188,115,.28); border-radius: 16px; padding: 14px; background: linear-gradient(120deg, rgba(230,188,115,.08), rgba(147,197,253,.055)); }
    .h3-final-action button { min-height: 54px !important; font-size: 15px !important; }
    .h3-muted-note { color: var(--h3-muted) !important; font-size: 12px !important; }
    .h3-groq-credentials { padding: 15px !important; border: 1px solid rgba(230,188,115,.25) !important; border-radius: 15px !important; background: linear-gradient(145deg, rgba(32,27,21,.68), rgba(15,18,24,.92)) !important; gap: 10px !important; }
    .h3-groq-key-row { align-items: end !important; gap: 8px !important; }
    .h3-groq-key-row > div:first-child { min-width: 0; flex: 1 1 auto; }
    .h3-groq-key-toggle button { min-width: 92px; }
    .h3-groq-action-row { gap: 9px !important; align-items: stretch !important; }
    .h3-groq-status { border: 1px solid rgba(230,188,115,.16); border-radius: 11px; padding: 10px 12px; background: rgba(0,0,0,.22); font-size: 12px !important; }
    .h3-stage-note { color: #e7c98f !important; font-size: 10px !important; font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important; letter-spacing: .12em !important; }

    /* Live operation feedback: spinner, elapsed clock and restrained disabled controls. */
    .h3-progress-region { margin: 10px 0 2px !important; }
    .h3-progress-card { display: grid; grid-template-columns: 38px minmax(0,1fr) auto; gap: 13px; align-items: center;
      padding: 13px 15px; border: 1px solid rgba(230,188,115,.22); border-radius: 14px;
      background: linear-gradient(105deg, rgba(230,188,115,.075), rgba(17,20,28,.91) 45%); }
    .h3-progress-icon { width: 36px; height: 36px; display: grid; place-items: center; border-radius: 50%;
      background: rgba(230,188,115,.11); border: 1px solid rgba(230,188,115,.24); }
    .h3-spinner { width: 18px; height: 18px; display: block; border: 2px solid rgba(230,188,115,.24);
      border-top-color: #f0cb88; border-right-color: #f0cb88; border-radius: 50%; animation: h3-spin .8s linear infinite; }
    @keyframes h3-spin { to { transform: rotate(360deg); } }
    .h3-progress-check, .h3-progress-error { font-size: 18px; font-weight: 900; color: #79d6a0; }
    .h3-progress-error { color: #f2a18e; }
    .h3-progress-copy { min-width: 0; display: flex; flex-direction: column; gap: 3px; }
    .h3-progress-label { color: #d7b779; font: 800 9px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: .18em; }
    .h3-progress-stage { color: #f5f6f8; font-size: 13px; font-weight: 800; overflow-wrap: anywhere; }
    .h3-progress-detail { color: #aab3c1; font-size: 11px; line-height: 1.45; overflow-wrap: anywhere; }
    .h3-progress-elapsed { display: flex; flex-direction: column; align-items: flex-end; gap: 3px; padding-left: 12px; }
    .h3-progress-elapsed span { color: #788395; font: 700 8px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: .14em; }
    .h3-progress-elapsed strong { color: #e9edf4; font: 700 14px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }
    .h3-shell button:disabled, .h3-shell button[disabled] { opacity: .48 !important; filter: grayscale(.7) saturate(.55) !important;
      cursor: not-allowed !important; transform: none !important; box-shadow: none !important; }
    .h3-word-count { color: #8e9bad !important; font: 700 10px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace !important;
      letter-spacing: .08em !important; text-align: right !important; margin: 0 !important; }
    .h3-render-monitor { margin-top: 12px; padding: 16px; border: 1px solid var(--h3-border); border-radius: 15px;
      background: linear-gradient(145deg, rgba(18,22,30,.95), rgba(8,11,16,.96)); }
    .h3-render-monitor-head { display: flex; justify-content: space-between; gap: 12px; align-items: center; margin-bottom: 12px; }
    .h3-render-monitor-title { color: #eff2f6; font-size: 13px; font-weight: 800; letter-spacing: .04em; }
    .h3-render-monitor-state { color: #e6c486; font: 800 9px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: .14em; }
    .h3-render-monitor-metrics { display: flex; justify-content: space-between; gap: 10px; align-items: baseline; margin-bottom: 8px; }
    .h3-render-monitor-count { color: #f4f5f7; font: 800 22px/1.1 ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }
    .h3-render-monitor-count small { color: #8f9bac; font-size: 11px; font-weight: 600; }
    .h3-render-monitor-remaining { color: #9da8b8; font-size: 11px; }
    .h3-render-track { height: 7px; overflow: hidden; border-radius: 999px; background: rgba(255,255,255,.075); }
    .h3-render-fill { height: 100%; border-radius: inherit; background: linear-gradient(90deg, #c99a54, #f2d49a); transition: width .4s ease; }
    .h3-render-monitor-foot { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; margin-top: 10px; color: #8793a3; font-size: 10px; }

    @media (max-width: 900px) {
      .h3-shell { padding: 12px 12px 38px; }
      .h3-mode-picker .wrap { grid-template-columns: 1fr !important; }
      .h3-story-editor textarea { min-height: 300px !important; }
      .h3-shot-grid { grid-template-columns: 1fr; }
      .h3-input-grid { flex-direction: column !important; }
      .h3-groq-action-row { flex-direction: column !important; }
      .h3-groq-key-row { flex-wrap: nowrap !important; }
      .h3-progress-card { grid-template-columns: 32px minmax(0,1fr); }
      .h3-progress-elapsed { grid-column: 2; align-items: flex-start; padding-left: 0; }
      .h3-render-monitor-head, .h3-render-monitor-metrics { align-items: flex-start; flex-direction: column; }
    }
    @media (prefers-reduced-motion: reduce) {
      html { scroll-behavior: auto !important; }
      .h3-card, .h3-result-card, .h3-shell button { transition: none !important; }
    }
    """

    css += STUDIO_CSS + CARDS_CSS + SPATIAL_CSS

    initial_mode = initial_mode if initial_mode in {LOCAL_QWEN_MODE, GROQ_MODE, IMPORTED_JSON_MODE} else LOCAL_QWEN_MODE
    initial_is_groq = initial_mode == GROQ_MODE
    initial_is_json = initial_mode == IMPORTED_JSON_MODE
    if initial_is_groq:
        initial_mode_help = GROQ_HELP
    elif initial_is_json:
        initial_mode_help = (
            "**JSON IMPORT**\n\n"
            "Paste the canonical production JSON below. The same production finalizer, "
            "validation and H3 rendering pipeline will be used."
        )
    else:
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

    with gr.Blocks(title="MiniMax H3 Film Studio", elem_id="h3-film-studio") as demo:
        # Gradio 6 consumes theme/css from launch(); preserve the existing launch contract.
        # The whole design is dark. Force Gradio's dark theme so a light-mode OS/browser cannot render
        # dark text on dark panels (Gradio only goes dark by itself when the OS asks for it).
        demo.h3_launch_options = {
            "theme": theme,
            "css": css,
            "js": SPATIAL_JS,
            "head": '<meta name="color-scheme" content="dark">' + paste_script,
        }

        with gr.Column(elem_classes=["h3-shell"]):
            gr.HTML(render_header())
            dock_html = gr.HTML(
                render_dock(production_snapshot("", controller._load_plan, ProductionCheckpoint(ROOT).load), []),
                elem_classes=["h3-dock-wrap"],
            )
            dock_timer = gr.Timer(value=3.0, active=True)

            with gr.Tabs(elem_classes=["h3-tabs"]):
                with gr.Tab("01 · Story", id="story"):
                    gr.Markdown("01 / STORY WORKSPACE", elem_classes=["h3-section-kicker"])
                    gr.Markdown("What's your film?", elem_classes=["h3-section-title"])
                    gr.Markdown(
                        "Choose a source, edit the story or import a canonical plan. The production backend remains the same for every route.",
                        elem_classes=["h3-section-copy"],
                    )
                    mode = gr.Radio(
                        choices=[
                            ("Local Qwen · Convert completed story", "local_qwen"),
                            ("Groq · Generate, edit & convert", "groq"),
                            ("Import canonical JSON", "imported_json"),
                        ],
                        value=initial_mode,
                        label="SOURCE & CONVERSION MODE",
                        info=None,
                        elem_classes=["h3-mode-picker"],
                    )

                    with gr.Row(elem_classes=["h3-input-grid"]):
                        with gr.Column(scale=7, elem_classes=["h3-card", "h3-card-accent", "h3-story-card"]):
                            with gr.Row(elem_classes=["h3-actions"]):
                                gr.Markdown("STORY EDITOR", elem_classes=["h3-card-heading"])
                                story_word_count = gr.Markdown(
                                    f"{len(str(initial_story or '').split())} words",
                                    elem_classes=["h3-word-count"],
                                )
                            instruction = gr.Textbox(
                                label="Step 1 · Groq brief · paste your story instructions here",
                                placeholder="Genre, premise, characters, setting, tone, ending…",
                                lines=7,
                                visible=initial_is_groq,
                                elem_classes=["h3-field"],
                            )
                            generate_groq = gr.Button(
                                "Step 2 · Write story + production preview with Groq",
                                variant="primary",
                                visible=initial_is_groq,
                                elem_classes=["h3-primary"],
                            )
                            groq_story_progress = gr.HTML(value="", elem_classes=["h3-progress-region"])
                            story = gr.Textbox(
                                label=LOCAL_STORY_LABEL,
                                value="" if initial_is_groq else (initial_story or ""),
                                placeholder=LOCAL_STORY_PLACEHOLDER,
                                lines=23,
                                visible=not (initial_is_json or initial_is_groq),
                                elem_classes=["h3-field", "h3-story-editor"],
                            )
                            groq_story = gr.Textbox(
                                label=GROQ_STORY_LABEL,
                                value=(initial_story or "") if initial_is_groq else "",
                                placeholder=GROQ_STORY_PLACEHOLDER,
                                lines=23,
                                visible=initial_is_groq,
                                elem_classes=["h3-field", "h3-groq-story"],
                            )
                            gr.Markdown(
                                "Your narrative remains the source of truth. The selected director converts it into a canonical production plan without rewriting the story.",
                                elem_classes=["h3-muted-note"],
                            )
                            with gr.Column(visible=initial_is_json) as json_import:
                                json_file = gr.File(
                                    label="Import a .json file from your device", file_types=[".json"],
                                    file_count="single", type="filepath", height=130,
                                )
                                json_file_status = gr.Markdown(elem_classes=["h3-muted-note"])
                                # A fixed-height text box: long files scroll inside it instead of stretching the page.
                                production_json = gr.Textbox(
                                    label="Or paste the production JSON here", lines=18, max_lines=18,
                                    autoscroll=False, placeholder='{ "title": "...", "characters": [...], "scenes": [...], "shots": [...] }',
                                    elem_classes=["h3-field", "h3-json-editor"],
                                )
                        with gr.Column(scale=5, elem_classes=["h3-card", "h3-source-card"]):
                            gr.Markdown("DIRECTOR CONSOLE", elem_classes=["h3-card-heading"])
                            mode_help = gr.Markdown(initial_mode_help, elem_classes=["h3-mode-help"])
                            groq_credentials_heading = gr.Markdown(
                                "GROQ CREDENTIALS · SESSION OVERRIDE",
                                elem_classes=["h3-card-heading"],
                                visible=initial_is_groq,
                            )
                            groq_api_key = gr.Textbox(
                                label="Groq API key",
                                type="password",
                                value="",
                                lines=1,
                                placeholder="gsk_••••••••••••••••••••",
                                visible=initial_is_groq,
                                elem_id="groq-api-key",
                                elem_classes=["h3-field"],
                            )
                            with gr.Row(elem_classes=["h3-actions", "h3-groq-key-row"]):
                                groq_key_toggle = gr.Button(
                                    "Show key",
                                    variant="secondary",
                                    visible=initial_is_groq,
                                    elem_id="groq-key-toggle",
                                    elem_classes=["h3-secondary", "h3-groq-key-toggle"],
                                )
                                test_groq = gr.Button(
                                    "Test connection",
                                    variant="secondary",
                                    visible=initial_is_groq,
                                    elem_id="test-groq-connection",
                                    elem_classes=["h3-secondary"],
                                )
                            groq_credentials_note = gr.Markdown(
                                "Leave blank to use `GROQ_API_KEY` from Kaggle Secrets or `.env`. A typed key is used only for this Gradio session/request and is never written to a production file.",
                                elem_classes=["h3-muted-note"],
                                visible=initial_is_groq,
                            )
                            groq_connection_status = gr.Markdown(
                                "Credentials have not been tested. Use Test connection before generating a story.",
                                visible=initial_is_groq,
                                elem_classes=["h3-groq-status"],
                            )
                            director_console = gr.HTML(_director_console_html(initial_mode))

                    with gr.Row(elem_classes=["h3-starters"], visible=not initial_is_json) as starter_row:
                        for starter_name, starter_text in STARTER_STORIES:
                            def _starter(mode_value: str, text: str = starter_text):
                                if mode_value == GROQ_MODE:
                                    return f"Write a complete cinematic short story from this premise: {text}", gr.update(), gr.update()
                                return gr.update(), text, f"{len(text.split())} words"

                            gr.Button(f"Try: {starter_name}", variant="secondary", size="sm").click(
                                fn=_starter, inputs=[mode], outputs=[instruction, story, story_word_count],
                                show_progress="hidden", api_visibility="private", queue=False,
                            )
                    mode.change(
                        fn=lambda value: gr.update(visible=value != "imported_json"), inputs=[mode], outputs=[starter_row],
                        show_progress="hidden", api_visibility="private", queue=False,
                    )

                    json_file.upload(
                        fn=_load_json_file, inputs=[json_file], outputs=[production_json, json_file_status],
                        show_progress="minimal", api_visibility="private",
                    )
                    story.input(
                        fn=lambda value: f"{len(str(value or '').split())} words",
                        inputs=[story], outputs=[story_word_count], show_progress="hidden",
                    )
                    groq_story.input(
                        fn=lambda value: f"{len(str(value or '').split())} words",
                        inputs=[groq_story], outputs=[story_word_count], show_progress="hidden",
                    )

                    mode.change(fn=_maybe_start_qwen_staging, inputs=[mode], outputs=None, show_progress="hidden", api_visibility="private", queue=False)
                    mode.change(
                        fn=_mode_visibility_ui,
                        inputs=[mode, story, groq_story],
                        outputs=[
                            story, groq_story, instruction, groq_api_key, groq_key_toggle,
                            test_groq, generate_groq, groq_connection_status,
                            json_import, mode_help,
                            groq_credentials_heading, groq_credentials_note, story_word_count,
                        ],
                    )
                    # Show/hide is a client-side presentation toggle only. The
                    # credential value remains a password by default and is
                    # never copied into browser storage or sent to JavaScript.
                    groq_key_toggle.click(
                        fn=None,
                        inputs=None,
                        outputs=None,
                        js="""() => {
                            const root = document.getElementById('groq-api-key');
                            const control = root && root.querySelector('input, textarea');
                            const buttonRoot = document.getElementById('groq-key-toggle');
                            const button = buttonRoot && buttonRoot.querySelector('button');
                            if (!control) return [];
                            const currentlyHidden = control.type === 'password' || control.style.webkitTextSecurity === 'disc';
                            if ('type' in control && control.tagName === 'INPUT') {
                                control.type = currentlyHidden ? 'text' : 'password';
                            } else {
                                control.style.webkitTextSecurity = currentlyHidden ? 'none' : 'disc';
                            }
                            if (button) button.textContent = currentlyHidden ? 'Hide key' : 'Show key';
                            return [];
                        }""",
                    )
                    test_groq.click(
                        fn=controller.test_groq_connection,
                        inputs=[groq_api_key],
                        outputs=[groq_connection_status],
                        show_progress="minimal",
                        api_visibility="private",
                    )
                    groq_api_key.change(
                        fn=lambda _key: "Credentials changed. Test the connection again before generating a story.",
                        inputs=[groq_api_key],
                        outputs=[groq_connection_status],
                        show_progress="hidden",
                        api_visibility="private",
                    )

                    with gr.Column(elem_classes=["h3-launch"]):
                        with gr.Row(elem_classes=["h3-main-actions", "h3-actions"]):
                            generate = gr.Button("Generate Storyboard · Convert & Validate", variant="primary", scale=3, elem_classes=["h3-primary"])
                            regenerate = gr.Button("Retry conversion", variant="secondary", scale=1, elem_classes=["h3-secondary"])
                        conversion_progress_panel = gr.HTML(value="", elem_classes=["h3-progress-region"])
                        gr.Markdown(
                            "Conversion creates the canonical plan and 36-shot storyboard. Review it before approving H3 rendering.",
                            elem_classes=["h3-muted-note"],
                        )
                        status = gr.Markdown("Ready when you are. Choose an input mode and build your production storyboard.", elem_classes=["h3-status"])

                    with gr.Accordion("Saved previews · reload by story title · resume a production", open=True, elem_classes=["h3-accordion"]):
                        resume_id = gr.Textbox(
                            label="Production ID", value="", placeholder="production_YYYYMMDD_…", lines=1,
                            elem_classes=["h3-field"],
                        )
                        saved_draft = gr.Dropdown(
                            choices=controller._draft_choices(), label="Saved storyboard", value=None,
                            interactive=True, allow_custom_value=False, elem_classes=["h3-field"],
                        )
                        export_plan = gr.DownloadButton(
                            "Download current production plan (JSON)", value=None, interactive=False, variant="secondary",
                        )
                        with gr.Row(elem_classes=["h3-actions"]):
                            resume_button = gr.Button("Resume production", variant="secondary", elem_classes=["h3-secondary"])
                            retry_finalization_button = gr.Button("Retry finalization", variant="secondary", elem_classes=["h3-secondary"])
                            refresh = gr.Button("Refresh drafts", variant="secondary", elem_classes=["h3-secondary"])
                            preview = gr.Button("Preview selected", variant="secondary", elem_classes=["h3-secondary"])
                            latest = gr.Button("Preview latest", variant="secondary", elem_classes=["h3-secondary"])

                with gr.Tab("02 · Storyboard", id="storyboard"):
                    gr.Markdown("02 / STORYBOARD & DIRECTION", elem_classes=["h3-section-kicker"])
                    gr.Markdown("Review the film before rendering.", elem_classes=["h3-section-title"])
                    gr.Markdown("Inspect the character roster, scene progression and shot-level direction. All edits remain attached to the current production plan.", elem_classes=["h3-section-copy"])
                    with gr.Column(elem_classes=["h3-result-card"]):
                        gr.Markdown("CHARACTER ROSTER", elem_classes=["h3-card-heading"])
                        characters = gr.HTML()
                    with gr.Column(elem_classes=["h3-result-card"]):
                        gr.Markdown("SCENES & SHOTS · THE FILM AT A GLANCE", elem_classes=["h3-card-heading"])
                        scenes = gr.HTML()
                    with gr.Accordion("Full shot direction (every field)", open=False, elem_classes=["h3-accordion"]):
                        shots = gr.HTML()
                    with gr.Accordion("Film look · art style and outfits per scene", open=False, elem_classes=["h3-accordion"]):
                        look_style = gr.Dropdown(label="Art style for the whole film", choices=ProductionController.STYLE_PRESETS, value=None, allow_custom_value=True, interactive=True, elem_classes=["h3-field"])
                        gr.Markdown("Leave an outfit empty to keep the character's usual clothes.", elem_classes=["h3-muted-note"])
                        look_table = gr.Dataframe(headers=["Scene", "Place", "Character", "Outfit in this scene"], datatype=["str"] * 4, value=[], interactive=True, column_count=(4, "fixed"), static_columns=[0, 1, 2], wrap=True, elem_classes=["h3-dataframe"])
                        look_save = gr.Button("Save look", variant="primary", elem_classes=["h3-primary"])
                        look_status = gr.Markdown()
                    with gr.Accordion("Your references (optional) · characters, backgrounds, music", open=True, elem_classes=["h3-accordion"]):
                        gr.Markdown("Upload only what you want to control. Everything else is created from the story.", elem_classes=["h3-muted-note"])
                        ref_reuse = gr.Checkbox(label="Re-attach my uploads to new storyboards with the same character and place names", value=load_library(ROOT).get("enabled", True))
                        ref_table = gr.Markdown("Create or load a storyboard first, then attach references here.")
                        ref_status = gr.Markdown()
                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("CHARACTER", elem_classes=["h3-card-heading"])
                                ref_character = gr.Dropdown(label="Character", choices=[], value=None, interactive=True, elem_classes=["h3-field"])
                                ref_images = gr.File(label=f"Photos, up to {MAX_IMAGES_PER_CHARACTER} (face first, then full body)", file_count="multiple", file_types=["image"], type="filepath")
                                ref_voice = gr.Audio(label=f"Voice sample (first {VOICE_MAX_SECONDS}s used)", type="filepath", sources=["upload"])
                                ref_outfit = gr.Checkbox(label="Keep the outfit in the photo", value=False)
                                with gr.Row():
                                    ref_character_save = gr.Button("Save character", variant="primary", elem_classes=["h3-primary"])
                                    ref_character_remove = gr.Button("Remove", variant="secondary", elem_classes=["h3-secondary"])
                            with gr.Column():
                                gr.Markdown("BACKGROUND", elem_classes=["h3-card-heading"])
                                ref_location = gr.Dropdown(label="Location", choices=[], value=None, interactive=True, elem_classes=["h3-field"])
                                ref_background = gr.Image(label="Background picture", type="filepath", sources=["upload"], height=240)
                                with gr.Row():
                                    ref_location_save = gr.Button("Save background", variant="primary", elem_classes=["h3-primary"])
                                    ref_location_remove = gr.Button("Remove", variant="secondary", elem_classes=["h3-secondary"])
                            with gr.Column():
                                gr.Markdown("MUSIC", elem_classes=["h3-card-heading"])
                                ref_part = gr.Dropdown(label="Use this track for", choices=[(title, part) for part, title in MUSIC_PARTS.items()], value="all", interactive=True, elem_classes=["h3-field"])
                                ref_music = gr.Audio(label="Background music / BGM", type="filepath", sources=["upload"])
                                ref_volume = gr.Slider(label="Music volume", minimum=0.05, maximum=1.0, value=0.35, step=0.05)
                                with gr.Row():
                                    ref_music_save = gr.Button("Save music", variant="primary", elem_classes=["h3-primary"])
                                    ref_music_remove = gr.Button("Remove", variant="secondary", elem_classes=["h3-secondary"])
                        ref_gallery = gr.Gallery(label="Attached pictures", columns=6, height=220, object_fit="contain")
                    with gr.Accordion("Test render · try up to 3 shots before the full film", open=True, elem_classes=["h3-accordion"]):
                        gr.Markdown("Renders only the chosen shots, with your references and music. Your storyboard stays as it is.", elem_classes=["h3-muted-note"])
                        test_shots = gr.Dropdown(label="Shots to test", choices=[], value=[], multiselect=True, max_choices=ProductionController.TEST_SHOT_LIMIT, interactive=True, elem_classes=["h3-field"])
                        test_quality = gr.Radio(label="Test quality", choices=ProductionController.QUALITY_CHOICES, value="turbo")
                        with gr.Row(elem_classes=["h3-actions"]):
                            test_run = gr.Button("Render test clip", variant="primary", elem_classes=["h3-primary"])
                            test_check = gr.Button("Check test render", variant="secondary", elem_classes=["h3-secondary"])
                        test_status = gr.Markdown()
                        test_video = gr.Video(label="Test clip", elem_classes=["h3-video"])
                    with gr.Accordion("Provider diagnostics", open=False, elem_classes=["h3-accordion"]):
                        provider_metrics_panel = gr.JSON(label="Run metrics and actionable findings")

                    gr.Markdown("SHOT INSPECTOR", elem_classes=["h3-section-kicker"])
                    gr.Markdown("Select a shot to inspect its direction.", elem_classes=["h3-section-title"])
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
                            gr.Markdown("Prepare a focused retake from this shot. The request appears in the Render stage.", elem_classes=["h3-muted-note"])
                            shot_load_retake = gr.Button("Prepare selective retake", variant="primary", elem_classes=["h3-primary"])

                with gr.Tab("03 · Timeline", id="timeline"):
                    gr.Markdown("03 / EDITORIAL TIMELINE", elem_classes=["h3-section-kicker"])
                    gr.Markdown("One sequence. Every shot accounted for.", elem_classes=["h3-section-title"])
                    gr.Markdown("Review timing and continuity, then inspect the latest sampling preview. The table edits the saved production plan.", elem_classes=["h3-section-copy"])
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
                            gr.Markdown("Optional current sampling preview. It does not replace the ComfyUI rendering backend.", elem_classes=["h3-muted-note"])
                            live_preview = gr.Image(label="Current sampling preview", type="filepath", height=360, elem_classes=["h3-preview"])
                            live_preview_status = gr.Markdown()
                            refresh_live_preview = gr.Button("Refresh live preview", variant="secondary", elem_classes=["h3-secondary"])
                            live_preview_timer = gr.Timer(value=3.0, active=False)
                        with gr.Column(scale=1, elem_classes=["h3-card"]):
                            gr.Markdown("SEQUENCE SUMMARY", elem_classes=["h3-card-heading"])
                            gr.Markdown("The timeline is loaded from the saved production plan. Apply edits to persist the revised timing before rendering.", elem_classes=["h3-muted-note"])

                with gr.Tab("04 · Render", id="render"):
                    gr.Markdown("04 / RENDER & DELIVERY", elem_classes=["h3-section-kicker"])
                    gr.Markdown("Final film control room.", elem_classes=["h3-section-title"])
                    gr.Markdown("Check runtime readiness, prepare selective retakes and approve the final H3 render.", elem_classes=["h3-section-copy"])
                    with gr.Row(elem_classes=["h3-result-grid"]):
                        with gr.Column(scale=2, elem_classes=["h3-card"]):
                            gr.Markdown("FILM MONITOR", elem_classes=["h3-card-heading"])
                            final_video = gr.Video(label="Final output", elem_classes=["h3-video"])
                        with gr.Column(scale=1, elem_classes=["h3-card"]):
                            gr.Markdown("PRE-FLIGHT READINESS", elem_classes=["h3-card-heading"])
                            runtime_status_card = gr.Markdown("**Runtime**\n\nPress Check Runtime Health to inspect the configured environment.", elem_classes=["h3-status"])
                            vlm_status_card = gr.Markdown(
                                "**VLM**\n\nConfigured from `H3_VLM_ENABLED`, `H3_VLM_ENDPOINT` and `H3_VLM_MODEL`.",
                                elem_classes=["h3-status"],
                            )
                            runtime_check = gr.Button("Check runtime health", variant="secondary", elem_classes=["h3-secondary"])
                    with gr.Accordion("Runtime diagnostics", open=False, elem_classes=["h3-accordion"]):
                        runtime_json = gr.JSON()
                        runtime_status = gr.Markdown()
                    with gr.Accordion("Selective retake workbench", open=False, elem_classes=["h3-accordion"]):
                        gr.Markdown("Mark only the defective time range. The retake manager persists the request so the renderer can replace that range and reassemble the shot.", elem_classes=["h3-muted-note"])
                        retake_shot_id = gr.Textbox(label="Shot ID", elem_classes=["h3-field"])
                        with gr.Row():
                            retake_start = gr.Number(label="Start (seconds)", value=0.0, minimum=0.0)
                            retake_end = gr.Number(label="End (seconds)", value=4.0, minimum=0.01)
                        retake_reason = gr.Textbox(label="Why should this range be retaken?", lines=3, elem_classes=["h3-field"])
                        request_retake = gr.Button("Create retake request", variant="secondary", elem_classes=["h3-secondary"])
                        retake_status = gr.Markdown()
                    with gr.Column(elem_classes=["h3-card"]):
                        gr.Markdown("SHOT FIELD · LIVE FROM THE PRODUCTION CHECKPOINT", elem_classes=["h3-card-heading"])
                        shot_field = gr.HTML(render_shot_field(production_snapshot("", controller._load_plan, ProductionCheckpoint(ROOT).load)))
                    gr.Markdown("FINAL APPROVAL", elem_classes=["h3-section-kicker"])
                    render_quality = gr.Radio(label="Render quality", choices=ProductionController.QUALITY_CHOICES, value="quality")
                    with gr.Row(elem_classes=["h3-final-action", "h3-actions"]):
                        approve = gr.Button("▶ Approve & Generate Video · Start rendering", variant="primary", scale=3, elem_classes=["h3-primary"])
                        stop_render = gr.Button("■ Stop rendering", variant="stop", scale=1, interactive=False)
                        refresh_job = gr.Button("Refresh job status", variant="secondary", scale=1, elem_classes=["h3-secondary"])
                    result_status = gr.Markdown(elem_classes=["h3-status"])
                    with gr.Accordion("Upscale to 1080p (optional, after rendering)", open=False, elem_classes=["h3-accordion"]):
                        gr.Markdown("The film renders at 720p. Turn this on to make a separate 1080p copy of the finished film; the 720p file is kept.", elem_classes=["h3-muted-note"])
                        upscale_toggle = gr.Checkbox(label="Enable upscaling", value=False)
                        upscale_mode = gr.Radio(label="1080p method", choices=ProductionController.UPSCALE_CHOICES, value="ai", interactive=False)
                        with gr.Row(elem_classes=["h3-actions"]):
                            upscale_run = gr.Button("Upscale finished film", variant="primary", interactive=False, elem_classes=["h3-primary"])
                            upscale_check = gr.Button("Check upscale", variant="secondary", elem_classes=["h3-secondary"])
                        upscale_status_box = gr.Markdown(elem_classes=["h3-status"])
                        upscale_video = gr.Video(label="1080p film", elem_classes=["h3-video"])
                    job_monitor = gr.HTML(
                        value=(
                            '<div class="h3-render-monitor"><div class="h3-render-monitor-head">'
                            '<span class="h3-render-monitor-title">H3 PRODUCTION MONITOR</span>'
                            '<span class="h3-render-monitor-state">NO ACTIVE JOB</span></div>'
                            '<div class="h3-render-monitor-foot">Approve a storyboard to start a persisted render job. Progress is read from the production checkpoint.</div></div>'
                        ),
                        elem_classes=["h3-render-monitor-wrap"],
                    )
                    job_status_timer = gr.Timer(value=4.0, active=False)
                    gr.Markdown("Job status refreshes automatically every 4 seconds while queued or running.", elem_classes=["h3-muted-note"])

            session_plan_path = gr.Textbox(value="", visible=False, interactive=False)
            # A reloaded page must list everything saved since the app started.
            demo.load(fn=refresh_saved_drafts_ui, inputs=[saved_draft], outputs=[saved_draft], api_visibility="private")

            generation_outputs = [status, characters, scenes, shots, result_status, final_video, session_plan_path, saved_draft, provider_metrics_panel]

            def _job_monitor_markup(plan_path_value: str, headline: str = "") -> tuple[str, bool]:
                """Build render progress only from the persisted plan and checkpoint, never estimated work."""
                try:
                    plan, _plan_path = controller._load_plan(plan_path_value)
                    production_id = str(plan.get("production_id", "") or "").strip()
                    total = len(plan.get("shots", []) or [])
                    checkpoint = {}
                    if production_id:
                        try:
                            checkpoint = ProductionCheckpoint(ROOT).load(production_id)
                        except FileNotFoundError:
                            checkpoint = {}
                    valid_ids = {
                        str(item.get("shot_id", "")).strip()
                        for item in (plan.get("shots", []) or [])
                        if isinstance(item, dict) and str(item.get("shot_id", "")).strip()
                    }
                    completed = {
                        str(value).strip() for value in (checkpoint.get("completed_shot_ids", []) or [])
                        if str(value).strip()
                    }
                    completed_records = checkpoint.get("completed_shots", {})
                    if isinstance(completed_records, dict):
                        completed.update(str(value).strip() for value in completed_records if str(value).strip())
                    if valid_ids:
                        completed_count = len(completed & valid_ids)
                    else:
                        completed_count = len(completed)
                    if total:
                        completed_count = min(completed_count, total)
                    remaining = max(0, total - completed_count) if total else 0
                    percent = int(round((completed_count / total) * 100)) if total else 0
                    job_state = str(plan.get("job_status", "") or "").strip().lower()
                    if not job_state:
                        first_line = str(headline or "").splitlines()[0].strip()
                        if first_line.startswith("### "):
                            job_state = first_line[4:].strip().lower()
                    stage = str(checkpoint.get("stage", "") or "").replace("_", " ").strip()
                    current_scene = str(checkpoint.get("current_scene_id", "") or "").strip()
                    if not stage:
                        stage = "waiting for first render checkpoint" if job_state in {"queued", "running"} else "not started"
                    stage_text = stage + (f" · {current_scene}" if current_scene else "")
                    tone = "is-error" if job_state == "failed" else ("is-done" if job_state == "completed" else "")
                    state_label = job_state.upper() if job_state else "NOT STARTED"
                    if job_state == "failed" and str(plan.get("job_error", "")).startswith(("Stopped by you", "Interrupted")):
                        state_label, tone = "STOPPED", ""
                    progress_markup = (
                        '<div class="h3-render-monitor ' + tone + '">'
                        '<div class="h3-render-monitor-head">'
                        '<span class="h3-render-monitor-title">H3 PRODUCTION MONITOR</span>'
                        f'<span class="h3-render-monitor-state">{html.escape(state_label)}</span></div>'
                        '<div class="h3-render-monitor-metrics">'
                        f'<div class="h3-render-monitor-count">{completed_count}<small> / {total if total else "—"} shots completed</small></div>'
                        f'<div class="h3-render-monitor-remaining">{remaining} remaining</div></div>'
                        f'<div class="h3-render-track"><div class="h3-render-fill" style="width:{percent}%"></div></div>'
                        '<div class="h3-render-monitor-foot">'
                        f'<span>Stage: {html.escape(stage_text)}</span>'
                        f'<span>{percent}% of shots persisted</span></div></div>'
                    )
                    return progress_markup, job_state in {"queued", "running"}
                except Exception as exc:
                    return (
                        '<div class="h3-render-monitor"><div class="h3-render-monitor-title">H3 PRODUCTION MONITOR</div>'
                        f'<div class="h3-render-monitor-foot">Progress is not available: {html.escape(type(exc).__name__ + ": " + str(exc)[:180])}</div></div>',
                        False,
                    )

            def _render_buttons(active: bool):
                return (
                    gr.update(value="⏳ Rendering…" if active else "▶ Approve & Generate Video · Start rendering", interactive=not active),
                    gr.update(interactive=active),
                )

            def _refresh_job_ui(plan_path_value: str):
                message, video, stored_path = controller.refresh_job_status(plan_path_value)
                monitor_html, active = _job_monitor_markup(stored_path, message)
                if active:
                    monitor_html += render_activity(ROOT / "data" / "workers", gpu_snapshot(), controller.render_activity)
                return (message, video, stored_path, monitor_html, gr.update(active=active), *_render_buttons(active))

            def _stop_job_ui(plan_path_value: str):
                message, stored_path = controller.stop_render(plan_path_value)
                return message, stored_path, gr.update(active=True), gr.update(interactive=False)

            def _approve_job_ui(plan_path_value: str, quality: str):
                message, video, stored_path = controller.approve_and_generate(plan_path_value, quality)
                monitor_html, active = _job_monitor_markup(stored_path, message)
                return (message, video, stored_path, monitor_html, gr.update(active=active), *_render_buttons(active))

            generation_ui_outputs = generation_outputs + [
                conversion_progress_panel, generate, regenerate, generate_groq, mode,
            ]
            generate_groq.click(
                fn=_stream_groq_full_ui,
                inputs=[instruction, groq_api_key, groq_story],
                outputs=[groq_story, story_word_count, groq_story_progress] + generation_ui_outputs,
                show_progress="hidden", api_visibility="private",
            )
            generate.click(
                fn=generate_storyboard_ui, inputs=[story, mode, instruction, production_json, groq_api_key, groq_story],
                outputs=generation_ui_outputs, show_progress="hidden", api_visibility="private",
            )
            regenerate.click(
                fn=regenerate_storyboard_ui, inputs=[story, mode, instruction, production_json, groq_api_key, groq_story],
                outputs=generation_ui_outputs, show_progress="hidden", api_visibility="private",
            )
            resume_button.click(fn=controller.resume_production, inputs=[resume_id], outputs=generation_outputs)
            retry_finalization_button.click(fn=controller.retry_finalization, inputs=[resume_id], outputs=generation_outputs)
            preview.click(fn=controller.preview_saved, inputs=[saved_draft], outputs=[status, characters, scenes, shots, result_status, final_video, session_plan_path])
            latest.click(fn=preview_latest_ui, inputs=[mode], outputs=[saved_draft, status, characters, scenes, shots, result_status, final_video, session_plan_path])
            refresh.click(fn=refresh_saved_drafts_ui, inputs=[saved_draft], outputs=[saved_draft])

            render_buttons = [approve, stop_render]
            # Grey the button the moment it is clicked; the reply then sets the true state.
            approve.click(
                fn=lambda: gr.update(value="⏳ Starting…", interactive=False), inputs=None, outputs=[approve],
                show_progress="hidden", api_visibility="private", queue=False,
            ).then(
                fn=_approve_job_ui, inputs=[session_plan_path, render_quality],
                outputs=[result_status, final_video, session_plan_path, job_monitor, job_status_timer] + render_buttons,
                show_progress="minimal", api_visibility="private",
            )
            stop_render.click(
                fn=_stop_job_ui, inputs=[session_plan_path],
                outputs=[result_status, session_plan_path, job_status_timer, stop_render],
                show_progress="hidden", api_visibility="private", queue=False,
            )
            refresh_job.click(
                fn=_refresh_job_ui, inputs=[session_plan_path],
                outputs=[result_status, final_video, session_plan_path, job_monitor, job_status_timer] + render_buttons,
                show_progress="hidden", api_visibility="private",
            )
            job_status_timer.tick(
                fn=_refresh_job_ui, inputs=[session_plan_path],
                outputs=[result_status, final_video, session_plan_path, job_monitor, job_status_timer] + render_buttons,
                show_progress="hidden", api_visibility="private",
            )
            def _studio_panels_ui(plan_path_value: str):
                snap = production_snapshot(plan_path_value, controller._load_plan, ProductionCheckpoint(ROOT).load)
                return render_dock(snap, gpu_snapshot(), background_stage_status()), render_shot_field(snap)

            def _director_console_ui(mode_value: str):
                return _director_console_html(mode_value)

            for trigger in (dock_timer.tick, mode.change):
                trigger(
                    fn=_director_console_ui, inputs=[mode], outputs=[director_console],
                    show_progress="hidden", api_visibility="private", queue=False,
                )
            dock_timer.tick(
                fn=_studio_panels_ui, inputs=[session_plan_path], outputs=[dock_html, shot_field],
                show_progress="hidden", api_visibility="private", queue=False,
            )
            session_plan_path.change(
                fn=_studio_panels_ui, inputs=[session_plan_path], outputs=[dock_html, shot_field],
                show_progress="hidden", api_visibility="private", queue=False,
            )

            def _restore_active_job_ui():
                """After a browser reload, re-attach the newest storyboard whose render job is still active."""
                try:
                    for _label, path in controller._saved_drafts()[:12]:
                        try:
                            state = str(json.loads(Path(path).read_text(encoding="utf-8")).get("job_status", "") or "").strip().lower()
                        except (OSError, ValueError):
                            continue
                        if state in {"queued", "running"}:
                            return str(path), gr.update(active=True)
                except Exception:
                    pass
                return gr.update(), gr.update()

            demo.load(
                fn=_restore_active_job_ui, inputs=None, outputs=[session_plan_path, job_status_timer],
                show_progress="hidden", api_visibility="private", queue=False,
            )
            refresh_live_preview.click(fn=controller.latest_live_preview, inputs=[session_plan_path], outputs=[live_preview, live_preview_status])
            live_preview_timer.tick(fn=controller.latest_live_preview, inputs=[session_plan_path], outputs=[live_preview, live_preview_status])
            load_timeline.click(fn=controller.timeline_table, inputs=[session_plan_path], outputs=[timeline_table, timeline_status])
            def _autoload_timeline_ui(plan_path_value: str):
                """Fill the timeline and shot picker as soon as a storyboard is attached."""
                if not str(plan_path_value or "").strip():
                    return gr.update(), gr.update(), gr.update(), gr.update()
                try:
                    table, message = controller.timeline_table(plan_path_value)
                    choices, detail = controller.shot_options(plan_path_value)
                except Exception as exc:
                    return gr.update(), f"Timeline could not be loaded: {type(exc).__name__}: {exc}", gr.update(), gr.update()
                return table, message, choices, detail

            def _export_plan_ui(plan_path_value: str):
                try:
                    _plan, path = controller._load_plan(plan_path_value)
                    return gr.update(value=str(path), interactive=True)
                except Exception:
                    return gr.update(value=None, interactive=False)

            def _reference_panel_ui(plan_path_value):
                characters_choices, location_choices, table = controller.reference_panel(plan_path_value)
                try:
                    shots_choices = shot_choices(controller._load_plan(plan_path_value)[0])
                except Exception:
                    shots_choices = []
                return (
                    gr.update(choices=characters_choices, value=None),
                    gr.update(choices=location_choices, value=None),
                    table,
                    "",
                    controller.reference_gallery(plan_path_value),
                    gr.update(choices=shots_choices, value=shots_choices[:1]),
                    "",
                    None,
                    *_look_values(plan_path_value),
                    "",
                    None,
                    gr.update(value=controller.quality_for(plan_path_value)),
                )

            def _look_values(plan_path_value):
                style, rows = controller.look_panel(plan_path_value)
                return gr.update(value=style or None), gr.update(value=rows or None), ""

            def _save_reference_ui(plan_path_value, kind, remove=False, **values):
                message = controller.save_references(plan_path_value, kind, remove=remove, **values)
                return message, controller.reference_panel(plan_path_value)[2], controller.reference_gallery(plan_path_value)

            def _save_character_ui(plan_path_value, target, images, voice, keep_outfit):
                return _save_reference_ui(plan_path_value, "character", target=target or "", images=images, voice=voice, keep_outfit=keep_outfit)

            def _remove_character_ui(plan_path_value, target):
                return _save_reference_ui(plan_path_value, "character", True, target=target or "")

            def _save_location_ui(plan_path_value, target, image):
                return _save_reference_ui(plan_path_value, "location", target=target or "", images=image)

            def _remove_location_ui(plan_path_value, target):
                return _save_reference_ui(plan_path_value, "location", True, target=target or "")

            def _save_music_ui(plan_path_value, music, volume, part):
                return _save_reference_ui(plan_path_value, "music", music=music, volume=volume, part=part)

            def _remove_music_ui(plan_path_value, part):
                return _save_reference_ui(plan_path_value, "music", True, part=part)

            session_plan_path.change(
                fn=_reference_panel_ui, inputs=[session_plan_path],
                outputs=[ref_character, ref_location, ref_table, ref_status, ref_gallery, test_shots, test_status, test_video,
                         look_style, look_table, look_status, upscale_status_box, upscale_video, render_quality],
                show_progress="hidden", api_visibility="private", queue=False,
            )
            for button, handler, inputs in (
                (ref_character_save, _save_character_ui, [ref_character, ref_images, ref_voice, ref_outfit]),
                (ref_character_remove, _remove_character_ui, [ref_character]),
                (ref_location_save, _save_location_ui, [ref_location, ref_background]),
                (ref_location_remove, _remove_location_ui, [ref_location]),
                (ref_music_save, _save_music_ui, [ref_music, ref_volume, ref_part]),
                (ref_music_remove, _remove_music_ui, [ref_part]),
            ):
                button.click(fn=handler, inputs=[session_plan_path, *inputs], outputs=[ref_status, ref_table, ref_gallery], api_visibility="private")
            ref_reuse.input(fn=controller.set_reuse_uploads, inputs=[ref_reuse], outputs=[ref_status], api_visibility="private")
            test_run.click(fn=controller.queue_test_render, inputs=[session_plan_path, test_shots, test_quality], outputs=[test_status], api_visibility="private")
            look_save.click(fn=controller.save_look, inputs=[session_plan_path, look_style, look_table], outputs=[look_status], api_visibility="private")

            def _toggle_upscale(enabled):
                return gr.update(interactive=bool(enabled)), gr.update(interactive=bool(enabled))

            upscale_toggle.change(fn=_toggle_upscale, inputs=[upscale_toggle], outputs=[upscale_mode, upscale_run], show_progress="hidden", api_visibility="private")
            upscale_run.click(fn=controller.queue_upscale, inputs=[session_plan_path, upscale_mode], outputs=[upscale_status_box], api_visibility="private")
            upscale_check.click(fn=controller.upscale_status, inputs=[session_plan_path], outputs=[upscale_status_box, upscale_video], api_visibility="private")
            test_check.click(fn=controller.test_render_status, inputs=[session_plan_path], outputs=[test_status, test_video], api_visibility="private")
            session_plan_path.change(
                fn=_export_plan_ui, inputs=[session_plan_path], outputs=[export_plan],
                show_progress="hidden", api_visibility="private", queue=False,
            )
            session_plan_path.change(
                fn=_autoload_timeline_ui, inputs=[session_plan_path],
                outputs=[timeline_table, timeline_status, shot_selector, shot_detail],
                show_progress="hidden", api_visibility="private", queue=False,
            )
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
                    server_key = bool((report.get("providers", {}) or {}).get(GROQ_MODE, {}).get("configured"))
                    session_key_provided = bool(str(session_groq_key or "").strip())
                    runtime_text += (
                        f" · Groq key: session={'provided (not yet validated)' if session_key_provided else 'not provided'}, "
                        f"server={'configured' if server_key else 'not configured'}"
                    )
                    return runtime_text, vlm_text
                except Exception as exc:
                    return "**Runtime:** 🔴 diagnostics failed", f"**VLM:** status unavailable — {exc}"

            runtime_check.click(
                fn=runtime_card_ui, inputs=[groq_api_key], outputs=[runtime_status_card, vlm_status_card],
                api_visibility="private",
            )

    return demo


def serve_storyboard_gradio(
    plan_path: Path | None = None,
    wait_for_approval: bool = False,
    initial_story: str | None = None,
    initial_mode: str = LOCAL_QWEN_MODE,
):

    del plan_path
    del wait_for_approval

    os.environ.setdefault("H3_DIRECTOR_ENABLED", "1")

    controller = (
        ProductionController()
    )

    _maybe_start_qwen_staging(initial_mode)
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
        concurrency_limit = int(os.getenv("H3_GRADIO_CONCURRENCY_LIMIT") or setting("storyboard.concurrency_limit"))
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
