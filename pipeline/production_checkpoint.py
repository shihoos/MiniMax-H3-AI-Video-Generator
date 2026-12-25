from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from contextlib import contextmanager

import yaml

from planner.config import GROQ_MODE, IMPORTED_JSON_MODE, LOCAL_QWEN_MODE

try:
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None


def json_safe(value: Any) -> Any:
    """Recursively convert durable checkpoint values into JSON primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


class ProductionCheckpoint:
    """Durable, atomic, cross-process-safe production state.

    The checkpoint is the authority for render progress. Thread locks protect
    one Python process; an adjacent lock file + flock protects independent
    processes on Linux/Kaggle as well.
    """

    VERSION = 5
    FILENAME = "production_checkpoint.json"
    LEGACY_FILENAME = "director_checkpoint.json"
    LOCK_FILENAME = ".production_checkpoint.lock"

    _update_locks: dict[str, threading.RLock] = {}
    _update_locks_guard = threading.Lock()
    _held = threading.local()

    def __init__(self, project_root: Path | str):
        self.project_root = Path(project_root).resolve()
        self.root = self.project_root / "data" / "production" / "sessions"
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _lock_for(cls, path: Path) -> threading.RLock:
        key = str(path.resolve())
        with cls._update_locks_guard:
            lock = cls._update_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                cls._update_locks[key] = lock
            return lock

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def digest_text(value: str) -> str:
        normalized = (
            str(value or "")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .strip()
        )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def digest_object(value: Any) -> str:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    SHOT_RUNTIME_FIELDS = (
        "gpu_id",
        "observed_visual_state",
        "observed_previous_shot_state",
        "h3_context_ir",
        "h3_effective_prompt",
        "h3_prompt",
        "visual_feedback",
        "visual_feedback_after_retake",
        "quality_gate",
        "quality_gate_after_retake",
        "retake_recommended",
        "retake_executed",
        "retake_execution",
        "retake_execution_warning",
        "retake_execution_error",
        "retake_attempts",
        "max_auto_retries",
        "audio_duration_seconds",
        "audio_duration_source",
        "av_sync_validated",
    )

    @classmethod
    def runtime_fields_for_record(cls, shot: dict[str, Any]) -> dict[str, Any]:
        """Return the single authoritative JSON-safe runtime-state snapshot for one shot."""
        record: dict[str, Any] = {}
        for key in cls.SHOT_RUNTIME_FIELDS:
            if key not in shot:
                continue
            value = shot.get(key)
            if key == "gpu_id" and value is not None:
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    pass
            elif key in {"retake_recommended", "retake_executed", "retake_execution_warning", "av_sync_validated"}:
                value = bool(value)
            elif key in {"retake_attempts", "max_auto_retries"}:
                try:
                    value = int(value or 0)
                except (TypeError, ValueError):
                    value = 0
            record[key] = json_safe(value)
        return record

    @classmethod
    def plan_digest(cls, plan: dict[str, Any]) -> str:
        """Hash semantic plan content while excluding volatile metadata.

        This prevents a changed/foreign plan from reusing old completed shot
        outputs while allowing harmless metadata such as timestamps, queue
        bookkeeping and per-shot render telemetry to differ.
        """
        if not isinstance(plan, dict):
            raise TypeError("Production plan must be a dictionary.")

        normalized = deepcopy(plan)
        for key in (
            "created_at",
            "updated_at",
            "preview_ready",
            "production_id",
            "plan_sha256",
            "runtime_diagnostics",
            "runtime_diagnostics_warning",
            "production_manifest",
            "production_manifest_path",
            "approval",
            "_qwen_story_metrics",
            # Queue bookkeeping is operational metadata, not semantic plan content.
            # The persistent job can legitimately add/change these fields after
            # the render plan has been fingerprinted.
            "job_id",
            "job_status",
            "job_error",
            "context_ir_capture_root",
            "h3_effective_prompt",
            "h3_context_ir",
            "visual_feedback",
            "visual_feedback_after_retake",
            "quality_gate",
            "retake_recommended",
            "observed_visual_state",
            "final_video",
            "shot_outputs",
            "job_result",
            "completed_shot_ids",
            "completed_scene_ids",
        ):
            normalized.pop(key, None)
        shots = normalized.get("shots")
        if isinstance(shots, list):
            for shot in shots:
                if not isinstance(shot, dict):
                    continue
                for key in cls.SHOT_RUNTIME_FIELDS:
                    shot.pop(key, None)
        return cls.digest_object(normalized)

    RENDER_FINGERPRINT_VERSION = 3

    # Only code that can affect the compiled plan, reference binding, H3 shot
    # execution, QA/retake decisions or final media assembly belongs here.
    # Provider implementations and broad planner/config modules are deliberately
    # excluded: editing Groq or Qwen story-generation settings must not invalidate
    # a saved production whose canonical plan is already persisted.
    PRODUCTION_FINGERPRINT_FILES = (
        "planner/entity_resolver.py",
        "planner/production_schema.py",
        "planner/production_compiler.py",
        "schemas/__init__.py",
        "schemas/character.py",
        "schemas/shot.py",
        "schemas/dialogue.py",
        "pipeline/production_orchestrator.py",
        "pipeline/production_checkpoint.py",
        "pipeline/dialogue_duration.py",
        "pipeline/dialogue_timeline.py",
        "pipeline/continuity_ledger.py",
        "pipeline/context_ir.py",
        "pipeline/seed_lineage.py",
        "pipeline/storyboard_reference_builder.py",
        "pipeline/storyboard_cache.py",
        "pipeline/reference_manager.py",
        "pipeline/identity_continuity.py",
        "pipeline/identity_anchor_store.py",
        "pipeline/h3_scene_continuity.py",
        "pipeline/quality_gate.py",
        "pipeline/visual_feedback.py",
        "pipeline/visual_state_observer.py",
        "pipeline/retake_manager.py",
        "pipeline/vram_profile.py",
        "pipeline/vlm_analyzer.py",
        "pipeline/production_manifest.py",
        "pipeline/timeline.py",
        "execution/production_runner.py",
        "execution/shot_executor.py",
        "execution/retake_executor.py",
        "execution/assembly_manager.py",
        "execution/h3_runtime.py",
        "execution/h3_workflow_builder.py",
        "execution/h3_upscaled_workflow_builder.py",
        "execution/execution_policy.py",
        "execution/comfy_client.py",
        "execution/media_process.py",
        "scheduler/gpu_scheduler.py",
    )

    PRODUCTION_FINGERPRINT_GLOBS = (
        "workflows/**/*.json",
    )

    RENDER_RUNTIME_CONFIG_SECTIONS = (
        "comfyui",
        "cuda_runtime",
        "generation",
        "upscale",
        "delivery",
        "production",
        "runtime",
        "features",
        "assembly",
        "storage",
        "pytorch",
        "sage_attention",
        "h3_optimization",
    )

    @classmethod
    def production_fingerprint(cls, project_root: Path) -> str:
        """Hash render-affecting source, workflows and effective runtime settings.

        Provider story-generation code/configuration is recorded separately in
        provider_fingerprint and does not invalidate already-rendered shots.
        """
        root = Path(project_root).resolve()
        entries = set(cls.PRODUCTION_FINGERPRINT_FILES)
        for pattern in cls.PRODUCTION_FINGERPRINT_GLOBS:
            entries.update(
                path.relative_to(root).as_posix()
                for path in sorted(root.glob(pattern))
                if path.is_file()
            )
        missing = sorted(name for name in entries if not (root / name).is_file())
        if missing:
            raise FileNotFoundError(
                "Render fingerprint cannot be computed because required source files are missing: "
                + ", ".join(missing)
            )

        material = "".join(
            f"{name}:{cls.digest_file(root / name)}\n"
            for name in sorted(entries)
        )

        runtime_path = root / "configs" / "runtime_versions.yaml"
        runtime: dict[str, Any] = {}
        if runtime_path.is_file():
            loaded = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise RuntimeError("configs/runtime_versions.yaml must contain a mapping.")
            runtime = loaded
        selected_runtime = {
            key: runtime.get(key)
            for key in cls.RENDER_RUNTIME_CONFIG_SECTIONS
            if key in runtime
        }

        inventory_path = root / "configs" / "model_paths.yaml"
        inventory: dict[str, Any] = {}
        if inventory_path.is_file():
            loaded = yaml.safe_load(inventory_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                # Keep the H3 rendering models/policy only. The optional Qwen
                # Director model is plan-generation provenance, not an H3 render dependency.
                inventory = {
                    "models": loaded.get("models", {}),
                    "policy": loaded.get("policy", {}),
                }
        custom_nodes_path = root / "configs" / "custom_nodes.yaml"
        custom_nodes: dict[str, Any] = {}
        if custom_nodes_path.is_file():
            loaded = yaml.safe_load(custom_nodes_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                custom_nodes = loaded

        from planner.config import (
            DELIVERY_FPS,
            DELIVERY_HEIGHT,
            DELIVERY_WIDTH,
            DIRECTOR_SHOTS_PER_SCENE,
            DIRECTOR_STORY_SCENES,
            H3_ASSEMBLY_AUDIO_BITRATE,
            H3_ASSEMBLY_AUDIO_CODEC,
            H3_ASSEMBLY_CRF,
            H3_ASSEMBLY_PRESET,
            H3_ASSEMBLY_VIDEO_CODEC,
            H3_COMFY_CPU_VAE_POLICY,
            H3_COMFY_LOWVRAM,
            H3_CONTEXT_IR_VERSION,
            H3_FPS,
            H3_FRAMES_PER_SHOT,
            H3_HEIGHT,
            H3_MAX_REFERENCE_AUDIO,
            H3_MAX_REFERENCE_IMAGES,
            H3_MAX_REFERENCE_VIDEOS,
            H3_QA_ENABLED,
            H3_REF_IMAGE_SIZE,
            H3_STEPS,
            H3_VLM_ENABLED,
            H3_VLM_QA_REQUIRED,
            H3_VLM_REFERENCE_ANALYSIS,
            H3_VLM_VISUAL_QA,
            H3_WIDTH,
            TURBO_STEPS,
            UPSCALE_HEIGHT,
            UPSCALE_WIDTH,
        )
        effective_settings = {
            "scene_count": DIRECTOR_STORY_SCENES,
            "shots_per_scene": DIRECTOR_SHOTS_PER_SCENE,
            "generation": {
                "width": H3_WIDTH,
                "height": H3_HEIGHT,
                "fps": H3_FPS,
                "frames_per_shot": H3_FRAMES_PER_SHOT,
                "normal_steps": H3_STEPS,
                "turbo_steps": TURBO_STEPS,
                "ref_image_size": H3_REF_IMAGE_SIZE,
            },
            "upscale": {"width": UPSCALE_WIDTH, "height": UPSCALE_HEIGHT},
            "delivery": {
                "width": DELIVERY_WIDTH,
                "height": DELIVERY_HEIGHT,
                "fps": DELIVERY_FPS,
            },
            "assembly": {
                "video_codec": H3_ASSEMBLY_VIDEO_CODEC,
                "preset": H3_ASSEMBLY_PRESET,
                "crf": H3_ASSEMBLY_CRF,
                "audio_codec": H3_ASSEMBLY_AUDIO_CODEC,
                "audio_bitrate": H3_ASSEMBLY_AUDIO_BITRATE,
            },
            "runtime": {
                "lowvram": H3_COMFY_LOWVRAM,
                "cpu_vae": H3_COMFY_CPU_VAE_POLICY,
            },
            "features": {
                "context_ir_version": H3_CONTEXT_IR_VERSION,
                "qa_enabled": H3_QA_ENABLED,
                "vlm_enabled": H3_VLM_ENABLED,
                "vlm_reference_analysis": H3_VLM_REFERENCE_ANALYSIS,
                "vlm_visual_qa": H3_VLM_VISUAL_QA,
                "vlm_qa_required": H3_VLM_QA_REQUIRED,
            },
            "max_references": {
                "images": H3_MAX_REFERENCE_IMAGES,
                "videos": H3_MAX_REFERENCE_VIDEOS,
                "audio": H3_MAX_REFERENCE_AUDIO,
            },
        }
        relevant_env_names = (
            "H3_COMFY_LOWVRAM",
            "H3_COMFY_CPU_VAE",
            "H3_UPSCALE_WIDTH",
            "H3_UPSCALE_HEIGHT",
            "H3_FFMPEG_VIDEO_CODEC",
            "H3_FFMPEG_PRESET",
            "H3_FFMPEG_CRF",
            "H3_FFMPEG_AUDIO_CODEC",
            "H3_FFMPEG_AUDIO_BITRATE",
            "H3_CONTEXT_IR_VERSION",
            "H3_VLM_ENABLED",
            "H3_QA_ENABLED",
            "H3_VLM_REFERENCE_ANALYSIS",
            "H3_VLM_VISUAL_QA",
            "H3_VLM_QA_REQUIRED",
            "H3_VLM_MODEL",
            "H3_VLM_TIMEOUT",
            "H3_VLM_TIMEOUT_SECONDS",
        )
        effective_env = {
            name: os.getenv(name)
            for name in relevant_env_names
            if os.getenv(name) is not None
        }
        # The endpoint can contain deployment details. Hash it so it affects
        # compatibility without persisting the raw URL or any embedded credential.
        endpoint = os.getenv("H3_VLM_ENDPOINT", "").strip()
        if endpoint:
            effective_env["H3_VLM_ENDPOINT_SHA256"] = hashlib.sha256(endpoint.encode("utf-8")).hexdigest()

        material += "render-config:" + cls.digest_object({
            "runtime_versions": selected_runtime,
            "h3_model_inventory": inventory,
            "custom_nodes": custom_nodes,
            "effective_settings": effective_settings,
            "effective_environment": effective_env,
            "fingerprint_version": cls.RENDER_FINGERPRINT_VERSION,
        }) + "\n"
        return cls.digest_text(material)


    PROVIDER_FINGERPRINT_FILES = {
        LOCAL_QWEN_MODE: ("planner/qwen_director_runtime.py", "planner/story_director.py"),
        GROQ_MODE: ("planner/groq_provider.py", "planner/story_director.py"),
        IMPORTED_JSON_MODE: (),
    }

    @classmethod
    def provider_fingerprint(cls, project_root: Path, input_mode: str) -> str:
        root = Path(project_root).resolve()
        files = cls.PROVIDER_FINGERPRINT_FILES.get(str(input_mode or IMPORTED_JSON_MODE), ())
        material = "".join(f"{name}:{cls.digest_file(root / name)}\n" for name in files)
        material += f"mode:{input_mode or IMPORTED_JSON_MODE}\n"
        return cls.digest_text(material)

    @staticmethod
    def digest_file(path: Path) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _safe_session_id(session_id: str) -> str:
        sid = str(session_id or "").strip()
        if not sid or sid in {".", ".."}:
            raise ValueError("Invalid production session id.")
        if "/" in sid or "\\" in sid:
            raise ValueError("Production session id cannot contain path separators.")
        sid = re.sub(r"[^A-Za-z0-9._-]+", "_", sid).strip("._-")
        if not sid:
            raise ValueError("Production session id contains no valid characters.")
        return sid[:128]

    def session_dir(self, session_id: str) -> Path:
        path = self.root / self._safe_session_id(session_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / self.FILENAME

    def legacy_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / self.LEGACY_FILENAME

    def _lock_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / self.LOCK_FILENAME

    @contextmanager
    def _process_lock(self, session_id: str) -> Iterator[None]:
        lock_path = self._lock_path(session_id)
        thread_lock = self._lock_for(self.path(session_id))
        key = str(lock_path.resolve())
        depths = getattr(type(self)._held, "depths", None)
        if depths is None:
            depths = {}
            type(self)._held.depths = depths
        depth = int(depths.get(key, 0))
        with thread_lock:
            if depth > 0:
                depths[key] = depth + 1
                try:
                    yield
                finally:
                    depths[key] = depth
                return
            handle = lock_path.open("a+b")
            try:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                depths[key] = 1
                yield
            finally:
                depths.pop(key, None)
                if fcntl is not None:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                handle.close()

    def _save_unlocked(self, session_id: str, state: dict[str, Any]) -> Path:
        if not isinstance(state, dict):
            raise TypeError("Checkpoint state must be a dictionary.")

        path = self.path(session_id)
        payload = deepcopy(state)
        payload["checkpoint_version"] = self.VERSION
        payload["session_id"] = self._safe_session_id(session_id)
        payload["updated_at"] = self._now()

        encoded = json.dumps(
            json_safe(payload),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(
            prefix=".checkpoint_",
            suffix=".tmp",
            dir=str(path.parent),
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
            try:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        finally:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
        return path

    def save(self, session_id: str, state: dict[str, Any]) -> Path:
        with self._process_lock(session_id):
            return self._save_unlocked(session_id, state)

    def _load_unlocked(self, session_id: str) -> dict[str, Any]:
        path = self.path(session_id)
        if not path.is_file():
            legacy = self.legacy_path(session_id)
            if not legacy.is_file():
                raise FileNotFoundError(path)
            path = legacy
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid production checkpoint: {path}") from exc
        if not isinstance(data, dict):
            raise RuntimeError("Production checkpoint must be a JSON object.")

        try:
            version = int(data.get("checkpoint_version", 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Production checkpoint version is invalid.") from exc
        if version not in {4, self.VERSION}:
            raise RuntimeError(
                f"Incompatible production checkpoint version {version}; "
                f"this simplified production schema requires version {self.VERSION}. "
                "Start a new production instead of resuming the old plan."
            )
        if version == 4:
            data.setdefault("production_plan", data.get("director_plan", {}))
            data.setdefault("production_fingerprint", data.get("director_sha256", ""))
            data.setdefault("input_mode", data.get("mode", ""))
            data.setdefault("provider", data.get("production_source", data.get("mode", "")))
            data.pop("director_plan", None)
            data.pop("director_sha256", None)
            data["checkpoint_version"] = self.VERSION
        return data

    def load(self, session_id: str) -> dict[str, Any]:
        # Readers are locked too, so load never observes a partial replace.
        with self._process_lock(session_id):
            return self._load_unlocked(session_id)

    def update(self, session_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(updates, dict):
            raise TypeError("Checkpoint updates must be a dictionary.")

        with self._process_lock(session_id):
            try:
                state = self._load_unlocked(session_id)
            except FileNotFoundError:
                # The first checkpoint update is allowed to create the checkpoint.
                # Keep the existing caller-provided session id and merge normally.
                state = {}
            merged = deepcopy(updates)

            for key in ("completed_shot_ids", "completed_scene_ids"):
                if key in merged:
                    existing = {
                        str(v).strip()
                        for v in (state.get(key, []) or [])
                        if str(v).strip()
                    }
                    incoming = {
                        str(v).strip()
                        for v in (merged.get(key, []) or [])
                        if str(v).strip()
                    }
                    merged[key] = sorted(existing | incoming)

            if "completed_shots" in merged:
                existing_shots = state.get("completed_shots", {})
                if not isinstance(existing_shots, dict):
                    existing_shots = {}
                incoming_shots = merged.get("completed_shots", {})
                if not isinstance(incoming_shots, dict):
                    incoming_shots = {}
                combined = deepcopy(existing_shots)
                combined.update(deepcopy(incoming_shots))
                merged["completed_shots"] = combined

            durable_shots = merged.get("completed_shots", state.get("completed_shots", {}))
            if isinstance(durable_shots, dict):
                merged["completed_shot_ids"] = sorted(
                    {
                        str(k).strip()
                        for k in durable_shots
                        if str(k).strip()
                    }
                    | {
                        str(v).strip()
                        for v in (merged.get("completed_shot_ids", []) or [])
                        if str(v).strip()
                    }
                )

            state.update(merged)
            return_state = deepcopy(state)
            self._save_unlocked(session_id, return_state)
            return return_state

    def mark_completed(
        self,
        session_id: str,
        *,
        final_video: str,
        shot_outputs: list[str],
        completed_shot_ids: list[str],
    ) -> dict[str, Any]:
        return self.update(
            session_id,
            {
                "status": "completed",
                "stage": "render_complete",
                "current_scene_id": "",
                "completed_shot_ids": list(completed_shot_ids),
                "final_video": str(final_video),
                "shot_outputs": [str(p) for p in shot_outputs],
                "error": "",
            },
        )
