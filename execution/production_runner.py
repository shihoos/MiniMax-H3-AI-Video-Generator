from __future__ import annotations

import errno
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from execution.assembly_manager import (
    AssemblyManager,
)
from execution.h3_runtime import H3Runtime
from execution.shot_executor import (
    ShotExecutor,
)
from execution.execution_policy import ExecutionPolicy
from execution.retake_executor import RetakeExecutor
from pipeline.storyboard_reference_builder import StoryboardReferenceBuilder
from pipeline.dialogue_duration import FFProbeMediaDurationProvider
from pipeline.reference_manager import music_for_shot
from pipeline.seed_lineage import ensure_shot_uid, semantic_content_digest, stable_seed
from pipeline.visual_state_observer import VisualStateObserver
from pipeline.visual_feedback import VisualFeedbackEngine
from pipeline.quality_gate import ProductionQualityGate
from pipeline.vlm_analyzer import VLMAnalyzer
from pipeline.context_ir import H3ContextIRCompiler
from pipeline.production_manifest import ProductionManifest
from pipeline.runtime_diagnostics import RuntimeDiagnostics
from pipeline.h3_scene_continuity import (
    H3SceneContinuity,
)
from pipeline.production_checkpoint import (
    ProductionCheckpoint,
)
from pipeline.identity_anchor_store import (
    IdentityAnchorStore,
)
from planner.config import (
    setting,
    COMFYUI_DIRECTORY,
    DELIVERY_FPS,
    DELIVERY_HEIGHT,
    DELIVERY_WIDTH,
    H3_MAX_REFERENCE_IMAGES,
    H3_QA_ENABLED,
    H3_VLM_ENABLED,
    H3_VLM_QA_REQUIRED,
    H3_VLM_VISUAL_QA,
    PROFILE_BASE,
    PROFILE_TURBO,
    PROFILE_UPSCALE,
    WORKFLOW_REF2VA,
    WORKFLOW_TURBO_REF2VA,
)
from scheduler.gpu_scheduler import (
    GPUScheduler,
)


class ProductionRunner:

    def __init__(
        self,
        project_root: Path,
        comfy_clients: dict[int, object],
    ):

        self.project_root = Path(
            project_root
        ).resolve()

        self.clients = dict(
            comfy_clients
        )

        if not self.clients:
            raise ValueError(
                "At least one ComfyUI client is required."
            )

        self.input_root = (
            self.project_root
            / COMFYUI_DIRECTORY
            / "input"
        )

        self.production_id = None
        self._active_story = ""
        self._active_plan = {}
        self._active_plan_sha256 = ""
        self._completed_shots_lock = threading.RLock()
        self._manifest_lock = threading.RLock()
        self.visual_observer = VisualStateObserver(self.project_root)
        self.vlm_analyzer = VLMAnalyzer()
        self.vlm_qa_required = bool(
            H3_QA_ENABLED and H3_VLM_VISUAL_QA and H3_VLM_QA_REQUIRED and H3_VLM_ENABLED
        )
        self.vlm_qa_policy = (
            "required" if self.vlm_qa_required else "optional_technical_only"
        )
        self.quality_gate = ProductionQualityGate(
            accept_score=float(os.getenv("H3_QA_ACCEPT_SCORE") or setting("features.qa_accept_score")),
            review_score=float(os.getenv("H3_QA_REVIEW_SCORE") or setting("features.qa_review_score")),
            semantic_required=self.vlm_qa_required,
        )
        self.visual_feedback = VisualFeedbackEngine(
            self.visual_observer,
            self.vlm_analyzer,
            quality_gate=self.quality_gate,
        )
        self.context_ir = H3ContextIRCompiler()
        self.production_manifest = ProductionManifest(self.project_root)
        self.retake_executor = RetakeExecutor(self.project_root)

        self.production_input_root = (
            self.input_root
        )

        self.output_root = (
            self.project_root
            / "data"
            / "production"
            / "h3"
        )

        self.runtime_diagnostics = RuntimeDiagnostics(self.project_root)


    @staticmethod
    def _safe_name(
        value,
    ) -> str:

        text = str(
            value or ""
        ).strip()

        cleaned = "".join(
            char
            if (
                char.isalnum()
                or char in "._-"
            )
            else "_"
            for char in text
        )

        return (
            cleaned[:96]
            or "production"
        )

    def _resolve_production_id(
        self,
        production_plan: dict,
    ) -> str:

        requested = str(
            production_plan.get(
                "production_id",
                "",
            )
            or ""
        ).strip()

        if requested:
            return self._safe_name(
                requested
            )

        return (
            "production_"
            f"{uuid.uuid4().hex}"
        )

    def _validate_checkpoint_plan(
        self,
        production_plan: dict[str, Any],
        checkpoint: dict | None,
    ) -> str:
        plan_hash = ProductionCheckpoint.plan_digest(production_plan)
        if not checkpoint:
            return plan_hash

        existing_hash = str(checkpoint.get("plan_sha256", "") or "").strip()
        status = str(checkpoint.get("status", "") or "").strip().lower()
        resume_statuses = {"rendering", "interrupted", "failed", "ready", "running"}

        if existing_hash:
            if existing_hash != plan_hash:
                raise RuntimeError(
                    "Production checkpoint plan fingerprint does not match the supplied plan. "
                    "Refusing to reuse completed shots from a different plan. "
                    f"checkpoint={existing_hash} supplied={plan_hash}"
                )
            expected_fingerprint = self._checkpoint_store().production_fingerprint(self.project_root)
            stored_version = checkpoint.get("render_fingerprint_version")
            if stored_version is None:
                raise RuntimeError(
                    "This checkpoint predates render-fingerprint versioning. "
                    "Its completed shots cannot be safely reused; start a new production or explicitly migrate it."
                )
            try:
                stored_version = int(stored_version)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("Checkpoint render-fingerprint version is invalid; refusing unsafe resume.") from exc
            if stored_version != ProductionCheckpoint.RENDER_FINGERPRINT_VERSION:
                raise RuntimeError(
                    "Checkpoint render-fingerprint version is incompatible with this renderer: "
                    f"checkpoint={stored_version}, current={ProductionCheckpoint.RENDER_FINGERPRINT_VERSION}. "
                    "Refusing to reuse completed shots."
                )
            stored_fingerprint = str(checkpoint.get("production_fingerprint", "") or "").strip()
            if not stored_fingerprint:
                raise RuntimeError(
                    "Production checkpoint has no render-compatibility fingerprint; refusing unsafe resume."
                )
            if stored_fingerprint != expected_fingerprint:
                raise RuntimeError(
                    "Production checkpoint render-compatibility fingerprint does not match the current "
                    "schema/compiler/Context-IR/H3 runtime. Refusing to reuse completed shots. "
                    f"checkpoint={stored_fingerprint} current={expected_fingerprint}"
                )
            return plan_hash

        if status in resume_statuses:
            raise RuntimeError(
                "This production checkpoint predates plan fingerprinting. "
                "Refusing unsafe resume; start a new production or migrate the checkpoint explicitly."
            )
        return plan_hash

    def _prepare_production_paths(
        self,
        production_id: str,
    ) -> None:

        self.production_id = (
            production_id
        )

        self.production_input_root = (
            self.input_root
            / production_id
        )

        self.output_root = (
            self.project_root
            / "data"
            / "production"
            / production_id
            / "h3"
        )

        self.production_input_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.output_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Production-scoped continuity state.
        #
        # The production ID is only known when run() starts,
        # so these stores must be created here rather than left
        # as the global instances created during __init__.
        self.continuity = (
            H3SceneContinuity(
                self.project_root,
                production_id=production_id,
            )
        )

        self.identity_anchors = (
            IdentityAnchorStore(
                self.project_root,
                production_id=production_id,
            )
        )

    def _executor(
        self,
        gpu_id: int,
        scene_id: str,
        *,
        turbo: bool,
        upscale: bool,
    ):

        metrics_path = self.project_root / "data" / "production" / str(self.production_id) / "metrics.jsonl"
        policy = ExecutionPolicy.from_runtime(
            mode="production",
            turbo=bool(turbo),
            upscale=bool(upscale),
            gpu_id=gpu_id,
        )
        return ShotExecutor(
            comfy_client=self.clients[gpu_id],
            project_root=self.project_root,
            comfy_input_dir=(
                self.production_input_root
                / f"gpu_{gpu_id}"
                / self._safe_name(scene_id)
            ),
            gpu_id=gpu_id,
            metrics_path=metrics_path,
            preview_dir=self.project_root / "data" / "production" / str(self.production_id) / "previews",
            execution_policy=policy,
        )

    @staticmethod
    def _scene_batches(scene_jobs: list[tuple[str, list[dict]]]) -> list[list[tuple[str, list[dict]]]]:
        """Create ordered batches where no two concurrent scenes share characters.

        Scenes sharing a character are forced into later batches so identity-anchor
        writes remain deterministic. Unrelated scenes can occupy the same batch and
        therefore use both T4 GPUs even when the overall production is not globally
        marked parallel-safe.
        """
        batches: list[list[tuple[str, list[dict]]]] = []
        scene_characters: dict[str, set[str]] = {}
        scene_batch: dict[str, int] = {}

        for scene_id, scene_shots in scene_jobs:
            chars = {
                str(name).strip().lower()
                for shot in scene_shots
                for name in (shot.get("characters", []) or [])
                if str(name).strip()
            }
            scene_characters[scene_id] = chars
            earliest_batch = 0
            for previous_id, previous_chars in scene_characters.items():
                if previous_id == scene_id:
                    continue
                if chars and previous_chars and chars.intersection(previous_chars):
                    earliest_batch = max(earliest_batch, scene_batch[previous_id] + 1)
            while len(batches) <= earliest_batch:
                batches.append([])
            batches[earliest_batch].append((scene_id, scene_shots))
            scene_batch[scene_id] = earliest_batch

        return batches

    @staticmethod
    def _workflow_for_shot(
        shot: dict,
        turbo: bool,
    ) -> str:

        explicit = str(
            shot.get(
                "workflow_mode",
                "",
            )
            or ""
        ).strip()

        if explicit in {
            WORKFLOW_REF2VA,
            WORKFLOW_TURBO_REF2VA,
        }:
            return explicit

        if turbo:
            return WORKFLOW_TURBO_REF2VA

        return WORKFLOW_REF2VA

    @staticmethod
    def _sort_shots(
        shots,
    ):

        return sorted(
            shots,
            key=lambda shot: int(
                shot.get(
                    "order",
                    0,
                )
            ),
        )

    def _character_map(
        self,
        production_plan: dict,
    ) -> dict:

        return {
            str(
                character.get(
                    "name",
                    "",
                )
            ).strip().lower():
                character
            for character
            in production_plan.get(
                "characters",
                [],
            )
            if str(
                character.get(
                    "name",
                    "",
                )
            ).strip()
        }

    def _add_identity_anchors(
        self,
        shot: dict,
        character_map: dict,
    ) -> None:

        references = list(
            shot.get(
                "reference_images",
                [],
            )
            or []
        )
        roles = [
            dict(item)
            for item in (shot.get("reference_roles", []) or [])
            if isinstance(item, dict)
        ]
        role_by_path = {
            str(item.get("path", "")): item
            for item in roles
            if str(item.get("path", "")).strip()
        }

        for name in (
            shot.get(
                "characters",
                [],
            )
            or []
        ):

            character = character_map.get(
                str(name).lower()
            )

            if not character:
                continue

            if (
                character.get(
                    "reference_mode"
                )
                == "provided"
            ):
                continue

            character_id = (
                character.get(
                    "character_id"
                )
            )

            if not character_id:
                continue

            anchor = (
                self.identity_anchors
                .latest_anchor(
                    character_id
                )
            )

            if (
                anchor
                and str(anchor)
                not in references
            ):
                anchor_path = str(anchor)
                references.insert(0, anchor_path)
                role_by_path[anchor_path] = {
                    "path": anchor_path,
                    "role": "character_identity",
                    "character_name": character.get("name", name),
                    "character_id": character_id,
                    "label": (
                        f"Production identity anchor for {character.get('name', name)}; "
                        "use for stable identity only."
                    ),
                    "priority": 95,
                }

        normalized_roles = []
        for path in references[:H3_MAX_REFERENCE_IMAGES]:
            role = dict(
                role_by_path.get(
                    str(path),
                    {
                        "path": str(path),
                        "role": "visual_reference",
                        "priority": 50,
                    },
                )
            )
            role["path"] = str(path)
            normalized_roles.append(role)

        shot["reference_images"] = [item["path"] for item in normalized_roles]
        shot["reference_roles"] = normalized_roles

    def _persist_first_appearance_anchors(
        self,
        shot: dict,
        character_map: dict,
        frame_path: Path,
    ) -> None:

        for name in (
            shot.get(
                "characters",
                [],
            )
            or []
        ):

            character = character_map.get(
                str(name).lower()
            )

            if not character:
                continue

            if (
                character.get(
                    "reference_mode"
                )
                == "provided"
            ):
                continue

            character_id = (
                character.get(
                    "character_id"
                )
            )

            if not character_id:
                continue

            self.identity_anchors.save_first_anchor(
                character_id=character_id,
                shot_id=str(
                    shot[
                        "shot_id"
                    ]
                ),
                source_frame=frame_path,
            )

    # ========================================================
    # RENDER CHECKPOINT / RESUME
    # ========================================================

    def _checkpoint_store(self) -> ProductionCheckpoint:
        return ProductionCheckpoint(
            self.project_root
        )

    def _load_render_checkpoint(
        self,
        production_id: str,
    ) -> dict | None:
        store = self._checkpoint_store()
        try:
            return store.load(production_id)
        except FileNotFoundError:
            return None
        except (RuntimeError, ValueError, TypeError) as exc:
            raise RuntimeError(
                f"Production checkpoint is unreadable or invalid: {production_id}"
            ) from exc

    def _update_render_checkpoint(
        self,
        production_id: str,
        *,
        status: str,
        stage: str,
        current_scene_id: str = "",
        completed_shot_ids: list[str] | None = None,
        completed_shot: dict[str, dict] | None = None,
        error: str = "",
        final_video: str = "",
        shot_outputs: list[str] | None = None,
    ) -> None:
        store = self._checkpoint_store()

        updates = {
            "status": status,
            "stage": stage,
            "current_scene_id": current_scene_id,
            "completed_shot_ids": list(completed_shot_ids or []),
            "error": str(error or ""),
        }

        if self._active_plan_sha256:
            updates["plan_sha256"] = self._active_plan_sha256

        if completed_shot is not None:
            updates[
                "completed_shots"
            ] = dict(
                completed_shot
            )

        if final_video:
            updates[
                "final_video"
            ] = str(
                final_video
            )

        if shot_outputs is not None:
            updates[
                "shot_outputs"
            ] = [
                str(path)
                for path in shot_outputs
            ]

        store.update(
            production_id,
            updates,
        )

    def _validate_completed_record(
        self,
        shot_id: str,
        record: dict,
        production_id: str,
        *,
        expected_digest: str = "",
    ) -> Path | None:
        record_hash = str(record.get("plan_sha256", "") or "").strip()
        record_digest = str(record.get("semantic_content_digest", "") or "").strip()
        if not record_hash and not record_digest:
            raise RuntimeError(
                f"Checkpoint record for {shot_id} has no plan fingerprint; refusing unsafe reuse."
            )
        if record_hash != self._active_plan_sha256:
            # A global plan edit (timeline/retake metadata) changes the plan
            # hash; the per-shot semantic digest is the authoritative reuse
            # rule for an individual completed shot.
            if not (record_digest and expected_digest and record_digest == expected_digest):
                raise RuntimeError(
                    f"Checkpoint record for {shot_id} belongs to a different plan."
                )
        recorded_output = str(record.get("output", "") or "").strip()
        if not recorded_output:
            return None
        path = self._existing_shot_output(Path(recorded_output))
        if path is None:
            return None
        production_root = (
            self.project_root / "data" / "production" / self._safe_name(production_id)
        ).resolve()
        try:
            path.relative_to(production_root)
        except ValueError as exc:
            raise RuntimeError(
                f"Checkpoint output for {shot_id} is outside the production directory: {path}"
            ) from exc
        return path

    @staticmethod
    def _valid_resumed_output(output: Path, shot: dict | None = None) -> bool:
        """A durable completed-shot record is reusable only if its media is valid."""
        try:
            media = FFProbeMediaDurationProvider().validate_video_audio_sync(
                output,
                tolerance_seconds=0.30,
            )
        except Exception:
            return False
        if not media.get("video_stream_present"):
            return False
        if media.get("within_tolerance") is False:
            return False
        require_audio = os.getenv("H3_FFMPEG_REQUIRE_AUDIO", "1").strip().lower() in {"1", "true", "yes", "on"}
        if (require_audio or (isinstance(shot, dict) and shot.get("dialogue_events"))) and not media.get("audio_stream_present"):
            return False
        return True

    @staticmethod
    def _existing_shot_output(
        output: Path,
        shot_id: str | None = None,
    ) -> Path | None:
        path = (
            Path(output)
            if shot_id is None
            else Path(output) / f"{shot_id}.mp4"
        )

        if (
            path.is_file()
            and path.stat().st_size > 0
        ):
            return path.resolve()

        return None

    @staticmethod
    def _reference_binding_text(
        reference_roles: list[dict],
    ) -> list[str]:
        bindings = []
        for index, role in enumerate(reference_roles, start=1):
            kind = str(role.get("role", "")).strip().lower()
            label = str(role.get("label", "")).strip()
            if not label:
                if kind == "storyboard":
                    label = "Unified storyboard for sequencing, composition and blocking."
                elif kind == "previous_shot_last_frame":
                    label = "Previous shot final-frame continuity reference."
                else:
                    character = str(role.get("character_name", "")).strip()
                    label = f"Canonical visual identity reference for {character}." if character else "Production visual reference."
            bindings.append(
                f"<Picture {index}> = {label}"
            )
        return bindings

    def _rebuild_reference_contract(
        self,
        shot: dict,
        references: list[str],
        roles: list[dict],
    ) -> None:
        if len(references) != len(roles):
            raise RuntimeError(
                f"Reference contract mismatch for {shot.get('shot_id', '')}: "
                f"{len(references)} images vs {len(roles)} roles before normalization."
            )
        normalized = []
        seen = set()
        for path, role in zip(references, roles):
            p = str(path).strip()
            if not p or p in seen:
                continue
            seen.add(p)
            item = dict(role)
            item["path"] = p
            normalized.append(item)
        shot["reference_images"] = [item["path"] for item in normalized][:9]
        shot["reference_roles"] = normalized[:9]
        shot["reference_bindings"] = self._reference_binding_text(shot["reference_roles"])

        # Rebuild the stored prompt through the schema object so Picture N
        # numbering always matches the actual runtime reference order.
        from schemas.shot import Shot
        field_names = {field.name for field in __import__("dataclasses").fields(Shot)}
        payload = {key: value for key, value in shot.items() if key in field_names}
        payload["reference_images"] = shot["reference_images"]
        payload["reference_roles"] = shot["reference_roles"]
        payload["reference_bindings"] = shot["reference_bindings"]
        shot_obj = Shot(**payload)
        shot["h3_prompt"] = shot_obj.h3_prompt()

        manifest_path = shot.get("reference_role_manifest")
        if manifest_path:
            with self._manifest_lock:
                entry = StoryboardReferenceBuilder.update_manifest(
                    manifest_path,
                    str(shot.get("shot_id", "")),
                    shot["reference_images"],
                    shot["reference_roles"],
                    shot["reference_bindings"],
                )
                StoryboardReferenceBuilder.assert_manifest_invariant(
                    entry,
                    shot["reference_images"],
                    shot["reference_bindings"],
                )

    @staticmethod
    def _continuity_carries(shot: dict[str, Any]) -> bool:
        mode = str(shot.get("continuity_mode", "chained") or "chained").strip().lower()
        if mode in {"independent", "hard_cut", "scene_reset"}:
            return False
        return not bool(shot.get("is_scene_boundary", False))

    @staticmethod
    def _starts_on_previous_frame(shot: dict[str, Any], previous: dict[str, Any] | None) -> bool:
        """Whether a shot should open on the previous shot's last frame.

        Always for "anchored"; for "chained" only when the camera does not change,
        because forcing the old frame onto a new angle would fight the cut.
        """
        mode = str(shot.get("continuity_mode", "chained") or "chained").strip().lower()
        if mode == "anchored":
            return True
        if mode != "chained" or not previous:
            return False

        def framing(item):
            return tuple(" ".join(str(item.get(key, "") or "").casefold().split())
                         for key in ("camera_shot", "camera_angle", "location"))

        return bool(framing(shot)[0]) and framing(shot) == framing(previous)

    @staticmethod
    def _retake_request_signature(shot: dict[str, Any]) -> str:
        """Fingerprint one explicit manual retake request for resume safety."""
        if not shot.get("retake_requested"):
            return ""
        return json.dumps(
            {
                "start": shot.get("retake_start_seconds"),
                "end": shot.get("retake_end_seconds"),
                "reason": str(shot.get("retake_reason", "") or ""),
            },
            sort_keys=True,
            default=str,
        )

    @staticmethod
    def _expected_state(shot: dict[str, Any], scene_id: str) -> dict[str, Any]:
        """Build VLM QA expected state from the real Shot schema fields."""
        identity_locks = list(shot.get("identity_locks", []) or [])
        identity_fingerprints = dict(shot.get("identity_fingerprints", {}) or {})
        anchors = list(identity_locks)
        if not anchors and identity_fingerprints:
            anchors = [
                f"{key}: {value}"
                for key, value in sorted(identity_fingerprints.items())
            ]
        camera = {
            "shot": str(shot.get("camera_shot", "") or ""),
            "angle": str(shot.get("camera_angle", "") or ""),
            "movement": str(shot.get("camera_movement", "") or ""),
            "lens_and_depth_of_field": str(shot.get("lens_and_depth_of_field", "") or ""),
            "composition_notes": str(shot.get("composition_notes", "") or ""),
        }
        return {
            "shot_id": str(shot.get("shot_id", "")),
            "scene_id": str(scene_id),
            "characters": shot.get("characters", []) or [],
            "character_names": shot.get("character_names", []) or [],
            "location": shot.get("location", ""),
            "time_of_day": shot.get("time_of_day", ""),
            "weather": shot.get("weather", ""),
            "action": shot.get("action", shot.get("beat", "")),
            "camera": camera,
            "composition": str(shot.get("composition_notes", "") or ""),
            "identity_anchors": anchors,
            "identity_locks": identity_locks,
            "identity_fingerprints": identity_fingerprints,
            "continuity_start_state": shot.get("continuity_start_state", {}) or {},
            "continuity_end_state": shot.get("continuity_end_state", {}) or {},
            "h3_prompt": shot.get("h3_effective_prompt") or shot.get("h3_prompt", shot.get("prompt", "")),
        }

    def _assess_after_retake(
        self,
        *,
        executor,
        production_id: str,
        result: Path,
        anchor: Path,
        shot: dict[str, Any],
        shot_id: str,
        expected_state: dict[str, Any],
        attempt_number: int,
    ) -> None:
        if executor.execution_policy.visual_qa_enabled():
            review_frames = []
            if getattr(self.visual_feedback.vision_analyzer, "available", False):
                review_dir = (
                    self.project_root
                    / "data"
                    / "production"
                    / production_id
                    / "qa"
                    / self._safe_name(shot_id)
                    / f"retake_{attempt_number}"
                )
                review_frames = self.visual_observer.extract_review_frames(
                    result,
                    review_dir,
                    count=3,
                )
            try:
                feedback = self.visual_feedback.analyze(
                    result,
                    anchor,
                    expected_state,
                    review_frames=review_frames,
                )
            except Exception as analysis_error:
                feedback = {
                    "deterministic_observation": False,
                    "qa_policy": self.vlm_qa_policy,
                    "warning": f"Visual QA exception after retake: {analysis_error}",
                    "observation_failed": True,
                }
            shot["visual_feedback_after_retake"] = feedback
            gate = feedback.get("quality_gate") if isinstance(feedback, dict) else None
            if not isinstance(gate, dict):
                try:
                    gate = self.quality_gate.evaluate(feedback, technical_ok=True)
                except Exception as gate_error:
                    gate = self.quality_gate.failure_result(
                        f"Quality gate exception after retake: {gate_error}",
                        technical_ok=False,
                    )
            shot["quality_gate_after_retake"] = gate
            shot["quality_gate"] = gate
        else:
            shot["visual_feedback_after_retake"] = {
                "enabled": False,
                "policy_mode": executor.execution_policy.mode,
            }
            shot["quality_gate_after_retake"] = {
                "status": "not_run",
                "recommended_action": "accept",
                "reason": "Visual QA disabled by authoritative ExecutionPolicy.",
            }
            shot["quality_gate"] = shot["quality_gate_after_retake"]
        shot["retake_recommended"] = (
            shot["quality_gate"].get("recommended_action") == "retake"
        )

    def _execute_retake_attempt(
        self,
        *,
        executor,
        production_id: str,
        scene_id: str,
        shot: dict[str, Any],
        base_result: Path,
        start_seconds: float,
        end_seconds: float,
        workflow_mode: str,
        upscale: bool,
        attempt_number: int,
        max_attempts: int,
        expected_state: dict[str, Any],
        reason: str,
        manual: bool = False,
    ) -> tuple[Path, Path]:
        shot_id = str(shot.get("shot_id", ""))
        shot["retake_reason"] = str(reason or "Retake")
        production_policy = executor.execution_policy
        executor.execution_policy = production_policy.for_mode("retake")
        try:
            retake_result = self.retake_executor.execute(
                production_id=production_id,
                scene_id=scene_id,
                shot=shot,
                base_video=base_result,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                shot_executor=executor,
                workflow_mode=workflow_mode,
                upscale=upscale,
                production_plan=self._active_plan,
            )
        finally:
            executor.execution_policy = production_policy

        result = Path(retake_result["output"]).resolve()
        shot["retake_executed"] = True
        execution_record = dict(retake_result)
        execution_record["attempt"] = int(attempt_number)
        execution_record["max_attempts"] = int(max_attempts)
        execution_record["manual"] = bool(manual)
        if isinstance(retake_result.get("context_ir"), dict):
            shot["h3_context_ir"] = dict(retake_result["context_ir"])
        if retake_result.get("h3_effective_prompt"):
            execution_record["h3_effective_prompt"] = str(
                retake_result["h3_effective_prompt"]
            )
            shot["h3_effective_prompt"] = str(retake_result["h3_effective_prompt"])
        shot["retake_execution"] = execution_record

        anchor = self.continuity.prepare_next_shot(
            result,
            scene_id,
            shot_id,
        )
        self._assess_after_retake(
            executor=executor,
            production_id=production_id,
            result=result,
            anchor=anchor,
            shot=shot,
            shot_id=shot_id,
            expected_state=expected_state,
            attempt_number=attempt_number,
        )
        return result, anchor

    @staticmethod
    def _merge_continuity_references(
        identity: list[tuple[str, dict]],
        storyboard: list[tuple[str, dict]],
        last_frame: str,
        last_frame_role: dict,
        max_images: int = H3_MAX_REFERENCE_IMAGES,
    ) -> list[tuple[str, dict]]:
        """Truncate image references while protecting the continuity anchor."""
        final_items = identity + storyboard + [(str(last_frame), last_frame_role)]
        if len(final_items) > max_images:
            final_items = (
                final_items[: max_images - 1]
                + [(str(last_frame), last_frame_role)]
            )
        return final_items

    def _execute_scene_batches(
        self,
        batches: list[list[tuple[str, list[dict]]]],
        *,
        profile: str,
        character_map: dict,
        upscale_enabled: bool,
        production_id: str,
        completed_shots: dict[str, dict],
    ) -> list[tuple[str, list]]:
        """Execute every scene in every batch, in order.

        Character-disjoint scenes in one batch run concurrently across multiple
        workers. With a single worker (or a single-scene batch) all scenes are
        executed sequentially so no scene is ever skipped.
        """
        scene_results = []
        gpu_ids = sorted(self.clients)
        scheduler = GPUScheduler(gpu_ids=gpu_ids)
        sequential_index = 0
        for batch_index, batch in enumerate(batches):
            if len(batch) > 1 and len(self.clients) > 1:
                batch_results = scheduler.run_independent(
                    batch,
                    lambda gpu_id, job: (
                        job[0],
                        self._run_scene(
                            gpu_id,
                            job[0],
                            job[1],
                            profile,
                            character_map,
                            upscale_enabled,
                            production_id,
                            completed_shots,
                        ),
                    ),
                )
                scene_results.extend(batch_results)
                sequential_index += len(batch)
            else:
                for scene_id, scene_shots in batch:
                    gpu_id = gpu_ids[sequential_index % len(gpu_ids)]
                    sequential_index += 1
                    scene_results.append(
                        (
                            scene_id,
                            self._run_scene(
                                gpu_id,
                                scene_id,
                                scene_shots,
                                profile,
                                character_map,
                                upscale_enabled,
                                production_id,
                                completed_shots,
                            ),
                        )
                    )
            self._update_render_checkpoint(
                production_id,
                status="rendering",
                stage="rendering",
                current_scene_id="batch_%s" % batch_index,
                completed_shot_ids=list(completed_shots.keys()),
            )
        return scene_results

    def _run_scene(
        self,
        gpu_id,
        scene_id,
        shots,
        profile,
        character_map,
        upscale_enabled,
        production_id: str,
        completed_shots: dict[str, dict],
    ):

        executor = self._executor(
            gpu_id,
            scene_id,
            turbo=(str(profile).strip().lower() == PROFILE_TURBO),
            upscale=bool(upscale_enabled),
        )

        output_dir = (
            self.output_root
            / f"gpu_{gpu_id}"
            / self._safe_name(scene_id)
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        results = []
        previous_video = None
        previous_shot = None

        for original in self._sort_shots(
            shots
        ):

            shot = dict(
                original
            )

            shot_id = str(
                shot.get(
                    "shot_id",
                    "",
                )
                or ""
            ).strip()

            if not shot_id:
                raise RuntimeError(
                    "Shot is missing shot_id."
                )

            # Preserve any explicit user/planner seed. Only synthesize a
            # deterministic seed when the plan did not provide one.
            ensure_shot_uid(shot, production_id)
            shot["semantic_content_digest"] = semantic_content_digest(shot)
            if shot.get("seed") in (None, ""):
                shot["seed"] = stable_seed(production_id, shot)

            # ------------------------------------------------
            # RESUME BY RECORDED OUTPUT PATH + GPU.
            # Never assume the original output was rendered
            # on the GPU currently executing the resume.
            # ------------------------------------------------
            with self._completed_shots_lock:
                record = completed_shots.get(
                    shot_id
                )

            existing = None

            if isinstance(record, dict):
                recorded_digest = str(record.get("semantic_content_digest", "") or "").strip()
                current_digest = str(shot.get("semantic_content_digest", "") or "").strip()
                if recorded_digest and current_digest and recorded_digest != current_digest:
                    # Only this shot changed (for example after a timeline edit);
                    # re-render it instead of rejecting the whole resume.
                    print(
                        "[H3 RESUME] shot semantic content changed; re-rendering",
                        shot_id,
                        flush=True,
                    )
                    record = None
                else:
                    current_request = self._retake_request_signature(shot)
                    recorded_request = str(record.get("retake_request_signature", "") or "")
                    if current_request and recorded_request != current_request:
                        # A new manual retake request must run the retake flow
                        # rather than silently reusing the previous render.
                        record = None

            if isinstance(
                record,
                dict,
            ):

                existing = self._validate_completed_record(
                    shot_id,
                    record,
                    production_id,
                    expected_digest=str(shot.get("semantic_content_digest", "") or "").strip(),
                )

                # Backward compatibility for older checkpoints that
                # have GPU ownership but no absolute output path.
                if existing is None:
                    recorded_gpu = record.get(
                        "gpu_id",
                        gpu_id,
                    )

                    legacy_output_dir = (
                        self.output_root
                        / f"gpu_{recorded_gpu}"
                        / self._safe_name(
                            scene_id
                        )
                    )

                    existing = (
                        self._existing_shot_output(
                            legacy_output_dir,
                            shot_id,
                        )
                    )

                if existing is not None and not self._valid_resumed_output(existing, shot):
                    print(
                        "[H3 RESUME] completed shot output failed media validation; re-rendering",
                        shot_id,
                        "->",
                        existing,
                        flush=True,
                    )
                    existing = None

                if existing is not None:

                    # Rehydrate all durable runtime state before a resumed shot is
                    # used as the continuity predecessor. Without this merge, a
                    # completed shot could be skipped while its observed visual
                    # state / Context-IR provenance remained trapped in the
                    # checkpoint, causing the next shot to lose continuity context.
                    if isinstance(record, dict):
                        for key in ProductionCheckpoint.SHOT_RUNTIME_FIELDS:
                            if key in record:
                                value = record[key]
                                if isinstance(value, dict):
                                    shot[key] = dict(value)
                                elif isinstance(value, list):
                                    shot[key] = list(value)
                                else:
                                    shot[key] = value

                    result = Path(
                        existing
                    )

                    results.append(
                        result
                    )

                    previous_video = result
                    previous_shot = shot

                    print(
                        "[H3 RESUME] skipping completed shot",
                        shot_id,
                        "->",
                        result,
                        flush=True,
                    )

                    continue

            self._update_render_checkpoint(
                production_id,
                status="rendering",
                stage="rendering",
                current_scene_id=scene_id,
            )

            self._add_identity_anchors(
                shot,
                character_map,
            )

            if previous_shot is not None and self._continuity_carries(shot):
                observed = previous_shot.get("observed_visual_state")
                if isinstance(observed, dict) and observed:
                    shot["observed_previous_shot_state"] = dict(observed)

            if previous_video is not None and self._continuity_carries(shot):

                last_frame = (
                    self.continuity
                    .prepare_next_shot(
                        previous_video,
                        scene_id,
                        str((previous_shot or {}).get("shot_id", "")),
                    )
                )

                references = list(
                    shot.get(
                        "reference_images",
                        [],
                    )
                    or []
                )
                roles = [
                    dict(item)
                    for item in (
                        shot.get("reference_roles", []) or []
                    )
                    if isinstance(item, dict)
                ]
                role_by_path = {
                    str(item.get("path", "")): item
                    for item in roles
                    if str(item.get("path", "")).strip()
                }

                ordered: list[tuple[str, dict]] = []
                for path in references:
                    role = dict(
                        role_by_path.get(
                            str(path),
                            {
                                "path": str(path),
                                "role": "visual_reference",
                                "priority": 50,
                            },
                        )
                    )
                    ordered.append((str(path), role))

                ordered = [
                    item
                    for item in ordered
                    if item[0] != str(last_frame)
                ]
                storyboard = [
                    item
                    for item in ordered
                    if item[1].get("role") == "storyboard"
                ]
                identity = [
                    item
                    for item in ordered
                    if item[1].get("role") != "storyboard"
                ]
                identity.sort(
                    key=lambda item: (
                        -int(item[1].get("priority", 50)),
                        item[0],
                    )
                )
                anchored = self._starts_on_previous_frame(shot, previous_shot)
                if anchored:
                    shot["first_frame_guide"] = str(last_frame)
                else:
                    shot.pop("first_frame_guide", None)
                role = {
                    "path": str(last_frame),
                    "role": "previous_shot_last_frame",
                    "label": (
                        f"Exact final frame of previous shot "
                        f"{(previous_shot or {}).get('shot_id', '')}; "
                        + ("this video starts on exactly this frame and continues from it." if anchored
                           else "use for temporal and visual continuity.")
                    ),
                    "priority": 100,
                }
                final_items = self._merge_continuity_references(
                    identity,
                    storyboard,
                    str(last_frame),
                    role,
                    H3_MAX_REFERENCE_IMAGES,
                )
            else:
                # First shot of a scene or an explicit scene boundary: no
                # previous-frame relay. Identity/storyboard references remain.
                final_items = []
                for path, role in zip(
                    list(shot.get("reference_images", []) or []),
                    list(shot.get("reference_roles", []) or []),
                ):
                    if isinstance(role, dict):
                        item = dict(role)
                        item["path"] = str(path)
                        final_items.append((str(path), item))
                final_items = final_items[:H3_MAX_REFERENCE_IMAGES]

            # Exactly one contract rebuild per shot. This incorporates identity
            # anchors, storyboard references, and optional last-frame continuity
            # before the manifest is persisted and <Picture N> is rebuilt.
            self._rebuild_reference_contract(
                shot,
                [path for path, _ in final_items],
                [role for _, role in final_items],
            )

            workflow_mode = (
                self._workflow_for_shot(
                    shot,
                    bool(executor.execution_policy.turbo),
                )
            )

            context_plan = dict(self._active_plan or {})
            context_plan["story"] = self._active_story
            context_plan["language"] = shot.get("language", shot.get("dialogue_language", ""))
            shot["h3_context_ir"] = self.context_ir.compile(
                context_plan,
                shot,
            )
            self.context_ir.persist_capture(shot["h3_context_ir"])
            shot["h3_effective_prompt"] = H3ContextIRCompiler.input_prompt(
                shot["h3_context_ir"]
            )

            result = (
                executor.execute_shot(
                    shot=shot,
                    workflow_mode=workflow_mode,
                    output_dir=output_dir,
                    upscale=upscale_enabled,
                    context_ir=shot.get("h3_context_ir"),
                )
            )

            result = Path(
                result
            ).resolve()

            if (
                not result.is_file()
                or result.stat().st_size <= 0
            ):
                raise RuntimeError(
                    "Shot execution returned an invalid output: "
                    f"{result}"
                )

            try:
                av_result = FFProbeMediaDurationProvider().validate_video_audio_sync(
                    result,
                    tolerance_seconds=0.30,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Rendered shot {shot_id} failed A/V media validation: {exc}"
                ) from exc
            if not av_result.get("video_stream_present"):
                raise RuntimeError(
                    f"Rendered shot {shot_id} has no valid video stream: {result}"
                )
            if av_result.get("within_tolerance") is False:
                raise RuntimeError(
                    f"Rendered shot {shot_id} has an A/V duration mismatch: "
                    f"video={av_result.get('video_duration_seconds')}s "
                    f"audio={av_result.get('audio_duration_seconds')}s "
                    f"delta={av_result.get('duration_delta_seconds')}s."
                )
            if av_result.get("audio_stream_present"):
                shot["audio_duration_seconds"] = av_result.get("audio_duration_seconds")
                shot["audio_duration_source"] = "ffprobe_rendered_output"
                shot["av_sync_validated"] = True
            elif shot.get("dialogue_events"):
                raise RuntimeError(
                    f"Rendered shot {shot_id} contains dialogue events but no audio stream was detected."
                )

            results.append(
                result
            )

            anchor_frame = (
                self.continuity
                .prepare_next_shot(
                    result,
                    scene_id,
                    shot["shot_id"],
                )
            )

            expected_state = self._expected_state(shot, scene_id)
            try:
                review_frames = []
                if getattr(self.visual_feedback.vision_analyzer, "available", False):
                    review_dir = self.project_root / "data" / "production" / production_id / "qa" / self._safe_name(shot_id)
                    review_frames = self.visual_observer.extract_review_frames(result, review_dir, count=3)
                policy = executor.execution_policy
                if policy.visual_qa_enabled():
                    try:
                        feedback = self.visual_feedback.analyze(
                            result,
                            anchor_frame,
                            expected_state,
                            review_frames=review_frames,
                        )
                    except Exception as analysis_error:
                        feedback = {
                            "deterministic_observation": False,
                            "qa_policy": self.vlm_qa_policy,
                            "warning": f"Visual QA exception: {analysis_error}",
                            "observation_failed": True,
                        }
                    shot["visual_feedback"] = feedback
                    # VisualFeedbackEngine already evaluated the gate; reuse its
                    # result (including its exception fallback) instead of
                    # recomputing and overwriting it.
                    gate = feedback.get("quality_gate") if isinstance(feedback, dict) else None
                    if not isinstance(gate, dict):
                        try:
                            gate = self.quality_gate.evaluate(
                                feedback,
                                technical_ok=True,
                            )
                        except Exception as gate_error:
                            gate = self.quality_gate.failure_result(
                                f"Quality gate exception: {gate_error}", technical_ok=False,
                            )
                            feedback["quality_gate_exception"] = str(gate_error)
                    shot["quality_gate"] = gate
                    shot["retake_recommended"] = shot["quality_gate"].get("recommended_action") == "retake"
                    shot["observed_visual_state"] = dict(
                        shot["visual_feedback"].get("observed_state", {}) or {}
                    )
                else:
                    shot["visual_feedback"] = {
                        "enabled": False,
                        "policy_mode": policy.mode,
                        "warning": "Visual QA disabled by authoritative ExecutionPolicy.",
                    }
                    shot["quality_gate"] = {
                        "status": "not_run",
                        "recommended_action": "accept",
                        "reason": "Visual QA disabled by ExecutionPolicy.",
                    }
                    shot["retake_recommended"] = False
                    shot["observed_visual_state"] = {}
            except Exception as feedback_error:
                shot["visual_feedback"] = {
                    "deterministic_observation": False,
                    "qa_policy": self.vlm_qa_policy,
                    "warning": f"Visual QA pipeline exception: {feedback_error}",
                    "observation_failed": True,
                }
                shot["quality_gate"] = self.quality_gate.failure_result(
                    f"Visual QA pipeline exception: {feedback_error}", technical_ok=False,
                )
                shot["retake_recommended"] = False
                shot["observed_visual_state"] = {}

            auto_retake_count = 0
            max_auto_retries = max(0, int(executor.execution_policy.max_auto_retries))
            shot["retake_attempts"] = 0
            shot["max_auto_retries"] = max_auto_retries
            retake_degraded = False
            base_result = result
            current_anchor = anchor_frame

            # Manual selective retake requested from the UI/plan. It runs once
            # over the requested range and never consumes the automatic retry
            # budget. A failed manual retake keeps the valid base render and
            # records the error instead of aborting the production.
            if shot.get("retake_requested"):
                if not executor.execution_policy.allow_retake_mode:
                    shot["retake_execution_warning"] = True
                    shot["retake_execution_error"] = (
                        "Retake execution mode is disabled by runtime configuration."
                    )
                else:
                    try:
                        manual_start = float(shot.get("retake_start_seconds", 0.0) or 0.0)
                        manual_end = float(
                            shot.get("retake_end_seconds", shot.get("duration_seconds", 5.2))
                            or shot.get("duration_seconds", 5.2)
                        )
                        result, current_anchor = self._execute_retake_attempt(
                            executor=executor,
                            production_id=production_id,
                            scene_id=scene_id,
                            shot=shot,
                            base_result=base_result,
                            start_seconds=manual_start,
                            end_seconds=manual_end,
                            workflow_mode=workflow_mode,
                            upscale=upscale_enabled,
                            attempt_number=1,
                            max_attempts=1,
                            expected_state=expected_state,
                            reason=str(shot.get("retake_reason") or "Manual retake request"),
                            manual=True,
                        )
                        base_result = result
                        anchor_frame = current_anchor
                    except Exception as retake_error:
                        shot["retake_execution_warning"] = True
                        shot["retake_execution_error"] = f"{type(retake_error).__name__}: {retake_error}"
                        print(
                            "[H3 RETAKE] manual retake failed; keeping base render",
                            shot_id,
                            "->",
                            shot["retake_execution_error"],
                            flush=True,
                        )

            if (
                executor.execution_policy.visual_qa_enabled()
                and executor.execution_policy.auto_retake
                and max_auto_retries > 0
                and shot.get("quality_gate", {}).get("recommended_action") == "retake"
            ):
                while (
                    auto_retake_count < max_auto_retries
                    and shot.get("quality_gate", {}).get("recommended_action") == "retake"
                ):
                    attempt_number = auto_retake_count + 1
                    try:
                        retake_start = float(shot.get("retake_start_seconds", 0.0) or 0.0)
                        retake_end = float(
                            shot.get(
                                "retake_end_seconds",
                                shot.get("duration_seconds", 5.2),
                            )
                            or shot.get("duration_seconds", 5.2)
                        )
                        retake_reason = "; ".join(
                            str(v)
                            for v in (
                                shot.get("quality_gate", {}).get("findings", [])
                                or []
                            )
                        ) or "Automatic quality-gate retake"
                        result, retake_anchor = self._execute_retake_attempt(
                            executor=executor,
                            production_id=production_id,
                            scene_id=scene_id,
                            shot=shot,
                            base_result=base_result,
                            start_seconds=retake_start,
                            end_seconds=retake_end,
                            workflow_mode=workflow_mode,
                            upscale=upscale_enabled,
                            attempt_number=attempt_number,
                            max_attempts=max_auto_retries,
                            expected_state=expected_state,
                            reason=retake_reason,
                        )
                        auto_retake_count += 1
                        shot["retake_attempts"] = auto_retake_count
                        current_anchor = retake_anchor
                        base_result = result
                        anchor_frame = current_anchor
                        if shot["quality_gate"].get("recommended_action") != "retake":
                            break
                    except Exception as retake_error:
                        # Keep the last valid render; record the failure in the
                        # durable record instead of discarding a good shot.
                        shot["retake_execution_warning"] = True
                        shot["retake_execution_error"] = f"{type(retake_error).__name__}: {retake_error}"
                        retake_degraded = True
                        print(
                            "[H3 RETAKE] automatic retake failed; keeping last valid render",
                            shot_id,
                            "->",
                            shot["retake_execution_error"],
                            flush=True,
                        )
                        break

                if (
                    shot.get("quality_gate", {}).get("recommended_action") == "retake"
                    and not retake_degraded
                ):
                    raise RuntimeError(
                        f"Automatic retake budget exhausted for {shot_id}: "
                        f"{auto_retake_count}/{max_auto_retries} attempts failed the quality gate."
                    )
                shot["retake_attempts"] = auto_retake_count
                anchor_frame = current_anchor

            self._persist_first_appearance_anchors(
                shot,
                character_map,
                anchor_frame,
            )

            previous_video = result
            previous_shot = shot

            with self._completed_shots_lock:
                completed_record = {
                    "gpu_id": int(gpu_id),
                    "scene_id": str(scene_id),
                    "output": str(result),
                    "plan_sha256": self._active_plan_sha256,
                    "shot_uid": str(shot.get("shot_uid", "")),
                    "semantic_content_digest": str(shot.get("semantic_content_digest", "")),
                    "retake_request_signature": self._retake_request_signature(shot),
                }
                completed_record.update(
                    ProductionCheckpoint.runtime_fields_for_record(shot)
                )
                completed_record["gpu_id"] = int(gpu_id)
                completed_record["scene_id"] = str(scene_id)
                completed_record["output"] = str(result)
                completed_shots[shot_id] = completed_record

            self._update_render_checkpoint(
                production_id,
                status="rendering",
                stage="rendering",
                current_scene_id=scene_id,
                completed_shot_ids=[
                    shot_id
                ],
                completed_shot={
                    shot_id: completed_record,
                },
            )

        return results

    @contextmanager
    def _production_lock(self, production_id: str):
        lock_dir = self.project_root / "data" / "production" / self._safe_name(production_id)
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / ".run.lock"
        handle = lock_path.open("a+")
        try:
            try:
                import fcntl
            except ImportError as exc:
                raise RuntimeError("Production locking requires fcntl on Linux production targets.") from exc
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN}:
                    raise RuntimeError(f"Production {production_id} is already running in another process.") from exc
                raise
            handle.seek(0)
            handle.truncate(0)
            handle.write(f"pid={os.getpid()}\n")
            handle.flush()
            os.fsync(handle.fileno())
            yield
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            handle.close()

    def _validate_vlm_qa_policy_preflight(self) -> None:
        """Explicit VLM QA policy: required fails preflight; optional degrades explicitly."""
        if not self.vlm_qa_required:
            return
        if not H3_VLM_ENABLED or not self.vlm_analyzer.available:
            raise RuntimeError(
                "VLM visual QA is required by features.vlm_qa_required but H3_VLM_ENDPOINT/"
                "H3_VLM_MODEL are not configured or VLM is disabled. Configure the VLM "
                "endpoint/model (including via project .env) or explicitly set "
                "features.vlm_qa_required: false / H3_VLM_QA_REQUIRED=0 for "
                "optional technical-only policy."
            )

    def run(
        self,
        production_plan: dict[str, Any],
    ):
        if not isinstance(production_plan, dict):
            raise TypeError("production_plan must be a mapping.")
        self._validate_vlm_qa_policy_preflight()
        production_id = self._resolve_production_id(production_plan)
        production_plan["production_id"] = production_id
        with self._production_lock(production_id):
            return self._run_locked(production_plan)

    def _run_locked(
        self,
        production_plan: dict[str, Any],
    ):
        shots = list(
            production_plan.get(
                "shots",
                [],
            )
        )

        if not shots:
            raise RuntimeError(
                "Production plan contains no shots."
            )

        production_id = (
            self._resolve_production_id(
                production_plan
            )
        )

        production_plan[
            "production_id"
        ] = production_id

        # Initialize production-scoped continuity and identity-anchor state
        # before any render/checkpoint path can consume it.
        self._prepare_production_paths(production_id)

        self._active_story = str(production_plan.get("story", "") or "")
        self._active_plan = production_plan
        self._active_profile = str(production_plan.get("profile", PROFILE_BASE) or PROFILE_BASE).strip().lower()
        manifest_path = self.project_root / "data" / "production" / production_id / "production_manifest.json"
        production_plan["production_manifest_path"] = str(manifest_path)
        production_plan["context_ir_capture_root"] = str((self.project_root / "data" / "production" / production_id / "context_ir").resolve())
        Path(production_plan["context_ir_capture_root"]).mkdir(parents=True, exist_ok=True)

        checkpoint = self._load_render_checkpoint(production_id)
        self._active_plan_sha256 = self._validate_checkpoint_plan(
            production_plan, checkpoint
        )
        production_plan["plan_sha256"] = self._active_plan_sha256
        # Pre-render manifest records the immutable source/model/workflow fingerprint;
        # local Context-IR artifacts are persisted as each shot executes.
        self.production_manifest.write(
            production_plan,
            manifest_path,
            require_context_ir_results=False,
        )

        profile = str(
            production_plan.get(
                "profile",
                PROFILE_BASE,
            )
            or PROFILE_BASE
        ).strip().lower()

        if profile not in {
            PROFILE_BASE,
            PROFILE_TURBO,
            PROFILE_UPSCALE,
        }:
            raise RuntimeError(
                f"Unsupported profile: {profile}"
            )

        upscale_enabled = bool(
            production_plan.get(
                "upscale_enabled",
                profile
                == PROFILE_UPSCALE,
            )
        )

        checkpoint_status = str(
            (checkpoint or {}).get(
                "status",
                "",
            )
            or ""
        ).strip().lower()

        if checkpoint_status == "completed":
            final_video = str(
                (checkpoint or {}).get(
                    "final_video",
                    "",
                )
                or ""
            ).strip()

            if final_video:
                final_path = Path(
                    final_video
                ).resolve()

                if (
                    final_path.is_file()
                    and final_path.stat().st_size > 0
                ):
                    raise RuntimeError(
                        "Production is already completed. "
                        "Start a new production instead of "
                        "rendering the completed session: "
                        f"{production_id}"
                    )


        completed_shots = {
            str(shot_id): dict(
                record
            )
            for shot_id, record
            in (
                (checkpoint or {}).get(
                    "completed_shots",
                    {},
                )
                or {}
            ).items()
            if isinstance(
                record,
                dict,
            )
        }

        # Backward-compatible migration from checkpoints that only have IDs.
        legacy_ids = {
            str(value).strip()
            for value in (
                (checkpoint or {}).get(
                    "completed_shot_ids",
                    [],
                )
                or []
            )
            if str(value).strip()
        }

        for shot_id in legacy_ids:
            completed_shots.setdefault(
                shot_id,
                {},
            )

        all_planned_shot_ids = {
            str(
                shot.get(
                    "shot_id",
                    "",
                )
                or ""
            ).strip()
            for shot in shots
            if str(
                shot.get(
                    "shot_id",
                    "",
                )
                or ""
            ).strip()
        }

        completed_shots = {
            shot_id: record
            for shot_id, record
            in completed_shots.items()
            if shot_id in all_planned_shot_ids
        }

        # Establish the durable render state before workers start.
        self._update_render_checkpoint(
            production_id,
            status="rendering",
            stage="rendering",
            current_scene_id=str(
                (checkpoint or {}).get(
                    "current_scene_id",
                    "",
                )
                or ""
            ),
            completed_shot_ids=list(
                completed_shots.keys()
            ),
        )

        scenes: dict[
            str,
            list[dict],
        ] = {}

        for shot in shots:

            scene_id = str(
                shot.get(
                    "scene_id",
                    "",
                )
                or ""
            ).strip()

            if not scene_id:
                raise RuntimeError(
                    "Shot is missing scene_id."
                )

            scenes.setdefault(
                scene_id,
                []
            ).append(
                shot
            )

        character_map = (
            self._character_map(
                production_plan
            )
        )

        scene_jobs = list(
            scenes.items()
        )

        try:
            # Hard handoff: release any remotely resident ComfyUI models and
            # clear local CUDA allocator state before concurrent H3 workers start.
            H3Runtime.vram_handoff(self.clients, unload_models=True)

            batches = self._scene_batches(scene_jobs)
            self._execute_scene_batches(
                batches,
                profile=profile,
                character_map=character_map,
                upscale_enabled=upscale_enabled,
                production_id=production_id,
                completed_shots=completed_shots,
            )

            # Re-read the checkpoint after all workers finish so the durable
            # merged state, rather than one worker's local dictionary, is
            # authoritative.
            final_checkpoint = (
                self._load_render_checkpoint(
                    production_id
                )
            )

            completed_shots = (
                self._completed_shot_records(
                    final_checkpoint
                )
            )

            # Every planned shot must have a durable record and a real file.
            videos = []

            for shot in self._sort_shots(
                shots
            ):

                shot_id = str(
                    shot.get(
                        "shot_id",
                        "",
                    )
                    or ""
                ).strip()

                record = (
                    completed_shots.get(
                        shot_id
                    )
                )

                if not isinstance(
                    record,
                    dict,
                ):
                    raise RuntimeError(
                        "Missing completed render record for shot: "
                        + shot_id
                    )

                output = str(
                    record.get(
                        "output",
                        "",
                    )
                    or ""
                ).strip()

                if not output:
                    raise RuntimeError(
                        "Completed render record has no output path for shot: "
                        + shot_id
                    )

                output_path = (
                    self._existing_shot_output(
                        Path(
                            output
                        )
                    )
                )

                if output_path is None:
                    raise RuntimeError(
                        "Completed render record points to a missing/invalid "
                        f"output for shot {shot_id}: {output}"
                    )

                videos.append(
                    output_path
                )

            if len(videos) != len(shots):
                raise RuntimeError(
                    "Rendered output count does not match "
                    f"planned shot count: {len(videos)} != {len(shots)}"
                )

            # Surface all durable render state back into the in-memory production plan
            # before the final manifest is generated. Identity/topology remain immutable.
            for planned in production_plan.get("shots", []) or []:
                sid = str(planned.get("shot_id", "") or "").strip()
                record = completed_shots.get(sid, {})
                if isinstance(record, dict):
                    for key in (
                        "gpu_id",
                        *ProductionCheckpoint.SHOT_RUNTIME_FIELDS,
                    ):
                        if key in record:
                            value = record[key]
                            if isinstance(value, dict):
                                planned[key] = dict(value)
                            elif isinstance(value, list):
                                planned[key] = list(value)
                            else:
                                planned[key] = value

            diagnostics_path = self.project_root / "data" / "production" / production_id / "runtime_diagnostics.json"
            production_plan["runtime_diagnostics"] = self.runtime_diagnostics.write(diagnostics_path)

            assembly_dir = (
                self.project_root
                / "data"
                / "production"
                / production_id
                / "final"
            )

            assembly_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            assembler = AssemblyManager(
                assembly_dir
            )

            final_video = (
                assembler.assemble(
                    videos,
                    final_name="final.mp4",
                    transitions=[str(shot.get("transition_in", "") or "") for shot in self._sort_shots(shots)],
                    width=int(
                        production_plan.get(
                            "delivery_width",
                            DELIVERY_WIDTH,
                        )
                    ),
                    height=int(
                        production_plan.get(
                            "delivery_height",
                            DELIVERY_HEIGHT,
                        )
                    ),
                    fps=int(
                        production_plan.get(
                            "delivery_fps",
                            DELIVERY_FPS,
                        )
                    ),
                )
            )

            print("[ASSEMBLY] levelling shot audio and normalising the film", flush=True)
            soundtrack = (production_plan.get("user_references") or {}).get("music") or {}
            final_video = assembler.finish_audio(
                final_video,
                videos,
                [music_for_shot(production_plan, shot) for shot in self._sort_shots(shots)],
                soundtrack.get("volume", 0.35),
            )

            final_video = Path(
                final_video
            ).resolve()

            if (
                not final_video.is_file()
                or final_video.stat().st_size <= 0
            ):
                raise RuntimeError(
                    "Final video assembly produced no valid file."
                )

            expected_duration = float(
                ((production_plan.get("timeline", {}) or {}).get("total_duration_seconds", 0.0))
                or 0.0
            )
            if expected_duration > 0.0:
                delivered_fps = int(production_plan.get("delivery_fps", DELIVERY_FPS))
                actual_duration = FFProbeMediaDurationProvider().duration_seconds(
                    final_video, stream_selector="v:0"
                )
                tolerance = max(0.10, 2.0 / max(delivered_fps, 1))
                if abs(actual_duration - expected_duration) > tolerance:
                    raise RuntimeError(
                        "Final video duration is inconsistent with the canonical timeline: "
                        f"expected={expected_duration:.3f}s actual={actual_duration:.3f}s "
                        f"tolerance={tolerance:.3f}s."
                    )

            production_plan["final_video"] = str(final_video)
            production_plan["shot_outputs"] = [str(path) for path in videos]
            final_manifest = self.production_manifest.write(
                production_plan,
                self.project_root / "data" / "production" / production_id / "production_manifest.json",
                require_context_ir_results=True,
            )
            if final_manifest.get("plan_sha256") != self._active_plan_sha256:
                raise RuntimeError(
                    "Final production manifest plan fingerprint drifted from the render plan: "
                    f"manifest={final_manifest.get('plan_sha256')} active={self._active_plan_sha256}"
                )
            # The manifest and diagnostics have their own files; keep them out of the saved plan.
            production_plan.pop("runtime_diagnostics", None)
            production_plan.pop("production_manifest", None)

            self._update_render_checkpoint(
                production_id,
                status="completed",
                stage="render_complete",
                current_scene_id="",
                completed_shot_ids=sorted(
                    all_planned_shot_ids
                ),
                final_video=str(
                    final_video
                ),
                shot_outputs=[
                    str(path)
                    for path in videos
                ],
            )

            return {
                "production_id": production_id,
                "shot_outputs": videos,
                "final_video": final_video,
                "profile": profile,
                "upscale_enabled": upscale_enabled,
            }

        except Exception as exc:

            try:
                checkpoint_now = (
                    self._load_render_checkpoint(
                        production_id
                    )
                )

                persisted = (
                    self._completed_shot_records(
                        checkpoint_now
                    )
                )

                self._update_render_checkpoint(
                    production_id,
                    status="failed",
                    stage="rendering",
                    current_scene_id=str(
                        (checkpoint_now or {}).get(
                            "current_scene_id",
                            "",
                        )
                        or ""
                    ),
                    completed_shot_ids=list(
                        persisted.keys()
                    ),
                    error=str(
                        exc
                    ),
                )

            except Exception as checkpoint_error:

                print(
                    "[CHECKPOINT] render failure update failed:",
                    str(
                        checkpoint_error
                    ),
                    flush=True,
                )

            raise

    UPSCALE_WIDTH_1080 = 1920
    UPSCALE_HEIGHT_1080 = 1088

    def upscale_production(self, production_plan: dict[str, Any], output_path: Path) -> Path:
        """Upscale every finished shot and rebuild the film at 1080p with its final sound.

        Shots already upscaled by an earlier, interrupted attempt are kept.
        """
        production_id = self._resolve_production_id(production_plan)
        self._prepare_production_paths(production_id)
        checkpoint = self._load_render_checkpoint(production_id) or {}
        film = Path(str(checkpoint.get("final_video", "") or ""))
        if str(checkpoint.get("status", "")) != "completed" or not film.is_file():
            raise RuntimeError("Upscaling needs a finished render.")
        records = self._completed_shot_records(checkpoint)
        shots = self._sort_shots([dict(item) for item in production_plan.get("shots", []) or []])
        folder = self.project_root / "data" / "production" / production_id / "upscaled"
        ffprobe = FFProbeMediaDurationProvider()
        jobs = []
        for shot in shots:
            shot_id = str(shot.get("shot_id", ""))
            source = Path(str((records.get(shot_id) or {}).get("output", "") or ""))
            if not source.is_file():
                raise RuntimeError(f"The rendered file for {shot_id} is missing; it cannot be upscaled.")
            jobs.append((shot, source, folder / f"{shot_id}.mp4"))

        H3Runtime.vram_handoff(self.clients, unload_models=True)
        gpu_ids = sorted(self.clients)

        def work(position: int) -> None:
            executor = self._executor(gpu_ids[position], "upscale", turbo=False, upscale=False)
            for shot, source, target in jobs[position::len(gpu_ids)]:
                if target.is_file() and target.stat().st_size > 0 and target.stat().st_mtime >= source.stat().st_mtime:
                    continue
                shot_id = str(shot.get("shot_id", ""))
                captured = self.project_root / "data" / "production" / production_id / "context_ir" / f"{self._safe_name(shot_id)}.json"
                prompt = str(shot.get("visual_prompt", ""))
                if captured.is_file():
                    prompt = str(json.loads(captured.read_text(encoding="utf-8")).get("context_ir_input") or prompt)
                seconds = ffprobe.duration_seconds(source, stream_selector="v:0")
                frames = round(float(seconds) * int(production_plan.get("delivery_fps", DELIVERY_FPS)))
                print(f"[UPSCALE] {shot_id} on GPU {gpu_ids[position]}", flush=True)
                executor.upscale_video(
                    shot=shot, source=source, destination=target, prompt=prompt,
                    width=self.UPSCALE_WIDTH_1080, height=self.UPSCALE_HEIGHT_1080,
                    frames=17 * max(0, round((frames - 5) / 17)) + 5,
                )

        with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
            list(pool.map(work, range(len(gpu_ids))))

        assembler = AssemblyManager(folder / "film")
        silent = assembler.assemble(
            [target for _, _, target in jobs], final_name="upscaled.mp4",
            width=1920, height=1080, fps=int(production_plan.get("delivery_fps", DELIVERY_FPS)),
            transitions=[str(shot.get("transition_in", "") or "") for shot, _, _ in jobs],
        )
        # The finished film's sound is already levelled and mixed, so it is carried over unchanged.
        return assembler.replace_audio(silent, film, output_path)

    def _completed_shot_records(
        self,
        checkpoint: dict | None,
    ) -> dict[str, dict]:
        records = (
            (checkpoint or {}).get(
                "completed_shots",
                {},
            )
            or {}
        )

        if isinstance(
            records,
            dict,
        ):
            return {
                str(shot_id): dict(
                    record
                )
                for shot_id, record
                in records.items()
                if isinstance(
                    record,
                    dict,
                )
            }

        # Legacy checkpoints can still provide completed_shot_ids, but without
        # output paths those records are not enough for safe cross-GPU resume.
        return {}

