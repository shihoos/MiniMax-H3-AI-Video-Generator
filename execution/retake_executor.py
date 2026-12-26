from __future__ import annotations

from pathlib import Path
from copy import deepcopy
from typing import Any

from planner.config import H3_FRAMES_PER_SHOT
from pipeline.context_ir import H3ContextIRCompiler
from pipeline.dialogue_duration import FFProbeMediaDurationProvider
from pipeline.h3_scene_continuity import H3SceneContinuity
from pipeline.retake_manager import RetakeManager
from pipeline.seed_lineage import semantic_content_digest, stable_seed


class RetakeExecutor:
    """Execute a bounded selective retake using the current H3 Ref2VA production path.

    H3's official FL2VA task is the ideal primitive for a boundary-anchored retake,
    but this repository deliberately has an exact Ref2VA production inventory. Until
    an FL2VA checkpoint/workflow is explicitly added to that inventory, this executor
    uses two extracted boundary frames as highest-priority Ref2VA references and then
    stitches the replacement back into the existing shot.
    """

    MIN_SECONDS = 4.0
    MAX_SECONDS = 15.0

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()
        self.retake_manager = RetakeManager(self.project_root)
        self.probe = FFProbeMediaDurationProvider()

    @staticmethod
    def _normalize_range(base_duration: float, start: float, end: float) -> tuple[float, float]:
        start = max(0.0, min(float(start), base_duration))
        end = max(start, min(float(end), base_duration))
        requested = end - start
        if requested >= RetakeExecutor.MIN_SECONDS:
            return start, min(end, start + RetakeExecutor.MAX_SECONDS)
        # H3 requires at least 4 seconds. Expand around the requested center while
        # staying within the existing shot. This guarantees a legal replacement.
        center = (start + end) / 2.0
        half = RetakeExecutor.MIN_SECONDS / 2.0
        expanded_start = max(0.0, center - half)
        expanded_end = min(base_duration, expanded_start + RetakeExecutor.MIN_SECONDS)
        if expanded_end - expanded_start < RetakeExecutor.MIN_SECONDS:
            expanded_start = max(0.0, base_duration - RetakeExecutor.MIN_SECONDS)
            expanded_end = base_duration
        return expanded_start, expanded_end

    def execute(
        self,
        *,
        production_id: str,
        scene_id: str,
        shot: dict[str, Any],
        base_video: Path,
        start_seconds: float,
        end_seconds: float,
        shot_executor,
        workflow_mode: str,
        upscale: bool,
        production_plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        base_video = Path(base_video).resolve()
        if not base_video.is_file():
            raise FileNotFoundError(base_video)
        base_duration = self.probe.duration_seconds(base_video, stream_selector="v:0")
        start, end = self._normalize_range(base_duration, start_seconds, end_seconds)
        # H3 cannot render a clip shorter than its configured frame count, so widen a
        # shorter selection to that length instead of rendering it and discarding it.
        shortest = H3_FRAMES_PER_SHOT / 24.0
        if end - start < shortest and base_duration >= shortest - 0.1:
            start = max(0.0, min(start, base_duration - shortest))
            end = min(base_duration, start + shortest)
        duration = end - start
        if not (self.MIN_SECONDS <= duration <= self.MAX_SECONDS):
            raise RuntimeError(f"Retake range is outside H3 limits after normalization: {duration:.3f}s")

        request_path = self.retake_manager.request(
            production_id,
            str(shot["shot_id"]),
            start_seconds=start,
            end_seconds=end,
            reason=str(shot.get("retake_reason", "Automatic quality-gate retake") or "Automatic quality-gate retake"),
            preserve_audio=True,
        )

        try:
            # Retake boundary frames belong to the production-scoped continuity
            # directory, never the shared global one.
            continuity = H3SceneContinuity(self.project_root, production_id=production_id)
            first_frame = continuity.extract_frame_at(
                base_video, start, scene_id=scene_id, shot_id=str(shot["shot_id"]), label="retake_start"
            )
            end_frame_time = min(max(0.0, end), max(0.0, base_duration - 1.0 / 24.0))
            last_frame = continuity.extract_frame_at(
                base_video, end_frame_time, scene_id=scene_id, shot_id=str(shot["shot_id"]), label="retake_end"
            )

            replacement = dict(shot)
            original_refs = list(replacement.get("reference_images", []) or [])
            original_roles = [dict(x) for x in (replacement.get("reference_roles", []) or []) if isinstance(x, dict)]
            original_role_map = {str(x.get("path", "")): x for x in original_roles if str(x.get("path", "")).strip()}
            boundary_items = [
                (
                    str(first_frame),
                    {
                        "path": str(first_frame),
                        "media_type": "picture",
                        "role": "retake_start_frame",
                        "relationship": "fully_preserved",
                        "priority": 200,
                        "label": "Exact base-shot frame at the retake start; preserve the visual state entering the replacement.",
                    },
                ),
                (
                    str(last_frame),
                    {
                        "path": str(last_frame),
                        "media_type": "picture",
                        "role": "retake_end_frame",
                        "relationship": "fully_preserved",
                        "priority": 199,
                        "label": "Exact base-shot frame at the retake end; preserve the visual state leaving the replacement.",
                    },
                ),
            ]
            remaining = []
            for path in original_refs:
                p = str(path)
                if p in {str(first_frame), str(last_frame)}:
                    continue
                remaining.append((p, dict(original_role_map.get(p, {"path": p, "role": "visual_reference", "priority": 50}))))
            ordered = boundary_items + remaining
            # Respect the H3 total reference budget (images + videos + audio
            # <= 12), not only the 9-image cap, while protecting the two
            # boundary frames at the front of the list.
            video_count = len(list(replacement.get("reference_videos", []) or []))
            audio_paths = list(replacement.get("reference_audio_paths", []) or [])
            audio_count = len(audio_paths) if audio_paths else (1 if replacement.get("reference_audio") else 0)
            image_limit = max(1, min(9, 12 - video_count - audio_count))
            ordered = ordered[:image_limit]
            replacement["reference_images"] = [p for p, _ in ordered]
            replacement["reference_roles"] = [r for _, r in ordered]
            replacement["reference_bindings"] = [
                f"<Picture {i}> = {r.get('label', r.get('role', 'visual reference'))}"
                for i, (_, r) in enumerate(ordered, start=1)
            ]
            base_prompt = str(replacement.get("visual_prompt", replacement.get("action", "")) or "").strip()
            replacement["context_ir_instruction"] = (
                "Selective retake: Picture 1 is the exact frame at the start boundary and Picture 2 is "
                "the exact frame at the end boundary. Recreate only the requested action inside this range "
                "while preserving character identity, wardrobe, environment, lighting, camera continuity, "
                "and all non-target story state. Do not invent a new scene. "
                + base_prompt
            ).strip()
            replacement["duration_seconds"] = duration
            replacement["shot_id"] = f"{shot['shot_id']}__retake"
            replacement["retake_source_shot_id"] = str(shot["shot_id"])
            replacement["retake_start_seconds"] = start
            replacement["retake_end_seconds"] = end
            replacement["retake_request_path"] = str(request_path)
            # A retake is a fresh render target: derive its lineage from the
            # requested range instead of inheriting the original shot's immutable uid.
            replacement.pop("shot_uid", None)
            replacement["seed"] = stable_seed(
                f"{production_id}:retake:{start:.3f}:{end:.3f}",
                replacement,
            )
            replacement["semantic_content_digest"] = semantic_content_digest(replacement)
            context_plan = dict(production_plan or {})
            context_plan["production_id"] = production_id
            context_plan["story"] = str(context_plan.get("story") or shot.get("story", "") or "")
            replacement_context_ir = H3ContextIRCompiler().compile(
                context_plan,
                replacement,
            )
            replacement["h3_context_ir"] = replacement_context_ir
            H3ContextIRCompiler.persist_capture(replacement_context_ir)
            replacement["h3_effective_prompt"] = H3ContextIRCompiler.input_prompt(
                replacement_context_ir
            )

            out_dir = self.project_root / "data" / "production" / str(production_id) / "retakes" / str(shot["shot_id"])
            out_dir.mkdir(parents=True, exist_ok=True)
            replacement_video = shot_executor.execute_shot(
                shot=replacement,
                workflow_mode=workflow_mode,
                output_dir=out_dir,
                upscale=upscale,
                context_ir=replacement_context_ir,
            )
            replacement_video = Path(replacement_video).resolve()
            replacement_media = self.probe.validate_video_audio_sync(
                replacement_video,
                tolerance_seconds=0.45,
            )
            retake_duration = float(replacement_media.get("video_duration_seconds") or 0.0)
            if abs(retake_duration - duration) > 0.45:
                raise RuntimeError(
                    f"Retake duration mismatch: requested {duration:.3f}s, generated {retake_duration:.3f}s."
                )
            if (
                replacement_media.get("audio_stream_present")
                and replacement_media.get("within_tolerance") is False
            ):
                raise RuntimeError(
                    "Retake replacement media has an A/V duration mismatch: "
                    f"video={replacement_media.get('video_duration_seconds')}s "
                    f"audio={replacement_media.get('audio_duration_seconds')}s."
                )

            stitched = out_dir / f"{shot['shot_id']}__replaced.mp4"
            self.retake_manager.stitch(
                base_video,
                replacement_video,
                stitched,
                start_seconds=start,
                end_seconds=end,
                preserve_audio=True,
            )
            self.retake_manager.mark_completed(request_path, stitched, replacement_video)
            # Every value returned here is persisted in the production
            # checkpoint (json.dumps), so filesystem paths must be strings.
            return {
                "output": str(stitched.resolve()),
                "replacement_video": str(replacement_video),
                "context_ir": deepcopy(replacement_context_ir),
                "context_ir_provenance": dict(
                    replacement_context_ir.get("context_ir_provenance", {}) or {}
                ),
                "h3_effective_prompt": str(replacement.get("h3_effective_prompt", "") or ""),
                "start_seconds": start,
                "end_seconds": end,
                "request_path": str(request_path),
            }
        except Exception as exc:
            try:
                self.retake_manager.mark_failed(
                    request_path,
                    f"{type(exc).__name__}: {exc}",
                )
            except Exception:
                pass
            raise
