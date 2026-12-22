from __future__ import annotations

from execution.media_process import run_media_command
from pathlib import Path

from pipeline.identity_anchor_store import (
    IdentityAnchorStore,
)


class H3SceneContinuity:

    def __init__(
        self,
        project_root: Path,
        production_id: str | None = None,
    ):

        self.project_root = Path(
            project_root
        ).resolve()

        base = (
            self.project_root
            / "data"
            / "production"
            / "continuity"
        )

        self.production_id = (
            self._safe(production_id)
            if production_id
            else None
        )

        self.root = (
            base / self.production_id
            if self.production_id
            else base
        )

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.identity_store = (
            IdentityAnchorStore(
                self.project_root,
                production_id=self.production_id,
            )
        )

    @staticmethod
    def _safe(
        value: str | None,
    ) -> str:

        text = str(
            value or ""
        ).strip()

        return "".join(
            char
            if (
                char.isalnum()
                or char in "._-"
            )
            else "_"
            for char in text
        )

    def extract_last_frame(
        self,
        video_path: Path,
        scene_id: str,
        shot_id: str,
    ) -> Path:

        video_path = Path(
            video_path
        ).resolve()

        if not video_path.is_file():
            raise FileNotFoundError(
                video_path
            )

        safe_scene = self._safe(
            scene_id
        )

        safe_shot = self._safe(
            shot_id
        )

        destination = (
            self.root
            / safe_scene
            / f"{safe_shot}_last_frame.png"
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Reuse an existing valid extraction for the same unchanged video
        # instead of decoding it twice (post-render QA anchor + next-shot relay).
        try:
            if (
                destination.is_file()
                and destination.stat().st_size > 0
                and destination.stat().st_mtime_ns >= video_path.stat().st_mtime_ns
            ):
                return destination
        except OSError:
            pass

        duration = None
        try:
            from pipeline.dialogue_duration import FFProbeMediaDurationProvider
            duration = FFProbeMediaDurationProvider().duration_seconds(
                video_path,
                stream_selector="v:0",
            )
        except Exception:
            duration = None

        if duration and duration > 0:
            # Output seeking decodes accurately to the final frame instead of
            # snapping to the preceding keyframe as input `-sseof` can do.
            timestamp = max(0.0, float(duration) - 1.0 / 24.0)
            command = [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-ss",
                f"{timestamp:.6f}",
                "-frames:v",
                "1",
                "-update",
                "1",
                str(destination),
            ]
        else:
            command = [
                "ffmpeg",
                "-y",
                "-sseof",
                "-0.05",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-update",
                "1",
                str(destination),
            ]

        from execution.media_process import MediaProcessTimeoutError
        try:
            result = run_media_command(
                command[0], command[1:], timeout=60.0, check=False, log_label="ffmpeg",
            )
        except MediaProcessTimeoutError as exc:
            raise RuntimeError(
                f"Timed out while extracting the last frame from {video_path}."
            ) from exc

        if result.returncode != 0:
            raise RuntimeError(
                "Unable to extract H3 last frame:\n"
                + result.stderr[-5000:]
            )

        if (
            not destination.is_file()
            or destination.stat().st_size <= 0
        ):
            raise RuntimeError(
                f"Last frame was not created correctly: "
                f"{destination}"
            )

        return destination

    def extract_frame_at(
        self,
        video_path: Path,
        seconds: float,
        *,
        scene_id: str,
        shot_id: str,
        label: str,
    ) -> Path:
        video_path = Path(video_path).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        seconds = max(0.0, float(seconds))
        safe_scene = self._safe(scene_id)
        safe_shot = self._safe(shot_id)
        safe_label = self._safe(label)
        destination = self.root / safe_scene / f"{safe_shot}_{safe_label}_frame.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Output seeking: decode from the input and seek after -i so the
        # requested timestamp is selected from decoded frames instead of
        # snapping to the nearest preceding keyframe. This is important for
        # exact boundary continuity references.
        command = [
            "ffmpeg", "-y", "-i", str(video_path), "-ss", f"{seconds:.6f}",
            "-frames:v", "1", "-update", "1", str(destination),
        ]
        from execution.media_process import MediaProcessTimeoutError
        try:
            result = run_media_command(command[0], command[1:], timeout=30.0, check=False, log_label="ffmpeg")
        except MediaProcessTimeoutError as exc:
            raise RuntimeError(f"Timed out while extracting frame at {seconds:.3f}s from {video_path}.") from exc
        if result.returncode != 0 or not destination.is_file() or destination.stat().st_size <= 0:
            raise RuntimeError("Unable to extract requested frame:\n" + result.stderr[-5000:])
        return destination

    def prepare_next_shot(
        self,
        video_path: Path,
        scene_id: str,
        shot_id: str,
    ) -> Path:

        return self.extract_last_frame(
            video_path=video_path,
            scene_id=scene_id,
            shot_id=shot_id,
        )

