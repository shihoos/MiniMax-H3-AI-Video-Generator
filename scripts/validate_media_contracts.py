from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.retake_manager import RetakeManager
from execution.retake_executor import RetakeExecutor


def run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120.0)
    if result.returncode != 0:
        raise RuntimeError("Command failed:\n" + " ".join(command) + "\n" + result.stderr[-4000:])


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-4000:])
    return json.loads(result.stdout)


def main() -> None:
    assert RetakeExecutor.__name__ == "RetakeExecutor"
    with tempfile.TemporaryDirectory(prefix="h3-media-contract-") as tmp:
        root = Path(tmp)
        base = root / "base.mp4"
        retake = root / "retake.mp4"
        out = root / "out.mp4"

        run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000",
            "-t", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "32000", "-ac", "2", "-shortest", str(base),
        ])
        run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=44100",
            "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "1", "-shortest", str(retake),
        ])

        RetakeManager(root).stitch(
            base,
            retake,
            out,
            start_seconds=1.0,
            end_seconds=5.0,
            preserve_audio=True,
        )

        base_probe = probe(base)
        out_probe = probe(out)
        base_video = next(s for s in base_probe["streams"] if s["codec_type"] == "video")
        out_video = next(s for s in out_probe["streams"] if s["codec_type"] == "video")
        out_audio = next((s for s in out_probe["streams"] if s["codec_type"] == "audio"), None)

        assert abs(float(out_video["duration"]) - float(base_video["duration"])) <= 1 / 24 + 0.01
        assert out_audio is not None
        assert out_audio.get("sample_rate") == "32000"
        assert int(out_audio.get("channels") or 0) == 2

        out_segmented = root / "out_segmented.mp4"
        RetakeManager(root).stitch(
            base, retake, out_segmented,
            start_seconds=1.0, end_seconds=5.0, preserve_audio=False,
        )
        segmented_probe = probe(out_segmented)
        segmented_video = next(s for s in segmented_probe["streams"] if s["codec_type"] == "video")
        segmented_audio = next((s for s in segmented_probe["streams"] if s["codec_type"] == "audio"), None)
        assert abs(float(segmented_video["duration"]) - float(base_video["duration"])) <= 1 / 24 + 0.01
        assert segmented_audio is not None
        assert segmented_audio.get("sample_rate") == "32000"
        assert int(segmented_audio.get("channels") or 0) == 2
        assert abs(float(segmented_audio.get("duration") or 0.0) - float(base_video["duration"])) <= 0.10

        # Stitch fallback must normalize a short replacement even when its
        # resolution/fps differs from the base shot.
        retake_small = root / "retake_small.mp4"
        out_small = root / "out_small.mp4"
        run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=44100",
            "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "1", "-shortest", str(retake_small),
        ])
        RetakeManager(root).stitch(
            base, retake_small, out_small,
            start_seconds=1.0, end_seconds=5.0,
            preserve_audio=True,
        )
        raw_frame = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", "2.0", "-i", str(out_small),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
            check=True,
            timeout=60.0,
        ).stdout
        assert len(raw_frame) == 320 * 180 * 3, (
            "Short retake fallback did not normalize the replacement to base resolution."
        )

        # Media validation must fail closed on unreadable or missing media.
        broken = root / "broken.mp4"
        broken.write_bytes(b"not a video")
        from pipeline.dialogue_duration import FFProbeMediaDurationProvider
        provider = FFProbeMediaDurationProvider()
        try:
            provider.validate_video_audio_sync(broken)
        except RuntimeError:
            pass
        else:
            raise AssertionError("validate_video_audio_sync accepted an unreadable video.")
        try:
            provider.validate_video_audio_sync(root / "missing.mp4")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("validate_video_audio_sync accepted a missing path.")

        from execution.production_runner import ProductionRunner
        assert ProductionRunner._valid_resumed_output(out, {}) is True, (
            "valid completed media was rejected by resume validation."
        )
        assert ProductionRunner._valid_resumed_output(broken, {}) is False, (
            "unreadable completed media must not be reused on resume."
        )

        # A failed retake must persist its failure state on the request record.
        class FailingShotExecutor:
            @staticmethod
            def execute_shot(**kwargs):
                raise RuntimeError("simulated retake failure")

        failed_shot = {
            "shot_id": "shot_retake_failure_test",
            "scene_id": "scene_001",
            "duration_seconds": 5.0,
            "h3_context_ir": {},
        }
        failure_production_id = f"failure_check_{os.getpid()}"
        try:
            RetakeExecutor(root).execute(
                production_id=failure_production_id,
                scene_id="scene_001",
                shot=failed_shot,
                base_video=base,
                start_seconds=1.0,
                end_seconds=5.0,
                shot_executor=FailingShotExecutor(),
                workflow_mode="ref2va",
                upscale=False,
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("RetakeExecutor did not propagate the simulated failure.")
        requests = list((root / "data" / "production" / failure_production_id / "retakes").glob("*.json"))
        assert len(requests) == 1, "RetakeExecutor did not persist its request record."
        request_payload = json.loads(requests[0].read_text(encoding="utf-8"))
        assert request_payload.get("status") == "failed", request_payload
        assert "simulated retake failure" in str(request_payload.get("error", "")), request_payload
        shutil.rmtree(
            Path(__file__).resolve().parents[1] / "data" / "production" / failure_production_id,
            ignore_errors=True,
        )

        # Reference validation must reject excess/empty media instead of truncating.
        from pipeline.reference_manager import ReferenceManager
        from schemas.character import Character
        ref_root = root / "reference_validation"
        for sub in ("characters", "references/alice/images", "audio", "videos"):
            (ref_root / "assets" / sub).mkdir(parents=True, exist_ok=True)
        for index in range(10):
            (ref_root / "assets" / "references" / "alice" / "images" / f"img_{index}.png").write_bytes(b"x")
        manager = ReferenceManager(ref_root)
        alice = Character(
            character_id="char_alice",
            name="alice",
            role="protagonist",
            description="test",
            personality="test",
        )
        alice.reference_paths = manager.resolve_character("alice")["reference_paths"]
        assert len(alice.reference_paths) == 10, "ReferenceManager silently truncated discovered images."
        try:
            manager.validate([alice])
        except RuntimeError as exc:
            assert "too many images" in str(exc), str(exc)
        else:
            raise AssertionError("ReferenceManager accepted more than MAX_IMAGES references.")
        empty_file = ref_root / "assets" / "characters" / "bob.png"
        empty_file.write_bytes(b"")
        bob = Character(
            character_id="char_bob",
            name="bob",
            role="support",
            description="test",
            personality="test",
        )
        bob.reference_paths = manager.resolve_character("bob")["reference_paths"]
        try:
            manager.validate([bob])
        except RuntimeError as exc:
            assert "empty media" in str(exc), str(exc)
        else:
            raise AssertionError("ReferenceManager accepted an empty reference file.")

    print("PASS media/retake contracts")


if __name__ == "__main__":
    main()
