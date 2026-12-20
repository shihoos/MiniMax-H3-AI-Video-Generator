"""Single Python wrapper for FFmpeg/FFprobe subprocess execution.

All media commands pass an argument list (never shell text), use explicit
timeouts, validate return codes, capture stderr, and parse FFprobe JSON in one
place.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

LOGGER = logging.getLogger(__name__)


class MediaProcessError(RuntimeError):
    """A media subprocess failed or returned invalid output."""


class MediaProcessTimeoutError(MediaProcessError):
    """A media subprocess exceeded its configured timeout."""


@dataclass(frozen=True)
class MediaCommandResult:
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


def _command_list(executable: str, args: Sequence[object]) -> list[str]:
    if not isinstance(executable, str) or not executable.strip():
        raise ValueError("media executable must be a non-empty string")
    if isinstance(args, (str, bytes)):
        raise TypeError("media arguments must be a list, not shell text")
    return [executable, *(str(item) for item in args)]


def run_media_command(
    executable: str,
    args: Sequence[object],
    *,
    timeout: float = 120.0,
    check: bool = True,
    log_label: str | None = None,
) -> MediaCommandResult:
    """Run one media command without a shell and return captured output."""
    command = _command_list(executable, args)
    label = log_label or Path(executable).name
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            timeout=float(timeout),
            shell=False,
        )
    except FileNotFoundError as exc:
        raise MediaProcessError(f"{label} executable was not found: {executable}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessTimeoutError(
            f"{label} timed out after {float(timeout):.1f}s: {' '.join(command[:6])}"
        ) from exc
    result = MediaCommandResult(
        command=tuple(command),
        returncode=int(completed.returncode),
        stdout=str(completed.stdout or ""),
        stderr=str(completed.stderr or ""),
    )
    if check and result.returncode != 0:
        detail = result.stderr.strip()[-4000:] or result.stdout.strip()[-1000:]
        LOGGER.error("[MEDIA] %s failed rc=%s command=%s", label, result.returncode, command[:8])
        raise MediaProcessError(
            f"{label} operation failed (rc={result.returncode}):\n{detail}"
        )
    return result


def ffmpeg_run(
    args: Sequence[object],
    *,
    timeout: float = 120.0,
    check: bool = True,
    ffmpeg_path: str | None = None,
    log_label: str = "ffmpeg",
) -> MediaCommandResult:
    executable = ffmpeg_path or shutil.which("ffmpeg") or "ffmpeg"
    return run_media_command(
        executable,
        ["-hide_banner", "-loglevel", "error", "-y", *[str(a) for a in args]],
        timeout=timeout,
        check=check,
        log_label=log_label,
    )


def ffprobe_json(
    path: str | Path,
    *,
    timeout: float = 30.0,
    ffprobe_path: str | None = None,
    extra_args: Sequence[object] = (),
) -> dict[str, Any]:
    executable = ffprobe_path or shutil.which("ffprobe") or "ffprobe"
    target = Path(path)
    if not target.is_file():
        raise MediaProcessError(f"media file does not exist: {target}")
    result = run_media_command(
        executable,
        [
            "-v", "error", "-show_streams", "-show_format", "-of", "json",
            *[str(item) for item in extra_args], str(target),
        ],
        timeout=timeout,
        check=True,
        log_label="ffprobe",
    )
    try:
        parsed = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaProcessError(f"Invalid ffprobe JSON output for {target}.") from exc
    if not isinstance(parsed, dict):
        raise MediaProcessError(f"Invalid ffprobe JSON output for {target}.")
    return parsed


def binary_version(executable: str, *, timeout: float = 10.0) -> str:
    resolved = shutil.which(executable) or executable
    result = run_media_command(resolved, ["-version"], timeout=timeout, check=True, log_label=executable)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[0] if lines else ""
