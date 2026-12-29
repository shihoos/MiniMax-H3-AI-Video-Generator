from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
from pathlib import Path
from typing import Iterable

from planner.config import (
    setting,
    DELIVERY_DEFAULT_FPS,
    DELIVERY_DEFAULT_HEIGHT,
    DELIVERY_DEFAULT_WIDTH,
    H3_ASSEMBLY_AUDIO_BITRATE,
    H3_ASSEMBLY_AUDIO_CODEC,
    H3_ASSEMBLY_CRF,
    H3_ASSEMBLY_PRESET,
    H3_ASSEMBLY_VIDEO_CODEC,
    STORAGE_KEEP_CONCAT_FILE,
)
from execution.media_process import MediaProcessTimeoutError, binary_version, ffprobe_json, run_media_command


class AssemblyManager:
    """Validate, concatenate and atomically publish the final video."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def check_ffmpeg() -> None:
        binary_version("ffmpeg", timeout=30.0)
        binary_version("ffprobe", timeout=30.0)

    @staticmethod
    def _validate_inputs(videos: Iterable[Path]) -> list[Path]:
        result: list[Path] = []
        for video in videos:
            path = Path(video).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.stat().st_size <= 0:
                raise RuntimeError(f"Video is empty: {path}")
            result.append(path)
        if not result:
            raise ValueError("No videos supplied.")
        return result

    @staticmethod
    def _probe(path: Path) -> dict:
        return ffprobe_json(path, timeout=60.0)

    @staticmethod
    def _stream_signature(probe: dict) -> tuple | None:
        video = next(
            (s for s in probe.get("streams", []) if s.get("codec_type") == "video"),
            None,
        )
        audio = next(
            (s for s in probe.get("streams", []) if s.get("codec_type") == "audio"),
            None,
        )
        if video is None:
            return None
        return (
            video.get("codec_name"),
            int(video.get("width") or 0),
            int(video.get("height") or 0),
            str(video.get("r_frame_rate") or ""),
            str(video.get("pix_fmt") or ""),
            video.get("profile"),
            audio.get("codec_name") if audio else None,
            audio.get("sample_rate") if audio else None,
            int(audio.get("channels") or 0) if audio else 0,
        )

    @classmethod
    def _can_stream_copy(
        cls,
        probes: list[dict],
        width: int,
        height: int,
        fps: int,
    ) -> bool:
        if not probes:
            return False
        signatures = [cls._stream_signature(p) for p in probes]
        if not signatures or any(sig is None for sig in signatures):
            return False
        if len(set(signatures)) != 1:
            return False
        video = next(
            s for s in probes[0].get("streams", [])
            if s.get("codec_type") == "video"
        )
        try:
            source_width = int(video.get("width") or 0)
            source_height = int(video.get("height") or 0)
            num, den = (str(video.get("r_frame_rate") or "0/1").split("/", 1))
            source_fps = float(num) / float(den) if float(den) else 0.0
        except Exception:
            return False
        return (
            source_width == int(width)
            and source_height == int(height)
            and abs(source_fps - float(fps)) < 0.01
        )

    @staticmethod
    def _has_audio(probe: dict) -> bool:
        return any(s.get("codec_type") == "audio" for s in probe.get("streams", []))

    @classmethod
    def _select_assembly_mode(
        cls,
        probes: list[dict],
        width: int,
        height: int,
        fps: int,
        *,
        force_transcode: bool,
    ) -> tuple[bool, str]:
        """Return (stream_copy, reason) for the final assembly command."""
        inputs_compatible = cls._can_stream_copy(probes, width, height, fps)
        if inputs_compatible and not force_transcode:
            return True, "inputs already match delivery codec/geometry/fps; preserving streams without re-encoding"
        if force_transcode:
            return False, "H3_FFMPEG_FORCE_TRANSCODE is enabled"
        return False, "inputs require geometry/fps/codec normalization"

    @staticmethod
    def _run_ffmpeg_command(command: list[str], *, timeout: float = 1800.0):
        try:
            return run_media_command(
                command[0],
                command[1:],
                timeout=timeout,
                check=False,
                log_label="ffmpeg",
            )
        except MediaProcessTimeoutError as exc:
            raise RuntimeError(
                f"FFmpeg assembly timed out after {int(timeout)} seconds."
            ) from exc

    @staticmethod
    def _write_concat_file(inputs: list[Path], output_dir: Path) -> Path:
        fd, name = tempfile.mkstemp(prefix="concat_", suffix=".txt", dir=output_dir)
        os.close(fd)
        path = Path(name)
        lines = []
        for item in inputs:
            lines.append(f"file '{str(item).replace(chr(39), chr(39)+chr(92)+chr(39)+chr(39))}'")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def assemble(
        self,
        videos: list[Path],
        final_name: str = "final_video.mp4",
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        *,
        video_preset: str | None = None,
        video_crf: int | None = None,
        video_codec: str | None = None,
        audio_codec: str | None = None,
        audio_bitrate: str | None = None,
        transitions: list[str] | None = None,
    ) -> Path:
        # runtime_versions.yaml is the production default authority. The
        # planner config module resolves deliberate environment overrides once,
        # while explicit per-call arguments still win for a controlled run.
        width = DELIVERY_DEFAULT_WIDTH if width is None else int(width)
        height = DELIVERY_DEFAULT_HEIGHT if height is None else int(height)
        fps = DELIVERY_DEFAULT_FPS if fps is None else int(fps)
        video_preset = str(video_preset or H3_ASSEMBLY_PRESET)
        try:
            video_crf = int(H3_ASSEMBLY_CRF if video_crf is None else video_crf)
            nvenc_cq = int(os.getenv("H3_FFMPEG_NVENC_CQ") or setting("assembly.nvenc_cq"))
        except (TypeError, ValueError) as exc:
            raise ValueError("FFmpeg CRF/CQ values must be integers.") from exc
        video_codec = str(video_codec or H3_ASSEMBLY_VIDEO_CODEC)
        audio_codec = str(audio_codec or H3_ASSEMBLY_AUDIO_CODEC)
        audio_bitrate = str(audio_bitrate or H3_ASSEMBLY_AUDIO_BITRATE)
        self.check_ffmpeg()
        inputs = self._validate_inputs(videos)

        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("Invalid final delivery parameters.")
        if not 0 <= int(video_crf) <= 51:
            raise ValueError("video_crf must be between 0 and 51.")
        if not 0 <= nvenc_cq <= 51:
            raise ValueError("H3_FFMPEG_NVENC_CQ must be between 0 and 51.")
        if not str(final_name).lower().endswith(".mp4"):
            raise ValueError("Final output must be an .mp4 file.")

        probes = []
        for path in inputs:
            probe = self._probe(path)
            streams = probe.get("streams", [])
            if not any(s.get("codec_type") == "video" for s in streams):
                raise RuntimeError(f"No video stream found in {path}")
            probes.append(probe)

        require_audio = os.getenv("H3_FFMPEG_REQUIRE_AUDIO", "1").strip().lower() in {"1", "true", "yes", "on"}
        if require_audio and any(not self._has_audio(probe) for probe in probes):
            missing = [str(path) for path, probe in zip(inputs, probes) if not self._has_audio(probe)]
            raise RuntimeError("H3 shot output is missing required audio:\n" + "\n".join(missing))

        destination = (self.output_dir / final_name).resolve()
        if destination.parent != self.output_dir:
            raise ValueError("final_name must not escape output_dir.")
        transitions = list(transitions or [""] * len(inputs))
        if len(transitions) != len(inputs):
            raise ValueError("One transition entry is required per shot.")
        with tempfile.TemporaryDirectory(prefix=".joins_", dir=self.output_dir) as work:
            joined = self._apply_transitions(inputs, probes, transitions, Path(work))
            if joined != inputs:
                # Re-encoded joins cannot be stream-copied beside the untouched shots.
                probes = [self._probe(path) for path in joined]
            return self._concatenate(
                joined, probes, destination, width, height, fps, video_preset, video_crf, nvenc_cq,
                video_codec, audio_codec, audio_bitrate, require_audio, joins=joined != inputs,
            )

    def _apply_transitions(self, inputs: list[Path], probes: list[dict], transitions: list[str],
                           work: Path) -> list[Path]:
        """Shot files with the requested dissolves and fades baked in, every shot keeping its length.

        A dissolve lays the previous shot's last frame over the start of the next one and fades it
        away. A fade dips through black: the previous shot fades out and the next one fades in.
        Nothing overlaps, so dialogue, music offsets and the film's length stay where they were.
        """
        from pipeline.dialogue_duration import FFProbeMediaDurationProvider
        length = FFProbeMediaDurationProvider().duration_seconds
        span = float(setting("assembly.transition_seconds"))
        kinds = [str(value or "").strip().lower() for value in transitions]
        result = list(inputs)
        for index, source in enumerate(inputs):
            fade_in = kinds[index] == "fade"
            dissolve = kinds[index] == "dissolve" and index > 0
            fade_out = index + 1 < len(inputs) and kinds[index + 1] == "fade"
            if not (fade_in or dissolve or fade_out):
                continue
            seconds = float(length(source, stream_selector="v:0"))
            step = min(span, seconds / 3)
            video, audio = [], []
            if fade_in:
                video.append(f"fade=t=in:st=0:d={step:.3f}")
                audio.append(f"afade=t=in:st=0:d={step:.3f}")
            if fade_out:
                video.append(f"fade=t=out:st={seconds - step:.3f}:d={step:.3f}")
                audio.append(f"afade=t=out:st={seconds - step:.3f}:d={step:.3f}")
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]
            picture = "[0:v:0]"
            graph = []
            if dissolve:
                still = work / f"tail_{index:03d}.png"
                self._checked_ffmpeg(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-sseof", "-1",
                     "-i", str(inputs[index - 1]), "-update", "1", "-an", str(still)],
                    still,
                )
                stream = next(s for s in probes[index]["streams"] if s.get("codec_type") == "video")
                size = f"{int(stream['width'])}:{int(stream['height'])}"
                command += ["-loop", "1", "-t", f"{step:.3f}", "-framerate",
                            str(stream.get("r_frame_rate") or "24"), "-i", str(still)]
                graph.append(f"[1:v]scale={size},format=yuva420p,fade=t=out:st=0:d={step:.3f}:alpha=1[tail]")
                graph.append("[0:v:0][tail]overlay=eof_action=pass:format=auto[mixed]")
                picture = "[mixed]"
            graph.append(f"{picture}{','.join([*video, 'format=yuv420p'])}[v]")
            target = work / f"join_{index:03d}.mp4"
            command += ["-filter_complex", ";".join(graph), "-map", "[v]", "-map", "0:a?"]
            command += ["-c:v", "libx264", "-preset", "medium", "-crf", "14"]
            command += ["-af", ",".join(audio), "-c:a", "aac", "-b:a", H3_ASSEMBLY_AUDIO_BITRATE] if audio else ["-c:a", "copy"]
            self._checked_ffmpeg([*command, str(target)], target)
            result[index] = target
        return result

    def _concatenate(self, inputs, probes, destination, width, height, fps, video_preset, video_crf,
                     nvenc_cq, video_codec, audio_codec, audio_bitrate, require_audio,
                     *, joins: bool) -> Path:
        concat_file = self._write_concat_file(inputs, self.output_dir)
        temp_output = self.output_dir / f".{destination.stem}.{os.getpid()}.tmp.mp4"
        force_transcode = joins or os.getenv("H3_FFMPEG_FORCE_TRANSCODE", "0").strip().lower() in {"1", "true", "yes", "on"}
        stream_copy, assembly_reason = self._select_assembly_mode(
            probes,
            width,
            height,
            fps,
            force_transcode=force_transcode,
        )
        if joins:
            assembly_reason = "dissolve/fade joins were re-encoded"
        print(
            f"[ASSEMBLY] mode={'stream-copy' if stream_copy else 'transcode'} reason={assembly_reason}",
            flush=True,
        )

        if stream_copy:
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_file),
                "-c", "copy",
                "-movflags", "+faststart",
                str(temp_output),
            ]
        else:
            vf = (
                f"fps={int(fps)},"
                f"scale={int(width)}:{int(height)}:force_original_aspect_ratio=increase,"
                f"crop={int(width)}:{int(height)}:"
                f"({int(width)}-iw)/2:({int(height)}-ih)/2,setsar=1"
            ).replace(" / ", "/")
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_file),
                "-vf", vf,
                "-c:v", video_codec,
                "-preset", video_preset,
            ]
            if video_codec.lower().endswith("_nvenc"):
                command += ["-cq", str(nvenc_cq), "-rc", "vbr"]
            else:
                command += ["-crf", str(int(video_crf))]
            command += [
                "-pix_fmt", "yuv420p",
                "-c:a", audio_codec,
                "-b:a", audio_bitrate,
                "-movflags", "+faststart",
                str(temp_output),
            ]

        try:
            result = self._run_ffmpeg_command(command, timeout=1800.0)
            if result.returncode != 0 and stream_copy:
                print(
                    "[ASSEMBLY] stream-copy failed; falling back to transcode",
                    flush=True,
                )
                vf = (
                    f"fps={int(fps)},scale={int(width)}:{int(height)}:force_original_aspect_ratio=increase,"
                    f"crop={int(width)}:{int(height)}:({int(width)}-iw)/2:({int(height)}-ih)/2,setsar=1"
                )
                command = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(concat_file),
                    "-vf", vf, "-c:v", video_codec, "-preset", video_preset,
                ]
                if video_codec.lower().endswith("_nvenc"):
                    command += ["-cq", str(nvenc_cq), "-rc", "vbr"]
                else:
                    command += ["-crf", str(int(video_crf))]
                command += [
                    "-pix_fmt", "yuv420p", "-c:a", audio_codec,
                    "-b:a", audio_bitrate, "-movflags", "+faststart", str(temp_output),
                ]
                result = self._run_ffmpeg_command(command, timeout=1800.0)
            if result.returncode != 0:
                raise RuntimeError("FFmpeg assembly failed:\n" + result.stderr[-5000:])
            if not temp_output.is_file() or temp_output.stat().st_size <= 0:
                raise RuntimeError("FFmpeg reported success but produced no output.")
            final_probe = self._probe(temp_output)
            final_streams = final_probe.get("streams", [])
            if not any(s.get("codec_type") == "video" for s in final_streams):
                raise RuntimeError("Final output contains no video stream.")
            if require_audio and not self._has_audio(final_probe):
                raise RuntimeError("Final output contains no audio stream.")
            final_video = next(s for s in final_streams if s.get("codec_type") == "video")
            if int(final_video.get("width") or 0) != int(width) or int(final_video.get("height") or 0) != int(height):
                raise RuntimeError(
                    f"Final output resolution mismatch: expected {width}x{height}, "
                    f"got {final_video.get('width')}x{final_video.get('height')}"
                )
            from pipeline.dialogue_duration import FFProbeMediaDurationProvider
            final_media = FFProbeMediaDurationProvider().validate_video_audio_sync(
                temp_output,
                tolerance_seconds=0.30,
            )
            if not final_media.get("video_stream_present"):
                raise RuntimeError("Final output contains no readable video stream.")
            if require_audio and not final_media.get("audio_stream_present"):
                raise RuntimeError("Final output contains no readable audio stream.")
            if final_media.get("within_tolerance") is False:
                raise RuntimeError(
                    "Final output A/V duration mismatch: "
                    f"video={final_media.get('video_duration_seconds')}s "
                    f"audio={final_media.get('audio_duration_seconds')}s."
                )
            os.replace(temp_output, destination)
            return destination
        finally:
            if not STORAGE_KEEP_CONCAT_FILE:
                concat_file.unlink(missing_ok=True)
            temp_output.unlink(missing_ok=True)

    # Delivery loudness, and how far one shot may be turned up or down to match the rest.
    TARGET_LUFS = -16.0
    TARGET_PEAK_DB = -1.5
    MAX_SHOT_GAIN_DB = 6.0

    def _loudness(self, media: Path) -> dict | None:
        """EBU R128 measurement of a file's audio; None when it is silent or unmeasurable."""
        result = self._run_ffmpeg_command(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", str(media), "-map", "0:a:0",
             "-af", f"loudnorm=I={self.TARGET_LUFS}:TP={self.TARGET_PEAK_DB}:LRA=11:print_format=json",
             "-f", "null", "-"],
        )
        block = result.stderr[result.stderr.rfind("{"):result.stderr.rfind("}") + 1]
        try:
            values = {key: float(value) for key, value in json.loads(block).items() if key != "normalization_type"}
        except (ValueError, TypeError):
            return None
        needed = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        if result.returncode != 0 or not all(math.isfinite(values.get(key, math.nan)) for key in needed):
            return None
        return values if values["input_i"] > -50.0 else None

    def shot_gains(self, shots: list[Path]) -> list[float]:
        """Gain in dB that brings each audible shot towards the film's median loudness."""
        measured = [self._loudness(Path(shot)) for shot in shots]
        levels = [item["input_i"] for item in measured if item]
        if not levels:
            return [0.0] * len(shots)
        middle = statistics.median(levels)
        limit = self.MAX_SHOT_GAIN_DB
        return [max(-limit, min(limit, middle - item["input_i"])) if item else 0.0 for item in measured]

    def finish_audio(
        self,
        video: Path,
        shots: list[Path],
        tracks: list[str] | None = None,
        volume: float = 0.35,
    ) -> Path:
        """Level the shots, lay the uploaded music over them and normalise the whole film.

        ``tracks`` names the music file (or "") under each shot; a track runs
        continuously across neighbouring shots that share it. The picture is copied.
        """
        video = self._validate_inputs([video])[0]
        probe = self._probe(video)
        if not self._has_audio(probe):
            print("[ASSEMBLY] the film has no audio stream; audio finishing skipped", flush=True)
            return video
        from pipeline.dialogue_duration import FFProbeMediaDurationProvider
        duration = FFProbeMediaDurationProvider().duration_seconds
        seconds = float(duration(video, stream_selector="v:0"))
        lengths = [float(duration(Path(shot), stream_selector="v:0")) for shot in shots]
        tracks = list(tracks or [""] * len(shots))
        if len(tracks) != len(shots):
            raise ValueError("One music entry is required per shot.")

        starts = [sum(lengths[:index]) for index in range(len(lengths))]
        chain = ["aresample=48000"]
        for start, length, gain in zip(starts, lengths, self.shot_gains(shots)):
            if abs(gain) >= 0.5:
                chain.append(
                    f"volume=volume={gain:.2f}dB:enable='gte(t,{start:.3f})*lt(t,{start + length:.3f})'"
                )
        graph = [f"[0:a:0]{','.join(chain)}[film]"]

        spans: list[list] = []
        for start, length, track in zip(starts, lengths, tracks):
            if spans and spans[-1][0] == track:
                spans[-1][2] = start + length
            else:
                spans.append([track, start, start + length])
        spans = [span for span in spans if span[0]]

        inputs: list[str] = ["-i", str(video)]
        level = min(1.0, max(0.0, float(volume)))
        for number, (track, start, end) in enumerate(spans, start=1):
            music = self._validate_inputs([Path(track)])[0]
            inputs += ["-stream_loop", "-1", "-i", str(music)]
            length = end - start
            fade = min(2.0, length / 4)
            graph.append(
                f"[{number}:a:0]aresample=48000,atrim=0:{length:.3f},asetpts=PTS-STARTPTS,volume={level:.3f},"
                f"afade=t=in:d={min(1.0, fade):.3f},afade=t=out:st={length - fade:.3f}:d={fade:.3f},"
                f"adelay={int(round(start * 1000))}:all=1[m{number}]"
            )
        if spans:
            labels = "".join(f"[m{number}]" for number in range(1, len(spans) + 1))
            graph.append(f"{labels}amix=inputs={len(spans)}:duration=longest:normalize=0,apad[music]")
            graph.append("[film]asplit=2[voice][key]")
            graph.append("[music][key]sidechaincompress=threshold=0.05:ratio=6:attack=20:release=400[ducked]")
            graph.append("[voice][ducked]amix=inputs=2:duration=first:normalize=0,"
                         "alimiter=limit=0.95:level=disabled[out]")
        else:
            graph.append("[film]anull[out]")

        mixed = self.output_dir / f".{video.stem}.mix.{os.getpid()}.tmp.wav"
        temp_output = self.output_dir / f".{video.stem}.audio.{os.getpid()}.tmp.mp4"
        try:
            self._checked_ffmpeg(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
                 "-filter_complex", ";".join(graph), "-map", "[out]", "-ar", "48000",
                 "-t", f"{seconds:.3f}", str(mixed)],
                mixed,
            )
            measured = self._loudness(mixed)
            normalise = []
            if measured:
                normalise.append(
                    f"loudnorm=I={self.TARGET_LUFS}:TP={self.TARGET_PEAK_DB}:LRA=11:linear=true:"
                    f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
                    f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
                    f"offset={measured['target_offset']}"
                )
            normalise += ["aresample=48000", "apad"]
            self._checked_ffmpeg(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-i", str(mixed),
                 "-map", "0:v:0", "-map", "1:a:0", "-af", ",".join(normalise),
                 "-c:v", "copy", "-c:a", H3_ASSEMBLY_AUDIO_CODEC, "-b:a", H3_ASSEMBLY_AUDIO_BITRATE,
                 "-t", f"{seconds:.3f}", "-movflags", "+faststart", str(temp_output)],
                temp_output,
            )
            os.replace(temp_output, video)
            return video
        finally:
            mixed.unlink(missing_ok=True)
            temp_output.unlink(missing_ok=True)

    def _checked_ffmpeg(self, command: list[str], output: Path) -> None:
        result = self._run_ffmpeg_command(command, timeout=1800.0)
        if result.returncode != 0 or not output.is_file() or output.stat().st_size <= 0:
            raise RuntimeError("FFmpeg processing failed:\n" + result.stderr[-3000:])

    def replace_audio(self, video: Path, sound: Path, output: Path) -> Path:
        """Write video's picture with sound's audio; neither input is changed."""
        video, sound = self._validate_inputs([video, sound])
        partial = self.output_dir / f".{output.stem}.{os.getpid()}.tmp.mp4"
        try:
            self._checked_ffmpeg(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-i", str(sound),
                 "-map", "0:v:0", "-map", "1:a:0?", "-c", "copy", "-movflags", "+faststart", str(partial)],
                partial,
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            os.replace(partial, output)
            return output
        finally:
            partial.unlink(missing_ok=True)

    def resize(self, video: Path, output: Path, width: int = 1920, height: int = 1080) -> Path:
        """Plain high-quality resize with light sharpening; no new detail is invented."""
        video = self._validate_inputs([video])[0]
        partial = self.output_dir / f".{output.stem}.{os.getpid()}.tmp.mp4"
        try:
            self._checked_ffmpeg(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                 "-vf", f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
                        f"crop={width}:{height},unsharp=5:5:0.5:5:5:0.0,setsar=1",
                 "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                 "-c:a", "copy", "-movflags", "+faststart", str(partial)],
                partial,
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            os.replace(partial, output)
            return output
        finally:
            partial.unlink(missing_ok=True)
