from __future__ import annotations

import importlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pipeline.vram_profile import resolve_vram_profile, vram_config_from_runtime
from planner.config import (
    RUNTIME, DIRECTOR_MODEL_CONFIG, DIRECTOR_MODEL_PATH, GROQ_MODE, GROQ_MODEL, LOCAL_QWEN_MODE,
    DIRECTOR_VLLM_ENV_DIR, groq_public_config, vlm_public_config,
    H3_AUTO_RETAKE, H3_CONTEXT_IR_REQUIRED, H3_CONTEXT_IR_VERSION,
    H3_DIAGNOSTIC_EXECUTION_MODE, H3_LIVE_PREVIEW,
    H3_MAX_AUTO_RETAKES_PER_SHOT, H3_PREVIEW_EXECUTION_MODE,
    H3_QA_ENABLED, H3_RETAKE_EXECUTION_MODE, H3_SELECTIVE_RETAKE,
    H3_VLM_ENABLED, H3_VLM_QA_REQUIRED, H3_VLM_REFERENCE_ANALYSIS,
    H3_VLM_VISUAL_QA,
)


class RuntimeDiagnostics:
    """Collect a machine-readable runtime health/fingerprint without mutating the environment."""

    SAFE_PREFIXES = ("H3_", "QWEN_", "COMFY_", "MINIMAX_", "CUDA_")
    SAFE_H3_ENV_KEYS = {
        "H3_VLLM_HOST", "H3_VLLM_PORT", "H3_VLLM_MODEL",
        "H3_VLLM_SPECULATIVE_MODEL", "H3_VLLM_NUM_SPECULATIVE_TOKENS",
        "H3_VLM_ENDPOINT", "H3_VLM_MODEL", "H3_VLM_TIMEOUT", "H3_VLM_TIMEOUT_SECONDS",
        "H3_PROFILE",
    }

    SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD", "_CREDENTIAL")

    @classmethod
    def _redact_value(cls, key: str, value: str) -> str:
        text = str(value)
        if any(key.upper().endswith(suffix) for suffix in cls.SECRET_SUFFIXES):
            return "<redacted>"
        if "://" in text:
            from urllib.parse import urlsplit, urlunsplit
            try:
                parts = urlsplit(text)
                if parts.query or parts.fragment:
                    text = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
            except ValueError:
                pass
        return text

    @staticmethod
    def _groq_status() -> dict[str, Any]:
        config = groq_public_config()
        return {"configured": bool(config["available"]), "model": GROQ_MODEL}

    @classmethod
    def _safe_environment(cls) -> dict[str, str]:
        result = {}
        for key, value in os.environ.items():
            upper = key.upper()
            if not any(upper.startswith(prefix) for prefix in cls.SAFE_PREFIXES):
                continue
            if any(upper.endswith(suffix) for suffix in cls.SECRET_SUFFIXES):
                continue
            result[key] = cls._redact_value(key, value)
        return dict(sorted(result.items()))

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()

    @staticmethod
    def _version(module_name: str) -> str:
        try:
            module = importlib.import_module(module_name)
            return str(getattr(module, "__version__", "present"))
        except Exception as exc:
            return f"unavailable: {exc}"

    @staticmethod
    def _isolated_vllm_version() -> str:
        env_dir = Path(DIRECTOR_VLLM_ENV_DIR).expanduser()
        python = env_dir / "bin" / "python"
        if not python.is_file():
            return f"unavailable: {python}"
        try:
            result = subprocess.run(
                [str(python), "-c", "import vllm; print(vllm.__version__)"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                timeout=10,
            )
            if result.returncode != 0:
                return f"unavailable: {result.stdout.strip()[-1000:]}"
            return result.stdout.strip().splitlines()[-1].strip()
        except Exception as exc:
            return f"unavailable: {exc}"

    @staticmethod
    def _command(command: list[str]) -> str:
        try:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False, timeout=10)
            return result.stdout.strip()[-4000:]
        except Exception as exc:
            return f"unavailable: {exc}"

    def collect(self, *, comfy_url: str | None = None) -> dict[str, Any]:
        gpu_id = None
        try:
            import torch
            if torch.cuda.is_available():
                gpu_id = torch.cuda.current_device()
        except Exception:
            gpu_id = None
        profile = resolve_vram_profile(vram_config_from_runtime(RUNTIME), gpu_id=gpu_id)
        vlm_settings_public = vlm_public_config()
        reference_analysis_wired = False
        report: dict[str, Any] = {
            "python": platform.python_version(),
            "features": {
                "live_preview": bool(H3_LIVE_PREVIEW),
                "qa_enabled": bool(H3_QA_ENABLED),
                "vlm_enabled": bool(H3_VLM_ENABLED),
                "vlm_qa_required": bool(H3_VLM_QA_REQUIRED),
                "vlm_reference_analysis": bool(H3_VLM_REFERENCE_ANALYSIS),
                "vlm_visual_qa": bool(H3_VLM_VISUAL_QA),
                "selective_retake": bool(H3_SELECTIVE_RETAKE),
                "auto_retake": bool(H3_AUTO_RETAKE),
                "max_auto_retakes_per_shot": int(H3_MAX_AUTO_RETAKES_PER_SHOT),
                "context_ir_version": int(H3_CONTEXT_IR_VERSION),
                "preview_execution_mode": bool(H3_PREVIEW_EXECUTION_MODE),
                "diagnostic_execution_mode": bool(H3_DIAGNOSTIC_EXECUTION_MODE),
                "retake_execution_mode": bool(H3_RETAKE_EXECUTION_MODE),
                "context_ir_required": bool(H3_CONTEXT_IR_REQUIRED),
            },
            "vlm_configuration": {
                **vlm_settings_public,
                "reference_analysis_enabled": bool(reference_analysis_wired),
                "reference_analysis_requested": bool(H3_VLM_REFERENCE_ANALYSIS),
                "reference_analysis_status": (
                    "active" if reference_analysis_wired
                    else (
                        "disabled" if not H3_VLM_REFERENCE_ANALYSIS
                        else ("unavailable" if not vlm_settings_public.get("available") else "not_implemented")
                    )
                ),
                "visual_qa_enabled": bool(H3_VLM_VISUAL_QA and H3_QA_ENABLED and H3_VLM_ENABLED),
                "qa_required": bool(H3_VLM_QA_REQUIRED),
                "qa_policy": (
                    "required" if bool(H3_VLM_QA_REQUIRED)
                    else "optional_technical_only"
                ),
                "semantic_implementation_required": bool(
                    H3_VLM_QA_REQUIRED
                    and H3_QA_ENABLED
                    and H3_VLM_VISUAL_QA
                    and H3_VLM_ENABLED
                ),
                "effective_mode": (
                    "full_semantic_vlm" if (
                        vlm_settings_public.get("available")
                        and H3_VLM_ENABLED
                        and H3_QA_ENABLED
                        and H3_VLM_VISUAL_QA
                    )
                    else ("unavailable_required_fails_preflight" if H3_VLM_QA_REQUIRED
                          else "technical_only_optional_policy")
                ),
            },
            "vram_profile": {
                "name": profile.name,
                "async_offload_streams": profile.async_offload_streams,
                "cpu_vae": profile.cpu_vae,
                "disable_pinned_memory": profile.disable_pinned_memory,
                "fast_disk": profile.fast_disk,
                "reserve_vram_gb": profile.reserve_vram_gb,
                "gpu_id": gpu_id,
                "reason": profile.reason,
            },
            "platform": platform.platform(),
            "gradio": self._version("gradio"),
            "pillow": self._version("PIL"),
            "yaml": self._version("yaml"),
            "websocket_client": self._version("websocket"),
            "director_backend": str((RUNTIME.get("director", {}) or {}).get("backend", "")),
            "director_model_path": str(DIRECTOR_MODEL_PATH),
            "providers": {
                LOCAL_QWEN_MODE: {
                    "backend": str((RUNTIME.get("director", {}) or {}).get("backend", "")),
                    "configured": bool(DIRECTOR_MODEL_CONFIG.get("path")),
                },
                GROQ_MODE: self._groq_status(),
            },
            "vllm": self._isolated_vllm_version(),
            "environment": self._safe_environment(),
            "nvidia_smi": self._command(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"]),
        }
        try:
            from execution.execution_policy import ExecutionPolicy
            report["execution_policy"] = ExecutionPolicy.from_runtime(gpu_id=gpu_id).as_dict()
        except Exception as exc:
            report["execution_policy"] = f"unavailable: {exc}"
        try:
            import torch
            report["torch"] = str(torch.__version__)
            report["torch_cuda"] = str(torch.version.cuda)
            report["cuda_available"] = bool(torch.cuda.is_available())
            report["gpu_count"] = int(torch.cuda.device_count())
            report["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        except Exception as exc:
            report["torch"] = f"unavailable: {exc}"
        if comfy_url:
            try:
                from execution.comfy_client import ComfyClient
                client = ComfyClient(comfy_url)
                report["comfyui"] = {"healthy": client.health_check(), "system_stats": client.get_system_stats()}
            except Exception as exc:
                report["comfyui"] = {"healthy": False, "error": str(exc)}
        return report

    @staticmethod
    def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, ensure_ascii=False, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def write(self, path: Path, *, comfy_url: str | None = None) -> dict[str, Any]:
        report = self.collect(comfy_url=comfy_url)
        self._atomic_write_json(Path(path), report)
        return report
