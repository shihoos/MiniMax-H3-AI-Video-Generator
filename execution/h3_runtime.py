from __future__ import annotations

import gc
import os
from dataclasses import replace
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from pipeline.vram_profile import VRAMProfile, resolve_vram_profile, vram_config_from_runtime
from planner.config import COMFYUI_DIRECTORY, RUNTIME, STORAGE_KEEP_WORKER_LOGS, setting


class H3Runtime:
    """Manage the production ComfyUI worker(s), including one dual-GPU TP2 worker."""

    @staticmethod
    def _locked_torch_runtime() -> tuple[str, str]:
        """Return the Torch/CUDA runtime expected by runtime_versions.yaml."""
        cfg = dict(RUNTIME.get("pytorch", {}) or {})
        version = str(cfg.get("version", "") or "").strip()
        cuda_tag = str(cfg.get("cuda", "") or "").strip().lower()
        if not version or not cuda_tag.startswith("cu") or not cuda_tag[2:].isdigit() or len(cuda_tag[2:]) < 3:
            raise RuntimeError("runtime_versions.yaml pytorch version/cuda configuration is invalid.")
        digits = cuda_tag[2:]
        expected_cuda = f"{int(digits[:-1])}.{int(digits[-1])}"
        return f"{version}+{cuda_tag}", expected_cuda

    @staticmethod
    def clear_cuda():
        try:
            import torch
            gc.collect()
            if not torch.cuda.is_available():
                return
            for device_id in range(torch.cuda.device_count()):
                with torch.cuda.device(device_id):
                    torch.cuda.empty_cache()
                    try:
                        torch.cuda.ipc_collect()
                    except Exception:
                        pass
        except Exception:
            pass

    @staticmethod
    def tensor_parallel_enabled() -> bool:
        """True: one worker, both T4s per shot (TP2). False (H3_TP2_ENABLED=0): one worker per T4, one shot each."""
        return H3Runtime._resolve_bool(
            os.getenv("H3_TP2_ENABLED"), bool(setting("runtime.tensor_parallel.enabled"))
        )

    @staticmethod
    def _flash_heads_benchmarked(project_root: Path | None, expected_torch: str) -> set[int]:
        """Head counts (56 full model, 28 per TP2 rank) for which bootstrap kept the T4 Flash kernel."""
        heads = os.getenv("H3_TURING_FLASH_HEADS")
        if heads is not None:
            return {int(value) for value in heads.split(",") if value.strip().isdigit()}
        explicit = os.getenv("H3_TURING_FLASH_ENABLED")
        if explicit is not None:
            return {56, 28} if H3Runtime._resolve_bool(explicit, False) else set()
        if project_root is None:
            return set()
        status_path = Path(project_root).resolve() / "data" / "workers" / "h3_turing_flash_status.json"
        try:
            import json
            status = json.loads(status_path.read_text(encoding="utf-8"))
            expected_cuda = H3Runtime._locked_torch_runtime()[1]
            current = (
                status.get("enabled") is True
                and status.get("query_rows") == int((RUNTIME.get("h3_optimization", {}) or {}).get("chunk_rows", 5120))
                and status.get("torch_version") == expected_torch
                and status.get("cuda_version") == expected_cuda
                and status.get("capability") == [7, 5]
            )
            return {int(value) for value in status.get("heads_tested", [])} if current else set()
        except (OSError, ValueError, TypeError):
            return set()

    @staticmethod
    def worker_environment(gpu_id: int, *, visible_gpu_ids: list[int] | None = None, project_root: Path | None = None) -> dict[str, str]:
        env = os.environ.copy()
        visible = list(visible_gpu_ids) if visible_gpu_ids is not None else [int(gpu_id)]
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(value)) for value in visible)
        if project_root is not None:
            env["H3_PROJECT_ROOT"] = str(Path(project_root).resolve())
        tp_cfg = dict(setting("runtime.tensor_parallel") or {})
        env["MMH3_TP_CHUNKS"] = str(int(tp_cfg.get("exchange_chunks", 4)))
        env["MMH3_TP_QKV_PREFETCH"] = "1" if tp_cfg.get("qkv_prefetch", True) else "0"
        env["MMH3_TP_SIDE_STREAMS"] = "1" if tp_cfg.get("side_streams", True) else "0"
        env["H3_TP2_FLASH_Q_ROWS"] = str(int((RUNTIME.get("h3_optimization", {}) or {}).get("chunk_rows", 5120)))
        env["H3_TP2_ENABLED"] = "1" if H3Runtime.tensor_parallel_enabled() else "0"
        # The T4 Flash kernel is used only at a head count it was benchmarked faster and accurate at.
        expected_torch = H3Runtime._locked_torch_runtime()[0]
        flash_heads = H3Runtime._flash_heads_benchmarked(project_root, expected_torch)
        env["H3_TP2_FLASH_ATTENTION"] = "1" if 28 in flash_heads else "0"
        env["H3_FLASH_ATTENTION_56"] = "1" if 56 in flash_heads else "0"
        env["PYTORCH_CUDA_ALLOC_CONF"] = env.get(
            "PYTORCH_CUDA_ALLOC_CONF",
            "expandable_segments:True",
        )
        env["PYTHONUNBUFFERED"] = "1"
        expected_torch, _ = H3Runtime._locked_torch_runtime()
        env["H3_LOCKED_TORCH_RUNTIME"] = expected_torch
        return env

    @staticmethod
    def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, int(port)))
            except OSError:
                return False
            return True

    @staticmethod
    def _resolve_bool(value: Any, default: bool) -> bool:
        if value is None:
            return default
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def vram_handoff(clients=None, *, unload_models: bool = True, min_free_vram_gib: float = 1.0) -> None:
        """Flush remote ComfyUI models and verify worker health before H3 rendering."""
        for client in (clients or {}).values():
            free_and_wait = getattr(client, "free_and_wait", None)
            if callable(free_and_wait):
                if not free_and_wait(unload_models=unload_models, free_memory=True):
                    raise RuntimeError("ComfyUI refused the VRAM handoff request.")
            else:
                free = getattr(client, "free_memory", None)
                if callable(free) and not free(unload_models=unload_models, free_memory=True):
                    raise RuntimeError("ComfyUI refused the VRAM free request.")
        H3Runtime.clear_cuda()
        # Controller-side CUDA memory is only a secondary signal. Worker-side
        # /system_stats must also report healthy availability after /free.
        for client in (clients or {}).values():
            stats_fn = getattr(client, "get_system_stats", None)
            if not callable(stats_fn):
                continue
            stats = stats_fn()
            devices = stats.get("devices", []) if isinstance(stats, dict) else []
            if not devices:
                continue
            for device in devices:
                free = device.get("vram_free")
                if free is None:
                    continue
                try:
                    free_gib = float(free) / (1024 ** 3)
                except (TypeError, ValueError):
                    continue
                if free_gib < float(min_free_vram_gib):
                    raise RuntimeError(f"Insufficient worker free VRAM after handoff: {free_gib:.2f} GiB < {min_free_vram_gib:.2f} GiB.")

    @classmethod
    def launch_worker(
        cls,
        comfy_root: Path,
        gpu_id: int,
        port: int,
        log_path: Path,
        *,
        lowvram: bool | None = None,
        cpu_vae: bool | None = None,
        extra_args: list[str] | None = None,
        vram_profile: VRAMProfile | None = None,
        visible_gpu_ids: list[int] | None = None,
    ):
        comfy_root = Path(comfy_root).resolve()
        main_py = comfy_root / "main.py"
        if not main_py.is_file():
            raise FileNotFoundError(
                f"ComfyUI main.py not found at {main_py}. Run kaggle/bootstrap.py first."
            )
        if not cls.port_is_free(port):
            raise RuntimeError(f"ComfyUI port {port} is already in use.")

        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("a", encoding="utf-8")
        command = [
            sys.executable,
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
        ]

        # Each ComfyUI process must have its own SQLite database. ComfyUI's
        # default user/comfyui.db is process-shared and causes cross-GPU lock
        # contention when multiple workers run in the same project tree.
        database_root = comfy_root.parent / "data" / "workers"
        database_root.mkdir(parents=True, exist_ok=True)
        database_path = database_root / f"comfyui_gpu_{int(gpu_id)}.db"
        command.extend(
            [
                "--database-url",
                f"sqlite:///{database_path.as_posix()}",
            ]
        )
        # ComfyUI 0.34+ uses DynamicVRAM by default on Nvidia. Explicitly keep
        # asynchronous weight offload enabled; it is a core H3 performance path.
        if vram_profile is None:
            try:
                profile = resolve_vram_profile(vram_config_from_runtime(RUNTIME), gpu_id=gpu_id)
            except Exception:
                profile = resolve_vram_profile({"cpu_vae": cpu_vae}, gpu_id=gpu_id)
        else:
            profile = vram_profile
        if cpu_vae is not None:
            profile = replace(profile, cpu_vae=bool(cpu_vae))
        if lowvram:
            command.append("--lowvram")
        if profile.async_offload_streams > 0:
            command.extend(["--async-offload", str(profile.async_offload_streams)])
        if profile.reserve_vram_gb > 0:
            command.extend(["--reserve-vram", str(profile.reserve_vram_gb)])
        if profile.disable_pinned_memory:
            command.append("--disable-pinned-memory")
        if profile.fast_disk:
            command.append("--fast-disk")
        if profile.cpu_vae:
            command.append("--cpu-vae")
        # ComfyUI's model compiler (allocation/CUDA graphs) is reported to stall MiniMax H3 at
        # "Model Initializing" with the GPU at 100% (ComfyUI issue #18370). H3_COMFY_COMPILER=1 turns it on.
        if not cls._resolve_bool(os.getenv("H3_COMFY_COMPILER"), bool(setting("runtime.comfy_compiler"))):
            command.append("--disable-comfy-compiler")
        if extra_args:
            command.extend(str(v) for v in extra_args)

        try:
            process = subprocess.Popen(
                command,
                cwd=str(comfy_root),
                env=cls.worker_environment(gpu_id, visible_gpu_ids=visible_gpu_ids, project_root=comfy_root.parent),
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except Exception:
            try:
                handle.close()
            finally:
                raise
        return process, handle

    @staticmethod
    def wait_http(url: str, timeout: float = 300.0, *, process=None) -> None:
        import urllib.request

        started = time.monotonic()
        last_error = None
        while time.monotonic() - started < timeout:
            if process is not None and process.poll() is not None:
                raise RuntimeError(
                    f"ComfyUI exited before readiness check completed (code {process.returncode})."
                )
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    if response.status == 200:
                        return
            except Exception as error:
                last_error = error
            time.sleep(1.5)
        detail = f" Last error: {last_error}" if last_error else ""
        raise TimeoutError(f"ComfyUI did not start: {url}.{detail}")

    @classmethod
    def launch_workers(
        cls,
        project_root: Path,
        gpu_ids: list[int],
        base_port: int = 8188,
        *,
        lowvram: bool | None = None,
        cpu_vae: bool | None = None,
        startup_timeout: float | None = None,
    ) -> dict[int, dict[str, Any]]:
        if startup_timeout is None:
            startup_timeout = float(
                os.getenv("H3_COMFY_STARTUP_TIMEOUT")
                or setting("runtime.comfyui_startup_timeout_seconds")
            )
        lowvram = bool(setting("runtime.lowvram")) if lowvram is None else bool(lowvram)
        lowvram = H3Runtime._resolve_bool(os.getenv("H3_COMFY_LOWVRAM"), lowvram)

        configured_cpu_vae = setting("runtime.cpu_vae")
        if cpu_vae is None:
            # Preserve the tri-state `auto` policy for resolve_vram_profile(),
            # which decides CPU-VAE placement from the actual worker GPU.
            cpu_vae_policy = os.getenv(
                "H3_COMFY_CPU_VAE",
                str(configured_cpu_vae),
            )
        else:
            cpu_vae_policy = "true" if bool(cpu_vae) else "false"
        import torch

        # Fail closed before launching any worker if the live interpreter does
        # not match the project-locked CUDA build. This prevents another long
        # H3 run on a silently downgraded cu128 environment.
        try:
            expected_torch, expected_cuda = cls._locked_torch_runtime()
            if torch.__version__ != expected_torch or torch.version.cuda != expected_cuda:
                raise RuntimeError(
                    "H3 worker refused to start because the live PyTorch runtime "
                    f"does not match the locked project runtime: got {torch.__version__} / "
                    f"CUDA {torch.version.cuda}, expected {expected_torch} / CUDA {expected_cuda}."
                )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to validate locked PyTorch runtime: {exc}") from exc

        vram_cfg = vram_config_from_runtime({"runtime": {"vram": setting("runtime.vram"), "cpu_vae": cpu_vae_policy}})

        if not torch.cuda.is_available():
            raise RuntimeError("NVIDIA CUDA is required for the production H3 runtime.")
        available = torch.cuda.device_count()
        normalized_gpu_ids = sorted({int(g) for g in gpu_ids})
        if not normalized_gpu_ids:
            raise ValueError("At least one GPU is required.")
        for gpu_id in normalized_gpu_ids:
            if gpu_id < 0 or gpu_id >= available:
                raise RuntimeError(
                    f"GPU {gpu_id} is unavailable. Detected {available} GPUs."
                )

        tensor_parallel = cls.tensor_parallel_enabled()
        capabilities = [torch.cuda.get_device_capability(gpu_id) for gpu_id in normalized_gpu_ids]
        if any(tuple(capability) != (7, 5) for capability in capabilities):
            raise RuntimeError(
                "The H3 runtime is built for Tesla T4 (SM75) GPUs; "
                f"detected capabilities={capabilities}."
            )
        if not tensor_parallel:
            return cls._launch_split_workers(
                Path(project_root).resolve(), normalized_gpu_ids, int(base_port),
                lowvram=lowvram, vram_cfg=vram_cfg, startup_timeout=startup_timeout,
            )
        tp_cfg = dict(setting("runtime.tensor_parallel") or {})
        world_size = int(tp_cfg.get("world_size", 2))
        if world_size != 2 or len(normalized_gpu_ids) != 2:
            raise RuntimeError(
                "H3 TP2 requires exactly two selected CUDA GPUs; "
                f"world_size={world_size}, selected={normalized_gpu_ids}."
            )
        project_root = Path(project_root).resolve()
        comfy_root = project_root / COMFYUI_DIRECTORY
        if not (comfy_root / "main.py").is_file():
            raise RuntimeError(
                f"ComfyUI is not installed at {comfy_root}. Run kaggle/bootstrap.py first."
            )

        log_root = project_root / "data" / "workers"
        processes: dict[int, dict[str, Any]] = {}
        gpu_id = normalized_gpu_ids[0]
        port = int(base_port)
        if not cls.port_is_free(port):
            raise RuntimeError(f"Cannot allocate free ComfyUI TP2 port {port}.")
        profile = resolve_vram_profile(vram_cfg, gpu_id=gpu_id)
        # TP2's row-parallel exchange requires pinned host buffers. A user
        # memory profile may not silently disable them in this mode.
        profile = replace(profile, disable_pinned_memory=False)
        headroom = float(tp_cfg.get("vram_headroom_gib", 2.0))
        process, handle = cls.launch_worker(
            comfy_root,
            gpu_id,
            port,
            log_root / "tp2_gpu_0_1.log",
            lowvram=lowvram,
            cpu_vae=profile.cpu_vae,
            vram_profile=profile,
            visible_gpu_ids=normalized_gpu_ids,
            extra_args=["--vram-headroom", str(headroom)],
        )
        processes[gpu_id] = {
            "process": process,
            "handle": handle,
            "url": f"http://127.0.0.1:{port}",
            "port": port,
            "visible_gpu_ids": list(normalized_gpu_ids),
            "tensor_parallel": True,
        }
        try:
            cls.wait_http(
                f"http://127.0.0.1:{port}/system_stats",
                timeout=startup_timeout,
                process=process,
            )
            cls.wait_http(
                f"http://127.0.0.1:{port}/object_info",
                timeout=startup_timeout,
                process=process,
            )
        except Exception:
            cls.stop_workers(processes)
            raise
        return processes

    @classmethod
    def _launch_split_workers(
        cls, project_root: Path, gpu_ids: list[int], base_port: int, *,
        lowvram: bool, vram_cfg, startup_timeout: float,
    ) -> dict[int, dict[str, Any]]:
        """One single-GPU ComfyUI worker per T4, so different scenes render at the same time."""
        comfy_root = project_root / COMFYUI_DIRECTORY
        if not (comfy_root / "main.py").is_file():
            raise RuntimeError(f"ComfyUI is not installed at {comfy_root}. Run kaggle/bootstrap.py first.")
        processes: dict[int, dict[str, Any]] = {}
        try:
            for index, gpu_id in enumerate(gpu_ids):
                port = base_port + index
                profile = resolve_vram_profile(vram_cfg, gpu_id=gpu_id)
                process, handle = cls.launch_worker(
                    comfy_root, gpu_id, port, project_root / "data" / "workers" / f"gpu_{gpu_id}.log",
                    lowvram=lowvram, cpu_vae=profile.cpu_vae, vram_profile=profile,
                )
                processes[gpu_id] = {
                    "process": process, "handle": handle, "url": f"http://127.0.0.1:{port}", "port": port,
                    "visible_gpu_ids": [gpu_id], "tensor_parallel": False,
                }
            for worker in processes.values():
                for endpoint in ("/system_stats", "/object_info"):
                    cls.wait_http(worker["url"] + endpoint, timeout=startup_timeout, process=worker["process"])
        except BaseException:
            cls.stop_workers(processes)
            raise
        return processes

    @staticmethod
    def _terminate_one(process, handle) -> None:
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        finally:
            try:
                handle.close()
            except Exception:
                pass
            if not STORAGE_KEEP_WORKER_LOGS:
                try:
                    log_path = getattr(handle, "name", "")
                    if log_path:
                        Path(log_path).unlink(missing_ok=True)
                except (OSError, TypeError):
                    pass

    @classmethod
    def stop_workers(cls, workers):
        for item in (workers or {}).values():
            process = item.get("process")
            handle = item.get("handle")
            if process is not None:
                cls._terminate_one(process, handle)
