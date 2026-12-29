from __future__ import annotations

import atexit
from contextlib import contextmanager
from copy import deepcopy
import faulthandler
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from functools import wraps
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests

from planner.model_staging import ensure_staged, resolve_launch_path

from planner.config import (
    setting,
    DIRECTOR_MAX_TOKENS,
    DIRECTOR_MODEL_PATH,
    DIRECTOR_STAGE_LOCAL,
    DIRECTOR_STAGE_ROOT,
    DIRECTOR_STAGE_THREADS,
    KAGGLE_INPUT_ROOT,
    DIRECTOR_TEMPERATURE,
    DIRECTOR_TOP_P,
    DIRECTOR_CONVERSION_TOP_K,
    DIRECTOR_CONVERSION_MIN_P,
    DIRECTOR_CONVERSION_PRESENCE_PENALTY,
    DIRECTOR_SHOT_TEMPERATURE,
    DIRECTOR_SHOT_TOP_P,
    DIRECTOR_VLLM_GPU_MEMORY_UTILIZATION,
    DIRECTOR_VLLM_MAX_MODEL_LEN,
    DIRECTOR_VLLM_PORT,
    DIRECTOR_VLLM_HOST,
    DIRECTOR_VLLM_TENSOR_PARALLEL_SIZE,
    DIRECTOR_VLLM_ENV_DIR,
    DIRECTOR_VLLM_MAX_NUM_SEQS,
    DIRECTOR_VLLM_ENABLE_PREFIX_CACHING,
    DIRECTOR_VLLM_GENERATION_CONFIG,
    DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY,
    DIRECTOR_VLLM_ENFORCE_EAGER,
    DIRECTOR_VLLM_JIT_WARMUP,
    DIRECTOR_VLLM_VERSION,
    DIRECTOR_VLLM_CACHE_ROOT,
    DIRECTOR_VLLM_LOG_PATH,
    DIRECTOR_VLLM_LEASE_PATH,
    DIRECTOR_VLLM_STARTUP_LOCK_PATH,
    director_enabled,
)

NO_THINK_SUFFIX = "\n/no_think"


def _h3_director_child_environment() -> dict[str, str]:
    """Launch the Director from its own venv without inheriting notebook Python paths.

    CUDA/compiler variables stay unchanged to match the tested server environment;
    Director and ComfyUI now share the same configured CUDA target.
    """
    child_env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
        child_env.pop(key, None)
    child_env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    return child_env


def _verbose() -> bool:
    return os.getenv("H3_DIRECTOR_VERBOSE", "0").strip().lower() in {"1", "true", "yes", "on"}


# H3_AUTOFIX_FAST_PORT_PROBE_V1
def _h3_probe_host(host: str, port: int, timeout: float = 0.25) -> bool:
    """H3_AUTOFIX_FAST_PORT_PROBE_V1: quick TCP connect probe."""
    import socket as _h3_socket
    _ph = host
    if _ph in ("0.0.0.0", "::", ""):
        _ph = "127.0.0.1"
    try:
        with _h3_socket.socket(_h3_socket.AF_INET, _h3_socket.SOCK_STREAM) as _s:
            _s.settimeout(float(timeout))
            return _s.connect_ex((_ph, int(port))) == 0
    except Exception:
        return False


def _chunked_file_sha256(path: Path, chunk_bytes: int = 32 * 1024 * 1024) -> str:
    """Compute a deterministic chunk-tree fingerprint without holding a model shard in memory."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        offset = 0
        while offset < size:
            chunk = handle.read(min(chunk_bytes, size - offset))
            if not chunk:
                raise IOError(f"short read while hashing {path} at byte {offset}")
            chunk_hash = hashlib.sha256(chunk).digest()
            digest.update(offset.to_bytes(8, "big"))
            digest.update(len(chunk).to_bytes(8, "big"))
            digest.update(chunk_hash)
            offset += len(chunk)
    return digest.hexdigest()


class QwenDirectorError(RuntimeError):
    """Base class for typed Qwen Director runtime failures."""

    code = "QWEN_DIRECTOR_ERROR"

    def __init__(self, message: str):
        super().__init__(message)
        self.code = str(getattr(type(self), "code", "QWEN_DIRECTOR_ERROR"))


class OutputTruncatedError(QwenDirectorError):
    """Qwen stopped because the configured completion token limit was reached."""

    code = "OUTPUT_TRUNCATED"

    def __init__(self, message: str, partial: str = ""):
        super().__init__(message)
        self.partial = partial


class QwenJsonTruncated(OutputTruncatedError):
    """Raised when structured Qwen output hits the token cap before completion."""


class InvalidModelJsonError(QwenDirectorError):
    """The model response was not valid JSON."""

    code = "INVALID_MODEL_JSON"


class OutputSchemaInvalidError(QwenDirectorError):
    """The model response was JSON but did not satisfy the requested schema."""

    code = "OUTPUT_SCHEMA_INVALID"


class RequestSchemaInvalidError(QwenDirectorError):
    """The request or structured-output schema could not be sent/validated."""

    code = "REQUEST_SCHEMA_INVALID"


class TransportError(QwenDirectorError):
    """The HTTP/transport layer failed before a usable model response was received."""

    code = "TRANSPORT_ERROR"


class RequestTimeoutError(QwenDirectorError):
    """The vLLM request timed out."""

    code = "REQUEST_TIMEOUT"


# Pin the Director sampling stream at the request layer as well as the server layer.
# This removes run-to-run RNG-state drift while preserving the existing temperature/top-p profile.
DIRECTOR_VLLM_SEED = int(os.getenv("H3_DIRECTOR_VLLM_SEED") or setting("director.seed"))

# Keep one Director server alive for the whole Python/Kaggle session.
# The orchestrator intentionally calls director.unload() after each operation;
# treating that as a hard vLLM shutdown causes a multi-minute cold start for
# every subsequent Director mode. The shared process/session below separates
# request-client lifetime from GPU model lifetime.
_SHARED_VLLM_LOCK = threading.RLock()
# Shot batches may be requested from several threads; they share one tokenizer.
_TOKENIZER_LOCK = threading.Lock()
_SHARED_VLLM_PROCESS: subprocess.Popen | None = None
_SHARED_VLLM_LOG_HANDLE = None
_SHARED_VLLM_LOG_PATH: Path | None = None
_SHARED_VLLM_TOKENIZER = None

# H3_V51_KEEP_ALIVE_DEFAULT_V1: a story-only run leaves the server running so the next run attaches in seconds (set H3_DIRECTOR_VLLM_KEEP_ALIVE=0 to turn off).
os.environ.setdefault("H3_DIRECTOR_VLLM_KEEP_ALIVE", "1")


def _shutdown_shared_vllm_at_exit() -> None:
    global _SHARED_VLLM_PROCESS, _SHARED_VLLM_LOG_HANDLE, _SHARED_VLLM_TOKENIZER
    keep_alive = os.getenv("H3_DIRECTOR_VLLM_KEEP_ALIVE", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    if not keep_alive:
        try:
            shutdown_qwen_before_render(project_root=_SHARED_VLLM_PROJECT_ROOT)
        except Exception as exc:
            print(f"[QWEN] owned vLLM shutdown at exit failed: {exc}", flush=True)
    else:
        # The child inherited its own log descriptor. Close only the parent's
        # descriptor while preserving the ownership lease for the next process.
        _SHARED_VLLM_PROCESS = None
    handle = _SHARED_VLLM_LOG_HANDLE
    _SHARED_VLLM_LOG_HANDLE = None
    if handle is not None:
        try:
            handle.close()
        except Exception:
            pass
    if not keep_alive:
        _SHARED_VLLM_TOKENIZER = None


atexit.register(_shutdown_shared_vllm_at_exit)


def _with_faulthandler_watchdog(func):
    """Arm a long-lived traceback watchdog around one Director operation."""
    @wraps(func)
    def wrapped(*args, **kwargs):
        try:
            seconds = float(os.getenv("H3_DIRECTOR_WATCHDOG_SECONDS") or setting("director.watchdog_seconds"))
        except (TypeError, ValueError):
            seconds = float(setting("director.watchdog_seconds"))
        armed = seconds > 0
        if armed:
            try:
                faulthandler.dump_traceback_later(seconds, repeat=False, file=sys.stderr)
            except Exception:
                armed = False
        try:
            return func(*args, **kwargs)
        finally:
            if armed:
                try:
                    faulthandler.cancel_dump_traceback_later()
                except Exception:
                    pass
    return wrapped


# Managed vLLM process ownership
#
# Only terminate a server that this application actually started. A small lease
# file survives notebook/app process restarts, while PID start-time and process
# group checks prevent PID reuse or unrelated process groups from being killed.
_SHARED_VLLM_PROJECT_ROOT: Path | None = None
_SHARED_VLLM_LEASE_OWNER: str | None = None
_LAST_QWEN_MODEL_IDENTITY: dict[str, str] = {}


@contextmanager
def _h3_vllm_startup_lock(project_root: Path | str | None = None):
    """Serialize Qwen startup/reuse using the lock file configured in model_paths.yaml."""
    del project_root
    lock_path = Path(DIRECTOR_VLLM_STARTUP_LOCK_PATH).expanduser().resolve()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - Kaggle/Linux always has fcntl
            pass
        try:
            yield
        finally:
            try:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except ImportError:  # pragma: no cover
                pass


def _h3_pid_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return False
    return stat.rsplit(")", 1)[-1].strip()[:1] not in {"Z", "X", ""}


def _h3_process_group_alive(pgid: int) -> bool:
    """Return whether a process group has live members (zombies do not hold GPUs).

    ``killpg(pgid, 0)`` also reports zombie-only groups as present. That can make
    a cleanly terminated vLLM leader look like an active GPU process. Inspect
    Linux /proc first; fall back to killpg only when /proc cannot establish the
    group state. This helper never signals a process.
    """
    target = int(pgid)
    proc_root = Path("/proc")
    saw_group_member = False
    try:
        for stat_path in proc_root.glob("[0-9]*/stat"):
            try:
                fields = stat_path.read_text(encoding="utf-8").rsplit(")", 1)[1].strip().split()
                state = fields[0]
                process_group = int(fields[2])
            except (OSError, IndexError, TypeError, ValueError):
                continue
            if process_group != target:
                continue
            saw_group_member = True
            if state not in {"Z", "X"}:
                return True
        if saw_group_member:
            return False
    except OSError:
        pass
    try:
        os.killpg(target, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # A process group that exists but cannot be signalled is still alive.
        return True


def _h3_proc_start_ticks(pid: int) -> int | None:
    """Return Linux /proc starttime (field 22), used to detect PID reuse."""
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
        fields_after_comm = stat.rsplit(")", 1)[1].strip().split()
        return int(fields_after_comm[19])
    except (OSError, IndexError, TypeError, ValueError):
        return None


def _h3_lease_path() -> Path:
    # The lease path is owned by model_paths.yaml; do not allow a second
    # environment-variable path source to drift from bootstrap/preflight.
    return Path(DIRECTOR_VLLM_LEASE_PATH).expanduser().resolve()


def _h3_validate_vllm_lease_file(path: Path) -> dict | None:
    """Validate one lease against the live Linux process, independently of checkout."""
    try:
        lease = json.loads(path.read_text(encoding="utf-8"))
        if int(lease.get("version", 0)) != 1 or not str(lease.get("owner_id", "")):
            return None
        pid = int(lease["pid"])
        pgid = int(lease["pgid"])
        start_ticks = int(lease["pid_start_ticks"])
        expected_model = str(lease["model_name"])
        expected_port = int(lease["port"])
        if pid <= 1 or not expected_model or expected_port <= 0:
            return None
        current_start_ticks = _h3_proc_start_ticks(pid)
        if current_start_ticks is None or current_start_ticks != start_ticks:
            return None
        if not _h3_pid_alive(pid):
            return None
        # start_new_session=True gives our vLLM child a unique session/process group.
        # The recorded project_root is informational and must never gate ownership.
        if pgid != pid or os.getpgid(pid) != pgid:
            return None
        cmd_args = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").split("\0")
        if not any("vllm.entrypoints.cli.main" in arg for arg in cmd_args):
            return None
        if "serve" not in cmd_args or expected_model not in cmd_args:
            return None
        try:
            port_index = cmd_args.index("--port")
            actual_port = int(cmd_args[port_index + 1])
        except (ValueError, IndexError, TypeError):
            return None
        if actual_port != expected_port:
            return None
        return lease
    except (OSError, ValueError, KeyError, TypeError, ProcessLookupError):
        return None


def _h3_legacy_lease_paths(primary: Path) -> list[Path]:
    """Find leases left in the parent directory or in other checkouts, without naming a clone."""
    shared_root = primary.parent.parent
    candidates: list[Path] = []
    # Older builds wrote the lease directly into the working directory.
    root_lease = shared_root / primary.name
    try:
        if root_lease.is_file():
            candidates.append(root_lease)
    except OSError:
        pass
    try:
        children = sorted(shared_root.iterdir(), key=lambda item: item.name)
    except OSError:
        return candidates
    for child in children:
        try:
            if child == primary.parent or child.is_symlink() or not child.is_dir():
                continue
            candidate = child / primary.name
            if candidate.is_file():
                candidates.append(candidate)
        except OSError:
            # Ignore inaccessible unrelated directories; they cannot provide a
            # lease that this process can safely validate or migrate.
            continue
    return candidates


def _h3_promote_legacy_lease(source: Path, target: Path, lease: dict) -> None:
    """Atomically migrate a verified legacy lease to the session-wide path."""
    target.parent.mkdir(parents=True, exist_ok=True)
    current = _h3_validate_vllm_lease_file(target)
    if current is not None:
        if current.get("owner_id") != lease.get("owner_id"):
            raise RuntimeError(
                "A different valid Qwen ownership lease already exists at the shared path; "
                "refusing to replace it."
            )
        return
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(lease, sort_keys=True), encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)
    # Remove only the exact verified legacy marker after the shared copy is durable.
    try:
        current_source = json.loads(source.read_text(encoding="utf-8"))
        if current_source.get("owner_id") == lease.get("owner_id"):
            source.unlink(missing_ok=True)
    except (OSError, json.JSONDecodeError):
        pass


def _h3_read_managed_vllm_lease() -> dict | None:
    """Read the session-wide lease, migrating a verified old checkout lease if needed."""
    path = _h3_lease_path()
    current = _h3_validate_vllm_lease_file(path)
    if current is not None:
        return current

    # A server started by an older build or another checkout recorded its lease
    # elsewhere under the working directory; adopt it so it can be stopped.
    verified: list[tuple[Path, dict]] = []
    for candidate in _h3_legacy_lease_paths(path):
        lease = _h3_validate_vllm_lease_file(candidate)
        if lease is not None:
            verified.append((candidate, lease))
    owner_ids = {str(lease.get("owner_id", "")) for _, lease in verified}
    if len(owner_ids) > 1:
        raise RuntimeError(
            "Multiple distinct live Qwen ownership leases were found under the shared working directory. "
            "Refusing to choose or terminate a process automatically."
        )
    if verified:
        source, lease = verified[0]
        _h3_promote_legacy_lease(source, path, lease)
        print(
            f"[QWEN] migrated verified process lease from legacy location {source} "
            "to the session-wide ownership path",
            flush=True,
        )
        return lease
    # A matching executable/command line is not proof that this application
    # started the process. Without a persisted, validated lease it remains unowned.
    return None


def _h3_write_managed_vllm_lease(
    process: subprocess.Popen,
    *,
    project_root: Path | str,
    model_name: str,
    port: int,
    log_path: Path,
) -> dict:
    pid = int(process.pid)
    pgid = int(os.getpgid(pid))
    if pgid != pid:
        raise RuntimeError(
            "Refusing to manage vLLM because its process group is not isolated; "
            "the server must be started with start_new_session=True."
        )
    start_ticks = _h3_proc_start_ticks(pid)
    if start_ticks is None:
        raise RuntimeError("Unable to read vLLM process start time; process ownership cannot be verified.")
    lease = {
        "version": 1,
        "owner_id": hashlib.sha256(
            f"{pid}:{start_ticks}:{model_name}:{port}:{time.time_ns()}".encode("utf-8")
        ).hexdigest(),
        "pid": pid,
        "pgid": pgid,
        "pid_start_ticks": start_ticks,
        "model_name": str(model_name),
        "port": int(port),
        "log_path": str(Path(log_path).resolve()),
        "project_root": str(Path(project_root).resolve()),
        "created_at": time.time(),
    }
    path = _h3_lease_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(lease, sort_keys=True), encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)
    return lease


def _h3_remove_managed_vllm_lease(
    *,
    owner_id: str | None = None,
) -> None:
    """Remove only the exact lease created by the caller; never wildcard-delete ownership."""
    if not owner_id:
        return
    path = _h3_lease_path()
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
        if current.get("owner_id") == owner_id:
            path.unlink(missing_ok=True)
    except (OSError, json.JSONDecodeError):
        pass


def _h3_find_vllm_pids(project_root: Path | str | None = None) -> list[int]:
    """Return only the PID recorded in a valid application-owned vLLM lease.

    Deliberately do not scan /proc for arbitrary matching vLLM processes: an
    external server or another user's process must never be treated as ours.
    """
    lease = _h3_read_managed_vllm_lease()
    return [int(lease["pid"])] if lease else []


def _h3_find_vllm_processes(port: int | None = None) -> list[int]:
    """Find local vLLM serve processes without claiming ownership.

    When port is supplied, limit detection to that listener. With no port,
    detect every local vLLM server because any of them may retain GPU memory.
    This is detection only: callers must never signal these PIDs without a
    separate persisted ownership lease that validates the exact process group.
    """
    matches: list[int] = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(entry.name)
            if pid == os.getpid():
                continue
            args = (entry / "cmdline").read_bytes().decode("utf-8", "replace").split("\0")
            if not any("vllm.entrypoints.cli.main" in arg for arg in args) or "serve" not in args:
                continue
            actual_port = None
            for index, arg in enumerate(args):
                if arg == "--port" and index + 1 < len(args):
                    actual_port = int(args[index + 1])
                    break
                if arg.startswith("--port="):
                    actual_port = int(arg.split("=", 1)[1])
                    break
            if actual_port is not None and (port is None or actual_port == int(port)):
                matches.append(pid)
        except (OSError, ValueError, IndexError, ProcessLookupError):
            continue
    return sorted(set(matches))


def _h3_kill_stray_vllm(
    reason: str = "",
    grace: float = 30.0,
    project_root: Path | str | None = None,
) -> int:
    """Stop only a lease-verified, application-owned isolated vLLM process group.

    Escalation is allowed only while the original process-group leader is still
    alive and its PID/start-time/PGID lease can be revalidated. If the leader exits
    while descendants remain, leave them untouched and report the orphan rather
    than risk signalling a subsequently reused process-group ID.
    """
    global _SHARED_VLLM_PROCESS, _SHARED_VLLM_LOG_HANDLE, _SHARED_VLLM_TOKENIZER, _SHARED_VLLM_LEASE_OWNER
    import signal as _sig

    lease = _h3_read_managed_vllm_lease()
    if lease is None:
        return 0
    pid = int(lease["pid"])
    pgid = int(lease["pgid"])
    owner_id = str(lease.get("owner_id", ""))
    if not owner_id or pgid != pid:
        raise RuntimeError("Refusing to stop vLLM without a valid isolated ownership lease.")

    print(f"[QWEN] stopping app-owned vLLM pid={pid} pgid={pgid} ({reason})", flush=True)
    try:
        os.killpg(pgid, _sig.SIGTERM)
    except ProcessLookupError:
        _h3_remove_managed_vllm_lease(owner_id=owner_id)
        return 1
    except PermissionError as exc:
        raise RuntimeError(f"Cannot stop app-owned vLLM process group {pgid}: {exc}") from exc

    deadline = time.monotonic() + max(1.0, float(grace))
    while time.monotonic() < deadline and _h3_process_group_alive(pgid):
        if not _h3_pid_alive(pid):
            raise RuntimeError(
                f"The vLLM leader process {pid} exited, but process group {pgid} still has members. "
                "The remaining processes were not signalled because ownership can no longer be safely "
                "revalidated. Inspect the vLLM process group manually before starting H3 rendering."
            )
        time.sleep(0.25)

    if _h3_process_group_alive(pgid):
        current = _h3_read_managed_vllm_lease()
        if not current or current.get("owner_id") != owner_id:
            raise RuntimeError(
                "vLLM did not exit after SIGTERM and its ownership lease could not be revalidated; "
                "refusing SIGKILL escalation."
            )
        try:
            os.killpg(pgid, _sig.SIGKILL)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and _h3_process_group_alive(pgid):
            if not _h3_pid_alive(pid):
                raise RuntimeError(
                    f"The vLLM leader {pid} exited during shutdown but process group {pgid} remains; "
                    "the remaining members were left untouched for safety."
                )
            time.sleep(0.25)

    if _h3_process_group_alive(pgid):
        raise RuntimeError(f"App-owned vLLM process group {pgid} did not exit after SIGKILL.")

    process = _SHARED_VLLM_PROCESS
    if process is not None and int(process.pid) == pid:
        try:
            process.wait(timeout=1)
        except Exception:
            pass

    _h3_remove_managed_vllm_lease(owner_id=owner_id)
    if _SHARED_VLLM_PROCESS is not None and int(_SHARED_VLLM_PROCESS.pid) == pid:
        _SHARED_VLLM_PROCESS = None
        handle = _SHARED_VLLM_LOG_HANDLE
        _SHARED_VLLM_LOG_HANDLE = None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
        _SHARED_VLLM_TOKENIZER = None
        _SHARED_VLLM_LEASE_OWNER = None
    return 1


def shutdown_qwen_before_render(director=None, project_root: Path | str | None = None) -> None:
    """Serialize the GPU handoff and stop only a verified app-owned Qwen server.

    The shared lock and ownership lease live outside the repository, so this
    handoff works even when the server and renderer were started from different
    checkouts in the same Kaggle session.
    """
    root = Path(
        project_root
        or getattr(director, "project_root", None)
        or _SHARED_VLLM_PROJECT_ROOT
        or Path(__file__).resolve().parents[1]
    )
    with _SHARED_VLLM_LOCK, _h3_vllm_startup_lock(root):
        _shutdown_qwen_before_render_locked(director=director, project_root=root)


def _shutdown_qwen_before_render_locked(
    director=None,
    project_root: Path | str | None = None,
) -> None:
    """Internal implementation; caller must hold the session-wide startup lock."""
    global _SHARED_VLLM_PROCESS, _SHARED_VLLM_LOG_HANDLE, _SHARED_VLLM_TOKENIZER, _SHARED_VLLM_LEASE_OWNER
    root = Path(project_root or getattr(director, "project_root", None) or _SHARED_VLLM_PROJECT_ROOT or Path(__file__).resolve().parents[1])
    external_server = os.getenv("H3_DIRECTOR_VLLM_EXTERNAL", "0").strip().lower() in {"1", "true", "yes", "on"}
    process = _SHARED_VLLM_PROCESS

    if process is not None and process.poll() is not None:
        pid = int(process.pid)
        if _h3_process_group_alive(pid):
            raise RuntimeError(
                f"The app-owned vLLM leader {pid} has exited but live processes remain in its isolated group. "
                "They were not signalled after the leader exited; inspect the vLLM group before H3 rendering."
            )
        if _SHARED_VLLM_LEASE_OWNER:
            _h3_remove_managed_vllm_lease(owner_id=_SHARED_VLLM_LEASE_OWNER)
        _SHARED_VLLM_PROCESS = None
        _SHARED_VLLM_LEASE_OWNER = None
        handle = _SHARED_VLLM_LOG_HANDLE
        _SHARED_VLLM_LOG_HANDLE = None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
        _SHARED_VLLM_TOKENIZER = None
        unowned_pids = _h3_find_vllm_processes()
        if unowned_pids or _h3_probe_host(DIRECTOR_VLLM_HOST, DIRECTOR_VLLM_PORT):
            raise RuntimeError(
                "The Qwen process leader exited, but a vLLM process or listener remains "
                f"on the configured port (PIDs: {unowned_pids or 'not identifiable'}). "
                "H3 rendering is blocked until it is stopped manually; no unowned process was terminated."
            )
        return

    if process is None:
        stopped = _h3_kill_stray_vllm("freeing GPUs before H3 rendering", project_root=root)
        if stopped:
            _SHARED_VLLM_TOKENIZER = None
        unowned_pids = _h3_find_vllm_processes()
        if unowned_pids or _h3_probe_host(DIRECTOR_VLLM_HOST, DIRECTOR_VLLM_PORT):
            source = "externally managed" if external_server else "unowned"
            raise RuntimeError(
                f"H3 rendering cannot take over the GPUs while an {source} vLLM server is active "
                f"or still starting on {DIRECTOR_VLLM_HOST}:{DIRECTOR_VLLM_PORT} "
                f"(PIDs: {unowned_pids or 'not identifiable'}). "
                "Stop that server manually or restart Qwen through this application. "
                "The application will not terminate a process without a valid ownership lease."
            )
        return

    lease = _h3_read_managed_vllm_lease()
    if lease is None or int(lease.get("pid", -1)) != int(process.pid):
        raise RuntimeError(
            "Refusing GPU handoff: the active vLLM process is not backed by a valid application ownership lease. "
            "Stop it explicitly and restart the application."
        )
    _h3_kill_stray_vllm("freeing GPUs before H3 rendering", project_root=root)
    _SHARED_VLLM_PROCESS = None
    handle = _SHARED_VLLM_LOG_HANDLE
    _SHARED_VLLM_LOG_HANDLE = None
    if handle is not None:
        try:
            handle.close()
        except Exception:
            pass
    _SHARED_VLLM_TOKENIZER = None
    remaining_pids = _h3_find_vllm_processes()
    if remaining_pids or _h3_probe_host(DIRECTOR_VLLM_HOST, DIRECTOR_VLLM_PORT):
        raise RuntimeError(
            "The owned Qwen process group stopped, but another vLLM process or listener remains "
            f"on the configured port (PIDs: {remaining_pids or 'not identifiable'}). "
            "H3 rendering is blocked to protect both GPUs; inspect it manually."
        )


class QwenDirectorRuntimeMixin:
    @staticmethod
    def _vllm_base_url() -> str:
        """Return the normalized OpenAI-compatible vLLM base URL.

        Keep this in one place so startup health checks, model discovery,
        warm-up requests and chat completions all target the same server.
        H3_DIRECTOR_VLLM_BASE_URL may override the host/port from the runtime
        manifest; both ``http://host:port`` and ``http://host:port/v1`` are
        accepted.
        """
        override = os.getenv("H3_DIRECTOR_VLLM_BASE_URL", "").strip()
        if override:
            parsed = urlsplit(override)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise RuntimeError(
                    "H3_DIRECTOR_VLLM_BASE_URL must be an absolute http(s) URL."
                )
            if parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise RuntimeError(
                    "H3_DIRECTOR_VLLM_BASE_URL must not contain credentials, query parameters or a fragment."
                )
            path = parsed.path.rstrip("/")
            if not path:
                path = "/v1"
            elif not path.endswith("/v1"):
                path = f"{path}/v1"
            return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")

        host = str(DIRECTOR_VLLM_HOST or "127.0.0.1").strip()
        if not host:
            raise RuntimeError("DIRECTOR_VLLM_HOST must not be empty.")
        # urlsplit requires IPv6 literals in a URL authority to be bracketed.
        authority_host = (
            f"[{host}]" if ":" in host and not host.startswith("[") else host
        )
        port = int(DIRECTOR_VLLM_PORT)
        if not 1 <= port <= 65535:
            raise RuntimeError(f"DIRECTOR_VLLM_PORT is outside the valid TCP range: {port}.")
        return f"http://{authority_host}:{port}/v1"

    def _vllm_model_name(self) -> str:
        """Return the exact model ID passed to vLLM's ``--served-model-name``."""
        configured = os.getenv("H3_DIRECTOR_VLLM_MODEL_NAME", "").strip()
        if configured:
            return configured
        model_path = getattr(self, "_model_path", None) or DIRECTOR_MODEL_PATH
        model_name = Path(model_path).name.strip()
        if not model_name:
            raise RuntimeError(
                "Unable to determine the vLLM served model name from the configured Qwen checkpoint path."
            )
        return model_name

    @staticmethod
    def _optional_directory_env(name: str) -> Path | None:
        value = os.getenv(name, "").strip()
        if not value:
            return None
        path = Path(value)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _strip_thinking(text: str) -> str:
        value = str(text or "").strip()
        value = re.sub(
            r"<think>.*?</think>",
            "",
            value,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()
        if re.search(r"<think>", value, flags=re.IGNORECASE):
            value = re.split(
                r"<think>",
                value,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
        return value

    def _record_qwen_call(
        self,
        *,
        call_name: str,
        elapsed: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        max_tokens: int = 0,
        min_tokens: int = 0,
        temperature: float | None = None,
        top_p: float | None = None,
        response_format=None,
        finish_reason: str = "",
        stop_reason: str | int | None = None,
        cache_hit: bool = False,
        error: str = "",
        thinking_enabled: bool = False,
        reasoning_tokens: int = 0,
        completion_candidates: int = 1,
    ) -> None:
        """Record bounded telemetry; usage tokens may aggregate multiple returned candidates."""
        prompt_tokens = max(0, int(prompt_tokens or 0))
        completion_tokens = max(0, int(completion_tokens or 0))
        reasoning_tokens = max(0, int(reasoning_tokens or 0))
        completion_candidates = max(1, int(completion_candidates or 1))
        elapsed = max(0.0, float(elapsed or 0.0))

        record = {
            "call_name": str(call_name or "unknown"),
            "elapsed_seconds": elapsed,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "decode_tps": (
                completion_tokens / elapsed
                if elapsed > 0 and completion_tokens > 0
                else 0.0
            ),
            "max_tokens": int(max_tokens or 0),
            "max_tokens_scope": "per_candidate",
            "completion_candidates": completion_candidates,
            "completion_tokens_scope": (
                "aggregate_across_candidates" if completion_candidates > 1 else "single_candidate"
            ),
            "min_tokens": int(min_tokens or 0),
            "temperature": temperature,
            "top_p": top_p,
            "thinking_enabled": bool(thinking_enabled),
            "reasoning_tokens": reasoning_tokens,
            "response_format": (
                "json_schema"
                if isinstance(response_format, dict)
                and response_format.get("type") == "json_schema"
                else (
                    response_format.get("type")
                    if isinstance(response_format, dict)
                    else None
                )
            ),
            "finish_reason": str(finish_reason or ""),
            "stop_reason": (str(stop_reason) if stop_reason is not None else ""),
            "cache_hit": bool(cache_hit),
            "error": str(error or ""),
        }

        calls = self._qwen_telemetry.setdefault("calls", [])
        calls.append(record)

        self._qwen_telemetry["total_elapsed_seconds"] += elapsed
        self._qwen_telemetry["prompt_tokens"] += prompt_tokens
        self._qwen_telemetry["completion_tokens"] += completion_tokens
        if cache_hit:
            self._qwen_telemetry["cache_hits"] += 1

        if "retry" in str(call_name).lower():
            self._qwen_telemetry["retries"] += 1

        print(
            "[QWEN]",
            call_name,
            f"elapsed={elapsed:.2f}s",
            f"prompt_tokens={prompt_tokens}",
            f"completion_tokens={completion_tokens}",
            f"reasoning_tokens={reasoning_tokens}" if reasoning_tokens else "",
            f"total_tokens={prompt_tokens + completion_tokens}",
            f"decode_tps_aggregate={record['decode_tps']:.2f}",
            (f"candidates={completion_candidates}" if completion_candidates > 1 else "candidates=1"),
            (f"max_tokens_per_candidate={int(max_tokens or 0)}" if completion_candidates > 1
             else f"max_tokens={int(max_tokens or 0)}"),
            f"min_tokens={int(min_tokens or 0)}" if int(min_tokens or 0) > 0 else "",
            (f"finish_reason={record['finish_reason']}" if record["finish_reason"] else ""),
            (f"stop_reason={record['stop_reason']}" if record["stop_reason"] else ""),
            (f"cache_hit={cache_hit}" if cache_hit else ""),
            (f"error={error}" if error else ""),
            flush=True,
        )

    def _trace_call(
        self,
        call_name: str,
        system_prompt: str,
        user_prompt: str,
        response,
        elapsed: float,
        error: str = "",
        response_format=None,
    ) -> None:
        if self._trace_dir is None:
            return

        raw_content = ""
        if isinstance(response, dict):
            try:
                message = response["choices"][0]["message"]
                raw_content = str(message.get("content") or "")
            except Exception:
                raw_content = ""

        reasoning_tokens = 0
        safe_response = response
        if isinstance(response, dict):
            try:
                usage = response.get("usage", {}) or {}
                details = usage.get("completion_tokens_details", {}) or {}
                reasoning_tokens = int(
                    details.get("reasoning_tokens", 0)
                    or details.get("reasoning", 0)
                    or 0
                )
            except Exception:
                reasoning_tokens = 0
            try:
                safe_response = deepcopy(response)
                message = safe_response["choices"][0]["message"]
                if isinstance(message, dict):
                    # Never persist chain-of-thought in trace files.
                    message.pop("reasoning_content", None)
                    message.pop("reasoning", None)
            except Exception:
                safe_response = {"omitted": "raw_response_unavailable"}

        payload = {
            "call_name": call_name,
            "elapsed_seconds": elapsed,
            "error": error,
            "response_format": response_format,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "raw_content": raw_content,
            "reasoning_tokens": reasoning_tokens,
            "raw_response": safe_response,
        }
        digest = hashlib.sha256(
            (
                self._cache_namespace
                + "\n"
                + call_name
                + "\n"
                + system_prompt
                + "\n"
                + user_prompt
            ).encode("utf-8")
        ).hexdigest()
        path = self._trace_dir / f"{call_name.replace(':', '_')}_{digest[:16]}.json"
        try:
            path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            print(
                "[QWEN]",
                "trace_write_failed",
                call_name,
                str(exc),
                flush=True,
            )

    def _cache_key(
        self,
        call_name: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict | None,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        json_mode: bool,
        disable_thinking: bool,
        seed: int | None = None,
        creative: bool = False,
    ) -> str:
        try:
            model_name = self._vllm_model_name()
        except Exception:
            model_name = "unknown"
        material = json.dumps(
            {
                "namespace": self._cache_namespace,
                "call_name": call_name,
                "system": system_prompt,
                "user": user_prompt,
                "schema": response_schema,
                "model": model_name,
                "model_path": str(self._model_path) if getattr(self, "_model_path", None) else "",
                "model_artifact_fingerprint": self._model_artifact_fingerprint(),
                "vllm_version": DIRECTOR_VLLM_VERSION,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_tokens": int(max_tokens),
                "json_mode": bool(json_mode),
                "disable_thinking": bool(disable_thinking),
                "creative_sampling": bool(creative),
                "conversion_top_k": int(DIRECTOR_CONVERSION_TOP_K) if creative else None,
                "conversion_min_p": float(DIRECTOR_CONVERSION_MIN_P) if creative else None,
                "conversion_presence_penalty": float(DIRECTOR_CONVERSION_PRESENCE_PENALTY) if creative else None,
                "generation_config": str(DIRECTOR_VLLM_GENERATION_CONFIG),
                "tensor_parallel": int(DIRECTOR_VLLM_TENSOR_PARALLEL_SIZE),
                "max_model_len": int(DIRECTOR_VLLM_MAX_MODEL_LEN),
                "seed": int(DIRECTOR_VLLM_SEED if seed is None else seed),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(
            material.encode("utf-8")
        ).hexdigest()

    def _cache_read(
        self,
        key: str,
        *,
        call_name: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict | None,
    ) -> dict | None:
        """Read only cache entries matching this exact request and valid schema.

        Cache entries are an optimization, never a validation boundary. Older,
        truncated, manually modified or mismatched entries are discarded and the
        request proceeds to vLLM normally.
        """
        if self._cache_dir is None:
            return None
        path = self._cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("cache payload is not an object")
            if payload.get("namespace") != self._cache_namespace:
                raise ValueError("cache namespace mismatch")
            if payload.get("call_name") != call_name:
                raise ValueError("cache call-name mismatch")
            if payload.get("system_prompt") != system_prompt:
                raise ValueError("cache system prompt mismatch")
            if payload.get("user_prompt") != user_prompt:
                raise ValueError("cache user prompt mismatch")
            expected_schema_hash = hashlib.sha256(
                json.dumps(response_schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest() if response_schema is not None else ""
            if payload.get("response_schema_sha256", "") != expected_schema_hash:
                raise ValueError("cache response-schema mismatch")
            result = payload.get("parsed")
            if not isinstance(result, dict):
                raise ValueError("cached parsed result is not an object")
            if response_schema is not None:
                self._validate_json_schema(result, response_schema)
            return result
        except Exception as exc:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            if _verbose():
                print(f"[QWEN] cache_entry_ignored call={call_name}: {type(exc).__name__}: {exc}", flush=True)
            return None

    def _cache_write(
        self,
        key: str,
        parsed: dict,
        *,
        call_name: str,
        system_prompt: str,
        user_prompt: str,
        elapsed: float,
        raw_content: str,
        response_schema: dict | None,
    ) -> None:
        if self._cache_dir is None:
            return
        path = self._cache_dir / f"{key}.json"
        payload = {
            "namespace": self._cache_namespace,
            "call_name": call_name,
            "response_schema_sha256": hashlib.sha256(
                json.dumps(response_schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest() if response_schema is not None else "",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "elapsed_seconds": elapsed,
            "raw_content": raw_content,
            "parsed": parsed,
        }
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            encoded = json.dumps(payload, indent=2, ensure_ascii=False)
            with temporary.open("w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except Exception as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            print(
                "[QWEN]",
                "cache_write_failed",
                call_name,
                str(exc),
                flush=True,
            )

    @staticmethod
    def _checkpoint_shard_paths(qwen_path: Path) -> list[Path]:
        """Resolve every safetensors shard named by the checkpoint index."""
        index_path = Path(qwen_path) / "model.safetensors.index.json"
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FileNotFoundError(f"Invalid or missing Qwen safetensors index: {index_path}") from exc
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"Qwen safetensors index has no non-empty weight_map: {index_path}")
        shard_names = sorted({str(name).strip() for name in weight_map.values() if str(name).strip()})
        if not shard_names:
            raise RuntimeError(f"Qwen safetensors index contains no shard filenames: {index_path}")
        root = Path(qwen_path).resolve()
        shards: list[Path] = []
        for name in shard_names:
            relative = Path(name)
            if relative.is_absolute() or len(relative.parts) != 1 or relative.name != name or not name.endswith(".safetensors"):
                raise RuntimeError(f"Unsafe or invalid shard name in Qwen index: {name!r}")
            shard = (root / relative).resolve()
            if shard.parent != root or not shard.is_file():
                raise FileNotFoundError(f"Qwen checkpoint shard referenced by index is missing: {shard}")
            shards.append(shard)
        return shards

    @classmethod
    def _checkpoint_shard_summary(cls, qwen_path: Path) -> dict[str, int]:
        shards = cls._checkpoint_shard_paths(qwen_path)
        sizes = [int(path.stat().st_size) for path in shards]
        return {
            "shard_count": len(shards),
            "total_shard_bytes": sum(sizes),
            "largest_shard_bytes": max(sizes, default=0),
        }

    def _model_artifact_fingerprint(self) -> str:
        """Return a content identity for the exact local Qwen checkpoint and runtime.

        Kaggle input datasets are immutable during a notebook run. Hash the small
        identity/configuration files, and fingerprint the large immutable weight
        shards by stable filesystem metadata. This avoids rereading ~9.3 GiB of
        checkpoint weights merely to create a request-cache key. Non-Kaggle paths
        retain full content hashing because they may be mutable.
        """
        cached = getattr(self, "_artifact_fingerprint_cache", None)
        if cached:
            return str(cached)
        root = Path(getattr(self, "_source_model_path", None) or self._model_path).resolve()
        identity_names = (
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "generation_config.json",
        )
        file_hashes: dict[str, str] = {}
        for relative in identity_names:
            path = root / relative
            if path.is_file():
                file_hashes[relative] = _chunked_file_sha256(path)

        shard_paths = self._checkpoint_shard_paths(root)
        if root.is_relative_to(KAGGLE_INPUT_ROOT):
            shard_identity = {}
            for path in shard_paths:
                stat = path.stat()
                shard_identity[path.relative_to(root).as_posix()] = {
                    "size": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                    "inode": int(getattr(stat, "st_ino", 0)),
                    "device": int(stat.st_dev),
                }
        else:
            shard_identity = {
                path.relative_to(root).as_posix(): _chunked_file_sha256(path)
                for path in shard_paths
            }

        try:
            config_data = json.loads((root / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            config_data = {}
        revision = str(
            config_data.get("_commit_hash")
            or config_data.get("transformers_version")
            or "content-addressed"
        ) if isinstance(config_data, dict) else "content-addressed"

        payload = {
            "model_name": self._vllm_model_name(),
            "model_revision": revision,
            "vllm_version": DIRECTOR_VLLM_VERSION,
            "context": int(DIRECTOR_VLLM_MAX_MODEL_LEN),
            "identity_files_sha256": file_hashes,
            "weight_shards_identity": shard_identity,
        }
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self._artifact_fingerprint_cache = fingerprint
        self._model_identity = {
            "model_name": str(payload["model_name"]),
            "model_revision": str(revision),
            "model_fingerprint": fingerprint,
            "vllm_version": str(DIRECTOR_VLLM_VERSION),
            "context_length": str(DIRECTOR_VLLM_MAX_MODEL_LEN),
        }
        return fingerprint

    @staticmethod
    def _find_model() -> Path:
        """Validate the exact checkpoint directory declared in model_paths.yaml."""
        path = Path(DIRECTOR_MODEL_PATH).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(
                "The Director checkpoint directory configured in "
                f"configs/model_paths.yaml does not exist: {path}. "
                "No alternate-path search or environment override is performed."
            )

        for required in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
            if not (path / required).is_file():
                raise FileNotFoundError(
                    f"Configured Qwen3-14B-AWQ checkpoint is incomplete at {path}: missing {required}."
                )

        QwenDirectorRuntimeMixin._checkpoint_shard_paths(path)
        return path

    @classmethod
    def _resolve_safetensors_strategy(cls, qwen_path: Path) -> str:
        """Pick the safetensors loader.

        - The configured Kaggle input checkpoint is read directly; lazy mmap is the
          production default because eager loading multiplies host-RAM pressure by TP.
        - An explicit eager override is allowed only when the container has measured
          RAM headroom; otherwise it safely resolves to lazy.
        An explicit H3_DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY is always honoured.
        """
        configured = DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY
        if configured != "eager" or os.getenv("H3_DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY", "").strip():
            return configured
        if not qwen_path.resolve().is_relative_to(KAGGLE_INPUT_ROOT):
            print("[QWEN] safetensors_load_strategy=lazy (checkpoint is on the immutable Kaggle input mount; eager would only add RAM pressure)", flush=True)
            return "lazy"
        try:
            shard = int(cls._checkpoint_shard_summary(qwen_path)["largest_shard_bytes"])
            director = __import__("planner.config", fromlist=["RUNTIME"]).RUNTIME["director"]
            factor = float(director["eager_ram_safety_factor"])
            reserve = float(director["eager_ram_warning_reserve_gib"]) * (1024 ** 3)
            required = int(int(DIRECTOR_VLLM_TENSOR_PARALLEL_SIZE) * shard * factor + reserve)
            available = cls._container_available_memory()
        except Exception as exc:
            print(f"[QWEN] safetensors_load_strategy=lazy (eager headroom could not be measured: {exc})", flush=True)
            return "lazy"
        if available < required:
            print(
                "[QWEN] safetensors_load_strategy=lazy "
                f"(eager needs ~{required / 2**30:.1f} GiB free RAM, container has {available / 2**30:.1f} GiB)",
                flush=True,
            )
            return "lazy"
        return "eager"

    def _validate_model_context(self, model_data: list[dict], *, external_server: bool) -> int:
        """Validate the served model context, requiring an explicit assertion for external servers."""
        model_name = self._vllm_model_name()
        entry = next(
            (item for item in model_data if str(item.get("id", "")) == model_name),
            None,
        )
        if not isinstance(entry, dict):
            raise RuntimeError(f"vLLM does not advertise the expected served model {model_name!r}.")
        observed = entry.get("max_model_len")
        if observed is not None:
            try:
                observed_context = int(observed)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"vLLM returned an invalid max_model_len: {observed!r}.") from exc
        elif external_server:
            configured = os.getenv("H3_DIRECTOR_VLLM_EXTERNAL_MAX_MODEL_LEN", "").strip()
            if not configured:
                raise RuntimeError(
                    "The external vLLM /v1/models response does not expose max_model_len. "
                    "Set H3_DIRECTOR_VLLM_EXTERNAL_MAX_MODEL_LEN to the context configured on that server."
                )
            try:
                observed_context = int(configured)
            except ValueError as exc:
                raise RuntimeError("H3_DIRECTOR_VLLM_EXTERNAL_MAX_MODEL_LEN must be a positive integer.") from exc
        else:
            # vLLM's OpenAI model response may omit this non-standard field for an owned
            # server. We launched it ourselves with the exact configured --max-model-len.
            observed_context = int(DIRECTOR_VLLM_MAX_MODEL_LEN)
        expected = int(DIRECTOR_VLLM_MAX_MODEL_LEN)
        if observed_context != expected:
            raise RuntimeError(
                f"vLLM context mismatch for {model_name!r}: server={observed_context}, configured={expected}."
            )
        return observed_context

    def _structured_output_smoke_test(self, session: requests.Session) -> None:
        """Verify the live engine can perform one small JSON-schema constrained completion."""
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "h3_director_startup_smoke",
                "schema": schema,
                "strict": False,
            },
        }
        payload = {
            "model": self._vllm_model_name(),
            "messages": [
                {"role": "system", "content": "Return only the requested JSON object."},
                {"role": "user", "content": "Return exactly {\"ok\":true}."},
            ],
            "temperature": 0,
            "top_p": 1,
            "max_tokens": 12,
            "seed": int(DIRECTOR_VLLM_SEED),
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": response_format,
        }
        try:
            response = session.post(
                self._vllm_base_url() + "/chat/completions",
                json=payload,
                timeout=float(os.getenv("H3_DIRECTOR_VLLM_SMOKE_TIMEOUT") or setting("director.smoke_timeout_seconds")),
            )
            response.raise_for_status()
            body = response.json()
            content = str(body["choices"][0]["message"].get("content", ""))
            parsed = json.loads(content)
            if parsed != {"ok": True}:
                raise RuntimeError(f"Unexpected structured-output smoke result: {parsed!r}.")
        except Exception as exc:
            raise RuntimeError(
                "vLLM passed liveness/readiness checks but failed the structured JSON output smoke test: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _wait_for_vllm(
        self,
        session: requests.Session,
        process: subprocess.Popen | None,
        *,
        external_server: bool = False,
    ) -> None:
        base_url = self._vllm_base_url().rsplit("/v1", 1)[0]
        health_url = base_url + "/health"
        generation_ready_url = base_url + "/health_generate?timeout_s=20"
        models_url = self._vllm_base_url() + "/models"
        version_url = base_url + "/version"
        deadline = time.monotonic() + float(
            os.getenv("H3_DIRECTOR_VLLM_STARTUP_TIMEOUT") or setting("director.startup_timeout_seconds")
        )

        last_error = ""
        health_ok = False
        generation_ready_ok = False
        model_ok = False
        version_ok = False
        context_ok = False
        while time.monotonic() < deadline:
            health_ok = False
            generation_ready_ok = False
            model_ok = False
            version_ok = False
            context_ok = False
            if process is not None and process.poll() is not None:
                log_path = Path(getattr(self, "_vllm_log_path", ""))
                log_tail = ""
                if log_path.is_file():
                    try:
                        lines = log_path.read_text(errors="replace").splitlines()
                        log_tail = "\n".join(lines[-120:])
                    except Exception:
                        log_tail = "<unable to read vLLM startup log>"
                raise RuntimeError(
                    "vLLM Director server exited during startup "
                    f"with code {process.returncode}. See {log_path or 'vLLM log'}.\n"
                    "Last vLLM log lines:\n"
                    f"{log_tail}"
                )
            try:
                response = session.get(health_url, timeout=5)
                health_ok = response.status_code == 200
                if not health_ok:
                    last_error = f"health HTTP {response.status_code}: {response.text[:500]}"
            except Exception as exc:
                last_error = f"health {type(exc).__name__}: {exc}"
            try:
                response = session.get(models_url, timeout=5)
                if response.status_code == 200:
                    data = response.json().get("data", [])
                    model_ok = bool(data) and self._vllm_model_name() in {
                        str(item.get("id", "")) for item in data
                    }
                    if model_ok:
                        try:
                            self._validate_model_context(data, external_server=external_server)
                            context_ok = True
                        except RuntimeError as exc:
                            last_error = str(exc)
                else:
                    last_error = f"models HTTP {response.status_code}: {response.text[:500]}"
            except Exception as exc:
                last_error = f"models {type(exc).__name__}: {exc}"
            try:
                response = session.get(version_url, timeout=5)
                if response.status_code == 200:
                    version_data = response.json()
                    observed_version = str(version_data.get("version", "")).strip() if isinstance(version_data, dict) else ""
                    version_ok = observed_version == DIRECTOR_VLLM_VERSION
                    if not version_ok:
                        last_error = f"vLLM version mismatch: observed={observed_version!r}, expected={DIRECTOR_VLLM_VERSION!r}"
                else:
                    last_error = f"version HTTP {response.status_code}: {response.text[:500]}"
            except Exception as exc:
                last_error = f"version {type(exc).__name__}: {exc}"

            if health_ok and model_ok and context_ok and version_ok:
                try:
                    # vLLM's readiness endpoint checks every engine rank,
                    # unlike /health which only proves process liveness.
                    ready_response = session.get(generation_ready_url, timeout=30)
                    generation_ready_ok = ready_response.status_code == 200
                    if not generation_ready_ok:
                        last_error = (
                            f"generation readiness HTTP {ready_response.status_code}: "
                            f"{ready_response.text[:1000]}"
                        )
                except Exception as exc:
                    last_error = f"generation readiness {type(exc).__name__}: {exc}"
                if generation_ready_ok:
                    return
            time.sleep(1.0)

        raise RuntimeError(
            "Timed out waiting for the Qwen3-14B-AWQ vLLM server. "
            f"health_ok={health_ok}, generation_ready_ok={generation_ready_ok}, "
            f"model_ok={model_ok}, context_ok={context_ok}, version_ok={version_ok}, "
            f"last_error={last_error}. Log: {getattr(self, '_vllm_log_path', 'unknown')}"
        )

    def _vllm_server_log_path(self) -> Path:
        return Path(DIRECTOR_VLLM_LOG_PATH).expanduser()

    def load(
        self,
    ) -> None:
        global _SHARED_VLLM_PROCESS, _SHARED_VLLM_LOG_HANDLE, _SHARED_VLLM_LOG_PATH
        global _SHARED_VLLM_TOKENIZER, _SHARED_VLLM_PROJECT_ROOT, _SHARED_VLLM_LEASE_OWNER
        global _LAST_QWEN_MODEL_IDENTITY

        _SHARED_VLLM_PROJECT_ROOT = self.project_root
        if not self.available:
            return

        if self._vllm_session is not None:
            return

        _LAST_QWEN_MODEL_IDENTITY = {}
        with _SHARED_VLLM_LOCK, _h3_vllm_startup_lock(self.project_root):
            session = requests.Session()
            model_name = self._vllm_model_name()

            try:
                reuse_timeout = float(
                    os.getenv("H3_DIRECTOR_VLLM_REUSE_TIMEOUT") or setting("director.reuse_timeout_seconds")
                )
            except (TypeError, ValueError):
                reuse_timeout = float(setting("director.reuse_timeout_seconds"))
            reuse_timeout = max(1.0, reuse_timeout)

            health_url = self._vllm_base_url().rsplit("/v1", 1)[0] + "/health"
            models_url = self._vllm_base_url() + "/models"
            version_url = self._vllm_base_url().rsplit("/v1", 1)[0] + "/version"
            external_server = os.getenv("H3_DIRECTOR_VLLM_EXTERNAL", "0").strip().lower() in {
                "1", "true", "yes", "on"
            }
            base_url_override = os.getenv("H3_DIRECTOR_VLLM_BASE_URL", "").strip()
            if base_url_override and not external_server:
                session.close()
                raise RuntimeError(
                    "H3_DIRECTOR_VLLM_BASE_URL is only valid with H3_DIRECTOR_VLLM_EXTERNAL=1. "
                    "An application-owned vLLM server binds to DIRECTOR_VLLM_HOST/DIRECTOR_VLLM_PORT."
                )
            if not external_server:
                managed_pids = set(_h3_find_vllm_pids(self.project_root))
                unowned_pids = [
                    pid for pid in _h3_find_vllm_processes()
                    if pid not in managed_pids
                ]
                if unowned_pids:
                    session.close()
                    raise RuntimeError(
                        "A local vLLM server process is already loading or running "
                        f"without a valid application ownership lease (PIDs: {unowned_pids}). "
                        "Stop it manually or restart Qwen through this application; it will not be terminated automatically."
                    )
            if not external_server and not self._vllm_server_log_path().exists() and _h3_find_vllm_pids(self.project_root):
                # The project folder (and the server log inside it) was deleted and re-created while a server from
                # the earlier run kept running. That server writes to a deleted file, so no log would ever appear.
                # Restart it: a fresh server logs into the new project folder, exactly like a first run.
                print("[QWEN] Director server from an earlier run has lost its log file; restarting it so the log is written", flush=True)
                _h3_kill_stray_vllm("its log file was deleted with the previous project folder", project_root=self.project_root)
            shared_process_alive = (
                _SHARED_VLLM_PROCESS is not None
                and _SHARED_VLLM_PROCESS.poll() is None
            )
            reuse_deadline = time.monotonic() + reuse_timeout
            last_error = ""
            # External endpoints may be remote; never probe the local bind port
            # when attachment mode is explicitly selected.
            _h3_port_open_initial = (
                False if external_server else _h3_probe_host(DIRECTOR_VLLM_HOST, DIRECTOR_VLLM_PORT)
            )
            # H3_AUTOFIX_UNCONDITIONAL_PREFLIGHT_V1
            # H3_V51: a server left from an aborted or finished run may still be loading (its port opens only at the end); wait for it instead of failing or starting a second one.
            _h3_waiting_stray = False
            if not external_server and _h3_find_vllm_pids(self.project_root):
                try:
                    _h3_healthy = session.get(health_url, timeout=1.5).status_code == 200
                except Exception:
                    _h3_healthy = False
                if not _h3_healthy:
                    _h3_waiting_stray = True
                    _h3_port_open_initial = True
                    try:
                        _h3_wait = float(os.getenv("H3_DIRECTOR_VLLM_STARTUP_TIMEOUT") or setting("director.startup_timeout_seconds"))
                    except (TypeError, ValueError):
                        _h3_wait = float(setting("director.startup_timeout_seconds"))
                    reuse_deadline = time.monotonic() + _h3_wait
                    print("[QWEN] a vLLM Director server from an earlier run is still starting; waiting for it instead of restarting", flush=True)
            while _h3_port_open_initial and time.monotonic() < reuse_deadline:
                try:
                    health = session.get(health_url, timeout=1.5)
                    if health.status_code == 200:
                        models = session.get(models_url, timeout=1.5)
                        if models.status_code == 200:
                            data = models.json().get("data", [])
                            if data and model_name in {
                                str(item.get("id", "")) for item in data
                            }:
                                version_response = session.get(version_url, timeout=1.5)
                                version_data = version_response.json() if version_response.status_code == 200 else {}
                                observed_server_version = str(version_data.get("version", "")).strip() if isinstance(version_data, dict) else ""
                                if observed_server_version != DIRECTOR_VLLM_VERSION:
                                    last_error = (
                                        f"running vLLM version={observed_server_version!r}; "
                                        f"expected={DIRECTOR_VLLM_VERSION!r}"
                                    )
                                    if not external_server:
                                        _h3_kill_stray_vllm("stale vLLM version", project_root=self.project_root)
                                        _h3_port_open_initial = False
                                        break
                                    raise RuntimeError(last_error)
                                try:
                                    self._validate_model_context(data, external_server=external_server)
                                except RuntimeError as exc:
                                    last_error = str(exc)
                                    if not external_server:
                                        _h3_kill_stray_vllm("stale vLLM context", project_root=self.project_root)
                                        _h3_waiting_stray = False
                                        break
                                    raise
                                # Do not trust a fast /health + /models reuse alone.
                                ready = session.get(
                                    self._vllm_base_url().rsplit("/v1", 1)[0] + "/health_generate?timeout_s=20",
                                    timeout=30,
                                )
                                if ready.status_code != 200:
                                    last_error = f"generation readiness HTTP {ready.status_code}: {ready.text[:1000]}"
                                    if external_server:
                                        raise RuntimeError(last_error)
                                    time.sleep(0.5)
                                    continue
                                managed_lease = _h3_read_managed_vllm_lease()
                                if (
                                    _SHARED_VLLM_PROCESS is None
                                    and managed_lease is None
                                    and not external_server
                                ):
                                    raise RuntimeError(
                                        "Found a healthy vLLM server that is not owned by this application. "
                                        "Set H3_DIRECTOR_VLLM_EXTERNAL=1 to attach explicitly, and set "
                                        "H3_DIRECTOR_VLLM_EXTERNAL_MAX_MODEL_LEN if /v1/models omits the context length."
                                    )
                                self._structured_output_smoke_test(session)
                                tokenizer = _SHARED_VLLM_TOKENIZER
                                if tokenizer is None:
                                    from transformers import AutoTokenizer
                                    tokenizer = AutoTokenizer.from_pretrained(
                                        str(self._model_path),
                                        local_files_only=True,
                                        trust_remote_code=True,
                                        use_fast=True,
                                    )
                                # A reused keep-alive server is still a successful model load;
                                # capture the exact local checkpoint identity before exposing it.
                                self._model_artifact_fingerprint()
                                _LAST_QWEN_MODEL_IDENTITY = dict(self._model_identity)
                                _SHARED_VLLM_TOKENIZER = tokenizer
                                self._tokenizer = tokenizer
                                self._vllm_session = session
                                self._vllm_process = _SHARED_VLLM_PROCESS
                                self._vllm_log_handle = None
                                self._vllm_log_path = _SHARED_VLLM_LOG_PATH
                                print(
                                    "[QWEN] vLLM Director reused",
                                    f"model={model_name}",
                                    f"pid={_SHARED_VLLM_PROCESS.pid if _SHARED_VLLM_PROCESS is not None else 'external'}",
                                    f"reason={'shared-process' if shared_process_alive else 'keep-alive/external'}",
                                    flush=True,
                                )
                                return
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                if _h3_waiting_stray and not _h3_find_vllm_pids(self.project_root):
                    print("[QWEN] the earlier vLLM server exited; starting a fresh one", flush=True)
                    _h3_waiting_stray = False
                    break
                time.sleep(0.5)

            if external_server:
                try:
                    self._wait_for_vllm(session, None, external_server=True)
                    self._structured_output_smoke_test(session)
                    tokenizer = _SHARED_VLLM_TOKENIZER
                    if tokenizer is None:
                        from transformers import AutoTokenizer
                        tokenizer = AutoTokenizer.from_pretrained(
                            str(self._model_path),
                            local_files_only=True,
                            trust_remote_code=True,
                            use_fast=True,
                        )
                    _SHARED_VLLM_TOKENIZER = tokenizer
                    self._tokenizer = tokenizer
                    self._model_artifact_fingerprint()
                    _LAST_QWEN_MODEL_IDENTITY = dict(self._model_identity)
                    self._vllm_session = session
                    self._vllm_process = None
                    self._vllm_log_handle = None
                    self._vllm_log_path = None
                except Exception:
                    session.close()
                    self._vllm_session = None
                    self._tokenizer = None
                    raise
                print(
                    "[QWEN] vLLM Director attached to external server",
                    f"model={model_name}",
                    flush=True,
                )
                return

            if _h3_waiting_stray and _h3_find_vllm_pids(self.project_root):
                print("[QWEN] the earlier vLLM server never became ready; stopping it and starting fresh", flush=True)
                _h3_kill_stray_vllm("startup wait expired", project_root=self.project_root)
            # H3_AUTOFIX_PORT_GUARD_V1: refuse to spawn on occupied-but-unhealthy port
            if _h3_probe_host(DIRECTOR_VLLM_HOST, DIRECTOR_VLLM_PORT):
                raise RuntimeError(
                    f"[H3_AUTOFIX_PORT_GUARD_V1] Port "
                    f"{DIRECTOR_VLLM_HOST}:{DIRECTOR_VLLM_PORT} is already occupied "
                    f"by a server that is not a healthy {model_name!r} instance. "
                    f"last_reuse_error={last_error!r}. "
                    f"Stop the offending process, or set H3_DIRECTOR_VLLM_EXTERNAL=1 to attach externally."
                )

            host = DIRECTOR_VLLM_HOST
            port = DIRECTOR_VLLM_PORT
            log_path = self._vllm_server_log_path()
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
            except Exception:
                session.close()
                raise

            stale_process = _SHARED_VLLM_PROCESS
            if stale_process is not None and stale_process.poll() is not None:
                _SHARED_VLLM_PROCESS = None
                stale_handle = _SHARED_VLLM_LOG_HANDLE
                _SHARED_VLLM_LOG_HANDLE = None
                if stale_handle is not None:
                    try:
                        stale_handle.close()
                    except Exception:
                        pass

            vllm_python = DIRECTOR_VLLM_ENV_DIR / "bin" / "python"
            if not vllm_python.is_file():
                session.close()
                raise RuntimeError(
                    "Qwen Director vLLM environment is missing: "
                    f"{vllm_python}. Run kaggle/bootstrap.py first."
                )

            # The inventory path stays authoritative for identity (served name, cache fingerprint).
            # Bootstrap stages a verified local copy so vLLM avoids slow FUSE random reads.
            self._source_model_path = Path(DIRECTOR_MODEL_PATH).expanduser().resolve()
            if not self._source_model_path.is_dir():
                session.close()
                raise FileNotFoundError(
                    f"Configured Qwen checkpoint does not exist: {self._source_model_path}"
                )
            if DIRECTOR_STAGE_LOCAL:
                ensure_staged(self._source_model_path, DIRECTOR_STAGE_ROOT, DIRECTOR_STAGE_THREADS)
            self._model_path, _origin = resolve_launch_path(
                self._source_model_path, DIRECTOR_STAGE_ROOT if DIRECTOR_STAGE_LOCAL else None
            )
            if DIRECTOR_STAGE_LOCAL and _origin == "source":
                print(
                    "[QWEN] WARNING: no complete local checkpoint copy; loading from the input path "
                    "(slow on FUSE, expect 10+ min). Staging failed or was disabled; see [STAGE] lines above.",
                    flush=True,
                )
            print(f"[QWEN] checkpoint_source={self._model_path} origin={_origin}", flush=True)

            max_batched_tokens = str(os.getenv("H3_DIRECTOR_VLLM_MAX_NUM_BATCHED_TOKENS") or setting("director.max_num_batched_tokens")).strip()

            command = [
                str(vllm_python),
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                str(self._model_path),
                "--host",
                host,
                "--port",
                str(port),
                "--served-model-name",
                model_name,
                "--tensor-parallel-size",
                str(DIRECTOR_VLLM_TENSOR_PARALLEL_SIZE),
                "--max-model-len",
                str(DIRECTOR_VLLM_MAX_MODEL_LEN),
                "--gpu-memory-utilization",
                str(DIRECTOR_VLLM_GPU_MEMORY_UTILIZATION),
                "--max-num-seqs",
                str(DIRECTOR_VLLM_MAX_NUM_SEQS),
                "--max-num-batched-tokens",
                str(max_batched_tokens),
                "--seed",
                str(DIRECTOR_VLLM_SEED),
                "--generation-config",
                DIRECTOR_VLLM_GENERATION_CONFIG,
                "--reasoning-parser",
                "qwen3",
                "--reasoning-config",
                json.dumps({
                    "reasoning_start_str": "<think>",
                    "reasoning_end_str": "</think>",
                }, ensure_ascii=False, separators=(",", ":")),
                "--trust-remote-code",
                "--disable-custom-all-reduce",
                # vLLM 0.34+ defaults: block size 64 (set explicitly so it never changes silently) and an
                # extensible KV cache with gpu_memory_utilization 1.0. Keep the 0.82 fraction's fixed KV sizing.
                "--block-size",
                "64",
                "--disable-extensible-kv-cache",
            ]
            if DIRECTOR_VLLM_ENABLE_PREFIX_CACHING:
                command.append("--enable-prefix-caching")

            enforce_eager_base_val = "1" if DIRECTOR_VLLM_ENFORCE_EAGER else "0"
            if enforce_eager_base_val in {"1", "true", "yes", "on"}:
                command.append("--enforce-eager")
            elif not DIRECTOR_VLLM_JIT_WARMUP:
                command.extend(["--kernel-config", json.dumps({"enable_jit_warmup": False}, separators=(",", ":"))])

            safetensors_strategy = self._resolve_safetensors_strategy(self._model_path)
            self._effective_safetensors_strategy = safetensors_strategy
            command.extend([
                "--safetensors-load-strategy",
                safetensors_strategy,
            ])
            print(
                f"[QWEN] safetensors_load_strategy={safetensors_strategy} "
                f"vllm={DIRECTOR_VLLM_VERSION} enforce_eager={DIRECTOR_VLLM_ENFORCE_EAGER} "
                f"jit_warmup={DIRECTOR_VLLM_JIT_WARMUP} prefix_caching={DIRECTOR_VLLM_ENABLE_PREFIX_CACHING}",
                flush=True,
            )

            kv_cache_memory_bytes = os.getenv(
                "H3_DIRECTOR_VLLM_KV_CACHE_MEMORY_BYTES",
                "",
            ).strip()
            if kv_cache_memory_bytes:
                if not kv_cache_memory_bytes.isdigit() or int(kv_cache_memory_bytes) <= 0:
                    session.close()
                    raise RuntimeError(
                        "H3_DIRECTOR_VLLM_KV_CACHE_MEMORY_BYTES must be a positive integer byte count."
                    )
                command.extend([
                    "--kv-cache-memory-bytes",
                    kv_cache_memory_bytes,
                ])

            cudagraph_capture_sizes = os.getenv(
                "H3_DIRECTOR_VLLM_CUDAGRAPH_CAPTURE_SIZES",
                "",
            ).strip()
            if cudagraph_capture_sizes:
                try:
                    capture_sizes = [
                        int(value.strip())
                        for value in cudagraph_capture_sizes.split(",")
                        if value.strip()
                    ]
                except ValueError as exc:
                    session.close()
                    raise RuntimeError(
                        "H3_DIRECTOR_VLLM_CUDAGRAPH_CAPTURE_SIZES must be a comma-separated list of positive integers."
                    ) from exc
                if not capture_sizes or any(value <= 0 for value in capture_sizes):
                    session.close()
                    raise RuntimeError(
                        "H3_DIRECTOR_VLLM_CUDAGRAPH_CAPTURE_SIZES must contain positive integers."
                    )
                if len(set(capture_sizes)) != len(capture_sizes):
                    session.close()
                    raise RuntimeError(
                        "H3_DIRECTOR_VLLM_CUDAGRAPH_CAPTURE_SIZES must not contain duplicates."
                    )
                capture_sizes = sorted(capture_sizes)
                command.extend([
                    "--compilation-config",
                    json.dumps(
                        {"cudagraph_capture_sizes": capture_sizes},
                        separators=(",", ":"),
                    ),
                ])

            child_env = _h3_director_child_environment()
            # Disable FlashInfer sampler probe on SM75 (T4) to use native paths cleanly.
            # H3_AUTOFIX_FORCE_AOT_LOAD_OFF_V1
            child_env["VLLM_FORCE_AOT_LOAD"] = "0"

            # Keep compilation caches at the repository-root path configured in
            # model_paths.yaml; do not fall back to a process-wide default cache.
            cache_path = Path(DIRECTOR_VLLM_CACHE_ROOT).expanduser().resolve()

            try:
                cache_path.mkdir(parents=True, exist_ok=True)
            except Exception:
                session.close()
                raise

            child_env["VLLM_CACHE_ROOT"] = str(cache_path / "vllm")
            child_env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_path / "torchinductor")
            child_env["TRITON_CACHE_DIR"] = str(cache_path / "triton")
            child_env["CUDA_CACHE_PATH"] = str(cache_path / "cuda")
            for cache_dir in (
                cache_path / "vllm",
                cache_path / "torchinductor",
                cache_path / "triton",
                cache_path / "cuda",
            ):
                cache_dir.mkdir(parents=True, exist_ok=True)

            startup_plan_value = os.getenv(
                "H3_DIRECTOR_VLLM_ENABLE_STARTUP_PLAN",
                "0",
            ).strip().lower()
            if startup_plan_value:
                if startup_plan_value not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
                    session.close()
                    raise RuntimeError(
                        "H3_DIRECTOR_VLLM_ENABLE_STARTUP_PLAN must be a boolean environment value."
                    )
                child_env["VLLM_ENABLE_STARTUP_PLAN"] = (
                    "1"
                    if startup_plan_value in {"1", "true", "yes", "on"}
                    else "0"
                )

            warmup_sampler_jit_value = os.getenv(
                "H3_DIRECTOR_VLLM_WARMUP_SAMPLER_JIT",
                "1",
            ).strip().lower()
            if warmup_sampler_jit_value not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
                session.close()
                raise RuntimeError(
                    "H3_DIRECTOR_VLLM_WARMUP_SAMPLER_JIT must be a boolean environment value."
                )
            warmup_sampler_jit = warmup_sampler_jit_value in {
                "1", "true", "yes", "on"
            }

            _startup_t0 = time.perf_counter()
            if _verbose(): print(
                "[QWEN] vLLM startup config",
                f"cache_root={cache_path or 'default(/root/.cache/vllm)'}",
                f"startup_plan={'1' if startup_plan_value in {'1', 'true', 'yes', 'on'} else '0'}",
                f"enforce_eager={enforce_eager_base_val in {'1', 'true', 'yes', 'on'}}",
                f"max_batched_tokens={max_batched_tokens}",
                f"cudagraph_capture_sizes={capture_sizes if cudagraph_capture_sizes else 'auto'}",
                f"kv_cache_memory_bytes={kv_cache_memory_bytes or 'auto'}",
                f"warmup_sampler_jit={warmup_sampler_jit}",
                flush=True,
            )

            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_handle = log_path.open("ab")
            except Exception:
                session.close()
                raise

            process = None
            owned_lease_owner = None
            # Record the log path before starting the process.
            self._vllm_log_path = log_path
            self._vllm_process = None
            try:
                process = subprocess.Popen(
                    command,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    env=child_env,
                    start_new_session=True,
                )
                lease = _h3_write_managed_vllm_lease(
                    process,
                    project_root=self.project_root,
                    model_name=model_name,
                    port=port,
                    log_path=log_path,
                )
                owned_lease_owner = str(lease["owner_id"])
                _SHARED_VLLM_LEASE_OWNER = owned_lease_owner
                _SHARED_VLLM_PROCESS = process
                _SHARED_VLLM_LOG_HANDLE = log_handle
                _SHARED_VLLM_LOG_PATH = log_path

                self._vllm_process = process
                self._vllm_log_handle = log_handle
                self._vllm_log_path = log_path
                self._vllm_session = session

                self._wait_for_vllm(
                    session,
                    process,
                    external_server=False,
                )
                self._structured_output_smoke_test(session)

                # Warm only the non-thinking structured-conversion sampler used by
                # StoryDirector. The removed local-Qwen prose/story-writing path had
                # a separate thinking sampler that is no longer part of this product.
                if warmup_sampler_jit:
                    warmup_url = self._vllm_base_url() + "/chat/completions"
                    conversion_warmup = {
                        "model": model_name,
                        "messages": [{"role": "user", "content": "Return the JSON object {\"ok\":true}."}],
                        "max_tokens": 16,
                        "temperature": float(DIRECTOR_SHOT_TEMPERATURE),
                        "top_p": float(DIRECTOR_SHOT_TOP_P),
                        "top_k": int(DIRECTOR_CONVERSION_TOP_K),
                        "min_p": float(DIRECTOR_CONVERSION_MIN_P),
                        "presence_penalty": float(DIRECTOR_CONVERSION_PRESENCE_PENALTY),
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    try:
                        _r = session.post(warmup_url, json=conversion_warmup, timeout=60)
                        _r.raise_for_status()
                        print("[QWEN] sampler-JIT warmup completed mode=structured_conversion", flush=True)
                    except Exception as _h3_exc:
                        print(f"[QWEN] sampler-JIT warmup warning mode=structured_conversion: {_h3_exc}", flush=True)

                if _SHARED_VLLM_TOKENIZER is None:
                    from transformers import AutoTokenizer
                    _SHARED_VLLM_TOKENIZER = AutoTokenizer.from_pretrained(
                        str(self._model_path),
                        local_files_only=True,
                        trust_remote_code=True,
                        use_fast=True,
                    )
                self._tokenizer = _SHARED_VLLM_TOKENIZER
                self._model_artifact_fingerprint()
                _LAST_QWEN_MODEL_IDENTITY = dict(self._model_identity)

                print(
                    "[QWEN] vLLM Director ready",
                    f"model={model_name}",
                    f"tp={DIRECTOR_VLLM_TENSOR_PARALLEL_SIZE}",
                    f"context={DIRECTOR_VLLM_MAX_MODEL_LEN}",
                    f"startup={time.perf_counter() - _startup_t0:.0f}s",
                    f"log={log_path}",
                    flush=True,
                )

            except Exception as exc:
                if _SHARED_VLLM_PROCESS is process:
                    _SHARED_VLLM_PROCESS = None
                    _SHARED_VLLM_LOG_HANDLE = None
                    _SHARED_VLLM_LOG_PATH = None
                if process is not None and process.poll() is None:
                    try:
                        pid = int(process.pid)
                        if os.getpgid(pid) == pid:
                            import signal as _sig
                            os.killpg(pid, _sig.SIGTERM)
                            try:
                                process.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                # Escalate only while the Popen leader is still
                                # alive and still heads the isolated group.
                                if process.poll() is None and os.getpgid(pid) == pid:
                                    os.killpg(pid, _sig.SIGKILL)
                                    process.wait(timeout=10)
                        else:
                            process.terminate()
                            process.wait(timeout=15)
                    except Exception:
                        # Never send a second group signal after losing the
                        # original leader identity; report the original error.
                        pass
                if owned_lease_owner:
                    _h3_remove_managed_vllm_lease(
                        owner_id=owned_lease_owner,
                    )
                    if _SHARED_VLLM_LEASE_OWNER == owned_lease_owner:
                        _SHARED_VLLM_LEASE_OWNER = None
                try:
                    log_handle.close()
                except Exception:
                    pass
                try:
                    session.close()
                except Exception:
                    pass
                self._vllm_process = None
                self._vllm_log_handle = None
                self._vllm_session = None
                self._tokenizer = None
                raise RuntimeError(
                    "Failed to initialize Qwen3-14B-AWQ vLLM director. "
                    f"Model: {self._model_path}\nError: {exc}"
                ) from exc

    def unload(
        self,
    ) -> None:
        session = self._vllm_session
        self._vllm_session = None

        if session is not None:
            try:
                session.close()
            except Exception:
                pass

        tokenizer = getattr(self, "_tokenizer", None)
        self._tokenizer = None
        if tokenizer is not None:
            if tokenizer is not _SHARED_VLLM_TOKENIZER:
                del tokenizer

        self._vllm_process = _SHARED_VLLM_PROCESS
        self._vllm_log_handle = None
        self._vllm_log_path = _SHARED_VLLM_LOG_PATH

        gc.collect()

        try:
            import torch
            if torch.cuda.is_available():
                pass
        except Exception:
            pass

    def _available_output_tokens(
        self,
        system_prompt: str,
        user_prompt: str,
        minimum_completion: int = 512,
        *,
        enable_thinking: bool = False,
    ) -> tuple[int, int]:
        """Compute the completion budget from the exact chat-template tokenization sent to vLLM.

        Counting the raw concatenated system/user strings undercounts the rendered ChatML prompt. The
        request path uses apply_chat_template, so the preflight must use the same method and thinking flag.
        """
        context = int(DIRECTOR_VLLM_MAX_MODEL_LEN)
        safety = 128
        tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Qwen director tokenizer is not loaded for context validation.")
        messages = [
            {"role": "system", "content": str(system_prompt or "")},
            {"role": "user", "content": str(user_prompt or "")},
        ]
        try:
            with _TOKENIZER_LOCK:
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=bool(enable_thinking),
                )
            # Some tokenizer versions return a plain list[int]; others return a BatchEncoding
            # mapping with input_ids and attention_mask. len(BatchEncoding) counts mapping keys
            # (often 2), not tokens. Always count the actual input_ids payload.
            if hasattr(encoded, "input_ids"):
                prompt_ids = encoded.input_ids
            elif isinstance(encoded, dict):
                prompt_ids = encoded.get("input_ids")
            else:
                prompt_ids = encoded
            if prompt_ids is None:
                raise TypeError("chat-template tokenizer result has no input_ids")
            if hasattr(prompt_ids, "tolist"):
                prompt_ids = prompt_ids.tolist()
            if isinstance(prompt_ids, tuple):
                prompt_ids = list(prompt_ids)
            if not isinstance(prompt_ids, (list, tuple)):
                raise TypeError(f"unsupported input_ids type: {type(prompt_ids).__name__}")
            # A single prompt may be wrapped as batch shape [1, sequence].
            while len(prompt_ids) == 1 and isinstance(prompt_ids[0], (list, tuple)):
                prompt_ids = prompt_ids[0]
            if prompt_ids and isinstance(prompt_ids[0], (list, tuple)):
                raise ValueError("unexpected multi-row batch in single-prompt chat template")
            prompt_tokens = int(len(prompt_ids))
        except Exception as exc:
            raise RuntimeError(
                "Unable to count the exact Qwen chat-template prompt before selecting a completion budget."
            ) from exc

        available = context - prompt_tokens - safety

        if available < minimum_completion:
            raise RuntimeError(
                "Qwen director prompt is too large "
                f"for the {context}-token context window.\n"
                f"Prompt tokens: {prompt_tokens}.\n"
                f"Available completion tokens: {available}."
            )

        return (
            prompt_tokens,
            min(
                int(
                    DIRECTOR_MAX_TOKENS
                ),
                available,
            ),
        )

    @staticmethod
    def _extract_json(
        text: str,
    ) -> dict:
        """Strictly decode one complete JSON object/array from a model reply.

        A fenced block or surrounding whitespace is accepted. Partial,
        unterminated, or trailing-garbage JSON is rejected instead of being
        silently salvaged into a misleading incomplete payload.
        """
        value = QwenDirectorRuntimeMixin._strip_thinking(text)
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value).strip()
        if not value:
            raise InvalidModelJsonError("Qwen director returned an empty JSON response.")

        try:
            result = json.loads(value)
            if isinstance(result, dict):
                return result
            if isinstance(result, list):
                return {"items": result}
            raise InvalidModelJsonError("Qwen director output must be a JSON object or array.")
        except json.JSONDecodeError as initial_error:
            first_error = initial_error

        start_index = next((index for index, char in enumerate(value) if char in "{["), -1)
        if start_index < 0:
            raise InvalidModelJsonError("Qwen director returned invalid JSON: no object or array found.") from first_error
        opening = value[start_index]
        close_char = "}" if opening == "{" else "]"
        depth = 0
        in_string = False
        escaped = False
        end_index = -1
        for index in range(start_index, len(value)):
            current = value[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
                continue
            if current == opening:
                depth += 1
            elif current == close_char:
                depth -= 1
                if depth == 0:
                    end_index = index
                    break
        if end_index < 0:
            # No finish_reason=length evidence exists here, so this is malformed model JSON,
            # not an output-token truncation. Only the runtime completion response can classify
            # a genuine token-limit truncation.
            raise InvalidModelJsonError(
                "Qwen director JSON response is incomplete or unterminated "
                f"(finish_reason not reported as length; opening {opening!r} at offset {start_index})."
            )
        trailing = value[end_index + 1:].strip()
        if trailing:
            raise InvalidModelJsonError(
                "Qwen director returned trailing content after the JSON value; "
                f"refusing partial extraction ({trailing[:120]!r})."
            )
        candidate = value[start_index:end_index + 1]
        try:
            result = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise InvalidModelJsonError(
                f"Qwen director returned invalid JSON ({exc.msg} at pos {exc.pos})."
            ) from exc
        if isinstance(result, dict):
            return result
        if isinstance(result, list):
            return {"items": result}
        raise InvalidModelJsonError("Qwen director output must be a JSON object or array.")

    @classmethod
    def _validate_json_schema(cls, payload, schema: dict, path: str = "$") -> None:
        """Validate a decoded payload against the JSON-Schema subset used by the Director.

        This catches schema-violating but syntactically valid Qwen output before
        downstream code treats a missing field as an empty value.
        """
        if not isinstance(schema, dict):
            return
        expected_type = schema.get("type")
        def type_ok(value, kind):
            if kind == "object":
                return isinstance(value, dict)
            if kind == "array":
                return isinstance(value, list)
            if kind == "string":
                return isinstance(value, str)
            if kind == "integer":
                return isinstance(value, int) and not isinstance(value, bool)
            if kind == "number":
                return isinstance(value, (int, float)) and not isinstance(value, bool)
            if kind == "boolean":
                return isinstance(value, bool)
            if kind == "null":
                return value is None
            return True
        if expected_type:
            kinds = expected_type if isinstance(expected_type, list) else [expected_type]
            if not any(type_ok(payload, kind) for kind in kinds):
                raise RuntimeError(
                    f"Qwen JSON schema violation at {path}: expected {expected_type}, "
                    f"got {type(payload).__name__}."
                )
        if "enum" in schema and payload not in schema["enum"]:
            raise RuntimeError(
                f"Qwen JSON schema violation at {path}: value {payload!r} not in {schema['enum']!r}."
            )
        if "const" in schema and payload != schema["const"]:
            raise RuntimeError(f"Qwen JSON schema violation at {path}: value must be {schema['const']!r}.")
        if isinstance(payload, str):
            if "minLength" in schema and len(payload) < int(schema["minLength"]):
                raise RuntimeError(
                    f"Qwen JSON schema violation at {path}: string shorter than {schema['minLength']}."
                )
            if "maxLength" in schema and len(payload) > int(schema["maxLength"]):
                raise RuntimeError(
                    f"Qwen JSON schema violation at {path}: string longer than {schema['maxLength']}."
                )
        if isinstance(payload, (int, float)) and not isinstance(payload, bool):
            if "minimum" in schema and payload < schema["minimum"]:
                raise RuntimeError(f"Qwen JSON schema violation at {path}: {payload} < minimum {schema['minimum']}.")
            if "maximum" in schema and payload > schema["maximum"]:
                raise RuntimeError(f"Qwen JSON schema violation at {path}: {payload} > maximum {schema['maximum']}.")
        if isinstance(payload, list):
            if "minItems" in schema and len(payload) < int(schema["minItems"]):
                raise RuntimeError(
                    f"Qwen JSON schema violation at {path}: array has {len(payload)} items; minItems={schema['minItems']}."
                )
            if "maxItems" in schema and len(payload) > int(schema["maxItems"]):
                raise RuntimeError(
                    f"Qwen JSON schema violation at {path}: array has {len(payload)} items; maxItems={schema['maxItems']}."
                )
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for index, item in enumerate(payload):
                    cls._validate_json_schema(item, item_schema, f"{path}[{index}]")
        if isinstance(payload, dict):
            for required in schema.get("required", []) or []:
                if required not in payload:
                    raise RuntimeError(
                        f"Qwen JSON schema violation at {path}: missing required property {required!r}."
                    )
            properties = schema.get("properties", {}) or {}
            for key, value in payload.items():
                if key in properties:
                    cls._validate_json_schema(value, properties[key], f"{path}.{key}")
                elif schema.get("additionalProperties") is False:
                    raise RuntimeError(
                        f"Qwen JSON schema violation at {path}: unexpected property {key!r}."
                    )
        for subkey in ("anyOf", "oneOf"):
            options = schema.get(subkey)
            if isinstance(options, list) and options:
                failures = []
                for option in options:
                    try:
                        cls._validate_json_schema(payload, option, path)
                        failures = []
                        break
                    except RuntimeError as exc:
                        failures.append(str(exc))
                if failures:
                    raise RuntimeError(
                        f"Qwen JSON schema violation at {path}: payload matched no {subkey} option "
                        f"({failures[0]})."
                    )

    @_with_faulthandler_watchdog
    def _post_chat(
        self,
        *,
        messages: list[dict],
        temperature: float,
        top_p: float,
        max_tokens: int,
        response_format: dict | None = None,
        min_tokens: int = 0,
        seed: int | None = None,
        creative: bool = False,
        enable_thinking: bool = False,
        n_samples: int = 1,
    ) -> dict:
        if self._vllm_session is None:
            raise RuntimeError("Qwen director model is not loaded.")

        requested_output_tokens = int(max_tokens)
        if requested_output_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {requested_output_tokens}.")
        tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Qwen director tokenizer is not loaded for context validation.")
        try:
            with _TOKENIZER_LOCK:
                prompt_ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=bool(enable_thinking),
                )
            prompt_token_count = len(prompt_ids)
        except Exception as exc:
            raise RuntimeError(
                "Unable to count the exact Qwen chat-template prompt before sending "
                "the vLLM request; refusing to risk context-window overflow."
            ) from exc
        context_limit = int(DIRECTOR_VLLM_MAX_MODEL_LEN)
        context_safety_tokens = 128
        if prompt_token_count + requested_output_tokens + context_safety_tokens > context_limit:
            raise RuntimeError(
                "Qwen Director request exceeds the configured context reservation: "
                f"prompt={prompt_token_count}, output={requested_output_tokens}, "
                f"safety={context_safety_tokens}, context={context_limit}."
            )

        payload = {
            "model": self._vllm_model_name(),
            "messages": messages,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
            "seed": int(DIRECTOR_VLLM_SEED if seed is None else seed),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if creative:
            # Apply the configured Qwen conversion sampler to the actual structured
            # story-to-production-JSON calls (not only to startup warm-up).
            payload["top_k"] = int(DIRECTOR_CONVERSION_TOP_K)
            payload["min_p"] = float(DIRECTOR_CONVERSION_MIN_P)
            payload["presence_penalty"] = float(DIRECTOR_CONVERSION_PRESENCE_PENALTY)
        if int(min_tokens or 0) > 0:
            payload["min_tokens"] = int(min_tokens)
        if response_format is not None:
            payload["response_format"] = response_format
        if int(n_samples or 1) > 1:
            payload["n"] = int(n_samples)

        url = self._vllm_base_url() + "/chat/completions"
        timeout = float(os.getenv("H3_DIRECTOR_VLLM_REQUEST_TIMEOUT") or setting("director.request_timeout_seconds"))
        try:
            response = self._vllm_session.post(url, json=payload, timeout=timeout)
        except Exception as exc:
            timeout_marker = f"{type(exc).__name__} {exc}".casefold()
            if isinstance(exc, TimeoutError) or "timeout" in timeout_marker or "timed out" in timeout_marker:
                raise RequestTimeoutError(
                    f"vLLM request timed out after {timeout}s: {type(exc).__name__}: {exc}"
                ) from exc
            raise TransportError(
                f"vLLM transport request failed: {type(exc).__name__}: {exc}"
            ) from exc
        # Deliberately do not retry a rejected completion with weakened sampling.
        # The pinned vLLM API supports top_k, min_p and presence_penalty;
        # contract and make a supposedly single-pass story issue two requests.
        if response.status_code >= 400:
            body = response.text[:4000]
            body_lower = body.casefold()
            if response.status_code == 400 and any(
                marker in body_lower
                for marker in ("grammar error", "json_schema", "response_format", "schema")
            ):
                raise RequestSchemaInvalidError(
                    f"vLLM rejected the request/response schema with HTTP {response.status_code}: {body}"
                )
            raise TransportError(
                f"vLLM request failed with HTTP {response.status_code}: {body}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise TransportError(
                "vLLM returned a non-JSON transport response."
            ) from exc

    @staticmethod
    def _normalize_response_format(response_schema: dict, call_name: str) -> tuple[dict, dict]:
        """Return (raw_json_schema, single_vllm_response_format_envelope).

        Accepts either a raw JSON Schema or an already-formed vLLM response_format
        envelope and normalizes it exactly once. Never nests a json_schema envelope
        inside another envelope.
        """
        if not isinstance(response_schema, dict):
            raise RequestSchemaInvalidError(
                f"Qwen structured-output schema for {call_name} must be a JSON object."
            )
        default_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(call_name or "director_json"))[:64] or "director_json"
        if response_schema.get("type") == "json_schema":
            envelope = response_schema.get("json_schema")
            if isinstance(envelope, dict) and isinstance(envelope.get("schema"), dict):
                raw_schema = envelope["schema"]
                name = str(envelope.get("name", "") or "").strip() or default_name
                strict_present = "strict" in envelope
                strict_value = bool(envelope.get("strict"))
            elif isinstance(response_schema.get("schema"), dict):
                raw_schema = response_schema["schema"]
                name = default_name
                strict_present = "strict" in response_schema
                strict_value = bool(response_schema.get("strict"))
            else:
                raise RequestSchemaInvalidError(
                    f"Qwen structured-output response_format for {call_name} is missing its inner schema."
                )
            if raw_schema.get("type") == "json_schema":
                raise RequestSchemaInvalidError(
                    f"Qwen structured-output schema for {call_name} is nested twice as json_schema."
                )
            normalized = {
                "type": "json_schema",
                "json_schema": {
                    "name": name,
                    "schema": raw_schema,
                },
            }
            if strict_present:
                normalized["json_schema"]["strict"] = strict_value
            return raw_schema, normalized
        raw_schema = response_schema
        if raw_schema.get("type") == "json_schema":
            raise RequestSchemaInvalidError(
                f"Qwen structured-output schema for {call_name} is malformed."
            )
        normalized = {
            "type": "json_schema",
            "json_schema": {
                "name": default_name,
                "schema": raw_schema,
            },
        }
        return raw_schema, normalized

    def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        minimum_completion: int = 512,
        temperature: float | None = None,
        top_p: float | None = None,
        call_name: str = "unknown",
        max_completion: int | None = None,
        json_mode: bool = True,
        disable_thinking: bool = True,
        response_schema: dict | None = None,
        seed: int | None = None,
        creative: bool = False,
    ) -> dict:
        if self._vllm_session is None:
            raise RuntimeError(
                "Qwen director model is not loaded."
            )

        if temperature is None:
            temperature = DIRECTOR_TEMPERATURE

        if top_p is None:
            top_p = DIRECTOR_TOP_P

        if disable_thinking:
            user_prompt = user_prompt.rstrip() + NO_THINK_SUFFIX

        prompt_tokens, max_tokens = self._available_output_tokens(
            system_prompt,
            user_prompt,
            minimum_completion=minimum_completion,
            enable_thinking=not disable_thinking,
        )
        preflight_prompt_tokens = prompt_tokens

        if max_completion is not None:
            max_tokens = min(
                max_tokens,
                int(max_completion),
            )

        if max_tokens <= 0:
            raise RuntimeError(
                f"No completion budget remains for {call_name}."
            )
        required_completion = (
            min(int(minimum_completion), int(max_completion))
            if max_completion is not None else int(minimum_completion)
        )
        if int(max_tokens) < required_completion:
            raise RuntimeError(
                f"Qwen Director preflight failed for {call_name}: effective completion budget "
                f"{max_tokens} is below the required minimum {required_completion} "
                f"(prompt_tokens={preflight_prompt_tokens} context={int(DIRECTOR_VLLM_MAX_MODEL_LEN)})."
            )

        print(
            f"[QWEN] token_budget call={call_name} context={int(DIRECTOR_VLLM_MAX_MODEL_LEN)} "
            f"prompt_tokens={prompt_tokens} configured_completion_cap="
            f"{int(max_completion) if max_completion is not None else int(DIRECTOR_MAX_TOKENS)} "
            f"effective_completion={max_tokens} safety_tokens=128 thinking={not disable_thinking}",
            flush=True,
        )

        raw_response_schema = None
        response_format = None
        if json_mode:
            if response_schema is None:
                raise RequestSchemaInvalidError(
                    f"No JSON schema supplied for {call_name}."
                )
            raw_response_schema, response_format = self._normalize_response_format(
                response_schema, call_name,
            )

        effective_seed = int(DIRECTOR_VLLM_SEED if seed is None else seed)
        cache_key = None
        if self._cache_dir is not None:
            cache_key = self._cache_key(
                call_name,
                system_prompt,
                user_prompt,
                raw_response_schema,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                json_mode=json_mode,
                disable_thinking=disable_thinking,
                seed=effective_seed,
                creative=creative,
            )
            cached = self._cache_read(
                cache_key,
                call_name=call_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_schema=raw_response_schema,
            )
            if cached is not None:
                self._record_qwen_call(
                    call_name=call_name,
                    elapsed=0.0,
                    max_tokens=0,
                    temperature=temperature,
                    top_p=top_p,
                    response_format=response_format,
                    cache_hit=True,
                )
                return cached

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        kwargs = {
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        if json_mode:
            kwargs["response_format"] = response_format

        started = time.perf_counter()
        response = None
        error_text = ""

        print(f"[QWEN] START {call_name}", flush=True)

        try:
            response = self._post_chat(
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                response_format=kwargs.get("response_format"),
                enable_thinking=not disable_thinking,
                seed=effective_seed,
                creative=creative,
            )
        except Exception as exc:
            error_text = (
                f"{type(exc).__name__}: {exc}"
            )
            raise
        finally:
            elapsed = (
                time.perf_counter()
                - started
            )

            usage = (
                response.get("usage", {})
                if isinstance(response, dict)
                else {}
            )

            prompt_tokens = int(
                usage.get("prompt_tokens", 0) or 0
            )
            if prompt_tokens and prompt_tokens != preflight_prompt_tokens:
                print(
                    f"[QWEN] token_budget_warning call={call_name} "
                    f"preflight_prompt_tokens={preflight_prompt_tokens} server_prompt_tokens={prompt_tokens} "
                    "(chat-template/tokenizer mismatch; inspect tokenizer and server model revision)",
                    flush=True,
                )
            completion_tokens = int(
                usage.get("completion_tokens", 0) or 0
            )
            finish_reason = ""
            stop_reason = None
            if isinstance(response, dict):
                try:
                    choice = response["choices"][0]
                    finish_reason = str(choice.get("finish_reason", "") or "")
                    stop_reason = choice.get("stop_reason")
                except (KeyError, IndexError, TypeError, AttributeError):
                    finish_reason = ""
                    stop_reason = None

            self._record_qwen_call(
                call_name=call_name,
                elapsed=elapsed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                response_format=kwargs.get("response_format"),
                finish_reason=finish_reason,
                stop_reason=stop_reason,
                error=error_text,
            )

            self._trace_call(
                call_name,
                system_prompt,
                user_prompt,
                response,
                elapsed,
                error_text,
                kwargs.get("response_format"),
            )

        try:
            content = str(
                response["choices"][0]["message"]["content"] or ""
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise InvalidModelJsonError(
                "Qwen director returned an unexpected completion structure."
            ) from exc

        # Never pass a clipped structured response to JSON recovery or planner
        # reconciliation: doing so can turn truncation into a misleading empty roster.
        if finish_reason == "length":
            raise QwenJsonTruncated(
                f"Qwen structured output hit the completion limit for {call_name} "
                f"(finish_reason=length; completion_limit={max_tokens} tokens; "
                f"output_chars={len(content)}) before producing a complete JSON response.",
                partial=content,
            )

        if not content.strip():
            raise InvalidModelJsonError(
                "Qwen returned an empty response."
            )

        if disable_thinking and re.search(
            r"<think>",
            content,
            flags=re.IGNORECASE,
        ):
            content = self._strip_thinking(content)

        try:
            parsed = self._extract_json(content)
        except QwenJsonTruncated:
            raise
        except InvalidModelJsonError:
            raise
        except Exception as exc:
            raise InvalidModelJsonError(
                f"Qwen JSON decode failed for {call_name} "
                f"(finish_reason={finish_reason or 'unknown'}, completion_tokens={completion_tokens}): {exc}"
            ) from exc

        if not parsed:
            raise InvalidModelJsonError(
                f"Qwen returned an empty JSON object for {call_name}."
            )
        if raw_response_schema is not None:
            try:
                self._validate_json_schema(parsed, raw_response_schema)
            except RuntimeError as exc:
                raise OutputSchemaInvalidError(
                    f"Qwen response for {call_name} did not match the requested JSON schema: {exc}"
                ) from exc

        if cache_key is not None:
            self._cache_write(
                cache_key,
                parsed,
                call_name=call_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                elapsed=elapsed,
                raw_content=content,
                response_schema=raw_response_schema,
            )

        return parsed


def last_qwen_model_identity() -> dict[str, str]:
    """Return the verified model identity from the most recent successful local-Qwen load."""
    return dict(_LAST_QWEN_MODEL_IDENTITY)


class LocalQwenClient(QwenDirectorRuntimeMixin):
    """Minimal local-Qwen JSON inference client for story interpretation.

    This intentionally exposes only the vLLM runtime and JSON completion
    methods. It has no Architect, Author, critic, repair or story-writing
    workflow.
    """

    @property
    def available(self) -> bool:
        """Whether local Qwen is enabled and its resolved checkpoint is present.

        The model path is read only from the central inventory. Kaggle mounts
        the configured dataset before the client is constructed; no staging or
        alternate-path discovery is performed.
        """
        if not director_enabled():
            return False
        model_path = getattr(self, "_model_path", None)
        if model_path is None:
            return False
        try:
            return Path(model_path).is_dir()
        except (TypeError, OSError, ValueError):
            return False

    scenes_per_shot_batch = int(setting("director.conversion.scenes_per_shot_batch"))

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()
        self._vllm_session = None
        self._model_path = self._find_model() if director_enabled() else None
        self._tokenizer = None
        self._vllm_process = None
        self._vllm_log_handle = None
        self._vllm_log_path = None
        self._cache_dir = self._optional_directory_env("H3_DIRECTOR_CACHE_DIR")
        self._cache_namespace = "minimax-h3-qwen-production-json-v2"
        self._trace_dir = self._optional_directory_env("H3_DIRECTOR_TRACE_DIR")
        self._qwen_telemetry = {
            "calls": [],
            "total_elapsed_seconds": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "retries": 0,
            "cache_hits": 0,
        }

