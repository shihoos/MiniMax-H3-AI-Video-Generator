"""Stage the Director checkpoint from the slow FUSE-backed Kaggle input to local scratch disk.

vLLM's ``lazy`` loader mmaps the shards; on GCSFUSE that is many small random reads (~12 s per layer).
One sequential multi-threaded copy to local disk is far faster and runs during bootstrap, hidden behind the
installs. Standard library only. The staged dir keeps the source basename so the served model name is unchanged.
A staged copy is trusted only if the completion marker exists and every recorded file size matches.
The stage root must never be under /kaggle/working (limited quota).
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MARKER_NAME = ".h3_stage_complete.json"
_CHUNK_BYTES = 16 * 1024 * 1024
_DEFAULT_THREADS = 8
_FORBIDDEN_ROOT = Path("/kaggle/working")

# Background staging state (one staging job per process).
_BG = {"state": "idle", "done": 0, "total": 0, "path": None}
_BG_LOCK = threading.Lock()
_BG_DONE = threading.Event()
_BG_DONE.set()


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be a boolean value; got {raw!r}.")


def staging_settings(runtime: dict) -> tuple[bool, Path, int]:
    cfg = dict((runtime.get("director", {}) or {}).get("local_stage", {}) or {})
    enabled = _bool_env("H3_DIRECTOR_STAGE_LOCAL", bool(cfg["enabled"]))
    root = Path(os.getenv("H3_DIRECTOR_STAGE_ROOT", "").strip() or str(cfg["root"])).expanduser()
    threads = int(cfg["threads"])
    return enabled, root, max(1, min(threads, 32))


def staged_path_for(source: Path, stage_root: Path) -> Path:
    return Path(stage_root) / Path(source).name


def staged_copy_is_valid(staged: Path) -> bool:
    try:
        files = json.loads((staged / MARKER_NAME).read_text(encoding="utf-8"))["files"]
        if not isinstance(files, dict) or not files:
            return False
        return all((staged / rel).is_file() and (staged / rel).stat().st_size == int(size) for rel, size in files.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def resolve_launch_path(source: Path, stage_root: Path | None) -> tuple[Path, str]:
    """Return (directory vLLM should load, 'staged'|'source')."""
    if stage_root is not None:
        staged = staged_path_for(source, stage_root)
        if staged_copy_is_valid(staged):
            return staged, "staged"
    return Path(source), "source"


def _copy_range(src: Path, dst_fd: int, offset: int, length: int, counter: list[int], lock: threading.Lock,
                should_stop=None) -> None:
    with open(src, "rb", buffering=0) as handle:
        done = 0
        while done < length:
            if should_stop and should_stop():
                raise RuntimeError("Stopped by you while copying models.")
            chunk = os.pread(handle.fileno(), min(_CHUNK_BYTES, length - done), offset + done)
            if not chunk:
                raise OSError(f"Short read from {src} at offset {offset + done}")
            written = 0
            while written < len(chunk):
                written += os.pwrite(dst_fd, chunk[written:], offset + done + written)
            done += len(chunk)
            with lock:
                counter[0] += len(chunk)


def stage_checkpoint(source: Path, stage_root: Path, threads: int = _DEFAULT_THREADS, log=print) -> Path:
    source = Path(source).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {source}")
    stage_root = Path(stage_root).expanduser().resolve()
    if stage_root == _FORBIDDEN_ROOT or _FORBIDDEN_ROOT in stage_root.parents:
        raise ValueError(f"Refusing to stage under {_FORBIDDEN_ROOT} (limited quota): {stage_root}")
    final = staged_path_for(source, stage_root)
    if staged_copy_is_valid(final):
        log(f"[STAGE] reusing complete local copy: {final}")
        return final
    files = sorted(p for p in source.rglob("*") if p.is_file())
    if not any(p.suffix == ".safetensors" for p in files):
        raise FileNotFoundError(f"No .safetensors shards found in {source}")
    sizes = {p.relative_to(source).as_posix(): p.stat().st_size for p in files}
    total = sum(sizes.values())
    stage_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(stage_root).free
    if free < total + 2 * 1024**3:
        raise OSError(f"Not enough free disk to stage: need {total / 1024**3:.1f} GiB, free {free / 1024**3:.1f} GiB")

    part = final.with_name(final.name + ".part")
    if part.exists():
        shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    started = time.perf_counter()
    counter, lock, jobs, fds = [0], threading.Lock(), [], []
    try:
        for path in files:
            dst = part / path.relative_to(source)
            dst.parent.mkdir(parents=True, exist_ok=True)
            size = path.stat().st_size
            fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            fds.append(fd)
            if size:
                os.ftruncate(fd, size)
            span = max(_CHUNK_BYTES * 4, -(-size // max(1, threads)))
            for offset in range(0, size, span):
                jobs.append((path, fd, offset, min(span, size - offset)))
        stop = threading.Event()

        def report() -> None:
            ticks = 0
            while not stop.wait(1):
                with lock:
                    done = counter[0]
                _BG["done"], _BG["total"] = done, total
                ticks += 1
                if ticks % 30:
                    continue
                log(f"[STAGE] {done / 1024**3:.1f}/{total / 1024**3:.1f} GiB at {done / max(time.perf_counter() - started, 1e-6) / 1024**2:.0f} MiB/s")

        threading.Thread(target=report, daemon=True).start()
        try:
            with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="h3-stage") as pool:
                for future in [pool.submit(_copy_range, p, fd, off, ln, counter, lock) for p, fd, off, ln in jobs]:
                    future.result()
        finally:
            stop.set()
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    finally:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
    for rel, size in sizes.items():
        if (part / rel).stat().st_size != size:
            shutil.rmtree(part, ignore_errors=True)
            raise OSError(f"Staged file size mismatch: {rel}")
    (part / MARKER_NAME).write_text(json.dumps({"source": str(source), "files": sizes}), encoding="utf-8")
    if final.exists():
        shutil.rmtree(final, ignore_errors=True)
    os.replace(part, final)
    log(f"[STAGE] checkpoint staged locally in {time.perf_counter() - started:.0f}s ({total / 1024**3:.1f} GiB): {final}")
    return final


def background_stage_status() -> dict:
    """Snapshot for the UI: state is idle|running|done|failed; sizes in GiB."""
    with _BG_LOCK:
        return {
            "state": _BG["state"],
            "done_gib": _BG["done"] / 1024**3,
            "total_gib": _BG["total"] / 1024**3,
        }


def start_background_stage(source: Path, stage_root: Path, threads: int = _DEFAULT_THREADS, log=print) -> bool:
    """Start staging in a daemon thread. Idempotent: returns False if one is running/finished OK already."""
    source = Path(source)
    with _BG_LOCK:
        if _BG["state"] in {"running", "done"}:
            return False
        if staged_copy_is_valid(staged_path_for(source, stage_root)):
            _BG.update(state="done", path=staged_path_for(source, stage_root))
            return False
        _BG.update(state="running", done=0, total=0, path=None)
        _BG_DONE.clear()

    def _run() -> None:
        result = stage_checkpoint_safe(source, stage_root, threads, log)
        with _BG_LOCK:
            _BG.update(state="done" if result else "failed", path=result)
        _BG_DONE.set()

    threading.Thread(target=_run, name="h3-stage-bg", daemon=True).start()
    return True


def ensure_staged(source: Path, stage_root: Path, threads: int = _DEFAULT_THREADS, log=print, timeout: float = 1800.0) -> Path | None:
    """Return the staged path, starting staging if needed and waiting for it. None => use the source."""
    start_background_stage(source, stage_root, threads, log)
    if not _BG_DONE.is_set():
        log("[STAGE] waiting for the local Qwen checkpoint copy to finish (faster than loading from the input mount)…")
        _BG_DONE.wait(timeout)
    return resolve_launch_path(source, stage_root)[0] if staged_copy_is_valid(staged_path_for(source, stage_root)) else None


def stage_checkpoint_safe(source: Path, stage_root: Path, threads: int = _DEFAULT_THREADS, log=print) -> Path | None:
    """Never raises: on failure logs and returns None so Qwen loads from the source."""
    try:
        return stage_checkpoint(source, stage_root, threads, log)
    except Exception as exc:
        log(f"[STAGE] staging failed ({type(exc).__name__}: {exc}); Qwen will load from the source checkpoint.")
        return None


_MODEL_ORDER = ("text_encoders", "diffusion_models", "vae", "loras", "latent_upscale_models")


def stage_model_links(models_dir: Path, stage_root: Path, threads: int, keep_free_gib: float,
                      log=print, progress=None, should_stop=None) -> list[str]:
    """Copy ComfyUI's linked models from the slow input mount to local disk and repoint the links.

    ComfyUI reads weights on demand while it runs; from the network mount that is many small random reads
    and a render can sit for tens of minutes without using the GPU. A file that does not fit stays linked
    to the input mount. Returns the names left there.
    """
    models_dir, stage_root = Path(models_dir), Path(stage_root).expanduser().resolve()
    if stage_root == _FORBIDDEN_ROOT or _FORBIDDEN_ROOT in stage_root.parents:
        raise ValueError(f"Refusing to stage under {_FORBIDDEN_ROOT} (limited quota): {stage_root}")
    target_dir = stage_root / "comfy"
    target_dir.mkdir(parents=True, exist_ok=True)
    links = sorted(
        (path for path in models_dir.glob("*/*") if path.is_symlink()),
        key=lambda path: (_MODEL_ORDER.index(path.parent.name) if path.parent.name in _MODEL_ORDER else len(_MODEL_ORDER), path.name),
    )
    left: list[str] = []
    for number, link in enumerate(links, 1):
        source = link.resolve()
        if stage_root in source.parents or not source.is_file():
            continue
        size = source.stat().st_size
        target = target_dir / link.name
        if not (target.is_file() and target.stat().st_size == size):
            free = shutil.disk_usage(target_dir).free
            if free < size + keep_free_gib * 1024**3:
                log(f"[STAGE] not enough local disk for {link.name} ({size / 1024**3:.1f} GiB, free {free / 1024**3:.1f} GiB); it is read from the input mount")
                left.append(link.name)
                continue
            part = target.with_name(target.name + ".part")
            started = time.perf_counter()
            counter, lock = [0], threading.Lock()
            span = max(_CHUNK_BYTES * 4, -(-size // max(1, threads)))
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                os.ftruncate(fd, size)
                with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="h3-stage-model") as pool:
                    futures = [pool.submit(_copy_range, source, fd, offset, min(span, size - offset), counter, lock, should_stop)
                               for offset in range(0, size, span)]
                    while not all(future.done() for future in futures):
                        time.sleep(1)
                        if progress:
                            progress(f"Copying model {number}/{len(links)} to local disk: {counter[0] / 1024**3:.1f} of {size / 1024**3:.1f} GB")
                    for future in futures:
                        future.result()
            except BaseException:
                part.unlink(missing_ok=True)
                raise
            finally:
                os.close(fd)
            os.replace(part, target)
            log(f"[STAGE] {link.name}: {size / 1024**3:.1f} GiB in {time.perf_counter() - started:.0f}s")
        swap = link.with_name(link.name + ".swap")
        swap.unlink(missing_ok=True)
        swap.symlink_to(target)
        os.replace(swap, link)
    return left
