from __future__ import annotations

import ast
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
import yaml
ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)
try:
    from kaggle.env import load_project_env
except Exception:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from kaggle.env import load_project_env
load_project_env(ROOT)
_configured_input_root = os.getenv("H3_INPUT_ROOT", "").strip()
if _configured_input_root:
    KAGGLE_INPUT = Path(_configured_input_root).expanduser().resolve()
elif Path("/kaggle/input").is_dir():
    KAGGLE_INPUT = Path("/kaggle/input").resolve()
else:
    KAGGLE_INPUT = (ROOT / "input").resolve()
MODEL_MANIFEST = (
    ROOT
    / "configs"
    / "model_paths.yaml"
)
NODE_MANIFEST = (
    ROOT
    / "configs"
    / "custom_nodes.yaml"
)
RUNTIME_MANIFEST = (
    ROOT
    / "configs"
    / "runtime_versions.yaml"
)

# Runtime artifacts must survive the notebook's common `rm -rf repo && git
# clone` refresh pattern. Keep ComfyUI, custom nodes, vLLM environments and
# compilation/pip caches in one persistent Kaggle working directory. A project
# symlink preserves existing consumers that expect `<project>/ComfyUI`.
_BOOTSTRAP_RUNTIME_CONFIG = yaml.safe_load(RUNTIME_MANIFEST.read_text(encoding="utf-8"))
_BOOTSTRAP_STORAGE_CONFIG = dict((_BOOTSTRAP_RUNTIME_CONFIG or {}).get("storage", {}) or {})
RUNTIME_CACHE_ROOT = Path(
    os.getenv(
        "H3_RUNTIME_CACHE_ROOT",
        str(_BOOTSTRAP_STORAGE_CONFIG.get("runtime_cache_root", "/kaggle/working/.h3_runtime")),
    )
).expanduser().resolve()
COMFY_LINK = ROOT / "ComfyUI"
COMFY = RUNTIME_CACHE_ROOT / "ComfyUI"
CUSTOM = COMFY / "custom_nodes"
MODELS = COMFY / "models"


def _prepare_persistent_runtime_workspace() -> None:
    """Move/reuse ComfyUI outside the disposable checkout and expose a stable symlink."""
    RUNTIME_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    if COMFY_LINK.is_symlink():
        try:
            current_target = COMFY_LINK.resolve(strict=False)
        except OSError:
            current_target = None
        if current_target != COMFY.resolve():
            COMFY_LINK.unlink(missing_ok=True)
    elif COMFY_LINK.exists():
        if not COMFY.exists():
            COMFY.parent.mkdir(parents=True, exist_ok=True)
            os.replace(COMFY_LINK, COMFY)
            print(f"[BOOTSTRAP CACHE] preserved existing ComfyUI checkout at {COMFY}", flush=True)
        else:
            # A persistent checkout already exists; the disposable in-repo copy
            # is stale and must not shadow it on subsequent source refreshes.
            shutil.rmtree(COMFY_LINK, ignore_errors=True)
    COMFY.parent.mkdir(parents=True, exist_ok=True)
    if not COMFY_LINK.exists() and not COMFY_LINK.is_symlink():
        COMFY_LINK.symlink_to(COMFY, target_is_directory=True)
    elif COMFY_LINK.is_symlink() and COMFY_LINK.resolve(strict=False) != COMFY.resolve():
        COMFY_LINK.unlink(missing_ok=True)
        COMFY_LINK.symlink_to(COMFY, target_is_directory=True)


def _ensure_bootstrap_disk_space(
    stage: str, runtime: dict, *, purge_caches: bool = False, minimum_free_gib: float | None = None
) -> None:
    storage = dict(runtime.get("storage", {}) or {})
    free = shutil.disk_usage(RUNTIME_CACHE_ROOT).free / (1024 ** 3)
    if purge_caches and free < float(storage.get("trim_package_caches_below_gib", 5.0)):
        for name in ("pip-cache", "uv-cache"):
            cache = RUNTIME_CACHE_ROOT / name
            shutil.rmtree(cache, ignore_errors=True)
            cache.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(RUNTIME_CACHE_ROOT).free / (1024 ** 3)
    print(f"[BOOTSTRAP DISK] {stage}: {free:.2f} GiB free", flush=True)
    minimum = float(
        minimum_free_gib if minimum_free_gib is not None else storage.get("minimum_free_gib", 2.5)
    )
    if free < minimum:
        raise RuntimeError(
            f"Only {free:.2f} GiB is free before {stage}; at least {minimum:.2f} GiB is required. "
            "Remove unrelated files from /kaggle/working or attach the verified SageAttention wheel."
        )


def run(
    *args,
    env=None,
) -> None:
    print(
        "+",
        " ".join(
            str(value)
            for value in args
        ),
    )
    subprocess.run(
        [
            str(value)
            for value in args
        ],
        check=True,
        env=env,
    )
def load_yaml(
    path: Path,
) -> dict:
    value = yaml.safe_load(
        path.read_text(
            encoding="utf-8"
        )
    )
    if not isinstance(
        value,
        dict,
    ):
        raise RuntimeError(
            f"Invalid YAML mapping: {path}"
        )
    return value
def link_model(
    source: Path,
    destination: Path,
) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    if (
        destination.exists()
        or destination.is_symlink()
    ):
        destination.unlink()
    try:
        destination.symlink_to(
            source
        )
    except OSError:
        shutil.copy2(
            source,
            destination,
        )
def find_kaggle_files(
    filenames: tuple[str, ...],
) -> dict[str, Path]:
    """Resolve all requested Kaggle assets with one recursive traversal."""
    requested = {name.lower(): name for name in filenames}
    matches: dict[str, list[Path]] = {name: [] for name in requested}
    for path in KAGGLE_INPUT.rglob("*"):
        if not path.is_file():
            continue
        key = path.name.lower()
        if key in matches:
            matches[key].append(path)

    resolved: dict[str, Path] = {}
    for key, original_name in requested.items():
        candidates = matches[key]
        if not candidates:
            raise FileNotFoundError(
                "Required Kaggle asset not found: "
                f"{original_name}"
            )
        if len(candidates) > 1:
            raise RuntimeError(
                f"Multiple copies found for {original_name}:\n"
                + "\n".join(str(path) for path in candidates)
            )
        resolved[key] = candidates[0]
    return resolved


def _requirements_satisfied(requirements: Path) -> bool:
    """Return True when every normal requirement is already satisfied.

    Exact pins, unpinned packages, and standard version specifiers are checked
    against the live environment. Direct URLs/editable/path requirements are
    treated conservatively and force the normal pip install path.
    """
    if not requirements.is_file():
        return False
    try:
        from packaging.requirements import Requirement
    except Exception:
        return False

    for raw_line in requirements.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            return False
        try:
            requirement = Requirement(line)
        except Exception:
            return False
        if requirement.marker is not None:
            try:
                if not requirement.marker.evaluate():
                    continue
            except Exception:
                return False
        if requirement.url:
            return False
        name = requirement.name
        try:
            installed = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            return False
        if requirement.specifier and installed not in requirement.specifier:
            return False
    return True


def _package_version_satisfied(package: str, expected: str) -> bool:
    expected = str(expected or "").strip()
    if not package or not expected:
        return False
    try:
        return importlib_metadata.version(package) == expected
    except importlib_metadata.PackageNotFoundError:
        return False


def _probe_pillow(expected_version: str) -> bool:
    expected_version = str(expected_version or "").strip()
    if not expected_version:
        return False
    probe = (
        # Exercise only Pillow's public API. Pillow 13.0.0's private typing module
        # imports numbers._IntegralLike, which is absent on Kaggle's CPython 3.12.
        "import io, importlib.metadata as md; import PIL; from PIL import Image; "
        "import gradio as gr; "
        f"assert PIL.__version__ == {expected_version!r}; "
        f"assert md.version('Pillow') == {expected_version!r}; "
        "image = Image.new('RGB', (32, 24), (40, 80, 120)); "
        "image = image.resize((16, 12)); buffer = io.BytesIO(); "
        "image.save(buffer, format='PNG'); buffer.seek(0); "
        "decoded = Image.open(buffer); decoded.load(); "
        "assert decoded.size == (16, 12); "
        "assert hasattr(gr, 'Image'); "
        "print(PIL.__version__, gr.__version__, 'Pillow/Gradio image smoke: PASS')"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    return result.returncode == 0 and expected_version in result.stdout


def _git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def _git_has_revision(path: Path, revision: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(path), "cat-file", "-e", f"{revision}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def _ensure_git_revision(path: Path, revision: str) -> None:
    """Fetch only the pinned commit first; use a full fetch only as a fallback."""
    if _git_has_revision(path, revision):
        return
    targeted = subprocess.run(
        ["git", "-C", str(path), "fetch", "--no-tags", "origin", revision],
        capture_output=True,
        text=True,
        check=False,
    )
    if targeted.returncode == 0 and _git_has_revision(path, revision):
        print(f"[GIT] fetched missing pinned commit directly: {revision}")
        return
    print(
        "[GIT] targeted SHA fetch unavailable; falling back to full remote fetch for pinned commit",
        revision,
    )
    run("git", "-C", path, "fetch", "--all", "--tags", "--prune")
    if not _git_has_revision(path, revision):
        detail = (targeted.stderr or targeted.stdout or "").strip()
        raise RuntimeError(
            f"Pinned Git revision is still unavailable after fetch: {revision}. {detail}"
        )


SAGE_PREBUILT_SCHEMA = 1
SAGE_PREBUILT_PATCH_RECIPE = "h3-t4-sm75-v4"
TORCH_WHEELHOUSE_SCHEMA = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _torch_wheelhouse_dir(runtime: dict) -> Path | None:
    configured = str((runtime.get("pytorch", {}) or {}).get("wheelhouse_dir", "") or "").strip()
    if not configured:
        return None
    path = Path(configured).expanduser()
    return path if path.is_dir() else None


def _normalize_dist_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", str(value or "").strip().lower())


def _wheel_dist_name(filename: str) -> str:
    return _normalize_dist_name(str(filename).split("-", 1)[0])


def _requirement_dist_name(requirement: str) -> str:
    text = str(requirement or "").strip()
    if not text:
        return ""
    try:
        from packaging.requirements import Requirement
        return _normalize_dist_name(Requirement(text).name)
    except Exception:
        return _normalize_dist_name(re.split(r"[\s<>=!~;\[]", text, maxsplit=1)[0])


def _wheel_metadata_requires(wheel_path: Path) -> tuple[set[str], str]:
    """Read normalized Requires-Dist names from one wheel's METADATA."""
    try:
        with zipfile.ZipFile(wheel_path) as archive:
            names = [name for name in archive.namelist() if name.endswith("/METADATA") or name == "METADATA"]
            if not names:
                return set(), "wheel has no METADATA"
            metadata = archive.read(names[0]).decode("utf-8", errors="replace")
    except Exception as exc:
        return set(), f"unreadable wheel metadata: {exc}"
    requirements: set[str] = set()
    for line in metadata.splitlines():
        if not line.lower().startswith("requires-dist:"):
            continue
        value = line.split(":", 1)[1].strip()
        try:
            from packaging.requirements import Requirement
            req = Requirement(value)
            if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                continue
            requirements.add(_normalize_dist_name(req.name))
        except Exception:
            continue
    return requirements, ""


def _torch_wheelhouse_manifest_issues(runtime: dict, directory: Path) -> list[str]:
    issues: list[str] = []
    manifest_path = directory / "torch_wheelhouse_manifest.json"
    if not manifest_path.is_file():
        return [f"missing {manifest_path.name}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"invalid manifest JSON: {exc}"]
    if not isinstance(manifest, dict) or manifest.get("schema") != TORCH_WHEELHOUSE_SCHEMA:
        return ["manifest schema must be 1"]
    pytorch = dict(runtime.get("pytorch", {}) or {})
    expected_version = str(pytorch.get("version", "") or "").strip()
    expected_cuda = str(pytorch.get("cuda", "") or "").strip().lower()
    if str(manifest.get("torch_version", "") or "").strip() != expected_version:
        issues.append(f"torch_version mismatch: expected {expected_version!r}, got {manifest.get('torch_version')!r}")
    if str(manifest.get("torch_cuda", "") or "").strip().lower() != expected_cuda:
        issues.append(f"torch_cuda mismatch: expected {expected_cuda!r}, got {manifest.get('torch_cuda')!r}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        issues.append("manifest files must map wheel filenames to SHA-256 hashes")
        return issues
    for filename, expected_hash in files.items():
        wheel = directory / str(filename)
        if not wheel.is_file():
            issues.append(f"missing wheel {filename}")
            continue
        if not str(filename).endswith(".whl"):
            issues.append(f"manifest entry is not a wheel: {filename}")
            continue
        actual = _sha256_file(wheel)
        if actual != str(expected_hash or "").strip().lower():
            issues.append(f"sha256 mismatch for {filename}")
    # Offline --no-index use is only safe when the manifest declares and contains
    # the complete dependency closure, not merely the three primary Torch wheels.
    requires = manifest.get("requires")
    if not isinstance(requires, list) or not requires:
        issues.append("manifest requires the complete dependency closure as a non-empty 'requires' list")
        return issues
    provided = {_wheel_dist_name(str(name)) for name in files}
    for requirement in requires:
        dist = _requirement_dist_name(str(requirement))
        if not dist:
            issues.append(f"invalid wheelhouse requirement: {requirement!r}")
        elif dist not in provided:
            issues.append(f"wheelhouse closure missing dependency wheel: {dist}")
    # Verify the wheel METADATA dependency graph, not only the hand-written names.
    for filename in files:
        wheel = directory / str(filename)
        if not wheel.is_file() or not str(filename).endswith(".whl"):
            continue
        metadata_requires, metadata_error = _wheel_metadata_requires(wheel)
        if metadata_error:
            issues.append(f"{filename}: {metadata_error}")
            continue
        for dependency in sorted(metadata_requires - provided):
            issues.append(f"{filename}: METADATA requires wheel missing from closure: {dependency}")
    return issues


def _torch_wheelhouse_args(runtime: dict, packages: tuple[str, ...] = ("torch", "torchvision", "torchaudio")) -> list[str]:
    """Return offline pip/uv arguments when a complete verified local wheelhouse exists."""
    directory = _torch_wheelhouse_dir(runtime)
    if directory is None:
        configured = str((runtime.get("pytorch", {}) or {}).get("wheelhouse_dir", "") or "").strip()
        if configured:
            print(f"[WHEELHOUSE] configured Torch wheelhouse is not mounted: {configured}; using the locked package index.", flush=True)
        return []
    issues = _torch_wheelhouse_manifest_issues(runtime, directory)
    if issues:
        print("[WHEELHOUSE] ignored invalid local Torch wheelhouse: " + "; ".join(issues[:6]), flush=True)
        return []
    names = {item.name.lower() for item in directory.glob("*.whl")}
    missing = []
    for package in packages:
        normalized = package.lower().replace("-", "_")
        if not any(name.startswith(normalized + "_") or name.startswith(normalized + "-") for name in names):
            missing.append(package)
    if missing:
        print(f"[WHEELHOUSE] incomplete local Torch wheelhouse, missing: {', '.join(missing)}", flush=True)
        return []
    print(f"[WHEELHOUSE] using verified local Torch wheelhouse: {directory}", flush=True)
    return ["--no-index", "--find-links", str(directory)]


def _sage_prebuilt_candidate_dirs(runtime: dict) -> list[Path]:
    """Use only the wheel directory declared in runtime_versions.yaml."""
    configured = str((runtime.get("sage_attention", {}) or {}).get("prebuilt_wheel_dir", "") or "").strip()
    if not configured:
        return []
    directory = Path(configured).expanduser()
    if not directory.is_dir():
        return []
    return [directory.resolve()]


def _validate_sage_prebuilt_manifest(
    runtime: dict,
    manifest: dict,
    wheel_path: Path,
    install_dir: Path | None = None,
) -> list[str]:
    issues: list[str] = []
    sage = dict(runtime.get("sage_attention", {}) or {})
    pytorch = dict(runtime.get("pytorch", {}) or {})
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]
    if manifest.get("schema") != SAGE_PREBUILT_SCHEMA:
        issues.append(f"schema must be {SAGE_PREBUILT_SCHEMA}")
    if str(manifest.get("sage_revision", "") or "").strip() != str(sage.get("revision", "") or "").strip():
        issues.append("sage_revision mismatch")
    if str(manifest.get("sage_version", "") or "").strip() != str(sage.get("version", "") or "").strip():
        issues.append("sage_version mismatch")
    expected_torch = str(pytorch.get("version", "") or "").strip()
    expected_cuda = str(pytorch.get("cuda", "") or "").strip().lower()
    manifest_torch = str(manifest.get("torch_version", "") or "").strip()
    manifest_cuda = str(manifest.get("torch_cuda", "") or "").strip().lower()
    if manifest_torch not in {expected_torch, f"{expected_torch}+{expected_cuda}"}:
        issues.append(f"torch_version mismatch: expected {expected_torch!r}, got {manifest_torch!r}")
    if manifest_cuda != expected_cuda:
        issues.append(f"torch_cuda mismatch: expected {expected_cuda!r}, got {manifest_cuda!r}")
    expected_python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    manifest_python = str(manifest.get("python_tag", "") or manifest.get("python", "") or "").strip()
    if manifest_python not in {expected_python, f"{sys.version_info.major}.{sys.version_info.minor}"}:
        issues.append(f"python mismatch: expected {expected_python}, got {manifest_python!r}")
    if str(manifest.get("gpu_arch", "") or "").strip().lower() not in {"sm75", "7.5"}:
        issues.append("gpu_arch must be sm75/7.5")
    if str(manifest.get("platform", "") or "").strip().lower() not in {"linux_x86_64", "linux", "x86_64"}:
        issues.append("platform must be linux_x86_64")
    if str(manifest.get("patch_recipe", "") or "").strip() != SAGE_PREBUILT_PATCH_RECIPE:
        issues.append(f"patch_recipe must be {SAGE_PREBUILT_PATCH_RECIPE!r}")
    wheel_path = Path(wheel_path)
    if not wheel_path.is_file() or wheel_path.suffix != ".whl":
        issues.append(f"wheel missing or not a .whl: {wheel_path}")
    else:
        expected_hash = str(manifest.get("wheel_sha256", "") or "").strip().lower()
        actual_hash = _sha256_file(wheel_path)
        if not expected_hash or expected_hash != actual_hash:
            issues.append("wheel_sha256 mismatch")
        filename = wheel_path.name.lower()
        expected_wheel_version = str(sage.get("version", "") or "").strip().lower()
        normalized_wheel_version = re.sub(r"[-+.]+", "_", expected_wheel_version)
        if expected_wheel_version not in filename and normalized_wheel_version not in filename:
            issues.append("wheel filename does not contain configured sage_attention.version")
        if expected_python not in filename:
            issues.append(f"wheel filename does not contain {expected_python}")
    for key, relative in (
        ("patched_kernel_sha256", "csrc/qattn/attn_cuda_sm75.h"),
        ("patched_setup_sha256", "setup.py"),
    ):
        expected_hash = str(manifest.get(key, "") or "").strip().lower()
        if len(expected_hash) != 64:
            issues.append(f"{key} must be a 64-character SHA-256")
        if install_dir is not None:
            source_path = Path(install_dir) / relative
            if source_path.is_file() and expected_hash and _sha256_file(source_path) != expected_hash:
                issues.append(f"{key} does not match the patched pinned source")
    return issues


def _find_prebuilt_sage_wheel(runtime: dict) -> tuple[Path, dict, Path] | None:
    cfg = dict(runtime.get("sage_attention", {}) or {})
    manifest_name = str(cfg.get("prebuilt_wheel_manifest", "sageattention_sm75_wheel.json") or "sageattention_sm75_wheel.json")
    for directory in _sage_prebuilt_candidate_dirs(runtime):
        manifest_path = directory / manifest_name
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[SAGE WHEEL] ignoring invalid manifest {manifest_path}: {exc}", flush=True)
            continue
        wheel_name = str(manifest.get("wheel_filename", "") or "").strip() if isinstance(manifest, dict) else ""
        wheel_path = directory / wheel_name if wheel_name else next(iter(sorted(directory.glob("sageattention-*.whl"))), None)
        if wheel_path is None or not Path(wheel_path).is_file():
            print(f"[SAGE WHEEL] ignoring manifest without wheel: {manifest_path}", flush=True)
            continue
        issues = _validate_sage_prebuilt_manifest(runtime, manifest, Path(wheel_path))
        if issues:
            print("[SAGE WHEEL] prebuilt wheel rejected: " + "; ".join(issues[:6]), flush=True)
            continue
        return Path(wheel_path), manifest, manifest_path
    return None


def _install_prebuilt_sage_wheel(install_dir: Path, wheel_path: Path, manifest: dict, manifest_path: Path, runtime: dict) -> None:
    install_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    _run_logged_build(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "--disable-pip-version-check", "--no-deps", "--force-reinstall", "--upgrade",
            "--target", str(install_dir), str(wheel_path),
        ],
        env=env,
        label="SAGEATTENTION PREBUILT WHEEL",
    )
    package_dir = install_dir / "sageattention"
    if not (package_dir / "__init__.py").is_file() or not any(package_dir.rglob("*.so")):
        raise RuntimeError("Prebuilt SageAttention wheel did not install package files and compiled extensions.")
    record = {
        "schema": SAGE_PREBUILT_SCHEMA,
        "wheel_path": str(Path(wheel_path).resolve()),
        "wheel_sha256": _sha256_file(Path(wheel_path)),
        "manifest_sha256": _sha256_file(Path(manifest_path)),
        "manifest": manifest,
        "runtime": {
            "sage_revision": str((runtime.get("sage_attention", {}) or {}).get("revision", "")),
            "sage_version": str((runtime.get("sage_attention", {}) or {}).get("version", "")),
            "torch_version": str((runtime.get("pytorch", {}) or {}).get("version", "")),
            "torch_cuda": str((runtime.get("pytorch", {}) or {}).get("cuda", "")),
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "gpu_arch": "sm75",
        },
    }
    (install_dir / ".h3_t4_prebuilt_wheel.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    _register_sage_checkout(install_dir)


def _remote_tag_revision(repository: str, tag: str) -> str:
    result = subprocess.run(
        ["git", "ls-remote", "--tags", repository, f"refs/tags/{tag}"],
        capture_output=True, text=True, check=False, timeout=60,
    )
    if result.returncode != 0:
        return ""
    revisions = []
    for line in (result.stdout or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] in {f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"}:
            revisions.append(parts[0].strip())
    return revisions[-1] if revisions else ""


def _clone_comfyui_locked(repository: str, revision: str, expected_version: str) -> None:
    """Prefer a shallow fetch of the exact locked tag/commit, with full clone fallback."""
    tag = expected_version if expected_version.startswith("v") else f"v{expected_version}"
    tag_matches = bool(expected_version) and _remote_tag_revision(repository, tag) == revision
    attempts = []
    if tag_matches:
        attempts.append(["git", "clone", "--depth", "1", "--branch", tag, repository, str(COMFY)])
    attempts.append([
        "git", "clone", "--filter=blob:none", "--no-checkout", repository, str(COMFY),
    ])
    for command in attempts:
        if COMFY.exists():
            shutil.rmtree(COMFY, ignore_errors=True)
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            continue
        if command[2:4] == ["--depth", "1"]:
            if _git_has_revision(COMFY, revision) and _git_head(COMFY) == revision:
                print(f"[GIT] shallow cloned locked ComfyUI tag {tag}", flush=True)
                return
            continue
        fetch = subprocess.run(
            ["git", "-C", str(COMFY), "fetch", "--depth", "1", "origin", revision],
            capture_output=True, text=True, check=False,
        )
        if fetch.returncode == 0 and _git_has_revision(COMFY, revision):
            run("git", "-C", COMFY, "checkout", "--detach", revision)
            print(f"[GIT] shallow fetched locked ComfyUI commit {revision}", flush=True)
            return
    if COMFY.exists():
        shutil.rmtree(COMFY, ignore_errors=True)
    print("[GIT] shallow locked fetch unavailable; falling back to full ComfyUI clone", flush=True)
    run("git", "clone", repository, COMFY)


def _git_exact_tag(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "describe", "--tags", "--exact-match", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return (result.stdout or "").strip()


def _comfyui_checkout_is_locked(
    revision: str,
    expected_version: str,
) -> bool:
    if not COMFY.is_dir() or not (COMFY / ".git").is_dir():
        return False
    try:
        head = _git_head(COMFY)
        expected_head = subprocess.check_output(
            ["git", "-C", str(COMFY), "rev-list", "-n", "1", revision],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except subprocess.CalledProcessError:
        return False
    if head != expected_head:
        return False
    if expected_version:
        tagged = _git_exact_tag(COMFY)
        if tagged not in {expected_version, f"v{expected_version}"}:
            return False
    return True


def _cuda_runtime_from_tag(tag: str) -> str:
    """cu132 -> '13.2'. The CUDA runtime version is always derived from the manifest wheel tag."""
    match = re.fullmatch(r"cu(\d{2})(\d)", str(tag).strip().lower())
    if not match:
        raise RuntimeError(f"CUDA wheel tag must look like cu132, got {tag!r}.")
    return f"{match.group(1)}.{match.group(2)}"


def _normalize_torch_version(version: str, cuda: str) -> tuple[str, str]:
    base = version.split("+", 1)[0].strip()
    if not base:
        raise RuntimeError("runtime_versions.yaml pytorch.version is required.")
    return base, f"{base}+{cuda}"


def _pytorch_runtime_probe_code(runtime: dict) -> str:
    config = dict(runtime.get("pytorch", {}) or {})
    _, expected_torch = _normalize_torch_version(
        str(config.get("version", "") or "").strip(),
        str(config.get("cuda", "") or "").strip().lower(),
    )
    cuda_tag = str(config.get("cuda", "") or "").strip().lower()
    cuda_digits = cuda_tag[2:]
    expected_cuda = f"{cuda_digits[:2]}.{cuda_digits[2:]}"
    expected_tv = str(config.get("torchvision_version", "") or "").strip()
    expected_ta = str(config.get("torchaudio_version", "") or "").strip()
    return (
        "import importlib.metadata as md; import torch, torchvision, torchaudio; "
        f"assert torch.__version__ == {expected_torch!r}, torch.__version__; "
        f"assert torch.version.cuda == {expected_cuda!r}, torch.version.cuda; "
        f"assert md.version('torchvision') == {expected_tv!r}, md.version('torchvision'); "
        f"assert md.version('torchaudio') == {expected_ta!r}, md.version('torchaudio'); "
        "assert torchvision.__version__ == md.version('torchvision'); "
        "assert torchaudio.__version__ == md.version('torchaudio'); "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "assert torch.cuda.device_count() >= 1, 'no CUDA devices'; "
        "assert all(torch.cuda.get_device_capability(i) == (7, 5) for i in range(torch.cuda.device_count())), 'non-SM75 GPU'; "
        "from torchvision.ops import nms; "
        "boxes = torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.]], device='cuda'); "
        "scores = torch.tensor([0.9,0.8], device='cuda'); "
        "keep = nms(boxes, scores, 0.5); assert keep.numel() == 1; "
        "audio = torch.zeros(64, dtype=torch.float32); "
        "resampled = torchaudio.functional.resample(audio, 16000, 8000); "
        "assert resampled.numel() > 0; "
        "print('PyTorch:', torch.__version__); "
        "print('CUDA:', torch.version.cuda); "
        "print('torchvision:', torchvision.__version__); "
        "print('torchaudio:', torchaudio.__version__); "
        "print('GPU count:', torch.cuda.device_count()); "
        "print('GPU capability:', [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]); "
        "print('TorchVision CUDA NMS: PASS'); print('TorchAudio resample: PASS'); "
        "print('PyTorch runtime lock: PASS')"
    )


def _pytorch_runtime_is_locked(runtime: dict) -> bool:
    config = dict(runtime.get("pytorch", {}) or {})
    cuda_tag = str(config.get("cuda", "") or "").strip().lower()
    expected_tv = str(config.get("torchvision_version", "") or "").strip()
    expected_ta = str(config.get("torchaudio_version", "") or "").strip()
    try:
        _, expected_torch = _normalize_torch_version(
            str(config.get("version", "") or "").strip(), cuda_tag
        )
    except RuntimeError:
        return False
    if (
        not cuda_tag.startswith("cu")
        or not cuda_tag[2:].isdigit()
        or len(cuda_tag[2:]) != 3
        or not expected_tv
        or not expected_ta
    ):
        return False

    # A live, already-imported Torch module cannot be replaced by pip in-place.
    # If this kernel still holds an older build, force the installer to repair
    # disk state and rely on fresh-process validation for native extensions.
    if "torch" in sys.modules:
        try:
            if str(getattr(sys.modules["torch"], "__version__", "")) != expected_torch:
                return False
        except Exception:
            return False

    result = subprocess.run(
        [sys.executable, "-c", _pytorch_runtime_probe_code(runtime)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 and os.getenv("H3_BOOTSTRAP_VERBOSE", "0").strip().lower() in {"1", "true", "yes", "on"}:
        print("[PYTORCH PROBE]", result.stdout, result.stderr)
    return result.returncode == 0


def _probe_director_venv(runtime: dict, env_dir: Path) -> bool:
    """Return True only when the isolated vLLM environment matches every lock."""
    director = dict(runtime.get("director", {}) or {})
    vllm_version = str(director.get("vllm_version", "") or "").strip()
    wrapt_version = str(runtime.get("python", {}).get("wrapt_version", "") or "").strip()
    transformers_version = _exact_requirement_pin("transformers")
    tokenizers_version = _exact_requirement_pin("tokenizers")
    torch_version = str(director.get("vllm_torch_version", "") or "").strip()
    cuda_tag = str(director.get("vllm_cuda", "") or "").strip().lower()
    tp_size = int(director.get("tensor_parallel_size", 0) or 0)
    python = env_dir / "bin" / "python"
    pyvenv_cfg = env_dir / "pyvenv.cfg"
    if not all((python.is_file(), pyvenv_cfg.is_file(), vllm_version, wrapt_version, torch_version, re.fullmatch(r"cu\d{3}", cuda_tag), tp_size > 0)):
        return False
    try:
        venv_config = pyvenv_cfg.read_text(encoding="utf-8").lower()
    except OSError:
        return False
    if "include-system-site-packages = true" not in venv_config:
        return False
    expected_torch = f"{torch_version}+{cuda_tag}"
    torchvision_pin = str(dict(runtime.get("pytorch", {}) or {}).get("torchvision_version", "") or "").strip()
    code = (
        "import sys, inspect, vllm, torch, torchvision, torchaudio, wrapt, transformers, tokenizers; "
        "from pathlib import Path; "
        f"assert not Path(torch.__file__).resolve().is_relative_to(Path({str(env_dir)!r}).resolve()), 'Director copied a second Torch into its venv'; "
        f"assert torchvision.__version__ == {torchvision_pin!r}, torchvision.__version__; "
        f"assert torchaudio.__version__ == {str(dict(runtime.get('pytorch', {}) or {}).get('torchaudio_version', '') or '').strip()!r}, torchaudio.__version__; "
        "from transformers import Qwen3Config; "
        "from vllm.config.load import LoadConfig; "
        "from vllm.config import SpeculativeConfig; "
        f"assert sys.version_info[:2] == (3, 12), sys.version; "
        f"assert vllm.__version__ == {vllm_version!r}; "
        f"assert torch.__version__ == {expected_torch!r}, torch.__version__; "
        f"assert torch.version.cuda == {_cuda_runtime_from_tag(cuda_tag)!r}, torch.version.cuda; "
        f"assert wrapt.__version__ == {wrapt_version!r}; "
        f"assert transformers.__version__ == {transformers_version!r}; "
        f"assert tokenizers.__version__ == {tokenizers_version!r}; "
        "assert 'safetensors_load_strategy' in inspect.signature(LoadConfig).parameters; "
        "assert Qwen3Config.__name__ == 'Qwen3Config'; "
        "assert torch.cuda.is_available() and torch.cuda.device_count() == " + str(tp_size) + "; "
        "assert all(torch.cuda.get_device_capability(i) == (7, 5) for i in range(torch.cuda.device_count())); "
        "print('Director runtime probe: PASS')"
    )
    result = subprocess.run([str(python), "-c", code], capture_output=True, text=True, check=False)
    if result.returncode != 0 and os.getenv("H3_DIRECTOR_VERBOSE", "0").strip().lower() in {"1", "true", "yes", "on"}:
        print("[DIRECTOR WARM PROBE]", result.stdout, result.stderr)
    return result.returncode == 0




def _sage_build_stamp_path(install_dir: Path) -> Path:
    return install_dir / ".h3_t4_build_stamp.json"


def _tool_version(command: str) -> str:
    try:
        result = subprocess.run(
            [command, "--version"], capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"
    if result.returncode != 0:
        return "unavailable"
    lines = [line.strip() for line in (result.stdout or result.stderr).splitlines() if line.strip()]
    return " | ".join(lines[-2:]) if lines else "unknown"


def _sage_build_stamp(runtime: dict, install_dir: Path | None = None) -> dict:
    pytorch = dict(runtime.get("pytorch", {}) or {})
    sage = dict(runtime.get("sage_attention", {}) or {})
    cuda_runtime = dict(runtime.get("cuda_runtime", {}) or {})
    kernel = (install_dir / "csrc" / "qattn" / "attn_cuda_sm75.h") if install_dir else None
    setup_file = (install_dir / "setup.py") if install_dir else None
    setup_sha256 = (
        hashlib.sha256(setup_file.read_bytes()).hexdigest()
        if setup_file is not None and setup_file.is_file() else None
    )
    kernel_sha256 = None
    if kernel is not None and kernel.is_file():
        kernel_sha256 = hashlib.sha256(kernel.read_bytes()).hexdigest()
    prebuilt_record = (install_dir / ".h3_t4_prebuilt_wheel.json") if install_dir else None
    prebuilt_wheel_sha256 = None
    prebuilt_manifest_sha256 = None
    if prebuilt_record is not None and prebuilt_record.is_file():
        try:
            record = json.loads(prebuilt_record.read_text(encoding="utf-8"))
            prebuilt_wheel_sha256 = str(record.get("wheel_sha256", "") or "") or None
            prebuilt_manifest_sha256 = str(record.get("manifest_sha256", "") or "") or None
        except Exception:
            pass
    return {
        "schema": 2,
        "build_mode": "prebuilt_wheel" if prebuilt_wheel_sha256 else "source",
        "prebuilt_wheel_sha256": prebuilt_wheel_sha256,
        "prebuilt_manifest_sha256": prebuilt_manifest_sha256,
        "sage_revision": str(sage.get("revision", "") or "").strip(),
        "sage_version": str(sage.get("version", "") or "").strip(),
        "torch_version": str(pytorch.get("version", "") or "").strip(),
        "torchvision_version": str(pytorch.get("torchvision_version", "") or "").strip(),
        "torchaudio_version": str(pytorch.get("torchaudio_version", "") or "").strip(),
        "torch_cuda": str(pytorch.get("cuda", "") or "").strip().lower(),
        "cuda_runtime": str(cuda_runtime.get("runtime_version", "") or "").strip(),
        "cublas": str(cuda_runtime.get("cublas_version", "") or "").strip(),
        "python": sys.version,
        "platform": sys.platform,
        "machine": __import__("platform").machine(),
        "gpu_arch": "sm75",
        "cxx_compiler": _tool_version("c++"),
        "nvcc_compiler": _tool_version("nvcc"),
        "patched_kernel_sha256": kernel_sha256,
        "patched_setup_sha256": setup_sha256,
    }


def _sage_build_artifacts_match(runtime: dict, install_dir: Path) -> bool:
    """Cheaply detect a complete pinned SM75 build without importing Torch/CUDA yet."""
    if not install_dir.is_dir() or not (install_dir / ".git").is_dir():
        return False
    stamp_path = _sage_build_stamp_path(install_dir)
    kernel = install_dir / "csrc" / "qattn" / "attn_cuda_sm75.h"
    package_dir = install_dir / "sageattention"
    if not stamp_path.is_file() or not kernel.is_file() or not package_dir.is_dir():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        if stamp != _sage_build_stamp(runtime, install_dir):
            return False
        if _git_head(install_dir) != str(runtime.get("sage_attention", {}).get("revision", "")).strip():
            return False
        source = kernel.read_text(encoding="utf-8")
    except (OSError, ValueError, subprocess.CalledProcessError):
        return False
    required = (
        "H3-T4-SM75-KERNEL-FIX",
        "H3-T4-SM75-PV-FRAGMENT-FIX",
        "constexpr int WARP_K_SM75 = 64;",
        "uint32_t thread_row1 = thread_row0 + 8;",
    )
    if any(needle not in source for needle in required):
        return False
    if "constexpr int WARP_K_SM75 = 16;" in source:
        return False
    if not any(package_dir.rglob("*.so")):
        return False
    return True


def _sage_install_is_reusable(runtime: dict, install_dir: Path) -> bool:
    """Verify that a matching cached build imports and executes on the installed Torch runtime."""
    if not _sage_build_artifacts_match(runtime, install_dir):
        return False
    expected_version = str(runtime.get("sage_attention", {}).get("version", "") or "").strip()
    library_dirs = _cuda_library_dirs(runtime)
    if not library_dirs:
        return False
    env = _configure_cuda_environment(library_dirs)
    env["CUDA_VISIBLE_DEVICES"] = "0"

    def _imports() -> bool:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sageattention; assert sageattention.__version__ == {expected_version!r}; print(sageattention.__version__)",
            ],
            env=env,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return probe.returncode == 0

    if _imports():
        return True
    # The checkout, its stamp and its compiled .so live in /kaggle/working and survive a GPU toggle; the editable-install
    # registration in the reset system site-packages does not. Re-register the checkout instead of recompiling for minutes.
    pth = _register_sage_checkout(install_dir)
    if pth is None:
        return False
    if _imports():
        print(f"[BOOTSTRAP WARM] re-registered the SageAttention checkout without rebuilding ({pth.name})", flush=True)
        return True
    try:
        pth.unlink()
    except OSError:
        pass
    return False


def _register_sage_checkout(install_dir: Path, site_dir: Path | None = None) -> Path | None:
    """Make `import sageattention` resolve to the existing checkout (what an editable install would do)."""
    try:
        target = site_dir if site_dir is not None else _site_packages()[0]
        pth = Path(target) / "h3_sageattention_checkout.pth"
        pth.write_text(f"{install_dir}\n", encoding="utf-8")
    except (OSError, IndexError, subprocess.CalledProcessError):
        return None
    return pth

def _site_packages() -> list[Path]:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import site; "
                "print('\\n'.join(site.getsitepackages()))"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        Path(
            line.strip()
        )
        for line in result.stdout.splitlines()
        if line.strip()
    ]
def _cuda_library_dirs(runtime: dict) -> list[Path]:
    cuda_cfg = runtime["cuda_runtime"]
    runtime_version = str(cuda_cfg["runtime_version"]).strip()
    cublas_version = str(cuda_cfg["cublas_version"]).strip()
    if not runtime_version or not cublas_version:
        raise RuntimeError(
            "runtime_versions.yaml cuda_runtime.runtime_version and "
            "cuda_runtime.cublas_version are required."
        )
    runtime_major = runtime_version.split(".", 1)[0]
    cublas_major = cublas_version.split(".", 1)[0]
    if not runtime_major.isdigit() or not cublas_major.isdigit():
        raise RuntimeError(
            "runtime_versions.yaml cuda_runtime versions must begin with numeric major versions: "
            f"runtime_version={runtime_version!r}, cublas_version={cublas_version!r}."
        )
    directories = []
    for site_root in _site_packages():
        nvidia_root = (
            site_root
            / "nvidia"
        )
        if not nvidia_root.is_dir():
            continue
        for pattern in (
            f"libcudart.so.{runtime_major}*",
            f"libcublas.so.{cublas_major}*",
        ):
            for library in nvidia_root.rglob(
                pattern
            ):
                if not library.is_file():
                    continue
                directory = (
                    library.parent
                )
                if directory not in directories:
                    directories.append(
                        directory
                    )
    return directories
def _configure_cuda_environment(
    directories: list[Path],
) -> dict[str, str]:
    environment = dict(
        os.environ
    )
    existing = environment.get(
        "LD_LIBRARY_PATH",
        "",
    )
    values = [
        str(path)
        for path in directories
    ]
    if existing:
        values.append(
            existing
        )
    environment[
        "LD_LIBRARY_PATH"
    ] = ":".join(
        values
    )
    return environment
# nvcc + runtime headers, plus the cuBLAS/cuSPARSE/cuSOLVER headers that PyTorch's ATen/cuda/CUDAContext.h includes
# (SageAttention's fused.cu includes it); the first build with only the first two packages failed on cusparse.h.
_LOCKED_CUDA_TOOLKIT_PACKAGES = (
    "cuda-nvcc-{mm}", "cuda-cudart-dev-{mm}", "libcublas-dev-{mm}", "libcusparse-dev-{mm}", "libcusolver-dev-{mm}",
)
_LOCKED_CUDA_REQUIRED_HEADERS = (
    "cuda_runtime.h", "cuda_runtime_api.h", "cuda_fp16.h", "cuda_bf16.h", "cublas_v2.h", "cublasLt.h",
    "cusparse.h", "cusolverDn.h", "cusolver_common.h",
)
_SYSTEM_CUDA_HOME_BEFORE_APT: str = ""
_LOCKED_CUDA_TOOLKIT_ACTIVE: bool = False


def _cuda_major_minor(runtime: dict) -> str:
    version = str((runtime.get("cuda_runtime", {}) or {}).get("runtime_version", "") or "").strip()
    parts = version.split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise RuntimeError("runtime_versions.yaml cuda_runtime.runtime_version must look like 13.2.86.")
    return f"{parts[0]}.{parts[1]}"


def _nvcc_release(nvcc: Path) -> str:
    try:
        out = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    match = re.search(r"release (\d+\.\d+)", out.stdout or "")
    return match.group(1) if (out.returncode == 0 and match) else ""


def install_locked_cuda_toolkit(runtime: dict) -> Path | None:
    """Install NVIDIA's apt CUDA compiler (cuda-nvcc-<MM>, the real nvcc driver) next to Kaggle's own toolkit.

    Runs in the background while PyTorch installs. It never raises: if anything fails, bootstrap keeps using the
    system nvcc, which is the combination already proven on Kaggle. Returns the toolkit root or None.
    """
    try:
        mm = _cuda_major_minor(runtime)
        candidates = [Path(f"/usr/local/cuda-{mm}"), Path("/usr/local/cuda")]
        system_nvcc = shutil.which("nvcc")
        if system_nvcc:
            candidates.append(Path(system_nvcc).resolve().parent.parent)
        seen_candidates = set()
        for candidate in candidates:
            try:
                candidate = candidate.resolve()
            except OSError:
                continue
            if str(candidate) in seen_candidates:
                continue
            seen_candidates.add(str(candidate))
            nvcc = candidate / "bin" / "nvcc"
            include_dirs = (candidate / "include", candidate / "targets" / "x86_64-linux" / "include")
            missing_headers = [
                header for header in _LOCKED_CUDA_REQUIRED_HEADERS
                if not any((directory / header).is_file() for directory in include_dirs)
            ]
            has_cudart = any((candidate / lib / "libcudart.so").exists() for lib in ("lib64", "targets/x86_64-linux/lib"))
            if nvcc.is_file() and _nvcc_release(nvcc) == mm and has_cudart and not missing_headers:
                print(f"[CUDA TOOLKIT] reusing existing nvcc {mm} and development headers at {candidate}; apt install skipped", flush=True)
                return candidate
        global _SYSTEM_CUDA_HOME_BEFORE_APT
        try:
            _SYSTEM_CUDA_HOME_BEFORE_APT = str(Path("/usr/local/cuda").resolve()) if Path("/usr/local/cuda").exists() else ""
        except OSError:
            _SYSTEM_CUDA_HOME_BEFORE_APT = ""
        import platform
        release = {}
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            release[key] = value.strip().strip('"')
        if platform.machine() != "x86_64" or release.get("ID") != "ubuntu":
            print("[CUDA TOOLKIT] skipped: NVIDIA apt repository is only configured for Ubuntu x86_64.", flush=True)
            return None
        distro = "ubuntu" + release.get("VERSION_ID", "").replace(".", "")
        sudo = [] if os.geteuid() == 0 else (["sudo", "-n"] if shutil.which("sudo") else [])
        apt_env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
        keyring_url = f"https://developer.download.nvidia.com/compute/cuda/repos/{distro}/x86_64/cuda-keyring_1.1-1_all.deb"
        with tempfile.TemporaryDirectory(prefix="h3-cuda-keyring-") as temporary:
            keyring = Path(temporary) / "cuda-keyring.deb"
            import urllib.request
            with urllib.request.urlopen(keyring_url, timeout=60) as response:
                keyring.write_bytes(response.read())
            run(*sudo, "dpkg", "-i", keyring, env=apt_env)
        sources = sorted(Path("/etc/apt/sources.list.d").glob("cuda-*.list"))
        update = [*sudo, "apt-get", "update", "-qq"]
        if len(sources) == 1:
            # Refresh only NVIDIA's repository; Kaggle's other apt sources are irrelevant and can be slow.
            update += ["-o", f"Dir::Etc::sourcelist={sources[0]}", "-o", "Dir::Etc::sourceparts=-",
                       "-o", "APT::Get::List-Cleanup=0"]
        run(*update, env=apt_env)
        packages = [name.format(mm=mm.replace(".", "-")) for name in _LOCKED_CUDA_TOOLKIT_PACKAGES]
        run(*sudo, "apt-get", "install", "-y", "-qq", "--no-install-recommends", *packages, env=apt_env)
        # Free the ~1 GB of downloaded .deb files; the installed toolkit is unaffected.
        try:
            subprocess.run([*sudo, "apt-get", "clean"], env=apt_env, check=False, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            pass
        release_found = _nvcc_release(root / "bin" / "nvcc")
        if release_found != mm:
            raise RuntimeError(f"{root}/bin/nvcc reports release {release_found or 'unknown'}, expected {mm}")
        print(f"[CUDA TOOLKIT] installed {', '.join(packages)}; nvcc {mm} at {root / 'bin' / 'nvcc'}", flush=True)
        return root
    except Exception as exc:
        print(f"[CUDA TOOLKIT] apt install failed ({type(exc).__name__}: {exc}); the system nvcc will be used.", flush=True)
        return None


def activate_locked_cuda_toolkit(runtime: dict, root: Path | None) -> None:
    """Point the Sage build at the apt nvcc, but only if the headers/libraries PyTorch's CUDA headers need are present."""
    global _LOCKED_CUDA_TOOLKIT_ACTIVE
    if root is None:
        print("[CUDA TOOLKIT] using the system nvcc (apt toolkit not available).", flush=True)
        return
    mm = _cuda_major_minor(runtime)
    nvcc = root / "bin" / "nvcc"
    include_dirs = [root / "include", root / "targets" / "x86_64-linux" / "include"]
    missing = [
        header for header in _LOCKED_CUDA_REQUIRED_HEADERS
        if not any((directory / header).is_file() for directory in include_dirs)
    ]
    if not any((root / lib / "libcudart.so").exists() for lib in ("lib64", "targets/x86_64-linux/lib")):
        missing.append("libcudart.so")
    if _nvcc_release(nvcc) != mm or missing:
        print(f"[CUDA TOOLKIT] apt toolkit {root} is incomplete (missing: {', '.join(missing) or 'nvcc ' + mm}); "
              "the system nvcc will be used.", flush=True)
        _restore_system_cuda_toolkit()
        return
    os.environ["CUDA_HOME"] = str(root)
    os.environ["CUDA_PATH"] = str(root)
    os.environ["PATH"] = str(root / "bin") + os.pathsep + os.environ.get("PATH", "")
    _LOCKED_CUDA_TOOLKIT_ACTIVE = True
    print(f"[CUDA TOOLKIT] Sage will build with nvcc {mm} from {nvcc} (headers and libraries: PASS)", flush=True)


def _restore_system_cuda_toolkit() -> None:
    """Use the CUDA toolkit Kaggle shipped (apt may have re-pointed /usr/local/cuda at the new one)."""
    global _LOCKED_CUDA_TOOLKIT_ACTIVE
    _LOCKED_CUDA_TOOLKIT_ACTIVE = False
    previous = _SYSTEM_CUDA_HOME_BEFORE_APT
    if not previous or not (Path(previous) / "bin" / "nvcc").is_file():
        return
    os.environ["CUDA_HOME"] = previous
    os.environ["CUDA_PATH"] = previous
    parts = [part for part in os.environ.get("PATH", "").split(os.pathsep) if part and not part.startswith("/usr/local/cuda")]
    os.environ["PATH"] = os.pathsep.join([str(Path(previous) / "bin"), *parts])
    print(f"[CUDA TOOLKIT] building with the system toolkit {previous}", flush=True)


def ensure_kaggle_startup_wrapt(runtime: dict) -> None:
    """Provide Kaggle's sitecustomize dependency from the runtime lock."""
    wrapt_version = str(runtime["python"]["wrapt_version"]).strip()
    probe = subprocess.run(
        [sys.executable, "-c", "import wrapt; print(wrapt.__version__)"],
        capture_output=True,
        text=True,
        check=False,
    )
    installed_version = (probe.stdout or "").strip() if probe.returncode == 0 else ""
    if installed_version != wrapt_version:
        run(
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--no-deps",
            f"wrapt=={wrapt_version}",
        )

    verify = subprocess.run(
        [sys.executable, "-c", "import wrapt; print(wrapt.__version__)"],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        raise RuntimeError(
            "Kaggle wrapt verification failed.\n"
            + (verify.stdout or "")
            + (verify.stderr or "")
        )
    if "Error in sitecustomize" in (verify.stderr or ""):
        raise RuntimeError(
            "Kaggle sitecustomize still failed after installing wrapt.\n"
            + (verify.stderr or "")
        )
    verified_version = (verify.stdout or "").strip()
    if verified_version != wrapt_version:
        raise RuntimeError(
            f"Kaggle wrapt version mismatch: expected={wrapt_version}, "
            f"actual={verified_version!r}"
        )
    print(f"[KAGGLE STARTUP] wrapt={verified_version}: PASS")
    print("[KAGGLE STARTUP] sitecustomize: PASS")


def install_base_requirements() -> None:
    requirements = ROOT / "requirements.txt"
    if not requirements.is_file():
        raise RuntimeError(
            f"Repository dependency manifest is missing: {requirements}"
        )
    if _requirements_satisfied(requirements):
        print("[BOOTSTRAP WARM] project requirements already satisfy requirements.txt")
        return
    run(
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--disable-pip-version-check",
        "-r",
        requirements,
    )
def install_comfyui(runtime: dict) -> None:
    """Install the locked ComfyUI checkout and its dependencies."""
    config = dict(runtime.get("comfyui", {}) or {})
    repository = str(config.get("repository", "") or "").strip()
    revision = str(config.get("revision", "") or "").strip()
    expected_version = str(config.get("expected_version", "") or "").strip()
    if expected_version != "0.47.5" or revision != "fb5f03bf629f7e359afcaa609d041de790beb2c1":
        raise RuntimeError(
            "This runtime upgrade is locked to ComfyUI 0.47.5 at "
            "fb5f03bf629f7e359afcaa609d041de790beb2c1."
        )
    if not repository or not revision:
        raise RuntimeError("runtime_versions.yaml comfyui.repository/revision are required.")

    COMFY.parent.mkdir(parents=True, exist_ok=True)
    if COMFY.exists() and not (COMFY / ".git").is_dir():
        raise RuntimeError(f"ComfyUI path exists but is not a git checkout: {COMFY}")
    if not COMFY.exists():
        _clone_comfyui_locked(repository, revision, expected_version)

    if _comfyui_checkout_is_locked(revision, expected_version):
        print("[BOOTSTRAP WARM] reusing locked ComfyUI checkout")
    else:
        _ensure_git_revision(COMFY, revision)
        run("git", "-C", COMFY, "checkout", "--detach", revision)
    comfy_requirements = COMFY / "requirements.txt"
    if _requirements_satisfied(comfy_requirements):
        print("[BOOTSTRAP WARM] ComfyUI requirements already satisfied")
    else:
        run(
            sys.executable, "-m", "pip", "install", "-q",
            "--disable-pip-version-check", "-r", comfy_requirements,
        )

    head = subprocess.check_output(
        ["git", "-C", str(COMFY), "rev-parse", "HEAD"], text=True
    ).strip()
    expected_head = subprocess.check_output(
        ["git", "-C", str(COMFY), "rev-list", "-n", "1", revision], text=True
    ).strip()
    if head != expected_head:
        raise RuntimeError(f"ComfyUI checkout mismatch: expected={expected_head}, actual={head}")
    tagged = subprocess.run(
        ["git", "-C", str(COMFY), "describe", "--tags", "--exact-match", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    if expected_version and tagged not in {expected_version, f"v{expected_version}"}:
        raise RuntimeError(
            f"ComfyUI release mismatch: expected={expected_version}, actual={tagged or 'untagged'}"
        )
    print(f"[COMFYUI] revision={head} version={tagged or 'untagged'}")


def apply_embedded_h3_runtime_overlay() -> None:
    """Apply and verify only the ComfyUI 0.47.5 H3 changes still required on T4."""
    targets = (
        "comfy/ldm/minimax/model.py",
        "comfy/ldm/minimax/vae.py",
        "comfy/supported_models.py",
        "custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py",
    )
    missing_files = [str(COMFY / item) for item in targets if not (COMFY / item).is_file()]
    if missing_files:
        raise RuntimeError("H3 runtime overlay targets are missing:\n" + "\n".join(missing_files))
    runtime = load_yaml(RUNTIME_MANIFEST)
    patch_h3_fp16_runtime(runtime)
    patch_h3_vae_decoder_dtype(runtime)
    model_text = (COMFY / "comfy/ldm/minimax/model.py").read_text(encoding="utf-8")
    vae_text = (COMFY / "comfy/ldm/minimax/vae.py").read_text(encoding="utf-8")
    supported_text = (COMFY / "comfy/supported_models.py").read_text(encoding="utf-8")
    turbo_text = (COMFY / "custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py").read_text(encoding="utf-8")
    checks = {
        "model.py": ("class MiniMaxH3Model", "def _embed_and_pack(", "preferred_attention=self.comfy_attention"),
        "vae.py": ("# H3-T4-VAE-DTYPE: decoder input matches decoder parameters", "decoder_parameter.dtype"),
        "supported_models.py": ("memory_usage_factor = 0.17", "supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]"),
        "ComfyUI-MiniMax-H3-Turbo/__init__.py": ("class MiniMaxH3TurboLoRA",),
    }
    sources = {
        "model.py": model_text,
        "vae.py": vae_text,
        "supported_models.py": supported_text,
        "ComfyUI-MiniMax-H3-Turbo/__init__.py": turbo_text,
    }
    missing = [f"{name}: {item}" for name, markers in checks.items() for item in markers if item not in sources[name]]
    if missing:
        raise RuntimeError("H3 v0.47.5 source verification failed:\n" + "\n".join(missing))
    print("[H3 COMFY PATCH] v0.47.5 native forward + T4 dtype/memory/VAE overlay verified")




def verify_inventory() -> None:
    manifest = load_yaml(MODEL_MANIFEST)
    policy = dict(manifest.get("policy", {}) or {})
    exact_inventory = policy.get("exact_inventory") is True
    allow_extra = policy.get("allow_extra_production_models") is True
    allow_q4 = policy.get("allow_q4_models") is True
    allow_additional_qwen = policy.get("allow_additional_qwen_models") is True
    expected = {
        (model["directory"], model["filename"].lower())
        for model in manifest["models"].values()
    }
    placeholders = {
        "put_diffusion_model_files_here",
        "put_latent_upscale_models_here",
        "put_loras_here",
        "put_text_encoder_files_here",
        "put_vae_here",
    }
    actual = set()
    for directory_name in {"diffusion_models", "text_encoders", "loras", "vae", "latent_upscale_models"}:
        directory = MODELS / directory_name
        if not directory.is_dir():
            continue
        for item in directory.iterdir():
            if item.is_file() and item.name.lower() not in placeholders:
                actual.add((directory_name, item.name.lower()))
    missing = expected - actual
    unexpected = actual - expected
    if missing:
        raise RuntimeError("Missing H3 models:\n" + "\n".join(f"{d}/{f}" for d, f in sorted(missing)))
    if unexpected and (exact_inventory or not allow_extra):
        raise RuntimeError("Unexpected H3 production models:\n" + "\n".join(f"{d}/{f}" for d, f in sorted(unexpected)))
    if not allow_q4:
        q4 = [
            (directory, filename)
            for directory, filename in actual
            if filename.endswith((".gguf", ".gguf2")) or "q4" in filename
        ]
        if q4:
            raise RuntimeError(
                "Q4/GGUF production models are forbidden by model_paths.yaml policy:\n"
                + "\n".join(f"{d}/{f}" for d, f in sorted(q4))
            )
    if not allow_additional_qwen:
        expected_qwen = {
            filename
            for directory, filename in expected
            if directory == "text_encoders" and "qwen" in filename
        }
        unexpected_qwen = {
            (directory, filename)
            for directory, filename in actual
            if directory == "text_encoders"
            and "qwen" in filename
            and filename not in expected_qwen
        }
        if unexpected_qwen:
            raise RuntimeError(
                "Additional Qwen production models are forbidden by model_paths.yaml policy:\n"
                + "\n".join(f"{d}/{f}" for d, f in sorted(unexpected_qwen))
            )


def verify_runtime_files(runtime: dict) -> None:
    if not (COMFY / "main.py").is_file():
        raise RuntimeError(f"ComfyUI main.py is missing: {COMFY / 'main.py'}")
    if not CUSTOM.is_dir():
        raise RuntimeError(f"ComfyUI custom_nodes directory is missing: {CUSTOM}")
    if not MODELS.is_dir():
        raise RuntimeError(f"ComfyUI models directory is missing: {MODELS}")
    revision = str(runtime.get("comfyui", {}).get("revision", "") or "").strip()
    expected_version = str(runtime.get("comfyui", {}).get("expected_version", "") or "").strip()
    head = subprocess.check_output(["git", "-C", str(COMFY), "rev-parse", "HEAD"], text=True).strip()
    if revision:
        expected_head = subprocess.check_output(
            ["git", "-C", str(COMFY), "rev-list", "-n", "1", revision], text=True
        ).strip()
        if head != expected_head:
            raise RuntimeError("ComfyUI checkout is not at the locked revision.")
    tagged = subprocess.run(
        ["git", "-C", str(COMFY), "describe", "--tags", "--exact-match", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    if expected_version and tagged not in {expected_version, f"v{expected_version}"}:
        raise RuntimeError(
            f"ComfyUI checkout is not the expected release tag: expected={expected_version}, actual={tagged or 'untagged'}"
        )


def _version_tuple(value: str) -> tuple[int, ...]:
    parts = tuple(int(item) for item in re.findall(r"\d+", str(value)))
    if not parts:
        raise RuntimeError(f"Invalid version string: {value!r}")
    return parts


def _check_minimum_nvidia_driver(runtime: dict) -> None:
    """Fail before installing CUDA wheels when the host driver is below the manifest floor."""
    minimum = str((runtime.get("pytorch", {}) or {}).get("minimum_driver_version", "")).strip()
    if not minimum:
        raise RuntimeError("runtime_versions.yaml pytorch.minimum_driver_version is required.")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=15,
        )
    except Exception as exc:
        raise RuntimeError(
            "Unable to query the NVIDIA driver with nvidia-smi; refusing to install the CUDA 13.2 runtime."
        ) from exc
    versions = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not versions:
        raise RuntimeError("nvidia-smi returned no GPU driver versions.")
    required = _version_tuple(minimum)
    too_old = [value for value in versions if _version_tuple(value) < required]
    if too_old:
        raise RuntimeError(
            f"NVIDIA driver {too_old!r} is below the required {minimum} for the configured PyTorch CUDA wheel. "
            "Upgrade/select a compatible Kaggle GPU image before installing PyTorch."
        )
    print(f"[NVIDIA DRIVER] minimum={minimum} observed={','.join(versions)}: PASS")


def _director_prewarm_enabled(runtime: dict) -> bool:
    override = os.getenv("H3_DIRECTOR_PREWARM", "").strip().lower()
    if override:
        if override not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
            raise RuntimeError("H3_DIRECTOR_PREWARM must be a boolean value.")
        return override in {"1", "true", "yes", "on"}
    value = dict(runtime.get("director", {}) or {}).get("prewarm_during_bootstrap", False)
    if not isinstance(value, bool):
        raise RuntimeError("runtime_versions.yaml director.prewarm_during_bootstrap must be true or false.")
    return value


def _start_director_server_early() -> None:
    """Launch the Director vLLM server in a detached process; the planner reuses it when it is healthy.

    Best-effort: any failure only means the planner starts the server itself later, as before.
    """
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from planner.qwen_director_runtime import prewarm_director_server; "
        "prewarm_director_server(sys.argv[1])"
    )
    env = os.environ.copy()
    env["H3_DIRECTOR_VLLM_KEEP_ALIVE"] = "1"
    try:
        process = subprocess.Popen(
            [sys.executable, "-c", code, str(ROOT)],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            # Lower CPU priority (inherited by every vLLM worker): the SageAttention compile is the longest
            # step of the bootstrap and was slowed 254s -> 333s by the server start; the server had ~70s of slack.
            preexec_fn=lambda: os.nice(10),
        )
    except Exception as exc:
        print(f"[DIRECTOR] early start skipped: {type(exc).__name__}: {exc}", flush=True)
        return
    print(f"[DIRECTOR] server starting in the background (pid {process.pid}); it overlaps the SageAttention build", flush=True)


def verify_cuda_library_pins(runtime: dict) -> None:
    """Check the installed NVIDIA runtime/cuBLAS wheels against cuda_runtime in the runtime yaml."""
    cuda_cfg = dict(runtime.get("cuda_runtime", {}) or {})
    checks = (
        ("nvidia-cuda-runtime", str(cuda_cfg.get("runtime_version", "") or "").strip()),
        ("nvidia-cublas", str(cuda_cfg.get("cublas_version", "") or "").strip()),
    )
    mismatches = []
    for distribution, expected in checks:
        if not expected:
            raise RuntimeError(f"runtime_versions.yaml cuda_runtime is missing the {distribution} version.")
        try:
            installed = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            print(f"[CUDA LIBS] {distribution} metadata not found; skipped (the PyTorch GPU probe above is authoritative)")
            continue
        status = "PASS" if installed == expected else "MISMATCH"
        print(f"[CUDA LIBS] {distribution}={installed} expected={expected}: {status}")
        if installed != expected:
            mismatches.append(f"{distribution}: installed {installed}, runtime_versions.yaml cuda_runtime expects {expected}")
    if mismatches:
        raise RuntimeError(
            "The installed NVIDIA CUDA libraries do not match runtime_versions.yaml cuda_runtime "
            "(they must be the exact libraries the pinned PyTorch wheel depends on):\n" + "\n".join(mismatches)
        )


def install_pytorch_runtime(runtime: dict) -> None:
    """Install the locked SM75 PyTorch stack and validate native extensions in a child process."""
    _check_minimum_nvidia_driver(runtime)
    config = dict(runtime.get("pytorch", {}) or {})
    version = str(config.get("version", "") or "").strip()
    cuda = str(config.get("cuda", "") or "").strip().lower()
    index = str(config.get("index", "") or "").strip()
    torchvision_version = str(config.get("torchvision_version", "") or "").strip()
    torchaudio_version = str(config.get("torchaudio_version", "") or "").strip()
    if not all((version, cuda, index, torchvision_version, torchaudio_version)):
        raise RuntimeError("runtime_versions.yaml pytorch configuration is incomplete.")
    if not cuda.startswith("cu") or not cuda[2:].isdigit() or len(cuda[2:]) != 3:
        raise RuntimeError(
            "runtime_versions.yaml pytorch.cuda must use a cuNNN wheel tag; "
            f"got {cuda!r}."
        )
    base_version, expected_torch = _normalize_torch_version(version, cuda)
    if _pytorch_runtime_is_locked(runtime):
        print(f"[BOOTSTRAP WARM] reusing verified PyTorch={expected_torch}")
        return

    # The long-lived Kaggle notebook may still hold an older `torch` module in
    # sys.modules even after a previous bootstrap upgraded files on disk. Check
    # a clean interpreter before forcing another large wheel reinstall.
    disk_probe = subprocess.run(
        [sys.executable, "-c", _pytorch_runtime_probe_code(runtime)],
        capture_output=True, text=True, check=False,
    )
    if disk_probe.returncode == 0:
        live_torch = sys.modules.get("torch")
        if live_torch is not None and str(getattr(live_torch, "__version__", "")) != expected_torch:
            print(
                "[PYTORCH CACHE WARNING] the installed disk runtime is correct, but this notebook "
                f"still has torch {getattr(live_torch, '__version__', 'unknown')} loaded in memory. "
                "Fresh subprocesses use the locked build; do not reload torch in-place."
            )
        else:
            print(f"[BOOTSTRAP WARM] disk PyTorch runtime verified={expected_torch}")
        if disk_probe.stdout:
            print(disk_probe.stdout, end="")
        return

    expected_metadata = {
        "torch": expected_torch,
        "torchvision": torchvision_version,
        "torchaudio": torchaudio_version,
    }
    metadata_matches = all(
        _package_version_satisfied(package, expected)
        for package, expected in expected_metadata.items()
    )
    if os.getenv("H3_BOOTSTRAP_VERBOSE", "0").strip().lower() in {"1", "true", "yes", "on"}:
        print("[PYTORCH PROBE BEFORE INSTALL]", disk_probe.stdout, disk_probe.stderr)
    print("=" * 80)
    print("INSTALLING LOCKED PYTORCH RUNTIME")
    print("=" * 80)
    wheelhouse_args = _torch_wheelhouse_args(runtime)
    if wheelhouse_args:
        source_args = wheelhouse_args
    else:
        source_args = ["--index-url", index]
    args = [
        sys.executable, "-m", "pip", "install", "-q",
        "--disable-pip-version-check", "--no-cache-dir", "--upgrade", *source_args,
        f"torch=={base_version}",
        f"torchvision=={torchvision_version}",
        f"torchaudio=={torchaudio_version}",
    ]
    # Only force-reinstall when metadata already matches but the clean native
    # extension/CUDA probe failed. Normal version upgrades remain cacheable.
    if metadata_matches:
        args.insert(args.index("--upgrade"), "--force-reinstall")
    run(*args)

    verify = subprocess.run(
        [sys.executable, "-c", _pytorch_runtime_probe_code(runtime)],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.stdout:
        print(verify.stdout, end="")
    if verify.stderr:
        print(verify.stderr, end="")
    if verify.returncode != 0:
        raise RuntimeError(
            "Locked PyTorch/TorchVision/TorchAudio SM75 verification failed. "
            "See the fresh-process probe output above; refusing to continue with an unverified GPU stack."
        )
    print("[PYTORCH] exact CUDA wheel trio + TorchVision CUDA op + TorchAudio import/resample: PASS")

def _enforce_no_restart() -> None:
    """Require execution inside the live Kaggle IPython kernel."""
    try:
        from IPython import get_ipython
        in_kernel = get_ipython() is not None
    except Exception:
        in_kernel = False
    if os.getenv("JPY_PARENT_PID") and not in_kernel:
        raise RuntimeError("NO-RESTART bootstrap must run in the current Kaggle kernel; use `%run kaggle/bootstrap.py`, not `!python kaggle/bootstrap.py`.")
def _repair_loaded_pillow(expected_version: str) -> None:
    """Report the live-module boundary; never spoof PIL.__version__ after a wheel replacement."""
    loaded_pkg = sys.modules.get("PIL")
    if loaded_pkg is not None:
        loaded_version = str(getattr(loaded_pkg, "__version__", "unknown"))
        if loaded_version != expected_version:
            print(
                f"[PILLOW] notebook process holds Kaggle's preloaded Pillow {loaded_version}; "
                f"{expected_version} is installed on disk and verified in a fresh process. "
                "No kernel restart is needed: ComfyUI, the Director and the storyboard UI "
                "run as separate processes and import the installed version."
            )
            return
    import importlib
    importlib.invalidate_caches()
    import PIL
    if str(PIL.__version__) != expected_version:
        raise RuntimeError(
            f"Live Pillow version mismatch: expected={expected_version}, actual={PIL.__version__}."
        )
    print("[PILLOW CACHE] live Pillow module already matches disk version:", expected_version)

def patch_h3_fp16_runtime(runtime: dict) -> None:
    """Enable the native ComfyUI 0.47.5 H3 FP16 model path on T4 without stale forward rewrites."""
    model = COMFY / "comfy/ldm/minimax/model.py"
    supported = COMFY / "comfy/supported_models.py"
    if not model.is_file() or not supported.is_file():
        raise RuntimeError("Required ComfyUI H3 source files are missing.")
    model_text = model.read_text(encoding="utf-8")
    required_native = (
        "class MiniMaxH3Model",
        "def _embed_and_pack(",
        "preferred_attention=self.comfy_attention",
    )
    missing = [item for item in required_native if item not in model_text]
    if missing:
        raise RuntimeError(
            "ComfyUI H3 model.py does not match the v0.47.5 source contract; "
            "refusing to apply an old T4 forward patch: " + ", ".join(missing)
        )
    source = supported.read_text(encoding="utf-8")
    if "memory_usage_factor = 0.17" not in source:
        old_factor = "memory_usage_factor = 0.114"
        if source.count(old_factor) != 1:
            raise RuntimeError("MiniMaxH3 memory factor source contract changed; expected one 0.114 declaration.")
        source = source.replace(old_factor, "memory_usage_factor = 0.17", 1)
    expected_dtypes = "supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]"
    if expected_dtypes not in source:
        old_dtypes = "supported_inference_dtypes = [torch.bfloat16, torch.float32]"
        if source.count(old_dtypes) != 1:
            raise RuntimeError("MiniMaxH3 supported dtype declaration changed; refusing broad source modification.")
        source = source.replace(old_dtypes, expected_dtypes, 1)
    compile(source, str(supported), "exec")
    supported.write_text(source, encoding="utf-8")
    print("[H3 COMFY PATCH] native v0.47.5 H3 forward retained; T4 FP16 dtype and memory estimate enabled")


def _validate_h3_vae_decoder_source(source: str, filename: str) -> None:
    """Fail closed unless the pinned VAE class retains a valid guarded decoder."""
    marker = "# H3-T4-VAE-DTYPE: decoder input matches decoder parameters"
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise RuntimeError(
            f"Patched H3 VAE source is not valid Python: {filename}:{exc.lineno}: {exc.msg}"
        ) from exc

    vae_classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3VideoVAE"
    ]
    if len(vae_classes) != 1:
        raise RuntimeError(
            "Refusing to accept H3 VAE patch: expected exactly one top-level "
            "MiniMaxH3VideoVAE class."
        )
    methods = [
        node for node in vae_classes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_decode_pixels"
    ]
    if len(methods) != 1:
        raise RuntimeError(
            "H3 VAE decoder patch is invalid: MiniMaxH3VideoVAE must retain "
            "exactly one _decode_pixels(self, z) method."
        )

    method = methods[0]
    if len(method.args.args) < 2 or [arg.arg for arg in method.args.args[:2]] != ["self", "z"]:
        raise RuntimeError(
            "H3 VAE decoder patch is invalid: _decode_pixels must accept self and z."
        )
    segment = ast.get_source_segment(source, method) or ""
    required = (
        marker,
        "z = self.post_quant_conv(z)",
        "decoder_parameter = next(self.decoder.parameters(), None)",
        "if decoder_parameter is not None and z.dtype != decoder_parameter.dtype:",
        "z = z.to(decoder_parameter.dtype)",
        "return self.decoder(z)",
    )
    missing = [item for item in required if item not in segment]
    if missing:
        raise RuntimeError(
            "H3 VAE decoder patch is missing required method statements: "
            + ", ".join(missing)
        )
    if len(method.body) != 4 or not isinstance(method.body[2], ast.If):
        raise RuntimeError(
            "H3 VAE decoder patch has an unexpected _decode_pixels control-flow shape."
        )


def patch_h3_vae_decoder_dtype(runtime: dict) -> None:
    """Protect the v0.47.5 MiniMaxH3VideoVAE decoder input dtype."""
    enabled = bool(runtime.get("comfyui", {}).get("h3_vae_decoder_dtype_patch", True))
    if not enabled:
        print("[H3 VAE PATCH] disabled by runtime configuration")
        return
    target = COMFY / "comfy" / "ldm" / "minimax" / "vae.py"
    if not target.is_file():
        raise RuntimeError(f"H3 VAE source not found: {target}")

    source = target.read_text(encoding="utf-8")
    marker = "# H3-T4-VAE-DTYPE: decoder input matches decoder parameters"
    if marker in source:
        # A marker alone is not evidence of a valid patch. In particular, a
        # previous broken patch could leave the marker while deleting the def.
        _validate_h3_vae_decoder_source(source, str(target))
        print("[H3 VAE PATCH] already applied and AST-verified")
        return

    pattern = re.compile(
        r"(?m)^(?P<defline>[ \t]*def _decode_pixels\(self, z\):)[ \t]*\n"
        r"(?P<bodyindent>[ \t]+)return self\.decoder\(self\.post_quant_conv\(z\)\)[ \t]*$"
    )
    matches = list(pattern.finditer(source))
    if len(matches) != 1:
        raise RuntimeError(
            "Refusing to patch H3 VAE: expected exactly one pinned v0.47.5 "
            "MiniMaxH3VideoVAE._decode_pixels(self, z) return expression."
        )

    match = matches[0]
    indent = match.group("bodyindent")
    replacement = "\n".join(
        (
            match.group("defline"),
            f"{indent}z = self.post_quant_conv(z)",
            f"{indent}{marker}",
            f"{indent}decoder_parameter = next(self.decoder.parameters(), None)",
            f"{indent}if decoder_parameter is not None and z.dtype != decoder_parameter.dtype:",
            f"{indent}    z = z.to(decoder_parameter.dtype)",
            f"{indent}return self.decoder(z)",
        )
    )
    patched = source[:match.start()] + replacement + source[match.end():]
    compile(patched, str(target), "exec")
    _validate_h3_vae_decoder_source(patched, str(target))
    target.write_text(patched, encoding="utf-8")
    print("[H3 VAE PATCH] v0.47.5 _decode_pixels dtype guard applied and AST-verified")


def _exact_requirement_pin(package_name: str) -> str:
    """Return the sole exact pin for a package from requirements.txt."""
    requirements_path = ROOT / "requirements.txt"
    if not requirements_path.is_file():
        raise RuntimeError(f"Project dependency manifest is missing: {requirements_path}")
    matches = []
    for raw in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "==" not in line:
            continue
        name, version = line.split("==", 1)
        if name.strip().lower().replace("_", "-") == package_name.lower().replace("_", "-"):
            version = version.split(";", 1)[0].strip()
            if version:
                matches.append(version)
    if len(matches) != 1:
        raise RuntimeError(
            f"requirements.txt must contain exactly one exact pin for {package_name}."
        )
    return matches[0]


def _director_isolated_environment() -> dict[str, str]:
    """Environment for building/running the Director venv: no notebook Python paths, no implicit uv torch backend."""
    isolated = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "UV_SYSTEM_PYTHON", "UV_TORCH_BACKEND"):
        isolated.pop(key, None)
    isolated["UV_LINK_MODE"] = os.getenv("H3_DIRECTOR_UV_LINK_MODE", "hardlink").strip() or "hardlink"
    # Share one uv cache across bootstrap processes when a writable local directory is available.
    if not isolated.get("UV_CACHE_DIR"):
        shared_cache = Path(
            os.getenv("H3_UV_CACHE_DIR", str(RUNTIME_CACHE_ROOT / "uv-cache"))
        ).expanduser()
        try:
            shared_cache.mkdir(parents=True, exist_ok=True)
            isolated["UV_CACHE_DIR"] = str(shared_cache)
        except OSError:
            pass
    return isolated


def _read_installed_vllm_requirements(venv_python: Path, env: dict[str, str]) -> list[str]:
    """vLLM's own requirements for this platform, read from the installed metadata, without the torch family.

    The vLLM wheel pins its build torch; the project torch is installed separately and held by constraints.
    """
    code = r'''
import json
from importlib import metadata
from pip._vendor.packaging.requirements import Requirement
skip = {"torch", "torchvision", "torchaudio"}
out = []
for raw in metadata.requires("vllm") or []:
    req = Requirement(raw)
    if req.marker is not None and not req.marker.evaluate({"extra": ""}):
        continue
    if req.name.lower().replace("_", "-") in skip:
        continue
    out.append(str(req))
print("H3_VLLM_REQUIREMENTS=" + json.dumps(out))
'''
    result = subprocess.run([str(venv_python), "-c", code], capture_output=True, text=True, check=False, env=env)
    line = next((ln for ln in result.stdout.splitlines() if ln.startswith("H3_VLLM_REQUIREMENTS=")), "")
    if result.returncode != 0 or not line:
        raise RuntimeError("Could not read the installed vLLM requirements: " + (result.stderr or result.stdout)[-600:])
    requirements = json.loads(line.split("=", 1)[1])
    if not requirements:
        raise RuntimeError("The installed vLLM wheel reported no requirements; refusing a dependency-less Director.")
    return [str(item) for item in requirements]


def _resolve_director_checkpoint() -> Path:
    """Validate the exact Director checkpoint directory declared in model_paths.yaml."""
    model_config = dict(load_yaml(MODEL_MANIFEST).get("director_model", {}) or {})
    configured_value = str(model_config.get("path", "") or "").strip()
    if not configured_value:
        raise FileNotFoundError("model_paths.yaml director_model.path is empty.")

    configured_path = Path(configured_value).expanduser()
    if not configured_path.is_absolute():
        raise RuntimeError("model_paths.yaml director_model.path must be an absolute path.")
    model_path = configured_path.resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(
            "The Director checkpoint directory configured in model_paths.yaml does not exist: "
            f"{model_path}. No alternate-path search or environment override is performed."
        )

    checkpoint = dict(model_config.get("checkpoint", {}) or {})
    index_name = str(checkpoint.get("index_file", "model.safetensors.index.json"))
    required = tuple(str(name) for name in checkpoint.get("required_files", ("config.json", "tokenizer.json"))) + (index_name,)
    missing = [name for name in required if not (model_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Configured Qwen3-14B-AWQ checkpoint is incomplete at {model_path}: missing {', '.join(missing)}."
        )

    try:
        index_data = json.loads((model_path / index_name).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise FileNotFoundError(f"Invalid checkpoint index {model_path / index_name}: {exc}") from exc
    weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise FileNotFoundError(f"Checkpoint index has no non-empty weight_map: {model_path / index_name}")

    shards = sorted({str(name).strip() for name in weight_map.values() if str(name).strip()})
    if not shards:
        raise FileNotFoundError(f"Checkpoint index contains no shard filenames: {model_path / index_name}")
    for shard_name in shards:
        shard_path = Path(shard_name)
        if shard_path.is_absolute() or len(shard_path.parts) != 1 or shard_path.name != shard_name:
            raise RuntimeError(f"Unsafe shard filename in Qwen checkpoint index: {shard_name!r}")
        if not (model_path / shard_path).is_file():
            raise FileNotFoundError(f"Qwen checkpoint shard referenced by index is missing: {model_path / shard_name}")

    return model_path


def install_director_runtime(
    runtime: dict,
) -> None:
    """Install the isolated local-Qwen vLLM runtime without mutating H3 Torch."""
    inventory = load_yaml(MODEL_MANIFEST)
    inventory_policy = dict(inventory.get("policy", {}) or {})
    if inventory_policy.get("allow_director_qwen") is not True:
        raise RuntimeError(
            "model_paths.yaml policy.allow_director_qwen must be true for the locked Director runtime."
        )
    director = runtime.get("director", {}) or {}
    model_config = dict(inventory.get("director_model", {}) or {})
    if str(model_config.get("runtime", "") or "").strip().lower() != "vllm":
        raise RuntimeError("model_paths.yaml director_model.runtime must be 'vllm'.")
    model_path = _resolve_director_checkpoint()
    vllm_version = str(director.get("vllm_version", "") or "").strip()
    wrapt_version = str(runtime["python"]["wrapt_version"]).strip()
    director_python = tuple(int(value) for value in str(runtime.get("python", {}).get("kaggle", "3.12")).split(".")[:2])
    if director_python != (3, 12) or sys.version_info[:2] != director_python:
        raise RuntimeError(
            "The isolated vLLM Director environment must be created from Python 3.12; "
            f"configured={director_python}, current={sys.version_info[:2]}."
        )
    torch_version = str(director.get("vllm_torch_version", "") or "").strip()
    cuda_tag = str(director.get("vllm_cuda", "") or "").strip().lower()
    loader_strategy = str(director.get("safetensors_load_strategy", "lazy") or "lazy").strip().lower()
    if not vllm_version:
        raise RuntimeError("runtime_versions.yaml director.vllm_version is required.")
    if director.get("system_site_packages") is not True:
        raise RuntimeError("runtime_versions.yaml director.system_site_packages must be true to share the project Torch stack.")
    if not torch_version:
        raise RuntimeError("runtime_versions.yaml director.vllm_torch_version is required.")
    expected_director_cuda = _cuda_runtime_from_tag(cuda_tag)
    if loader_strategy not in {"eager", "lazy", "prefetch", "torchao"}:
        raise RuntimeError(
            "runtime_versions.yaml director.safetensors_load_strategy must be one of "
            f"eager/lazy/prefetch/torchao, got {loader_strategy!r}."
        )
    expected_director_torch = f"{torch_version}+{cuda_tag}"
    transformers_version = _exact_requirement_pin("transformers")
    tokenizers_version = _exact_requirement_pin("tokenizers")
    env_dir_value = str(director.get("vllm_env_dir", "") or "").strip()
    tensor_parallel_size = int(director.get("tensor_parallel_size", 0) or 0)
    if not env_dir_value:
        raise RuntimeError("runtime_versions.yaml director.vllm_env_dir is required.")
    if tensor_parallel_size <= 0:
        raise RuntimeError("runtime_versions.yaml director.tensor_parallel_size must be positive.")
    env_dir = Path(
        os.getenv("H3_DIRECTOR_VLLM_ENV_DIR", env_dir_value)
    ).expanduser().resolve()
    print("=" * 80)
    print("INSTALLING QWEN DIRECTOR RUNTIME")
    print("=" * 80)
    print("[DIRECTOR]", f"model={model_path}")
    print("[DIRECTOR]", f"backend=vllm version={vllm_version}")
    print("[DIRECTOR]", f"isolated_env={env_dir}")
    uv = shutil.which("uv")
    if uv is None:
        run(sys.executable, "-m", "pip", "install", "-q", "uv")
        uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required to create the isolated Director environment.")
    # A failed/partial Director install must not be reused. The versioned env path
    # is deliberately separate from the historical 0.31 path; only this venv
    # is removed, never either model checkpoint directory.
    if env_dir.is_symlink():
        raise RuntimeError(f"Refusing to rebuild a symlinked Director environment: {env_dir}")
    if env_dir.exists():
        shutil.rmtree(env_dir)
    env_dir.parent.mkdir(parents=True, exist_ok=True)
    env = _director_isolated_environment()
    uv_link_mode = str(env.get("UV_LINK_MODE", "hardlink") or "hardlink")
    run(
        uv, "venv", str(env_dir), "--python", sys.executable,
        "--system-site-packages", "--link-mode", uv_link_mode,
        env=env,
    )
    venv_python = env_dir / "bin" / "python"
    if not venv_python.is_file() or not os.access(venv_python, os.X_OK):
        raise RuntimeError(f"Invalid executable Director Python: {venv_python}")
    wheel_build_cuda = str(director.get("vllm_wheel_build_cuda", "") or "").strip().lower()
    install_mode = str(director.get("vllm_install_mode", "") or "").strip().lower()
    if not re.fullmatch(r"cu\d{3}", wheel_build_cuda):
        raise RuntimeError("runtime_versions.yaml director.vllm_wheel_build_cuda must be a cuNNN tag.")
    if install_mode != "stable_abi_no_deps":
        raise RuntimeError("runtime_versions.yaml director.vllm_install_mode must be stable_abi_no_deps.")
    pytorch_cfg = dict(runtime.get("pytorch", {}) or {})
    pytorch_index = str(pytorch_cfg.get("index", "") or "").strip()
    if (
        str(pytorch_cfg.get("version", "") or "").strip() != torch_version
        or str(pytorch_cfg.get("cuda", "") or "").strip().lower() != cuda_tag
    ):
        raise RuntimeError(
            "The Director must use the same torch build as ComfyUI: runtime_versions.yaml director.vllm_torch_version/"
            "vllm_cuda must equal pytorch.version/pytorch.cuda."
        )
    torchvision_pin = str(pytorch_cfg.get("torchvision_version", "") or "").strip()
    torchaudio_pin = str(pytorch_cfg.get("torchaudio_version", "") or "").strip()
    if not (pytorch_index and torchvision_pin and torchaudio_pin):
        raise RuntimeError("runtime_versions.yaml pytorch.index/torchvision_version/torchaudio_version are required.")
    print("[DIRECTOR]", f"install_mode={install_mode} torch={expected_director_torch} (vLLM wheel built for {wheel_build_cuda})")
    # ComfyUI owns the one project-wide Torch installation. This venv isolates
    # vLLM and its Python dependencies but inherits that exact Torch stack via
    # --system-site-packages; duplicating Torch here used several GiB and caused
    # Kaggle working-disk exhaustion.
    index_args = (
        "--index-url", pytorch_index, "--extra-index-url", "https://pypi.org/simple",
        "--index-strategy", "unsafe-best-match",
    )
    shared_torch_probe = subprocess.run(
        [str(venv_python), "-c", (
            "import torch, torchvision, torchaudio; "
            f"assert torch.__version__ == {expected_director_torch!r}; "
            f"assert torchvision.__version__ == {torchvision_pin!r}; "
            f"assert torchaudio.__version__ == {torchaudio_pin!r}; "
            "print('Shared project Torch stack: PASS')"
        )],
        capture_output=True, text=True, check=False, env=env,
    )
    if shared_torch_probe.returncode != 0:
        raise RuntimeError(
            "The Director venv cannot see the locked project Torch stack. "
            "Install/verify PyTorch before creating the vLLM runtime.\n"
            + (shared_torch_probe.stdout or "") + (shared_torch_probe.stderr or "")
        )
    print(shared_torch_probe.stdout.strip(), flush=True)
    _stage_started = time.perf_counter()
    step = subprocess.run(
        [uv, "pip", "install", "-q", "--python", str(venv_python), "--link-mode", uv_link_mode, "--no-deps", f"vllm=={vllm_version}"],
        env=env, check=False, text=True,
    )
    if step.returncode != 0:
        raise RuntimeError(f"Failed to install vllm=={vllm_version} into the Director environment.")
    print(f"[DIRECTOR TIMING] vllm=={vllm_version} (no deps): {time.perf_counter() - _stage_started:.0f}s", flush=True)
    _stage_started = time.perf_counter()
    vllm_requirements = _read_installed_vllm_requirements(venv_python, env)
    with tempfile.TemporaryDirectory(prefix="h3_director_requirements_") as requirements_dir:
        requirements_path = Path(requirements_dir) / "vllm-requirements.txt"
        constraints_path = Path(requirements_dir) / "constraints.txt"
        requirements_path.write_text("\n".join(vllm_requirements) + "\n", encoding="utf-8")
        constraints_path.write_text(
            "\n".join(
                (
                    f"torch=={torch_version}+{cuda_tag}",
                    f"torchvision=={torchvision_pin}",
                    f"torchaudio=={torchaudio_pin}",
                    f"wrapt=={wrapt_version}",
                    f"transformers=={transformers_version}",
                    f"tokenizers=={tokenizers_version}",
                )
            )
            + "\n",
            encoding="utf-8",
        )
        step = subprocess.run(
            [
                uv, "pip", "install", "-q", "--python", str(venv_python), "--link-mode", uv_link_mode,
                *index_args, "--constraints", str(constraints_path), "-r", str(requirements_path),
                f"wrapt=={wrapt_version}", f"transformers=={transformers_version}", f"tokenizers=={tokenizers_version}",
            ],
            env=env, check=False, text=True,
        )
    if step.returncode != 0:
        raise RuntimeError("Failed to install the vLLM runtime dependencies into the Director environment.")
    print(f"[DIRECTOR TIMING] vLLM dependencies: {time.perf_counter() - _stage_started:.0f}s", flush=True)
    _stage_started = time.perf_counter()
    verification = subprocess.run(
        [
            str(venv_python), "-c",
            (
                "import sys, vllm, torch, inspect, wrapt, transformers, tokenizers; "
                "from pathlib import Path; "
                f"assert not Path(torch.__file__).resolve().is_relative_to(Path({str(env_dir)!r}).resolve()), 'Director copied a second Torch into its venv'; "
                "from transformers import Qwen3Config; "
                "from vllm.config import SpeculativeConfig; "
                "from vllm.config.load import LoadConfig; "
                "assert sys.version_info[:2] == (3, 12), sys.version; "
                "print('vLLM import: PASS'); "
                "print('wrapt version:', wrapt.__version__); "
                "print('vLLM version:', vllm.__version__); "
                "print('Director Torch version:', torch.__version__); "
                "print('Director CUDA runtime:', torch.version.cuda); "
                "print('safetensors_load_strategy supported:', 'safetensors_load_strategy' in inspect.signature(LoadConfig).parameters); "
                "print('Transformers version:', transformers.__version__); "
                "print('tokenizers version:', tokenizers.__version__); "
                "print('Qwen3 config import: PASS', Qwen3Config.__name__); "
                f"assert torch.__version__ == {expected_director_torch!r}; "
                f"assert torch.version.cuda == {expected_director_cuda!r}; "
                "import torchvision; "
                f"assert torchvision.__version__ == {torchvision_pin!r}, torchvision.__version__; "
                "assert 'safetensors_load_strategy' in inspect.signature(LoadConfig).parameters; "
                f"assert torch.cuda.is_available() and torch.cuda.device_count() == {tensor_parallel_size}; "
                "assert all(torch.cuda.get_device_capability(i) == (7, 5) for i in range(torch.cuda.device_count())); "
                "import importlib; importlib.import_module('vllm._C_stable_libtorch'); "
                "x = torch.randn(4, 256, device='cuda:0', dtype=torch.float16); "
                "y = torch.empty(4, 128, device='cuda:0', dtype=torch.float16); "
                "torch.ops._C.silu_and_mul(y, x); torch.cuda.synchronize(0); "
                "assert torch.allclose(y, torch.nn.functional.silu(x[:, :128]) * x[:, 128:], atol=1e-2, rtol=1e-2), 'Stable ABI CUDA op mismatch'; "
                "print('vLLM Stable ABI compiled CUDA op: PASS'); "
                "print('Torch CUDA:', torch.cuda.is_available()); "
                "print('GPU count:', torch.cuda.device_count()); "
                "print('GPU capability:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"
            ),
        ],
        capture_output=True, text=True, check=False, env=env,
    )
    print(verification.stdout)
    if verification.stderr:
        print(verification.stderr)
    if verification.returncode != 0:
        raise RuntimeError("vLLM isolated runtime verification failed.")
    print(f"[DIRECTOR TIMING] verification: {time.perf_counter() - _stage_started:.0f}s", flush=True)
    observed_wrapt_version = None
    for line in verification.stdout.splitlines():
        if line.startswith("wrapt version:"):
            observed_wrapt_version = line.split(":", 1)[1].strip()
            break
    if observed_wrapt_version != wrapt_version:
        raise RuntimeError(
            "Director isolated runtime wrapt mismatch: "
            f"observed={observed_wrapt_version!r}, expected={wrapt_version!r}."
        )
    observed_versions = {}
    for line in verification.stdout.splitlines():
        if ":" in line:
            name, value = line.split(":", 1)
            observed_versions[name.strip()] = value.strip()
    observed_version = observed_versions.get("vLLM version", "")
    if observed_version != vllm_version:
        raise RuntimeError(
            "Director runtime verification version mismatch: "
            f"observed={observed_version!r}, configured={vllm_version!r}."
        )
    observed_transformers = observed_versions.get("Transformers version", "")
    if observed_transformers != transformers_version:
        raise RuntimeError(
            "Director Transformers version mismatch: "
            f"observed={observed_transformers!r}, expected={transformers_version!r}."
        )
    observed_tokenizers = observed_versions.get("tokenizers version", "")
    if observed_tokenizers != tokenizers_version:
        raise RuntimeError(
            "Director tokenizers version mismatch: "
            f"observed={observed_tokenizers!r}, expected={tokenizers_version!r}."
        )
    if "Qwen3 config import: PASS" not in verification.stdout:
        raise RuntimeError("Director runtime did not import the pinned Transformers Qwen3 config.")
    if "vLLM Stable ABI compiled CUDA op: PASS" not in verification.stdout:
        raise RuntimeError("Director runtime did not run a vLLM Stable ABI CUDA kernel on the project torch.")
    observed_gpu_count = None
    for line in verification.stdout.splitlines():
        if line.startswith("GPU count:"):
            try:
                observed_gpu_count = int(line.split(":", 1)[1].strip())
            except ValueError:
                observed_gpu_count = None
            break
    if observed_gpu_count != tensor_parallel_size:
        raise RuntimeError(
            "Qwen Director GPU topology mismatch: "
            f"observed={observed_gpu_count}, configured tensor_parallel_size={tensor_parallel_size}."
        )
    print("[DIRECTOR] standard Qwen decoding is active.")
def install_storyboard_runtime(
    runtime: dict,
) -> None:
    """Install and verify the exact Gradio runtime before the Pillow override.

    Refuse to continue when this live notebook already imported a different
    Gradio version: replacing its package files cannot safely replace the
    already-loaded Python modules. Pillow is verified separately at the final
    dependency boundary, after every later installer has completed.
    """
    storyboard = runtime.get("storyboard", {}) or {}
    gradio_version = str(storyboard.get("gradio_version", "") or "").strip()
    if not gradio_version:
        raise RuntimeError("runtime_versions.yaml storyboard.gradio_version is required.")

    loaded_gradio = sys.modules.get("gradio")
    if loaded_gradio is not None:
        loaded_version = str(getattr(loaded_gradio, "__version__", "unknown"))
        if loaded_version != gradio_version:
            raise RuntimeError(
                "Gradio was already imported into the live Kaggle kernel at "
                f"version {loaded_version!r}; it cannot be safely hot-swapped to "
                f"{gradio_version}. Start a fresh Kaggle kernel before bootstrap."
            )

    if _package_version_satisfied("gradio", gradio_version):
        print("[BOOTSTRAP WARM] Gradio already locked", gradio_version)
    else:
        run(
            sys.executable, "-m", "pip", "install", "-q",
            "--disable-pip-version-check", f"gradio=={gradio_version}",
        )

    verify = subprocess.run(
        [sys.executable, "-c", (
            "import importlib.metadata as md, gradio; "
            f"assert md.version('gradio') == {gradio_version!r}; "
            f"assert gradio.__version__ == {gradio_version!r}; "
            "assert hasattr(gradio, 'Blocks') and hasattr(gradio, 'Image'); "
            "print('Gradio:', gradio.__version__); "
            "print('Gradio import/API smoke: PASS')"
        )],
        capture_output=True, text=True, check=False,
    )
    if verify.stdout:
        print(verify.stdout, end="")
    if verify.stderr:
        print(verify.stderr, end="")
    if verify.returncode != 0:
        raise RuntimeError(
            f"Fresh-process Gradio {gradio_version} verification failed. "
            "The bootstrap will not continue with an unverified storyboard UI runtime."
        )
def install_and_verify_pillow_runtime(runtime: dict) -> None:
    """Install Pillow last, intentionally bypassing Gradio 6.x's stale <13 metadata cap."""
    pillow_version = str(runtime.get("storyboard", {}).get("pillow_version", "")).strip()
    if not pillow_version:
        raise RuntimeError("runtime_versions.yaml storyboard.pillow_version is missing.")
    if _probe_pillow(pillow_version):
        print("[BOOTSTRAP WARM] Pillow + Gradio image smoke already verified", pillow_version)
    else:
        print(
            "[PILLOW] installing the runtime-pinned Pillow without dependency resolution; "
            "Pillow is installed last at the audited pin and smoke-tested with Gradio."
        )
        run(
            sys.executable, "-m", "pip", "install", "-q",
            "--disable-pip-version-check", "--no-deps", "--only-binary=:all:",
            "--upgrade", f"Pillow=={pillow_version}",
        )
    _repair_loaded_pillow(pillow_version)
    verify = subprocess.run(
        [sys.executable, "-c", (
            "import io, importlib.metadata as md, PIL, gradio; "
            "from PIL import Image; "
            f"assert PIL.__version__ == {pillow_version!r}; "
            f"assert md.version('Pillow') == {pillow_version!r}; "
            "b=io.BytesIO(); Image.new('RGB',(8,8)).save(b,format='PNG'); b.seek(0); "
            "im=Image.open(b); im.load(); assert im.size==(8,8); "
            "assert hasattr(gradio,'Image'); "
            "print('Pillow:', PIL.__version__); print('Gradio:', gradio.__version__); "
            "print('Pillow/Gradio image compatibility: PASS')"
        )],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.stdout:
        print(verify.stdout, end="")
    if verify.stderr:
        print(verify.stderr, end="")
    if verify.returncode != 0:
        raise RuntimeError(
            "Fresh-process Pillow/Gradio compatibility verification failed. "
            "The bootstrap will not continue with an unverified Pillow override."
        )

def remove_legacy_context_ir_node() -> None:
    """Remove the retired external Context-IR bridge from runtime custom_nodes."""
    destination = CUSTOM / "ComfyUI-MiniMax-H3-ContextIR"
    if destination.exists():
        shutil.rmtree(destination, ignore_errors=True)
    for key in (
        "H3_CONTEXT_IR_OFFICIAL_ENABLED",
        "H3_CONTEXT_IR_OFFICIAL_PREFERRED",
        "H3_CONTEXT_IR_OFFICIAL_REQUIRED",
        "H3_CONTEXT_IR_TIMEOUT_SECONDS",
        "H3_CONTEXT_IR_POLL_INTERVAL_SECONDS",
        "H3_CONTEXT_IR_MAX_POLLS",
        "H3_CONTEXT_IR_MAX_IMAGE_MB",
        "H3_CONTEXT_IR_MAX_VIDEO_MB",
        "H3_CONTEXT_IR_MAX_AUDIO_MB",
    ):
        os.environ.pop(key, None)
    print("[NODE] retired external MiniMax H3 Context-IR bridge removed")

def prepare_locked_h3_optimization_source(runtime: dict) -> None:
    """Verify the pinned H3-Optimizations commit without rewriting a valid checkout."""
    node_dir = CUSTOM / "H3-Optimizations"
    expected_revision = str(runtime.get("h3_optimization", {}).get("revision", "")).strip()
    if not node_dir.is_dir():
        raise RuntimeError(f"H3-Optimizations runtime directory is missing: {node_dir}")
    if len(expected_revision) != 40:
        raise RuntimeError("runtime_versions.yaml contains no valid H3-Optimizations SHA")
    actual_revision = _git_head(node_dir)
    if actual_revision != expected_revision:
        _ensure_git_revision(node_dir, expected_revision)
        run("git", "-C", node_dir, "reset", "--hard", expected_revision)
        actual_revision = _git_head(node_dir)
        if actual_revision != expected_revision:
            raise RuntimeError(
                "H3-Optimizations checkout did not reach the locked revision: "
                f"expected={expected_revision}, actual={actual_revision}"
            )
        print("[H3 OPT] checkout repaired to the locked revision: PASS")
        return

    # The following four project-owned patches are idempotent and verify their
    # own full source contracts. Preserve those exact overlays, but reset any
    # unexpected worktree edits before the patch functions re-apply/verify them.
    allowed_overlays = {
        "h3_optimizations/qkv/providers.py",
        "h3_optimizations/apply.py",
        "h3_optimizations/qkv/bf16.py",
        "h3_optimizations/attention_forward.py",
    }
    status = subprocess.run(
        ["git", "-C", str(node_dir), "status", "--porcelain"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    unexpected = [
        line[3:].strip() for line in status
        if len(line) >= 4 and line[3:].strip() not in allowed_overlays
    ]
    if unexpected:
        print("[H3 OPT] unexpected worktree changes; restoring pinned source: " + ", ".join(unexpected), flush=True)
        run("git", "-C", node_dir, "reset", "--hard", expected_revision)
    else:
        print("[BOOTSTRAP WARM] H3-Optimizations commit locked; preserving project-owned source overlays")


def patch_h3_bounded_qkv(runtime: dict) -> None:
    """Patch the locked H3-Optimizations resolver for the H3 T4 QKV edge case.

    The rule belongs inside resolve_qkv_provider's Preserve-precision branch:
    the resolver owns request semantics, while _resolve_preserve_precision_qkv
    does not receive request or memory_optimize. The apply layer only adds
    selected-provider telemetry and never overrides an explicit user request.
    """
    node_dir = CUSTOM / "H3-Optimizations"
    providers = node_dir / "h3_optimizations" / "qkv" / "providers.py"
    apply_source = node_dir / "h3_optimizations" / "apply.py"
    expected_revision = "c86419305a4563b54aa988722ef7c0dcb465a385"
    configured_revision = str(
        runtime.get("h3_optimization", {}).get("revision", "")
    ).strip()
    if configured_revision != expected_revision:
        raise RuntimeError(
            "Refusing the H3 T4 bounded-QKV patch because runtime_versions.yaml "
            "does not pin the source contract this patch targets: "
            f"expected={expected_revision}, configured={configured_revision or 'missing'}."
        )
    if not node_dir.is_dir():
        raise RuntimeError(f"H3-Optimizations runtime directory is missing: {node_dir}")

    actual_revision = subprocess.check_output(
        ["git", "-C", str(node_dir), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    if actual_revision != expected_revision:
        raise RuntimeError(
            "Refusing the H3 T4 bounded-QKV patch because the installed "
            f"H3-Optimizations revision is {actual_revision}, expected {expected_revision}."
        )
    for target in (providers, apply_source):
        if not target.is_file():
            raise RuntimeError(f"H3-Optimizations source is missing: {target}")

    provider_source = providers.read_text(encoding="utf-8")
    provider_marker = "# MINIMAX_H3_T4_PRESERVE_BOUNDED_QKV"
    provider_contract = (
        "request == FUSED_QKV_PRESERVE_BF16",
        "backend_kind == 'existing'",
        "memory_optimize",
        "inventory.qkv_convrot_int8_256",
        "QKV_BF16_CHUNKED",
        "reason=force_t4_bounded_native_projection",
    )
    if provider_marker in provider_source:
        missing = [needle for needle in provider_contract if needle not in provider_source]
        if missing:
            raise RuntimeError(
                "H3 T4 bounded-QKV provider marker exists but the resolver contract "
                "is incomplete; refusing to continue:\n" + "\n".join(missing)
            )
        compile(provider_source, str(providers), "exec")
        print("[H3 T4 QKV PATCH] providers.py already patched: AST/contract verified")
    else:
        resolver_anchor = """    if request == FUSED_QKV_PRESERVE_BF16:
        return _resolve_preserve_precision_qkv(
            inventory, backend_kind, kitchen_producer_available
        )"""
        resolver_replacement = """    if request == FUSED_QKV_PRESERVE_BF16:
        # MINIMAX_H3_T4_PRESERVE_BOUNDED_QKV
        # Keep the special case in this resolver: request and memory_optimize
        # are parameters here, not locals of _resolve_preserve_precision_qkv.
        # The native ConvRot-256 INT8 projection is processed in bounded token
        # chunks for the existing dense-attention Preserve-precision path.
        if (
            backend_kind == 'existing'
            and memory_optimize
            and inventory.qkv_convrot_int8_256
        ):
            print(
                '[H3T4_BOUNDED_QKV_SELECTED] '
                'backend=existing '
                'memory_optimize=True '
                'qkv=ConvRot-256-INT8 '
                'provider=chunked_bf16_qkv '
                'reason=force_t4_bounded_native_projection',
                flush=True,
            )
            return QKVProviderResolution(
                QKV_BF16_CHUNKED,
                False,
                'T4 H3 safety: bounded native ConvRot-256 INT8 QKV '
                'projection selected for existing dense attention',
            )
        return _resolve_preserve_precision_qkv(
            inventory, backend_kind, kitchen_producer_available
        )"""
        if provider_source.count(resolver_anchor) != 1:
            raise RuntimeError(
                "H3-Optimizations 0.4.0 providers.py no longer matches the locked "
                "Preserve-precision resolver contract; refusing to patch."
            )
        provider_source = provider_source.replace(resolver_anchor, resolver_replacement, 1)
        compile(provider_source, str(providers), "exec")
        providers.write_text(provider_source, encoding="utf-8")
        print("[H3 T4 QKV PATCH] providers.py patched: PASS")

    apply_text = apply_source.read_text(encoding="utf-8")
    apply_marker = "# MINIMAX_H3_T4_QKV_RUNTIME_SELECTION"
    apply_contract = (
        "QKV runtime selection: provider=%s projector=%s",
        "getattr(attention.projector, 'chunk_rows', None)",
    )
    if apply_marker in apply_text:
        missing = [needle for needle in apply_contract if needle not in apply_text]
        if missing:
            raise RuntimeError(
                "H3 T4 QKV apply telemetry marker exists but its source contract "
                "is incomplete; refusing to continue:\n" + "\n".join(missing)
            )
        compile(apply_text, str(apply_source), "exec")
        print("[H3 T4 QKV PATCH] apply.py telemetry already present: VERIFIED")
    else:
        log_anchor = """        environment.device_name,
    )
    if phase == 'prepare':"""
        log_replacement = """        environment.device_name,
    )
    # MINIMAX_H3_T4_QKV_RUNTIME_SELECTION
    logging.warning(
        '%s QKV runtime selection: provider=%s projector=%s '
        'backend_kind=%s chunk_rows=%s reason=%s',
        LOG_PREFIX,
        qkv.provider_id,
        getattr(attention.projector, 'name', None),
        attention.backend_kind,
        getattr(attention.projector, 'chunk_rows', None),
        qkv.reason,
    )
    if phase == 'prepare':"""
        if apply_text.count(log_anchor) != 1:
            raise RuntimeError(
                "H3-Optimizations 0.4.0 apply.py no longer matches the locked "
                "QKV runtime telemetry contract; refusing to patch."
            )
        apply_text = apply_text.replace(log_anchor, log_replacement, 1)
        compile(apply_text, str(apply_source), "exec")
        apply_source.write_text(apply_text, encoding="utf-8")
        print("[H3 T4 QKV PATCH] apply.py telemetry patched: PASS")

    # Confirm the branch is in the right function, after explicit Off handling,
    # and that its helper no longer references out-of-scope resolver variables.
    provider_source = providers.read_text(encoding="utf-8")
    apply_text = apply_source.read_text(encoding="utf-8")
    resolver = provider_source.split("def resolve_qkv_provider(", 1)
    if len(resolver) != 2:
        raise RuntimeError("H3 provider resolver definition is missing after patch.")
    resolver_tail = resolver[1]
    preserve_position = resolver_tail.find("if request == FUSED_QKV_PRESERVE_BF16:")
    off_position = resolver_tail.find("if request == FUSED_QKV_OFF:")
    if off_position < 0 or preserve_position < 0 or off_position > preserve_position:
        raise RuntimeError(
            "H3 T4 QKV resolver patch must preserve the explicit QKV Off guard before Preserve-precision handling."
        )
    helper = provider_source.split("def _resolve_preserve_precision_qkv(", 1)[1].split(
        "def resolve_qkv_provider(", 1
    )[0]
    if "memory_optimize" in helper or "request ==" in helper:
        raise RuntimeError(
            "H3 T4 QKV patch left resolver-only variables inside the preserve helper."
        )
    required = (
        provider_marker,
        "request == FUSED_QKV_PRESERVE_BF16",
        "backend_kind == 'existing'",
        "memory_optimize",
        "inventory.qkv_convrot_int8_256",
        "QKV_BF16_CHUNKED",
        apply_marker,
        *apply_contract,
    )
    missing = [needle for needle in required if needle not in provider_source + apply_text]
    if missing:
        raise RuntimeError(
            "H3 T4 bounded-QKV patch verification failed:\n" + "\n".join(missing)
        )
    compile(provider_source, str(providers), "exec")
    compile(apply_text, str(apply_source), "exec")
    print(
        "[H3 T4 QKV PATCH] PASS: locked providers.py + apply.py patched/verified "
        f"at H3-Optimizations {actual_revision}"
    )

def patch_h3_qkv_binding_lifetime(runtime: dict) -> None:
    """Keep the native ConvRot QKV binding alive while streamed Q is consumed."""
    node_dir = CUSTOM / "H3-Optimizations"
    target = node_dir / "h3_optimizations" / "qkv" / "bf16.py"
    expected_revision = "c86419305a4563b54aa988722ef7c0dcb465a385"
    configured_revision = str(runtime.get("h3_optimization", {}).get("revision", "") or "").strip()
    if configured_revision != expected_revision:
        raise RuntimeError(
            "Refusing the H3 T4 QKV binding-lifetime patch because runtime_versions.yaml "
            "does not pin the source contract this patch targets: "
            f"expected={expected_revision}, configured={configured_revision or 'missing'}."
        )
    marker = "# MINIMAX_H3_T4_KEEP_CONVROT_BINDING_FOR_Q_STREAM"

    if not target.is_file():
        raise RuntimeError(f"H3 QKV BF16 source is missing: {target}")
    actual_revision = subprocess.check_output(
        ["git", "-C", str(node_dir), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    if actual_revision != expected_revision:
        raise RuntimeError(
            "Refusing the H3 T4 QKV binding-lifetime patch because the installed "
            f"H3-Optimizations revision is {actual_revision}, expected {expected_revision}."
        )

    source = target.read_text(encoding="utf-8")
    if marker in source:
        required = (marker, "held=held,", "binding_factory=None,")
        missing = [needle for needle in required if needle not in source]
        if missing:
            raise RuntimeError(
                "H3 T4 QKV binding-lifetime marker exists but the complete source "
                "contract is missing:\n" + "\n".join(missing)
            )
        compile(source, str(target), "exec")
        print("[H3 T4 QKV FIX] bf16.py already patched: VERIFIED")
        return

    old = (
        "            if _held_cast_handle(held) is not None:\n"
        "                held.__exit__(None, None, None)\n"
        "                held = None\n"
        "            return PreparedStreamedDenseBF16QKV(\n"
        "                x=x,\n"
        "                k=k_full,\n"
        "                v=v_full,\n"
        "                rope_freqs=rope_freqs,\n"
        "                held=held,\n"
        "                binding_factory=(binding_factory if held is None else None),\n"
        "                chunk_rows=self.chunk_rows,\n"
        "                projection_mode=self.projection_mode,\n"
        "            )\n"
    )
    replacement = (
        "            # MINIMAX_H3_T4_KEEP_CONVROT_BINDING_FOR_Q_STREAM\n"
        "            # Keep the native ConvRot-256 binding alive after K/V projection.\n"
        "            # PreparedStreamedDenseBF16QKV.stream_q() reuses it for every Q slab.\n"
        "            return PreparedStreamedDenseBF16QKV(\n"
        "                x=x,\n"
        "                k=k_full,\n"
        "                v=v_full,\n"
        "                rope_freqs=rope_freqs,\n"
        "                held=held,\n"
        "                binding_factory=None,\n"
        "                chunk_rows=self.chunk_rows,\n"
        "                projection_mode=self.projection_mode,\n"
        "            )\n"
    )
    if source.count(old) != 1:
        raise RuntimeError(
            "H3-Optimizations 0.4.0 qkv/bf16.py no longer matches the locked "
            "binding-lifetime source contract; refusing to patch."
        )
    patched = source.replace(old, replacement, 1)
    compile(patched, str(target), "exec")
    target.write_text(patched, encoding="utf-8")
    print("[H3 T4 QKV FIX] bf16.py patched: PASS")


def patch_h3_sage_attention(runtime: dict) -> None:
    """Route the existing bounded H3 Q slabs into the pinned SM75 Sage kernel.

    This preserves the project-owned QKV lifetime/chunking contract and the
    existing output-projection contract. Sage is used as the local per-worker
    attention engine; no cross-GPU Q/K/V transfers are introduced.
    """
    node_dir = CUSTOM / "H3-Optimizations"
    target = node_dir / "h3_optimizations" / "attention_forward.py"
    expected_revision = "c86419305a4563b54aa988722ef7c0dcb465a385"
    configured_revision = str(runtime.get("h3_optimization", {}).get("revision", "") or "").strip()
    if configured_revision != expected_revision:
        raise RuntimeError(
            "Refusing the H3 T4 Sage-attention patch because runtime_versions.yaml "
            "does not pin the H3 source contract this patch targets: "
            f"expected={expected_revision}, configured={configured_revision or 'missing'}."
        )
    sage_cfg = dict(runtime.get("sage_attention", {}) or {})
    sage_version = str(sage_cfg.get("version", "") or "").strip()
    if "smooth_k" not in sage_cfg:
        raise RuntimeError("runtime_versions.yaml sage_attention.smooth_k is required.")
    smooth_k = sage_cfg["smooth_k"]
    if not isinstance(smooth_k, bool):
        raise RuntimeError("runtime_versions.yaml sage_attention.smooth_k must be boolean.")
    if "qk_quant_gran" not in sage_cfg:
        raise RuntimeError("runtime_versions.yaml sage_attention.qk_quant_gran is required.")
    qk_quant_gran = str(sage_cfg["qk_quant_gran"] or "").strip().lower()
    if qk_quant_gran != "per_warp":
        raise RuntimeError(
            "Production H3 T4 SageAttention requires qk_quant_gran='per_warp'; "
            f"got {qk_quant_gran!r}."
        )
    marker = "# MINIMAX_H3_T4_SAGE_ATTENTION"
    chunk_rows = int(runtime.get("h3_optimization", {}).get("chunk_rows", 0) or 0)

    if chunk_rows != 2560:
        raise RuntimeError(
            f"Production H3 Sage-attention patch requires chunk_rows=2560; got {chunk_rows}."
        )
    if not sage_version:
        raise RuntimeError("runtime_versions.yaml sage_attention.version is missing.")
    if not target.is_file():
        raise RuntimeError(f"H3 attention source is missing: {target}")

    actual_revision = subprocess.check_output(
        ["git", "-C", str(node_dir), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    if actual_revision != expected_revision:
        raise RuntimeError(
            "Refusing the H3 T4 Sage-attention patch because the installed "
            f"H3-Optimizations revision is {actual_revision}, expected {expected_revision}."
        )

    source = target.read_text(encoding="utf-8")
    if marker in source:
        required = (
            marker,
            "from sageattention import sageattn",
            "sageattn(",
            "tensor_layout='HND'",
            f"qk_quant_gran={qk_quant_gran!r}",
            f"smooth_k={smooth_k!r}",
            "SageAttention-SM75",
            "projected.release()",
        )
        missing = [needle for needle in required if needle not in source]
        if missing:
            raise RuntimeError(
                "H3 Sage-attention marker exists but the complete source contract is missing:\n"
                + "\n".join(missing)
            )
        compile(source, str(target), "exec")
        print("[H3 T4 SAGE ATTENTION] attention_forward.py already patched: VERIFIED")
        return

    marker_start = "def _finish_streamed_dense_bf16_projected("
    next_marker = "def make_forward("
    start = source.find(marker_start)
    end = source.find(next_marker, start)
    if start < 0 or end < 0 or end <= start:
        raise RuntimeError(
            "H3-Optimizations 0.4.0 attention_forward.py no longer exposes the "
            "locked streamed-BF16 attention function boundary; refusing to patch."
        )

    new_function = '''def _finish_streamed_dense_bf16_projected(
    module,
    projected,
    *,
    layer_index,
    transformer_options,
    out_projection=None,
):
    """Consume bounded Q slabs with the pinned SM75 SageAttention kernel."""
    del layer_index, transformer_options

    # The streamed projector may own a live Comfy weight binding. Enter the
    # release guard before imports, allocations, and casts so any setup or
    # execution failure releases that binding deterministically.
    k_attention = None
    v_attention = None
    try:
        import torch
        from sageattention import sageattn

        output = attention_output_buffer(projected.x)
        attention_dtype = torch.float16
        local_device = projected.k.device
        if local_device.type != 'cuda':
            raise RuntimeError(
                'H3 T4 SageAttention requires CUDA K/V tensors; got %s' % local_device
            )
        if int(module.head_dim) not in (64, 128):
            raise RuntimeError(
                'H3 T4 SageAttention SM75 supports head_dim 64/128; got %d'
                % int(module.head_dim)
            )
        if int(module.heads) != 56:
            raise RuntimeError(
                'MiniMax H3 T4 SageAttention integration expects 56 heads; got %d'
                % int(module.heads)
            )

        k_attention = projected.k.to(
            device=local_device,
            dtype=attention_dtype,
        ).contiguous()
        v_attention = projected.v.to(
            device=local_device,
            dtype=attention_dtype,
        ).contiguous()

        # MINIMAX_H3_T4_SAGE_ATTENTION
        if not getattr(_finish_streamed_dense_bf16_projected, '_h3_t4_logged', False):
            print(
                '[H3 T4 SAGE ATTENTION] '
                'backend=SageAttention-SM75 '
                'device=%s q_rows=%d heads=%d head_dim=%d dtype=%s '
                'smooth_k=__SAGE_SMOOTH_K_TEXT__ qk_quant_gran=__SAGE_QK_QUANT_GRAN_TEXT__'
                % (
                    local_device,
                    int(projected.chunk_rows),
                    int(module.heads),
                    int(module.head_dim),
                    attention_dtype,
                ),
                flush=True,
            )
            _finish_streamed_dense_bf16_projected._h3_t4_logged = True

        for start, end, q in projected.stream_q():
            local_rows = int(end - start)
            target_dtype = q.dtype
            q_attention = q.to(
                device=local_device,
                dtype=attention_dtype,
            ).contiguous()
            if q_attention.ndim != 4:
                raise RuntimeError(
                    'H3 T4 SageAttention expected rank-4 HND Q; got rank-%d'
                    % q_attention.ndim
                )
            if (
                int(q_attention.shape[0]) != 1
                or int(q_attention.shape[1]) != int(module.heads)
                or int(q_attention.shape[2]) != local_rows
                or int(q_attention.shape[3]) != int(module.head_dim)
            ):
                raise RuntimeError(
                    'H3 T4 SageAttention received invalid Q shape %s; '
                    'expected [1,%d,%d,%d]'
                    % (
                        tuple(q_attention.shape),
                        int(module.heads),
                        local_rows,
                        int(module.head_dim),
                    )
                )

            raw = sageattn(
                q_attention,
                k_attention,
                v_attention,
                tensor_layout='HND',
                is_causal=False,
                smooth_k=__SAGE_SMOOTH_K__,
                qk_quant_gran=__SAGE_QK_QUANT_GRAN__,
            )
            if raw.ndim != 4:
                raise RuntimeError(
                    'H3 T4 SageAttention returned rank-%d output; expected rank-4 HND'
                    % raw.ndim
                )
            if (
                int(raw.shape[0]) != 1
                or int(raw.shape[1]) != int(module.heads)
                or int(raw.shape[2]) != local_rows
                or int(raw.shape[3]) != int(module.head_dim)
            ):
                raise RuntimeError(
                    'H3 T4 SageAttention returned invalid HND shape %s; '
                    'expected [1,%d,%d,%d]'
                    % (
                        tuple(raw.shape),
                        int(module.heads),
                        local_rows,
                        int(module.head_dim),
                    )
                )

            raw = raw.to(dtype=target_dtype)
            out = flatten_attention_output(
                module,
                raw,
                'h3_t4_sage_attention',
            )
            del raw, q_attention
            with diagnostics.stage('attention_out'):
                output[start:end].copy_(
                    _project_attention_output(
                        module,
                        out.squeeze(0),
                        out_projection,
                    )
                )
            del q, out
        return output
    finally:
        del k_attention, v_attention
        projected.release()

'''
    new_function = new_function.replace("__SAGE_SMOOTH_K__", repr(smooth_k))
    new_function = new_function.replace("__SAGE_QK_QUANT_GRAN__", repr(qk_quant_gran))
    new_function = new_function.replace("__SAGE_SMOOTH_K_TEXT__", str(smooth_k))
    new_function = new_function.replace("__SAGE_QK_QUANT_GRAN_TEXT__", qk_quant_gran)
    patched = source[:start] + new_function + source[end:]
    compile(patched, str(target), "exec")
    target.write_text(patched, encoding="utf-8")
    print("[H3 T4 SAGE ATTENTION] attention_forward.py patched: PASS")


def patch_h3_embedding_memory_compatibility(runtime: dict) -> None:
    """Verify the locked ComfyUI/H3-Optimizations pair; ComfyUI 0.47.5 releases embedding temporaries itself."""
    node_dir = CUSTOM / "H3-Optimizations"
    expected_revision = str(runtime.get("h3_optimization", {}).get("revision", "") or "").strip()
    expected_comfy_revision = str(runtime.get("comfyui", {}).get("revision", "") or "").strip()
    for label, revision, checkout in (("H3-Optimizations", expected_revision, node_dir), ("ComfyUI", expected_comfy_revision, COMFY)):
        if not checkout.is_dir():
            raise RuntimeError(f"{label} checkout is missing: {checkout}")
        actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT).strip()
        if actual != revision:
            raise RuntimeError(f"{label} revision mismatch: expected={revision}, actual={actual}")
    model_source = (COMFY / "comfy/ldm/minimax/model.py").read_text(encoding="utf-8")
    if "self._embed_and_pack(" not in model_source:
        raise RuntimeError(
            "ComfyUI H3 _forward no longer delegates embedding assembly to _embed_and_pack; "
            "the locked H3-Optimizations release no longer carries its own embedding patch."
        )
    if (node_dir / "h3_optimizations" / "memory" / "embedding.py").exists():
        raise RuntimeError("H3-Optimizations unexpectedly ships a memory/embedding.py; re-audit this lock.")
    print("[H3 OPT MEMORY] ComfyUI releases embedding temporaries before block 0 (_embed_and_pack); no plugin patch required")




def verify_h3_optimization_runtime(runtime: dict) -> None:
    """Validate H3 optimization in a fresh Python process.
    Kaggle notebooks may already have imported a different Torch/CUDA build in
    the long-lived kernel. Native CUDA Python modules must not be hot-reloaded
    after pip replaces their shared objects, so the capability import is done
    in a clean child interpreter.
    """
    cfg = dict(runtime.get("h3_optimization", {}) or {})
    expected_revision = str(cfg.get("revision", "")).strip()
    expected_version = str(cfg.get("version", "")).strip()
    pytorch_cfg = dict(runtime.get("pytorch", {}) or {})
    pytorch_version = str(pytorch_cfg.get("version", "") or "").strip()
    pytorch_cuda = str(pytorch_cfg.get("cuda", "") or "").strip().lower()
    if not pytorch_version or not pytorch_cuda.startswith("cu") or not pytorch_cuda[2:].isdigit():
        raise RuntimeError("runtime_versions.yaml pytorch version/cuda configuration is incomplete.")
    cuda_digits = pytorch_cuda[2:]
    if len(cuda_digits) != 3:
        raise RuntimeError(f"Unsupported PyTorch CUDA wheel tag: {pytorch_cuda!r}")
    expected_torch = f"{pytorch_version}+{pytorch_cuda}"
    expected_cuda = f"{cuda_digits[:2]}.{cuda_digits[2:]}"
    node_dir = CUSTOM / "H3-Optimizations"
    if not node_dir.is_dir():
        raise RuntimeError(f"H3-Optimizations runtime directory is missing: {node_dir}")
    if len(expected_revision) != 40:
        raise RuntimeError("runtime_versions.yaml contains no valid H3-Optimizations SHA")
    actual_revision = subprocess.check_output(
        ["git", "-C", str(node_dir), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    if actual_revision != expected_revision:
        raise RuntimeError(
            "Installed H3-Optimizations revision does not match the runtime lock: "
            f"expected={expected_revision}, actual={actual_revision}"
        )
    library_dirs = _cuda_library_dirs(runtime)
    if not library_dirs:
        raise RuntimeError(
            "Fresh H3 verification could not locate the installed CUDA runtime libraries."
        )
    environment = _configure_cuda_environment(library_dirs)
    environment.update({
        "H3_EXPECTED_TORCH": expected_torch,
        "H3_EXPECTED_CUDA": expected_cuda,
        "H3_EXPECTED_H3_REVISION": expected_revision,
        "H3_EXPECTED_H3_VERSION": expected_version,
        "H3_EXPECTED_SAGE_VERSION": str(runtime["sage_attention"]["version"]).strip(),
        "H3_EXPECTED_SAGE_SMOOTH_K": str(bool(runtime["sage_attention"]["smooth_k"])).lower(),
        "H3_EXPECTED_SAGE_QK_GRAN": str(runtime["sage_attention"]["qk_quant_gran"]).strip().lower(),
        "H3_COMFY_ROOT": str(COMFY),
        "H3_NODE_ROOT": str(node_dir),
        "H3_SAGE_ROOT": str(CUSTOM / str(runtime["sage_attention"]["directory"])),
    })
    verify_script = """
import os
import subprocess
import sys
import time
from pathlib import Path
expected_torch = os.environ["H3_EXPECTED_TORCH"]
expected_cuda = os.environ["H3_EXPECTED_CUDA"]
expected_revision = os.environ["H3_EXPECTED_H3_REVISION"]
expected_version = os.environ["H3_EXPECTED_H3_VERSION"]
comfy = Path(os.environ["H3_COMFY_ROOT"]).resolve()
node_dir = Path(os.environ["H3_NODE_ROOT"]).resolve()
import torch
import sageattention
from sageattention import sageattn
from sageattention import _qattn_sm75 as _sage_sm75
from sageattention import core as _sage_core
actual_torch = str(torch.__version__)
actual_cuda = str(torch.version.cuda)
if actual_torch != expected_torch:
    raise RuntimeError(f"Torch mismatch: expected={expected_torch}, actual={actual_torch}")
if actual_cuda != expected_cuda:
    raise RuntimeError(f"Torch CUDA mismatch: expected={expected_cuda}, actual={actual_cuda}")
if not torch.cuda.is_available():
    raise RuntimeError("Torch CUDA is unavailable in the fresh verification process")
major, minor = torch.cuda.get_device_capability(0)
if (major, minor) != (7, 5):
    raise RuntimeError(f"Unexpected GPU capability: {(major, minor)}; expected Tesla T4 SM75")
sys.path.insert(0, str(node_dir))
sys.path.insert(0, str(comfy))
import h3_optimizations
from comfy.ldm.minimax.model import MiniMaxH3Model
from h3_optimizations.memory import forward as h3_forward
from h3_optimizations.memory import linear as h3_linear
from h3_optimizations.qkv import providers as h3_providers
from h3_optimizations import attention_forward as h3_attention
package_file = Path(getattr(h3_optimizations, "__file__", "")).resolve()
expected_package_root = (node_dir / "h3_optimizations").resolve()
if not package_file.is_relative_to(expected_package_root):
    raise RuntimeError(
        "H3-Optimizations import resolved outside the pinned custom-node directory: "
        f"{package_file}"
    )
if not hasattr(MiniMaxH3Model, "_forward"):
    raise RuntimeError("ComfyUI MiniMaxH3Model._forward is unavailable for the plugin fallback test")
import inspect
if "self._embed_and_pack(" not in inspect.getsource(MiniMaxH3Model._forward):
    raise RuntimeError("ComfyUI MiniMaxH3Model._forward no longer delegates embedding assembly to _embed_and_pack")
print("[H3 OPT MEMORY] ComfyUI 0.47.5 releases embedding temporaries itself (_embed_and_pack); no plugin embedding patch is used")
package_version = str(getattr(h3_optimizations, "__version__", "")).strip()
if expected_version and package_version != expected_version:
    raise RuntimeError(
        "Installed H3-Optimizations version does not match the runtime lock: "
        f"expected={expected_version}, actual={package_version}"
    )
required_symbols = (
    (h3_linear, "ConvRotTwoSliceMLP"),
    (h3_linear, "HeldMLP"),
    (h3_linear, "acquire_linear"),
    (h3_linear, "bind_convrot_mlp"),
    (h3_forward, "make_forward"),
    (h3_forward, "iter_mod_chunks"),
    (h3_providers, "MLP_CONVROT_INT8_TWO_SLICE"),
    (h3_providers, "resolve_mlp_provider"),
    (h3_attention, "make_forward"),
    (h3_attention, "_finish_streamed_dense_bf16_projected"),
)
missing = [name for module, name in required_symbols if not hasattr(module, name)]
if missing:
    raise RuntimeError(
        "H3-Optimizations bounded MLP capability check failed; missing symbols: "
        f"{missing}"
    )
provider_id = str(h3_providers.MLP_CONVROT_INT8_TWO_SLICE)
if provider_id != "convrot_int8_two_slice":
    raise RuntimeError(f"Unexpected H3 ConvRot MLP provider identifier: {provider_id!r}")
attention_source = (node_dir / "h3_optimizations" / "attention_forward.py").read_text(encoding="utf-8")
expected_sage_smooth = os.environ["H3_EXPECTED_SAGE_SMOOTH_K"].strip().lower()
expected_sage_qk = os.environ["H3_EXPECTED_SAGE_QK_GRAN"].strip().lower()
required_attention_markers = (
    "# MINIMAX_H3_T4_SAGE_ATTENTION",
    "from sageattention import sageattn",
    f"qk_quant_gran={expected_sage_qk!r}",
    f"smooth_k={expected_sage_smooth == 'true'!r}",
)
missing_attention_markers = [m for m in required_attention_markers if m not in attention_source]
if missing_attention_markers:
    raise RuntimeError("H3 Sage attention source marker verification failed: " + ", ".join(missing_attention_markers))
# Package wrapper flags do not prove the underlying SM75 binary was loaded.
expected_sage_version = str(os.environ.get("H3_EXPECTED_SAGE_VERSION", "")).strip()
if expected_sage_version and str(getattr(sageattention, "__version__", "")).strip() != expected_sage_version:
    raise RuntimeError(
        f"SageAttention package mismatch: expected={expected_sage_version}, actual={getattr(sageattention, '__version__', '')}"
    )
sage_package = Path(getattr(sageattention, "__file__", "")).resolve()
expected_sage_root = Path(os.environ["H3_SAGE_ROOT"]).resolve()
if not sage_package.is_relative_to(expected_sage_root / "sageattention"):
    raise RuntimeError(f"SageAttention imported outside pinned checkout: {sage_package}")
if not bool(getattr(sageattention, "SM75_CUDA_ENABLED", False)):
    raise RuntimeError("SageAttention SM75 CUDA wrapper is not enabled in fresh H3 verification")
if not bool(getattr(_sage_core, "SM75_ENABLED", False)):
    raise RuntimeError("Fresh H3 verification could not load SageAttention _qattn_sm75")
if not bool(getattr(_sage_core, "FUSED_ENABLED", False)):
    raise RuntimeError("Fresh H3 verification could not load SageAttention _fused")
if not callable(getattr(_sage_sm75, "qk_int8_sv_f16_accum_f32_attn_sm75", None)):
    raise RuntimeError("Fresh H3 verification found no SM75 CUDA attention entrypoint")
if not callable(getattr(_sage_core, "per_warp_int8_cuda", None)):
    raise RuntimeError("Fresh H3 verification found no fused per-warp quantizer")
actual_revision = subprocess.check_output(
    ["git", "-C", str(node_dir), "rev-parse", "HEAD"],
    text=True,
).strip()
if actual_revision != expected_revision:
    raise RuntimeError(
        "Fresh-process H3 revision mismatch: "
        f"expected={expected_revision}, actual={actual_revision}"
    )
print(f"[FRESH RUNTIME] torch={actual_torch} cuda={actual_cuda} gpu=SM{major}{minor}")
print(
    "[H3 OPT] revision={} version={} bounded_mlp=PASS ConvRotTwoSliceMLP=PASS provider={} sage=PASS source_marker=PASS".format(
        actual_revision, package_version, provider_id
    )
)
print("[H3 OPT] fresh-process runtime capability check passed; no H3 model generation was run.")
"""
    verification = subprocess.run(
        [sys.executable, "-c", verify_script],
        env=environment,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if verification.stdout:
        print(verification.stdout, end="")
    if verification.stderr:
        print(verification.stderr, end="")
    if verification.returncode != 0:
        raise RuntimeError(
            "Fresh-process H3 runtime verification failed.\n"
            + (verification.stdout or "")
            + (verification.stderr or "")
        )


def _ordered_custom_nodes(manifest: dict) -> list[dict]:
    """Return custom nodes in deterministic dependency order.

    The manifest's ``depends_on`` declarations are part of the runtime contract.
    Install order must not rely on the incidental YAML ordering of the current
    file, so perform a stable topological sort and fail closed on unknown or
    cyclic dependencies.
    """
    custom_nodes = manifest.get("custom_nodes", {}) or {}
    nodes = list(custom_nodes.get("required", []) or []) + list(
        custom_nodes.get("supporting", []) or []
    )
    by_name: dict[str, dict] = {}
    order_index: dict[str, int] = {}
    for index, node in enumerate(nodes):
        name = str(node.get("name", "") or "").strip()
        if not name:
            raise RuntimeError("Custom-node manifest contains a node with no name.")
        if name in by_name:
            raise RuntimeError(f"Custom-node manifest contains duplicate node: {name}")
        by_name[name] = node
        order_index[name] = index

    indegree = {name: 0 for name in by_name}
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for name, node in by_name.items():
        dependencies = [
            str(value).strip()
            for value in (node.get("depends_on", []) or [])
            if str(value).strip()
        ]
        for dependency in dependencies:
            if dependency not in by_name:
                raise RuntimeError(
                    f"Custom-node {name!r} depends on unknown node {dependency!r}."
                )
            indegree[name] += 1
            dependents[dependency].append(name)

    ready = sorted(
        [name for name, degree in indegree.items() if degree == 0],
        key=order_index.__getitem__,
    )
    ordered: list[dict] = []
    while ready:
        name = ready.pop(0)
        ordered.append(by_name[name])
        for dependent in sorted(dependents[name], key=order_index.__getitem__):
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
                ready.sort(key=order_index.__getitem__)

    if len(ordered) != len(by_name):
        cyclic = sorted(
            [name for name, degree in indegree.items() if degree > 0],
            key=order_index.__getitem__,
        )
        raise RuntimeError(
            "Custom-node dependency cycle detected: " + ", ".join(cyclic)
        )
    return ordered


def install_nodes() -> None:
    manifest = load_yaml(
        NODE_MANIFEST
    )
    policy = dict(manifest.get("policy", {}) or {})
    if policy.get("clone_at_runtime") is not True:
        raise RuntimeError(
            "custom_nodes.yaml policy.clone_at_runtime must be true for the locked Kaggle bootstrap."
        )
    if policy.get("pin_revisions") is not True:
        raise RuntimeError(
            "custom_nodes.yaml policy.pin_revisions must be true for the locked Kaggle bootstrap."
        )
    if policy.get("vendor_source_code") is not False:
        raise RuntimeError(
            "custom_nodes.yaml policy.vendor_source_code must be false for the locked bootstrap."
        )
    if policy.get("third_party_models") is not False:
        raise RuntimeError(
            "custom_nodes.yaml policy.third_party_models must be false for the locked bootstrap."
        )
    CUSTOM.mkdir(
        parents=True,
        exist_ok=True,
    )
    for node in _ordered_custom_nodes(manifest):
        name = str(node.get("name", "") or "").strip()
        repository = str(node.get("repository", "") or "").strip()
        revision = str(node.get("revision", "") or "").strip()
        if not repository or not revision:
            raise RuntimeError(
                f"Custom-node {name!r} must declare repository and pinned revision."
            )
        if len(revision) != 40 or any(ch not in "0123456789abcdefABCDEF" for ch in revision):
            raise RuntimeError(
                f"Custom-node {name!r} revision must be a full 40-character SHA: {revision!r}"
            )
        destination = (
            CUSTOM
            / node[
                "name"
            ]
        )
        if destination.exists():
            checkout_usable = (destination / ".git").is_dir() and not (destination / ".git" / "index.lock").exists()
            if checkout_usable:
                try:
                    _git_head(destination)
                except (OSError, subprocess.CalledProcessError):
                    checkout_usable = False
            if not checkout_usable:
                # A previous out-of-disk clone can leave an unusable directory.
                # Remove only that incomplete custom-node checkout, then retry cleanly.
                shutil.rmtree(destination, ignore_errors=True)
        if not destination.exists():
            run(
                "git", "clone", "--filter=blob:none", "--no-checkout",
                node["repository"], destination,
            )
            checkout_locked = False
        elif not (destination / ".git").is_dir():
            raise RuntimeError(
                f"Custom-node path exists but is not a git checkout: {destination}"
            )
        else:
            try:
                checkout_locked = _git_head(destination) == revision
            except (OSError, subprocess.CalledProcessError):
                checkout_locked = False
        if checkout_locked:
            print("[BOOTSTRAP WARM] reusing locked node", node["name"])
        else:
            _ensure_git_revision(destination, revision)
            if node["name"] == "H3-Optimizations":
                run("git", "-C", destination, "reset", "--hard")
            run(
                "git",
                "-C",
                destination,
                "checkout",
                "--detach",
                node[
                    "revision"
                ],
            )
        requirements = destination / "requirements.txt"
        if requirements.is_file():
            if _requirements_satisfied(requirements):
                print("[BOOTSTRAP WARM] node requirements already satisfied", node["name"])
            else:
                run(
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--disable-pip-version-check",
                    "-r",
                    requirements,
                )
                print(
                    "[NODE DEPS]",
                    node[
                        "name"
                    ],
                )
        print(
            "[NODE]",
            node[
                "name"
            ],
        )

# Project-owned SageAttention SM75 correction recipe.
# This is intentionally embedded here so the bootstrap is self-contained:
# no external patch file is required at runtime.
# The pinned upstream checkout is reset first; these exact source contracts are
# then applied in-place with fail-closed replacement counts. No external patch
# artifact or checksum bookkeeping is required.
def _apply_sage_sm75_source_corrections(source: str) -> str:
    old = r"""            // CRITICAL FIX: Renormalize RO AFTER computing both mq but BEFORE PV MMA
            // This ensures: O_new = exp(m_old - m_new) * O_old + P @ V
            // Each thread writes 2 output rows (2*(lane_id/4) and 2*(lane_id/4)+1).
            // Use __shfl_sync to fetch m_old/m_i from the lane that computed
            // the matching Q row (groupOf=4: src_lane = (row % 8) * 4).
            {
                uint32_t thread_row0 = (lane_id / 4) * 2;
                uint32_t thread_row1 = thread_row0 + 1;

                uint32_t src_lane0 = (thread_row0 % 8) * 4;
                uint32_t src_lane1 = (thread_row1 % 8) * 4;

                float m_old_0 = (thread_row0 < 8) ? __shfl_sync(0xffffffff, m_old[0], src_lane0) : __shfl_sync(0xffffffff, m_old[1], src_lane0);
                float m_i_0   = (thread_row0 < 8) ? __shfl_sync(0xffffffff, m_i[0],   src_lane0) : __shfl_sync(0xffffffff, m_i[1],   src_lane0);
                float m_old_1 = (thread_row1 < 8) ? __shfl_sync(0xffffffff, m_old[0], src_lane1) : __shfl_sync(0xffffffff, m_old[1], src_lane1);
                float m_i_1   = (thread_row1 < 8) ? __shfl_sync(0xffffffff, m_i[0],   src_lane1) : __shfl_sync(0xffffffff, m_i[1],   src_lane1);

                float o_scale_0 = math::ptx_exp2(m_old_0 - m_i_0);
                float o_scale_1 = math::ptx_exp2(m_old_1 - m_i_1);

                #pragma unroll
                for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
                    RO_accum[fk * 4 + 0] *= o_scale_0;
                    RO_accum[fk * 4 + 1] *= o_scale_0;
                    RO_accum[fk * 4 + 2] *= o_scale_1;
                    RO_accum[fk * 4 + 3] *= o_scale_1;
                }
            }

            // --- PV Computation (m16n8k8 FP16 MMA): RO += P × V ---
"""
    new = r"""            // H3-T4-SM75-PV-FRAGMENT-FIX
            // m16n8k8 accumulator layout: c0/c1 -> row=groupID,
            // c2/c3 -> row=groupID+8. m_old[0]/m_i[0] already belong to
            // the top 8 Q rows and m_old[1]/m_i[1] to the bottom 8 rows.
            {
                float o_scale_top = math::ptx_exp2(m_old[0] - m_i[0]);
                float o_scale_bottom = math::ptx_exp2(m_old[1] - m_i[1]);

                #pragma unroll
                for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
                    RO_accum[fk * 4 + 0] *= o_scale_top;
                    RO_accum[fk * 4 + 1] *= o_scale_top;
                    RO_accum[fk * 4 + 2] *= o_scale_bottom;
                    RO_accum[fk * 4 + 3] *= o_scale_bottom;
                }
            }

            // --- PV Computation (m16n8k8 FP16 MMA): RO += P × V ---
"""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"SageAttention SM75 PV renormalization correction: expected exactly one source match, found {count}"
        )
    source = source.replace(old, new, 1)
    print("[SAGE SM75 PATCH] SM75 PV renormalization correction: PASS")

    old = r"""    // --- Final Normalization ---
    // Each thread writes 2 output rows (2*(lane_id/4) and 2*(lane_id/4)+1).
    // Use __shfl_sync to fetch l_i from the lane group that computed
    // the matching Q row. src_lane = (row % 8) * 4 (groupOf=4 layout).
    {
        uint32_t thread_row0 = (lane_id / 4) * 2;
        uint32_t thread_row1 = thread_row0 + 1;

        uint32_t src_lane0 = (thread_row0 % 8) * 4;
        float l_i_0 = (thread_row0 < 8) ? __shfl_sync(0xffffffff, l_i[0], src_lane0) : __shfl_sync(0xffffffff, l_i[1], src_lane0);

        uint32_t src_lane1 = (thread_row1 % 8) * 4;
        float l_i_1 = (thread_row1 < 8) ? __shfl_sync(0xffffffff, l_i[0], src_lane1) : __shfl_sync(0xffffffff, l_i[1], src_lane1);

        float l_rcp_0 = (l_i_0 > 0.0f) ? math::ptx_rcp(l_i_0) : 0.0f;
        float l_rcp_1 = (l_i_1 > 0.0f) ? math::ptx_rcp(l_i_1) : 0.0f;

        #pragma unroll
        for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
            RO_accum[fk * 4 + 0] *= l_rcp_0;
            RO_accum[fk * 4 + 1] *= l_rcp_0;
            RO_accum[fk * 4 + 2] *= l_rcp_1;
            RO_accum[fk * 4 + 3] *= l_rcp_1;
        }
    }

    // --- Output ---
"""
    new = r"""    // --- Final Normalization ---
    // m16n8k8 maps c0/c1 to row=groupID and c2/c3 to row=groupID+8.
    {
        float l_rcp_top = (l_i[0] > 0.0f) ? math::ptx_rcp(l_i[0]) : 0.0f;
        float l_rcp_bottom = (l_i[1] > 0.0f) ? math::ptx_rcp(l_i[1]) : 0.0f;

        #pragma unroll
        for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
            RO_accum[fk * 4 + 0] *= l_rcp_top;
            RO_accum[fk * 4 + 1] *= l_rcp_top;
            RO_accum[fk * 4 + 2] *= l_rcp_bottom;
            RO_accum[fk * 4 + 3] *= l_rcp_bottom;
        }
    }

    // --- Output ---
"""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"SageAttention SM75 final normalization correction: expected exactly one source match, found {count}"
        )
    source = source.replace(old, new, 1)
    print("[SAGE SM75 PATCH] SM75 final normalization correction: PASS")

    old = r"""        // For m16n8k8, each thread covers a 2×2 block of the 16×8 output.
        // Thread i = lane_id: rows = 2*(i/4) and 2*(i/4)+1, cols = 2*(i%4) and 2*(i%4)+1
        uint32_t thread_row0 = (lane_id / 4) * 2;
        uint32_t thread_row1 = thread_row0 + 1;
        uint32_t thread_col0 = (lane_id % 4) * 2;
        uint32_t thread_col1 = thread_col0 + 1;
        uint32_t smem_row_base = o_start_row_warp;
"""
    new = r"""        // H3-T4-SM75-PV-FRAGMENT-FIX: c0/c1 are row=r, c2/c3 are row=r+8.
        uint32_t thread_row0 = lane_id / 4;
        uint32_t thread_row1 = thread_row0 + 8;
        uint32_t thread_col0 = (lane_id % 4) * 2;
        uint32_t thread_col1 = thread_col0 + 1;
        uint32_t smem_row_base = o_start_row_warp;
"""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"SageAttention SM75 staged-output fragment mapping correction: expected exactly one source match, found {count}"
        )
    source = source.replace(old, new, 1)
    print("[SAGE SM75 PATCH] SM75 staged-output fragment mapping correction: PASS")

    old = r"""        // Path B: Direct scattered write using the 2×2 per-thread mapping
        #pragma unroll
        for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
            uint32_t col_base = fk * MMA_SV_N_SM75;
            uint32_t thread_row0 = o_start_row_warp + (lane_id / 4) * 2;
            uint32_t thread_row1 = thread_row0 + 1;
            uint32_t thread_col0 = col_base + (lane_id % 4) * 2;
            uint32_t thread_col1 = thread_col0 + 1;

            // Check bounds and write (only write if global row < qo_len)
            if (thread_row0 < qo_len + o_start_row_warp) {
                uint32_t global_row0 = q_start_row_block + thread_row0;
                if (global_row0 < qo_len) {
                    uint32_t o_offset = batch_id * stride_bz_o + head_id * stride_h_o + global_row0 * stride_seq_o;
                    O[o_offset + thread_col0] = __float2half_rn(RO_accum[fk * 4 + 0]);
                    O[o_offset + thread_col1] = __float2half_rn(RO_accum[fk * 4 + 1]);
                }
            }
            if (thread_row1 < qo_len + o_start_row_warp) {
                uint32_t global_row1 = q_start_row_block + thread_row1;
                if (global_row1 < qo_len) {
                    uint32_t o_offset = batch_id * stride_bz_o + head_id * stride_h_o + global_row1 * stride_seq_o;
                    O[o_offset + thread_col0] = __float2half_rn(RO_accum[fk * 4 + 2]);
                    O[o_offset + thread_col1] = __float2half_rn(RO_accum[fk * 4 + 3]);
                }
            }
        }
    }
"""
    new = r"""        // Path B: Direct scattered write using the SM75 fragment row mapping.
        #pragma unroll
        for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
            uint32_t col_base = fk * MMA_SV_N_SM75;
            uint32_t thread_row0 = o_start_row_warp + (lane_id / 4);
            uint32_t thread_row1 = thread_row0 + 8;
            uint32_t thread_col0 = col_base + (lane_id % 4) * 2;
            uint32_t thread_col1 = thread_col0 + 1;

            uint32_t global_row0 = q_start_row_block + thread_row0;
            if (global_row0 < qo_len) {
                uint32_t o_offset = batch_id * stride_bz_o + head_id * stride_h_o + global_row0 * stride_seq_o;
                O[o_offset + thread_col0] = __float2half_rn(RO_accum[fk * 4 + 0]);
                O[o_offset + thread_col1] = __float2half_rn(RO_accum[fk * 4 + 1]);
            }

            uint32_t global_row1 = q_start_row_block + thread_row1;
            if (global_row1 < qo_len) {
                uint32_t o_offset = batch_id * stride_bz_o + head_id * stride_h_o + global_row1 * stride_seq_o;
                O[o_offset + thread_col0] = __float2half_rn(RO_accum[fk * 4 + 2]);
                O[o_offset + thread_col1] = __float2half_rn(RO_accum[fk * 4 + 3]);
            }
        }
    }
"""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"SageAttention SM75 direct-output fragment mapping correction: expected exactly one source match, found {count}"
        )
    source = source.replace(old, new, 1)
    print("[SAGE SM75 PATCH] SM75 direct-output fragment mapping correction: PASS")

    legacy = "constexpr int WARP_K_SM75 = 16;"
    fixed = "constexpr int WARP_K_SM75 = 64;"
    patch_marker = (
        "// H3-T4-SM75-KERNEL-FIX: pair each Q warp with the full CTA_K tile "
        "to eliminate cross-K-warp softmax/output races.\n"
    )
    legacy_count = source.count(legacy)
    fixed_count = source.count(fixed)
    marker_count = source.count("H3-T4-SM75-KERNEL-FIX")
    if not (legacy_count == 2 and fixed_count == 0 and marker_count == 0):
        raise RuntimeError(
            "SageAttention SM75 WARP_K source contract changed: expected exactly "
            "two unmodified WARP_K_SM75=16 declarations before applying the fix "
            f"(legacy={legacy_count}, fixed={fixed_count}, markers={marker_count})"
        )
    source = source.replace(legacy, patch_marker + fixed)
    print("[SAGE SM75 PATCH] SM75 WARP_K dual-declaration correction: PASS")

    return source

def _patch_sage_cxx_standard(install_dir: Path) -> None:
    """Build the Sage extension with C++20.

    PyTorch 2.14+ ATen/c10 headers need C++20, but the pinned SageAttention fork hard-codes
    -std=c++17 for both the host compiler and nvcc, which fails inside torch/extension.h
    (cascade of "no match for operator!=" errors). Replace the pinned flag, idempotently.
    """
    setup_py = install_dir / "setup.py"
    source = setup_py.read_text(encoding="utf-8")
    legacy = source.count('"-std=c++17"')
    if legacy:
        if legacy != 2:
            raise RuntimeError(
                f"SageAttention setup.py has {legacy} '-std=c++17' flags; expected exactly the cxx and nvcc lists."
            )
        source = source.replace('"-std=c++17"', '"-std=c++20"')
        setup_py.write_text(source, encoding="utf-8")
    if '"-std=c++17"' in source or source.count('"-std=c++20"') != 2:
        raise RuntimeError("SageAttention setup.py C++20 patch verification failed.")
    print("[SAGE BUILD PATCH] setup.py -std=c++17 -> -std=c++20 (cxx + nvcc): PASS")


def _describe_cuda_toolchain(runtime: dict, env: dict) -> None:
    """Print the CUDA toolchain a native build will use, and warn on a toolkit/torch major mismatch."""
    cuda_home = env.get("CUDA_HOME") or env.get("CUDA_PATH") or ""
    nvcc = shutil.which("nvcc", path=env.get("PATH")) or (
        str(Path(cuda_home) / "bin" / "nvcc") if cuda_home and (Path(cuda_home) / "bin" / "nvcc").is_file() else ""
    )
    if not nvcc and Path("/usr/local/cuda/bin/nvcc").is_file():
        nvcc = "/usr/local/cuda/bin/nvcc"
    nvcc_text = "not found"
    if nvcc:
        try:
            out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=False, timeout=20)
            match = re.search(r"release (\d+)\.(\d+)", out.stdout)
            nvcc_text = f"{nvcc} release {match.group(1)}.{match.group(2)}" if match else f"{nvcc} (version unparsed)"
            if match:
                torch_cuda = _cuda_runtime_from_tag(str((runtime.get("pytorch", {}) or {}).get("cuda", "")))
                if match.group(1) != torch_cuda.split(".", 1)[0]:
                    print(
                        f"[SAGE TOOLCHAIN] system nvcc {match.group(1)}.{match.group(2)} differs from PyTorch's "
                        f"CUDA {torch_cuda}; the SM75 build is checked by the compile and by the GPU correctness gates below."
                    )
        except Exception as exc:
            nvcc_text = f"{nvcc} (query failed: {exc})"
    print(f"[SAGE TOOLCHAIN] nvcc={nvcc_text} CUDA_HOME={cuda_home or '(unset; torch will search)'}", flush=True)


def _run_logged_build(args: list, env: dict, label: str, tail_lines: int = 200) -> None:
    """Run a long native build quietly; nothing is written to the project, the tail is printed on failure."""
    print("+", " ".join(str(value) for value in args), flush=True)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as handle:
        result = subprocess.run(
            [str(value) for value in args], env=env, stdout=handle, stderr=subprocess.STDOUT, text=True, check=False,
        )
        if result.returncode == 0:
            print(f"[{label}] PASS", flush=True)
            return
        handle.seek(0)
        tail = handle.read().splitlines()[-tail_lines:]
    print(f"[{label} FAILED] exit={result.returncode}; last {len(tail)} build log lines:", flush=True)
    print("\n".join(tail), flush=True)
    raise RuntimeError(f"{label} failed with exit code {result.returncode} (build log tail printed above).")


def install_sageattention_sm75(runtime: dict) -> None:
    """Clone, apply the proven SM75 fragment-mapping fix, build, and verify the pinned fork."""
    cfg = dict(runtime.get("sage_attention", {}) or {})
    repository = str(cfg.get("repository", "") or "").strip()
    revision = str(cfg.get("revision", "") or "").strip()
    expected_version = str(cfg.get("version", "") or "").strip()
    directory = str(cfg.get("directory", "") or "").strip()
    if not directory:
        raise RuntimeError("runtime_versions.yaml sage_attention.directory is required.")
    install_dir = CUSTOM / directory
    if not repository or len(revision) != 40:
        raise RuntimeError("runtime_versions.yaml sage_attention.repository/revision are required and must be SHA-pinned.")
    if not expected_version:
        raise RuntimeError("runtime_versions.yaml sage_attention.version is required.")

    prebuilt_sage = _find_prebuilt_sage_wheel(runtime)
    CUSTOM.mkdir(parents=True, exist_ok=True)
    if install_dir.exists():
        checkout_usable = (install_dir / ".git").is_dir() and not (install_dir / ".git" / "index.lock").exists()
        if checkout_usable:
            try:
                _git_head(install_dir)
            except (OSError, subprocess.CalledProcessError):
                checkout_usable = False
        if not checkout_usable:
            # Recover a partial clone left when the previous run exhausted disk.
            shutil.rmtree(install_dir, ignore_errors=True)
    if not install_dir.exists():
        run("git", "clone", "--filter=blob:none", "--no-checkout", repository, install_dir)

    _ensure_git_revision(install_dir, revision)
    run("git", "-C", install_dir, "reset", "--hard", revision)
    actual_revision = subprocess.check_output(
        ["git", "-C", str(install_dir), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    if actual_revision != revision:
        raise RuntimeError(
            "SageAttention checkout mismatch: "
            f"expected={revision}, actual={actual_revision}"
        )

    sage_kernel = install_dir / "csrc" / "qattn" / "attn_cuda_sm75.h"
    if not sage_kernel.is_file():
        raise RuntimeError(f"Pinned SageAttention SM75 kernel source is missing: {sage_kernel}")

    source = sage_kernel.read_text(encoding="utf-8")
    source = _apply_sage_sm75_source_corrections(source)
    sage_kernel.write_text(source, encoding="utf-8")
    print("[SAGE SM75 PATCH] embedded source corrections applied: PASS")

    sage_source = sage_kernel.read_text(encoding="utf-8")
    required_patch_contract = (
        "H3-T4-SM75-KERNEL-FIX",
        "constexpr int WARP_K_SM75 = 64;",
        "H3-T4-SM75-PV-FRAGMENT-FIX",
        "float o_scale_top = math::ptx_exp2(m_old[0] - m_i[0]);",
        "float o_scale_bottom = math::ptx_exp2(m_old[1] - m_i[1]);",
        "float l_rcp_top = (l_i[0] > 0.0f) ? math::ptx_rcp(l_i[0]) : 0.0f;",
        "float l_rcp_bottom = (l_i[1] > 0.0f) ? math::ptx_rcp(l_i[1]) : 0.0f;",
        "uint32_t thread_row1 = thread_row0 + 8;",
        "uint32_t thread_row0 = o_start_row_warp + (lane_id / 4);",
    )
    missing = [needle for needle in required_patch_contract if needle not in sage_source]
    if missing:
        raise RuntimeError(
            "SageAttention SM75 embedded patch application verification failed:\n"
            + "\n".join(missing)
        )
    if "constexpr int WARP_K_SM75 = 16;" in sage_source:
        raise RuntimeError("SageAttention SM75 patch application left a legacy WARP_K_SM75=16 declaration.")
    print("[SAGE SM75 PATCH] embedded bootstrap patch applied: PASS")
    _patch_sage_cxx_standard(install_dir)
    if prebuilt_sage is not None:
        prebuilt_wheel, prebuilt_manifest, prebuilt_manifest_path = prebuilt_sage
        issues = _validate_sage_prebuilt_manifest(runtime, prebuilt_manifest, prebuilt_wheel, install_dir)
        if issues:
            print("[SAGE WHEEL] prebuilt wheel does not match patched source; falling back to source build: " + "; ".join(issues[:6]), flush=True)
            prebuilt_sage = None
        else:
            print(f"[SAGE WHEEL] using verified prebuilt SM75 wheel: {prebuilt_wheel.name}", flush=True)

    if prebuilt_sage is None and not _LOCKED_CUDA_TOOLKIT_ACTIVE:
        print("[SAGE WHEEL] source build selected; ensuring the locked CUDA compiler is available.", flush=True)
        toolkit_root = install_locked_cuda_toolkit(runtime)
        activate_locked_cuda_toolkit(runtime, toolkit_root)

    for relative in ("build", "dist", "sageattention.egg-info"):
        path = install_dir / relative
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()
    sage_pkg_dir = install_dir / "sageattention"
    if sage_pkg_dir.is_dir():
        for artifact in sage_pkg_dir.glob("*.so"):
            artifact.unlink()

    def _build_sage() -> None:
        if prebuilt_sage is not None:
            prebuilt_wheel, prebuilt_manifest, prebuilt_manifest_path = prebuilt_sage
            _install_prebuilt_sage_wheel(install_dir, prebuilt_wheel, prebuilt_manifest, prebuilt_manifest_path, runtime)
            return
        build_env = dict(os.environ)
        build_env["TORCH_CUDA_ARCH_LIST"] = "7.5"
        build_env["MAX_JOBS"] = "1"
        build_env["CMAKE_BUILD_PARALLEL_LEVEL"] = "1"
        _describe_cuda_toolchain(runtime, build_env)
        _run_logged_build(
            [
                sys.executable, "-m", "pip", "install", "-v",
                "--disable-pip-version-check", "--no-deps", "--no-build-isolation",
                "-e", str(install_dir),
            ],
            env=build_env,
            label="SAGEATTENTION BUILD",
        )

    try:
        _build_sage()
    except RuntimeError:
        if not _LOCKED_CUDA_TOOLKIT_ACTIVE:
            raise
        # The apt nvcc could not build this source: rebuild once with the toolkit Kaggle shipped (proven on this stack).
        print("[CUDA TOOLKIT] Sage did not build with the apt nvcc; rebuilding once with the system toolkit.", flush=True)
        _restore_system_cuda_toolkit()
        for relative in ("build", "dist", "sageattention.egg-info"):
            leftover = install_dir / relative
            if leftover.is_dir():
                shutil.rmtree(leftover, ignore_errors=True)
        for artifact in (install_dir / "sageattention").glob("*.so"):
            artifact.unlink()
        _build_sage()

    library_dirs = _cuda_library_dirs(runtime)
    if not library_dirs:
        raise RuntimeError("SageAttention verification could not locate CUDA runtime libraries.")
    for gpu_id in (0, 1):
        child_env = _configure_cuda_environment(library_dirs)
        child_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        child_env["H3_EXPECTED_SAGE_VERSION"] = expected_version
        child_env["H3_SAGE_ROOT"] = str(install_dir)
        child_env["H3_SAGE_PHYSICAL_GPU_ID"] = str(gpu_id)
        probe = r'''import inspect
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F
import sageattention
from sageattention import sageattn
from sageattention import _qattn_sm75 as _sage_sm75
from sageattention import core as _sage_core

expected = os.environ["H3_EXPECTED_SAGE_VERSION"]
root = Path(os.environ["H3_SAGE_ROOT"]).resolve()
physical_gpu_id = os.environ["H3_SAGE_PHYSICAL_GPU_ID"]

# Package wrapper flags do not prove the underlying SM75 binary was loaded.
if str(getattr(sageattention, "__version__", "")).strip() != expected:
    raise RuntimeError(
        f"SageAttention version mismatch: expected={expected}, actual={getattr(sageattention, '__version__', '')}"
    )

package_file = Path(getattr(sageattention, "__file__", "")).resolve()
if not package_file.is_relative_to(root / "sageattention"):
    raise RuntimeError(f"SageAttention imported outside pinned checkout: {package_file}")
if not bool(getattr(sageattention, "SM75_CUDA_ENABLED", False)):
    raise RuntimeError("SageAttention SM75 CUDA wrapper is not enabled")
if not bool(getattr(_sage_core, "SM75_ENABLED", False)):
    raise RuntimeError("SageAttention core could not load the compiled _qattn_sm75 extension")
if not bool(getattr(_sage_core, "FUSED_ENABLED", False)):
    raise RuntimeError("SageAttention core could not load the compiled _fused extension")
if not callable(getattr(_sage_sm75, "qk_int8_sv_f16_accum_f32_attn_sm75", None)):
    raise RuntimeError("SageAttention _qattn_sm75 extension lacks its SM75 attention entrypoint")
if not callable(getattr(_sage_core, "per_warp_int8_cuda", None)):
    raise RuntimeError("SageAttention fused per-warp quantizer is unavailable")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable during SageAttention verification")
capability = torch.cuda.get_device_capability(0)
if capability != (7, 5):
    raise RuntimeError(f"Expected SM75/T4, got {capability}")
torch.cuda.set_device(0)

# This verifier is intentionally coupled to the SHA-pinned SM75 implementation.
# A change to the internal quantizer contract must fail closed rather than
# silently falling back to a weaker FP16-vs-INT8 statistical test.
from sageattention.quant import per_warp_int8
quant_params = set(inspect.signature(per_warp_int8).parameters)
required_quant_params = {
    "q", "k", "km", "BLKQ", "WARPQ", "BLKK", "tensor_layout",
}
missing = required_quant_params - quant_params
if missing:
    raise RuntimeError(
        "Pinned SageAttention per_warp_int8 contract changed; refusing to weaken verification. "
        f"Missing parameters: {sorted(missing)}"
    )

# These are part of the pinned SM75 implementation in core.py/attn_cuda_sm75.h:
# Q is quantized with BLKQ=64 and WARPQ=16; K is quantized per 64-key block.
BLKQ = 64
WARPQ = 16
BLKK = 64

# The Q scale indexing below is defined per WARPQ rows inside each BLKQ
# quantization tile. The pinned SM75 implementation requires BLKQ to be an
# exact multiple of WARPQ; fail closed if that geometry ever changes.
if BLKQ % WARPQ != 0:
    raise RuntimeError(
        f"Invalid SM75 quantization geometry: BLKQ={BLKQ} must be divisible by WARPQ={WARPQ}"
    )

EXPECTED_HEAD_DIMS = (64, 128)
MAX_KERNEL_RELATIVE_L2 = 0.02
MIN_KERNEL_COSINE = 0.999


def _reference_from_exact_quantized_inputs(q, v, q_int8, q_scale, k_int8, k_scale, sm_scale):
    """Reproduce the mathematical contract of the SM75 INT8-QK/FP16-PV kernel."""
    q_len = q.shape[-2]
    k_len = k_int8.shape[-2]
    expected_q_scales = ((q_len + BLKQ - 1) // BLKQ) * (BLKQ // WARPQ)
    expected_k_scales = (k_len + BLKK - 1) // BLKK

    if q_scale.ndim != 3 or q_scale.shape[-1] != expected_q_scales:
        raise RuntimeError(
            "SM75 Q scale layout mismatch: "
            f"shape={tuple(q_scale.shape)}, expected last dim={expected_q_scales} "
            f"for BLKQ={BLKQ}, WARPQ={WARPQ}, q_len={q_len}"
        )
    if k_scale.ndim != 3 or k_scale.shape[-1] != expected_k_scales:
        raise RuntimeError(
            "SM75 K scale layout mismatch: "
            f"shape={tuple(k_scale.shape)}, expected last dim={expected_k_scales} "
            f"for BLKK={BLKK}, k_len={k_len}"
        )

    q_row_scales = torch.arange(q_len, device=q.device) // WARPQ
    k_row_scales = torch.arange(k_len, device=q.device) // BLKK
    q_scale_expanded = q_scale.index_select(2, q_row_scales).unsqueeze(-1)
    k_scale_expanded = k_scale.index_select(2, k_row_scales).unsqueeze(-1)

    q_dequant = q_int8.float() * q_scale_expanded
    k_dequant = k_int8.float() * k_scale_expanded

    scores = torch.matmul(q_dequant, k_dequant.transpose(-2, -1)) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    # The CUDA kernel returns FP16, so round the dense reference to FP16 before
    # computing error metrics. This removes pure output-cast noise from the gate.
    return torch.matmul(probs, v.float()).to(torch.float16)


def _verify_case(head_dim, smooth_k, qo_len=1024, kv_len=1024, num_heads=56, seed=1729):
    torch.manual_seed(seed + head_dim + int(smooth_k) + qo_len + kv_len)
    dtype = torch.float16
    q = torch.randn((1, num_heads, qo_len, head_dim), device="cuda", dtype=dtype).contiguous()
    k = torch.randn((1, num_heads, kv_len, head_dim), device="cuda", dtype=dtype).contiguous()
    v = torch.randn((1, num_heads, kv_len, head_dim), device="cuda", dtype=dtype).contiguous()

    sm_scale = head_dim ** -0.5
    out = sageattn(
        q,
        k,
        v,
        tensor_layout="HND",
        is_causal=False,
        sm_scale=sm_scale,
        smooth_k=smooth_k,
        qk_quant_gran="per_warp",
    )
    torch.cuda.synchronize()

    if tuple(out.shape) != tuple(q.shape):
        raise RuntimeError(
            f"SageAttention output shape mismatch: {tuple(out.shape)} != {tuple(q.shape)}"
        )
    if out.dtype != torch.float16:
        raise RuntimeError(f"SageAttention SM75 output dtype mismatch: {out.dtype} != torch.float16")
    if not torch.isfinite(out).all().item():
        raise RuntimeError("SageAttention SM75 output contains non-finite values")

    # Pinned SM75 smooth-K contract: when enabled, SageAttention computes the
    # sequence-wise K mean (km) and applies the same mean-centered K contract
    # used by the fused kernel. The verifier passes that exact km to the same
    # pinned quantizer; it intentionally fails closed if the fork changes this
    # semantic contract rather than silently accepting a weaker reference.
    km = k.mean(dim=2, keepdim=True) if smooth_k else None
    q_int8, q_scale, k_int8, k_scale = per_warp_int8(
        q,
        k,
        km=km,
        tensor_layout="HND",
        BLKQ=BLKQ,
        WARPQ=WARPQ,
        BLKK=BLKK,
    )

    for name, tensor, expected_dtype in (
        ("q_int8", q_int8, torch.int8),
        ("k_int8", k_int8, torch.int8),
        ("q_scale", q_scale, torch.float32),
        ("k_scale", k_scale, torch.float32),
    ):
        if tensor.dtype != expected_dtype:
            raise RuntimeError(f"{name} dtype mismatch: {tensor.dtype} != {expected_dtype}")
        if not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")
        if not torch.isfinite(tensor.float()).all().item():
            raise RuntimeError(f"{name} contains non-finite values")

    quant_reference = _reference_from_exact_quantized_inputs(
        q, v, q_int8, q_scale, k_int8, k_scale, sm_scale
    )

    diff = out.float() - quant_reference.float()
    ref_norm = float(torch.linalg.vector_norm(quant_reference.float()).item())
    err_norm = float(torch.linalg.vector_norm(diff).item())
    relative_l2 = err_norm / max(ref_norm, 1e-12)
    cosine_tensor = F.cosine_similarity(
        out.float().reshape(1, -1),
        quant_reference.float().reshape(1, -1),
        dim=1,
    )
    if not torch.isfinite(cosine_tensor).all().item():
        raise RuntimeError("SageAttention SM75 cosine similarity is non-finite")
    # Cosine similarity is mathematically bounded to [-1, 1], but the
    # floating-point reduction can produce tiny round-off overshoots such as
    # 1.00000012. Clamp only the reported/gated metric; do not alter outputs.
    cosine = float(torch.clamp(cosine_tensor, -1.0, 1.0).item())
    if not math.isfinite(cosine):
        raise RuntimeError("SageAttention SM75 cosine similarity is non-finite after clamping")
    max_abs = float(diff.abs().max().item())
    mean_abs = float(diff.abs().mean().item())

    # Diagnostic only: compare the INT8 kernel to true FP16 SDPA. This must NOT
    # be used as a kernel-correctness gate because INT8 Q/K quantization is expected.
    k_reference = k - km if smooth_k else k
    fp16_reference = F.scaled_dot_product_attention(
        q, k_reference, v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=sm_scale,
    )
    fp16_diff = out.float() - fp16_reference.float()
    fp16_max_abs = float(fp16_diff.abs().max().item())
    fp16_mean_abs = float(fp16_diff.abs().mean().item())

    print(
        f"[SAGE SM75 CASE] gpu={physical_gpu_id} hd={head_dim} smooth_k={smooth_k} "
        f"shape={tuple(out.shape)} finite=PASS "
        f"kernel_relative_l2={relative_l2:.6g} "
        f"kernel_cosine={cosine:.8f} "
        f"kernel_max_abs={max_abs:.6g} "
        f"kernel_mean_abs={mean_abs:.6g} "
        f"fp16_max_abs={fp16_max_abs:.6g} "
        f"fp16_mean_abs={fp16_mean_abs:.6g}"
    )

    if relative_l2 > MAX_KERNEL_RELATIVE_L2 or cosine < MIN_KERNEL_COSINE:
        raise RuntimeError(
            "SageAttention SM75 kernel correctness gate failed: "
            f"gpu={physical_gpu_id}, hd={head_dim}, smooth_k={smooth_k}, relative_l2={relative_l2:.6g}, "
            f"cosine={cosine:.8f}, max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}; "
            f"required relative_l2<={MAX_KERNEL_RELATIVE_L2} and cosine>={MIN_KERNEL_COSINE}"
        )


# H3 production-shape validation: 56 heads, non-causal HND, per-warp Q/K, FP32
# accumulation, and a 1024x1024 multi-tile attention matrix. The head_dim=64 and
# smooth-K-off cases isolate architecture/quantization behavior without changing production behavior.
for _head_dim, _smooth_k in (
    (64, False),
    (64, True),
    (128, False),
    (128, True),
):
    if _head_dim not in EXPECTED_HEAD_DIMS:
        raise RuntimeError(f"Unexpected SageAttention verification head_dim={_head_dim}")
    _verify_case(
        head_dim=_head_dim,
        smooth_k=_smooth_k,
        qo_len=1024,
        kv_len=1024,
        num_heads=56,
    )

print(
    f"[SAGE SM75] version={sageattention.__version__} "
    f"gpu={torch.cuda.get_device_name(0)} capability=sm75 "
    f"all_kernel_correctness_gates=PASS"
)'''

        verification = subprocess.run(
            [sys.executable, "-c", probe],
            env=child_env,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if verification.stdout:
            print(verification.stdout, end="")
        if verification.stderr:
            print(verification.stderr, end="")
        if verification.returncode != 0:
            raise RuntimeError(
                f"SageAttention SM75 verification failed on physical GPU {gpu_id}."
            )

    stamp = _sage_build_stamp(runtime, install_dir)
    _sage_build_stamp_path(install_dir).write_text(
        json.dumps(stamp, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[SAGE SM75] repository={repository} revision={actual_revision} "
        f"version={expected_version} build=PASS gpu0=PASS gpu1=PASS"
    )


def install_models() -> None:
    manifest = load_yaml(MODEL_MANIFEST)
    models = tuple(manifest["models"].values())
    filenames = tuple(str(model["filename"]) for model in models)
    normalized_filenames = tuple(name.lower() for name in filenames)
    if len(set(normalized_filenames)) != len(normalized_filenames):
        raise RuntimeError(
            "Model manifest contains duplicate filenames (case-insensitive): "
            + ", ".join(filenames)
        )
    sources = find_kaggle_files(filenames)
    for model in models:
        filename = str(model["filename"])
        source = sources[filename.lower()]
        destination = MODELS / model["directory"] / filename
        link_model(source, destination)
        print("[MODEL]", filename)
_BOOTSTRAP_PHASES: list[dict] = []


def _timed_call(label: str, function, *args, **kwargs):
    started = time.perf_counter()
    print(f"[BOOTSTRAP TIMING] {label}: started")
    status = "passed"
    try:
        return function(*args, **kwargs)
    except Exception:
        status = "failed"
        raise
    finally:
        elapsed = round(time.perf_counter() - started, 3)
        _BOOTSTRAP_PHASES.append({"phase": label, "seconds": elapsed, "status": status})
        print(f"[BOOTSTRAP TIMING] {label}: {elapsed:.3f}s ({status})")


def _print_bootstrap_summary(started: float, status: str) -> None:
    print(f"[BOOTSTRAP] {status} in {time.perf_counter() - started:.0f}s", flush=True)


def _warn_if_torch_already_imported() -> None:
    """Warn when bootstrap is running in a process that already imported Torch."""
    if "torch" not in sys.modules:
        return
    print("=" * 80)
    print("[BOOTSTRAP WARNING] torch is already imported in this process.")
    print("Reinstalling PyTorch changes files on disk, not the native Torch runtime")
    print("already loaded into this Python process.")
    print("GPU-dependent validation/work must run in a FRESH subprocess after bootstrap.")
    print("Do NOT import or reload torch directly in this same kernel after reinstall.")
    print("=" * 80)


def main():
    bootstrap_started = time.perf_counter()
    bootstrap_status = "failed"
    _BOOTSTRAP_PHASES.clear()
    director_executor = None
    sage_executor = None
    try:
        _enforce_no_restart()
        _warn_if_torch_already_imported()
        runtime = load_yaml(RUNTIME_MANIFEST)
        _prepare_persistent_runtime_workspace()
        RUNTIME_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        pip_cache = RUNTIME_CACHE_ROOT / "pip-cache"
        uv_cache = RUNTIME_CACHE_ROOT / "uv-cache"
        pip_cache.mkdir(parents=True, exist_ok=True)
        uv_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PIP_CACHE_DIR", str(pip_cache))
        os.environ.setdefault("UV_CACHE_DIR", str(uv_cache))
        os.environ.setdefault("H3_UV_CACHE_DIR", str(uv_cache))
        os.environ.setdefault(
            "H3_DIRECTOR_VLLM_CACHE_ROOT",
            str(dict(runtime.get("director", {}) or {}).get("vllm_cache_root", RUNTIME_CACHE_ROOT / "vllm-cache")),
        )
        print(f"[BOOTSTRAP CACHE] persistent_runtime_root={RUNTIME_CACHE_ROOT}", flush=True)
        _ensure_bootstrap_disk_space("bootstrap start", runtime, purge_caches=True)

        _timed_call("ensure_kaggle_startup_wrapt", ensure_kaggle_startup_wrapt, runtime)
        install_qwen_value = os.getenv("H3_INSTALL_LOCAL_QWEN", "1").strip().lower()
        if install_qwen_value in {"0", "false", "no", "off"}:
            qwen_enabled = False
        elif install_qwen_value in {"1", "true", "yes", "on"}:
            qwen_enabled = True
        else:
            raise RuntimeError("H3_INSTALL_LOCAL_QWEN must be a boolean value.")

        director_model = None
        qwen_available = False
        if qwen_enabled:
            try:
                director_model = _resolve_director_checkpoint()
                qwen_available = True
                print(f"[DIRECTOR MODEL] resolved={director_model}")
            except (OSError, RuntimeError) as exc:
                print(f"[DIRECTOR MODEL] unavailable: {exc}")
                print("[DIRECTOR] local Qwen conversion is unavailable; Groq and imported-JSON modes remain active.")
        else:
            print("[DIRECTOR MODEL] disabled by H3_INSTALL_LOCAL_QWEN; Groq and imported-JSON modes remain active.")

        director_env = Path(
            os.getenv(
                "H3_DIRECTOR_VLLM_ENV_DIR",
                str(runtime.get("director", {}).get("vllm_env_dir", "")),
            )
        ).expanduser().resolve()
        sage_dir = CUSTOM / str(runtime.get("sage_attention", {}).get("directory", "") or "")
        sage_build_cached = _sage_build_artifacts_match(runtime, sage_dir)
        prebuilt_sage = None if sage_build_cached else _find_prebuilt_sage_wheel(runtime)
        toolkit_executor = None
        toolkit_future = None
        if not sage_build_cached and prebuilt_sage is None:
            from concurrent.futures import ThreadPoolExecutor as _ToolkitExecutor
            toolkit_executor = _ToolkitExecutor(max_workers=1, thread_name_prefix="h3-cuda-toolkit")
            toolkit_future = toolkit_executor.submit(
                _timed_call, "install_locked_cuda_toolkit", install_locked_cuda_toolkit, runtime
            )
            print("[CUDA TOOLKIT] source-build fallback selected; installing nvcc in parallel.", flush=True)
        elif prebuilt_sage is not None:
            print(
                f"[SAGE WHEEL] verified prebuilt wheel selected; skipping CUDA compiler installation: {prebuilt_sage[0].name}",
                flush=True,
            )
        else:
            print("[SAGE WHEEL] reusable compiled SM75 installation found; skipping CUDA compiler installation.", flush=True)
        director_future = None
        director_ready = False
        if not qwen_available:
            print("[DIRECTOR] local Qwen conversion is unavailable; skipping vLLM install.")

        _timed_call("install_comfyui", install_comfyui, runtime)
        _timed_call("install_custom_nodes", install_nodes)
        _timed_call("remove_legacy_context_ir_node", remove_legacy_context_ir_node)
        _timed_call("install_base_requirements", install_base_requirements)
        _timed_call("install_storyboard_runtime", install_storyboard_runtime, runtime)
        _timed_call("install_pytorch_runtime", install_pytorch_runtime, runtime)
        _timed_call("verify_cuda_library_pins", verify_cuda_library_pins, runtime)
        _timed_call("install_and_verify_pillow_runtime", install_and_verify_pillow_runtime, runtime)

        # PyTorch is now installed once in the project environment. The Director
        # venv uses --system-site-packages and installs only vLLM + its non-Torch
        # dependencies, avoiding a second 1.5+ GiB Torch/TorchVision/Audio stack.
        _ensure_bootstrap_disk_space("before Director and SageAttention setup", runtime, purge_caches=True)
        if qwen_available:
            director_ready = _probe_director_venv(runtime, director_env)
            if director_ready:
                _BOOTSTRAP_PHASES.append({
                    "phase": "reuse_director_vllm_environment",
                    "seconds": 0.0,
                    "status": "reused",
                })
                print(f"[BOOTSTRAP WARM] reusing shared-Torch Director environment={director_env}")
            else:
                from concurrent.futures import ThreadPoolExecutor
                director_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="h3-qwen-bootstrap"
                )
                director_future = director_executor.submit(
                    _timed_call, "install_director_runtime", install_director_runtime, runtime
                )
                print("[BOOTSTRAP PARALLEL] shared-Torch Director setup started")

        sage_reusable = _sage_install_is_reusable(runtime, sage_dir) if sage_build_cached else False
        if sage_build_cached and not sage_reusable:
            # The cached binary stamp matched but the just-installed Torch
            # runtime could not import/execute it. Fail closed into the source
            # build path, installing nvcc now because it was intentionally
            # skipped during the fast cached path.
            print("[SAGE CACHE] cached binary failed live verification; rebuilding against the locked runtime.", flush=True)
            if toolkit_future is None and prebuilt_sage is None:
                from concurrent.futures import ThreadPoolExecutor as _ToolkitExecutor
                toolkit_executor = _ToolkitExecutor(max_workers=1, thread_name_prefix="h3-cuda-toolkit")
                toolkit_future = toolkit_executor.submit(
                    _timed_call, "install_locked_cuda_toolkit", install_locked_cuda_toolkit, runtime
                )

        if toolkit_future is not None:
            _timed_call("activate_locked_cuda_toolkit", activate_locked_cuda_toolkit, runtime, toolkit_future.result())
            toolkit_executor.shutdown(wait=True)
        else:
            print("[CUDA TOOLKIT] skipped: verified SageAttention wheel/build does not require nvcc.", flush=True)

        source_build = not sage_reusable and prebuilt_sage is None
        sage_reserve = dict(runtime.get("storage", {}) or {}).get("sage_source_build_minimum_free_gib") if source_build else None
        _ensure_bootstrap_disk_space(
            "before SageAttention build", runtime, purge_caches=False,
            minimum_free_gib=float(sage_reserve) if sage_reserve is not None else None,
        )
        if sage_reusable:
            _BOOTSTRAP_PHASES.append({
                "phase": "reuse_sageattention_sm75_build",
                "seconds": 0.0,
                "status": "reused",
            })
            print(f"[BOOTSTRAP WARM] reusing SageAttention SM75 build={sage_dir}")
            sage_future = None
        else:
            if prebuilt_sage is None:
                print(
                    "[SAGE WHEEL] no compatible verified wheel is mounted; compiling the pinned SM75 source. "
                    "Build and attach configs.sage_attention.prebuilt_wheel_dir to avoid this on future sessions.",
                    flush=True,
                )
            from concurrent.futures import ThreadPoolExecutor
            sage_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="h3-sage-bootstrap"
            )
            sage_future = sage_executor.submit(
                _timed_call, "install_sageattention_sm75", install_sageattention_sm75, runtime
            )
            print("[BOOTSTRAP PARALLEL] SageAttention build started")

        _timed_call("prepare_h3_optimization_source", prepare_locked_h3_optimization_source, runtime)
        _timed_call("patch_h3_bounded_qkv", patch_h3_bounded_qkv, runtime)
        _timed_call("patch_h3_qkv_binding_lifetime", patch_h3_qkv_binding_lifetime, runtime)
        _timed_call("patch_h3_sage_attention", patch_h3_sage_attention, runtime)
        _timed_call("apply_embedded_h3_runtime_overlay", apply_embedded_h3_runtime_overlay)
        _timed_call("patch_h3_embedding_memory_compatibility", patch_h3_embedding_memory_compatibility, runtime)

        if qwen_available and (director_future is not None or director_ready):
            # The Director venv must be ready before the server starts. Model
            # weights are always read directly from the authoritative Kaggle path.
            if _director_prewarm_enabled(runtime):
                try:
                    if director_future is not None:
                        director_future.result()
                    _start_director_server_early()
                except Exception as exc:
                    print(f"[DIRECTOR] early start skipped: {type(exc).__name__}: {exc}", flush=True)

        background_failures = []
        if sage_future is not None:
            try:
                sage_future.result()
            except Exception as background_exc:
                background_failures.append(("SageAttention SM75 build", background_exc))
                print(
                    f"[BOOTSTRAP FAILURE] SageAttention SM75 build: {type(background_exc).__name__}: {background_exc}",
                    flush=True,
                )
        if background_failures:
            raise RuntimeError(
                "Bootstrap failed in "
                + "; ".join(f"{label}: {exc}" for label, exc in background_failures)
            ) from background_failures[0][1]
        if director_future is not None:
            try:
                director_future.result()
            except Exception as background_exc:
                print(
                    f"[DIRECTOR] optional local-Qwen install failed; Option 1 unavailable: "
                    f"{type(background_exc).__name__}: {background_exc}",
                    flush=True,
                )
                qwen_available = False
        _timed_call("verify_h3_optimization_runtime", verify_h3_optimization_runtime, runtime)
        _timed_call("install_models", install_models)
        _timed_call("verify_inventory", verify_inventory)
        _timed_call("verify_runtime_files", verify_runtime_files, runtime)
        print("=" * 80)
        print("MiniMax H3 Kaggle bootstrap PASSED.")
        bootstrap_status = "passed"
    finally:
        try:
            if director_executor is not None:
                director_executor.shutdown(wait=True, cancel_futures=False)
        finally:
            try:
                if sage_executor is not None:
                    sage_executor.shutdown(wait=True, cancel_futures=False)
            finally:
                _print_bootstrap_summary(bootstrap_started, bootstrap_status)


if __name__ == "__main__":
    main()
