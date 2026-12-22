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

# Path ownership is centralized in model_paths.yaml. runtime_versions.yaml is
# intentionally limited to version pins and runtime behavior/settings.
_BOOTSTRAP_MODEL_PATHS = yaml.safe_load(MODEL_MANIFEST.read_text(encoding="utf-8")) or {}
_BOOTSTRAP_DATASET_ROOTS = dict(_BOOTSTRAP_MODEL_PATHS.get("dataset_roots", {}) or {})
_BOOTSTRAP_RUNTIME_PATHS = dict(_BOOTSTRAP_MODEL_PATHS.get("runtime_paths", {}) or {})
_BOOTSTRAP_SAGE_WHEEL_ASSET = dict(
    (_BOOTSTRAP_MODEL_PATHS.get("runtime_assets", {}) or {}).get("sageattention_sm75_wheel", {}) or {}
)
_kaggle_input_value = str(_BOOTSTRAP_DATASET_ROOTS.get("kaggle_input", "") or "").strip()
if not _kaggle_input_value or not Path(_kaggle_input_value).is_absolute():
    raise RuntimeError("model_paths.yaml dataset_roots.kaggle_input must be an absolute path.")
KAGGLE_INPUT = Path(_kaggle_input_value).expanduser().resolve()

# ComfyUI keeps the established repository-local layout. Only cache/venv/log
# locations that benefit from reuse outside a repo re-clone are external.
_comfy_directory_value = str(_BOOTSTRAP_RUNTIME_PATHS.get("comfyui_directory", "") or "").strip()
if not _comfy_directory_value:
    raise RuntimeError("model_paths.yaml runtime_paths.comfyui_directory is required.")
_comfy_directory = Path(_comfy_directory_value).expanduser()
if _comfy_directory.is_absolute():
    raise RuntimeError("model_paths.yaml runtime_paths.comfyui_directory must be repository-relative.")
_comfy_checkout = ROOT / _comfy_directory
# One-time rollback for a symlink created by the previous patch: restore the
# existing ComfyUI checkout into the repository instead of keeping that layout.
if _comfy_checkout.is_symlink():
    _previous_target = _comfy_checkout.resolve(strict=False)
    _comfy_checkout.unlink(missing_ok=True)
    if _previous_target.is_dir() and not _comfy_checkout.exists():
        shutil.move(str(_previous_target), str(_comfy_checkout))
COMFY = _comfy_checkout.resolve()
if COMFY.parent != ROOT.resolve():
    raise RuntimeError("model_paths.yaml runtime_paths.comfyui_directory must remain directly under the repository root.")
CUSTOM = COMFY / "custom_nodes"
MODELS = COMFY / "models"


def run(
    *args,
    env=None,
) -> None:
    command = [str(value) for value in args]
    print(
        "+",
        " ".join(command),
    )
    try:
        subprocess.run(
            command,
            check=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Command failed with exit code {exc.returncode}: {' '.join(command)}"
        ) from exc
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


def _locked_custom_nodes_manifest() -> dict:
    manifest = load_yaml(NODE_MANIFEST)
    custom = dict(manifest.get("custom_nodes", {}) or {})
    if not custom:
        raise RuntimeError("custom_nodes.yaml contains no custom nodes.")
    return manifest


def _locked_custom_node_entry(name: str) -> dict:
    manifest = _locked_custom_nodes_manifest()
    for group in (manifest.get("custom_nodes", {}) or {}).values():
        for node in group or []:
            if isinstance(node, dict) and str(node.get("name", "") or "").strip() == name:
                return dict(node)
    raise RuntimeError(
        f"custom_nodes.yaml does not declare custom node {name!r}."
    )


def _locked_custom_node_revision(name: str) -> str:
    entry = _locked_custom_node_entry(name)
    revision = str(entry.get("revision", "") or "").strip()
    if len(revision) != 40 or any(
        char not in "0123456789abcdefABCDEF" for char in revision
    ):
        raise RuntimeError(
            f"custom_nodes.yaml node {name!r} must pin a full 40-character revision SHA."
        )
    return revision


def _locked_custom_node_dir(name: str) -> Path:
    entry = _locked_custom_node_entry(name)
    node_name = str(entry.get("name", "") or "").strip()
    if not node_name or Path(node_name).name != node_name or node_name in {".", ".."}:
        raise RuntimeError(
            f"custom_nodes.yaml node {name!r} has an unsafe installation directory name."
        )
    return CUSTOM / node_name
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    if not repository:
        raise RuntimeError("runtime_versions.yaml comfyui.repository is required.")
    if (
        not expected_version
        or not re.fullmatch(r"\d+\.\d+\.\d+", expected_version)
        or not re.fullmatch(r"[0-9a-fA-F]{40}", revision)
    ):
        raise RuntimeError(
            "runtime_versions.yaml comfyui.expected_version/revision are missing or invalid."
        )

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
    patch_h3_fp16_runtime()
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
    model_directories = sorted(
        {
            str(model.get("directory", "") or "").strip()
            for model in (manifest.get("models", {}) or {}).values()
            if isinstance(model, dict) and str(model.get("directory", "") or "").strip()
        }
    )
    for directory_name in model_directories:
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
    # Independently verify every custom-node checkout against custom_nodes.yaml.
    custom_manifest = _locked_custom_nodes_manifest()
    for group in (custom_manifest.get("custom_nodes", {}) or {}).values():
        for node in group or []:
            if not isinstance(node, dict):
                continue
            name = str(node.get("name", "") or "").strip()
            revision_expected = str(node.get("revision", "") or "").strip()
            if not name or not revision_expected:
                continue
            node_checkout = CUSTOM / name
            if not node_checkout.is_dir():
                raise RuntimeError(f"Custom node checkout is missing: {node_checkout}")
            if not (node_checkout / ".git").exists():
                raise RuntimeError(f"Custom node is not a git checkout: {node_checkout}")
            node_head = subprocess.check_output(
                ["git", "-C", str(node_checkout), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.STDOUT,
            ).strip()
            if node_head != revision_expected:
                raise RuntimeError(
                    f"Custom node {name!r} checkout mismatch: expected={revision_expected}, actual={node_head}"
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
    args = [
        sys.executable, "-m", "pip", "install", "-q",
        "--disable-pip-version-check", "--no-cache-dir", "--upgrade",
        "--index-url", index,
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

def patch_h3_fp16_runtime() -> None:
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
    """Keep notebook paths out of vLLM while sharing the one project Torch stack."""
    isolated = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "UV_SYSTEM_PYTHON", "UV_TORCH_BACKEND", "UV_CACHE_DIR"):
        isolated.pop(key, None)
    isolated["UV_LINK_MODE"] = "hardlink"
    isolated["UV_NO_CACHE"] = "1"
    return isolated


def _read_installed_vllm_requirements(venv_python: Path, env: dict[str, str]) -> list[str]:
    """vLLM's own requirements for this platform, read from the installed metadata, without the torch family.

    The vLLM wheel pins its build torch; the project torch is installed separately and held by constraints.
    """
    code = r'''
import json
import re
from importlib import metadata
skip = {"torch", "torchvision", "torchaudio"}
out = []
for raw in metadata.requires("vllm") or []:
    text = str(raw).strip()
    if not text:
        continue
    name = re.split(r"[\s;<>=!~\[]", text, maxsplit=1)[0].strip().lower().replace("_", "-")
    if name in skip:
        continue
    out.append(text)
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


def _install_director_runtime_isolated(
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
    env_dir_value = str(_BOOTSTRAP_RUNTIME_PATHS.get("director_vllm_env_dir", "") or "").strip()
    tensor_parallel_size = int(director.get("tensor_parallel_size", 0) or 0)
    if not env_dir_value:
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir is required.")
    if not Path(env_dir_value).is_absolute():
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir must be absolute.")
    if tensor_parallel_size <= 0:
        raise RuntimeError("runtime_versions.yaml director.tensor_parallel_size must be positive.")
    env_dir = Path(env_dir_value).expanduser().resolve()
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
    # The public install_director_runtime() wrapper supplies a fresh staging
    # path. Never delete an existing environment here; refuse so a direct call
    # cannot destroy a working runtime.
    if env_dir.is_symlink():
        raise RuntimeError(f"Refusing to rebuild a symlinked Director environment: {env_dir}")
    if env_dir.exists():
        raise RuntimeError(f"Refusing to overwrite an existing Director environment in place: {env_dir}")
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
        overrides_path = Path(requirements_dir) / "overrides.txt"
        requirements_path.write_text("\n".join(vllm_requirements) + "\n", encoding="utf-8")
        # uv does NOT treat packages in --system-site-packages as installed, so any vLLM dependency
        # that itself requires torch (compressed-tensors, torchao, ...) would pull a second multi-GiB
        # Torch into this venv. An always-false marker override removes the torch family from the
        # resolution entirely; the venv then imports the single project Torch from system site-packages.
        overrides_path.write_text(
            "\n".join(f"{name}; sys_platform == 'never'" for name in ("torch", "torchvision", "torchaudio")) + "\n",
            encoding="utf-8",
        )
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
                *index_args, "--constraints", str(constraints_path), "--override", str(overrides_path),
                "-r", str(requirements_path),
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


def install_director_runtime(
    runtime: dict,
) -> None:
    """Build/probe a replacement Director env, then atomically switch to it.

    A currently working environment is never deleted before its replacement
    has been fully installed and verified: the new environment is created in
    a staging directory, and an existing env is only swapped out after the
    staged install succeeds.
    """
    env_dir_value = str(_BOOTSTRAP_RUNTIME_PATHS.get("director_vllm_env_dir", "") or "").strip()
    if not env_dir_value:
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir is required.")
    if not Path(env_dir_value).is_absolute():
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir must be absolute.")
    env_dir = Path(env_dir_value).expanduser().resolve()
    if env_dir.is_symlink():
        raise RuntimeError(f"Refusing to rebuild a symlinked Director environment: {env_dir}")
    staging = env_dir.with_name(f"{env_dir.name}.staging-{os.getpid()}")
    backup = env_dir.with_name(f"{env_dir.name}.backup-{os.getpid()}")
    for stale in (staging, backup):
        if stale.exists():
            shutil.rmtree(stale)
    original_value = _BOOTSTRAP_RUNTIME_PATHS.get("director_vllm_env_dir")
    try:
        _BOOTSTRAP_RUNTIME_PATHS["director_vllm_env_dir"] = str(staging)
        _install_director_runtime_isolated(runtime)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        if original_value is None:
            _BOOTSTRAP_RUNTIME_PATHS.pop("director_vllm_env_dir", None)
        else:
            _BOOTSTRAP_RUNTIME_PATHS["director_vllm_env_dir"] = original_value
    # Verified replacement ready: swap it into place, keeping the old env until
    # the rename succeeds so a failure leaves the previous runtime usable.
    had_existing = env_dir.is_dir()
    if had_existing:
        env_dir.rename(backup)
    try:
        staging.rename(env_dir)
    except Exception:
        if had_existing and backup.is_dir() and not env_dir.exists():
            backup.rename(env_dir)
        raise
    if had_existing and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    print(f"[DIRECTOR] isolated environment switched into place: {env_dir}", flush=True)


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
    """Return the locked H3-Optimizations checkout to pristine source before patching."""
    node_dir = _locked_custom_node_dir("H3-Optimizations")
    expected_revision = _locked_custom_node_revision("H3-Optimizations")
    if not node_dir.is_dir():
        raise RuntimeError(f"H3-Optimizations runtime directory is missing: {node_dir}")
    current_revision = _git_head(node_dir)
    if current_revision != expected_revision:
        _ensure_git_revision(node_dir, expected_revision)
        run("git", "-C", node_dir, "checkout", "--detach", expected_revision)
    else:
        print("[BOOTSTRAP WARM] H3-Optimizations already at locked revision", flush=True)
    actual_revision = subprocess.check_output(
        ["git", "-C", str(node_dir), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    if actual_revision != expected_revision:
        raise RuntimeError(
            "H3-Optimizations source reset did not reach the locked revision: "
            f"expected={expected_revision}, actual={actual_revision}"
        )
    print("[H3 OPT] locked source reset: PASS")


def patch_h3_bounded_qkv() -> None:
    """Patch the locked H3-Optimizations resolver for the H3 T4 QKV edge case.

    The rule belongs inside resolve_qkv_provider's Preserve-precision branch:
    the resolver owns request semantics, while _resolve_preserve_precision_qkv
    does not receive request or memory_optimize. The apply layer only adds
    selected-provider telemetry and never overrides an explicit user request.
    """
    node_dir = _locked_custom_node_dir("H3-Optimizations")
    providers = node_dir / "h3_optimizations" / "qkv" / "providers.py"
    apply_source = node_dir / "h3_optimizations" / "apply.py"
    expected_revision = _locked_custom_node_revision("H3-Optimizations")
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

def patch_h3_qkv_binding_lifetime() -> None:
    """Keep the native ConvRot QKV binding alive while streamed Q is consumed."""
    node_dir = _locked_custom_node_dir("H3-Optimizations")
    target = node_dir / "h3_optimizations" / "qkv" / "bf16.py"
    expected_revision = _locked_custom_node_revision("H3-Optimizations")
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
    node_dir = _locked_custom_node_dir("H3-Optimizations")
    target = node_dir / "h3_optimizations" / "attention_forward.py"
    expected_revision = _locked_custom_node_revision("H3-Optimizations")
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
    node_dir = _locked_custom_node_dir("H3-Optimizations")
    expected_revision = _locked_custom_node_revision("H3-Optimizations")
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
    expected_revision = _locked_custom_node_revision("H3-Optimizations")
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
    node_dir = _locked_custom_node_dir("H3-Optimizations")
    if not node_dir.is_dir():
        raise RuntimeError(f"H3-Optimizations runtime directory is missing: {node_dir}")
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
    sage_cfg = dict(runtime.get("sage_attention", {}) or {})
    sage_version = str(sage_cfg.get("version", "") or "").strip()
    if not sage_version:
        raise RuntimeError("runtime_versions.yaml sage_attention.version is missing.")
    if "smooth_k" not in sage_cfg or not isinstance(sage_cfg["smooth_k"], bool):
        raise RuntimeError("runtime_versions.yaml sage_attention.smooth_k must be a boolean.")
    sage_qk_gran = str(sage_cfg.get("qk_quant_gran", "") or "").strip().lower()
    if not sage_qk_gran:
        raise RuntimeError("runtime_versions.yaml sage_attention.qk_quant_gran is missing.")
    sage_install_directory = str(_BOOTSTRAP_SAGE_WHEEL_ASSET.get("install_directory", "") or "").strip()
    if not sage_install_directory or Path(sage_install_directory).name != sage_install_directory or sage_install_directory in {".", ".."}:
        raise RuntimeError(
            "model_paths.yaml runtime_assets.sageattention_sm75_wheel.install_directory is required."
        )
    environment = _configure_cuda_environment(library_dirs)
    environment.update({
        "H3_EXPECTED_TORCH": expected_torch,
        "H3_EXPECTED_CUDA": expected_cuda,
        "H3_EXPECTED_H3_REVISION": expected_revision,
        "H3_EXPECTED_H3_VERSION": expected_version,
        "H3_EXPECTED_SAGE_VERSION": sage_version,
        "H3_EXPECTED_SAGE_SMOOTH_K": "true" if sage_cfg["smooth_k"] else "false",
        "H3_EXPECTED_SAGE_QK_GRAN": sage_qk_gran,
        "H3_COMFY_ROOT": str(COMFY),
        "H3_NODE_ROOT": str(node_dir),
        "H3_SAGE_ROOT": str(CUSTOM / sage_install_directory),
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
        if not destination.exists():
            run(
                "git",
                "clone",
                node[
                    "repository"
                ],
                destination,
            )
            checkout_locked = False
        elif not (destination / ".git").exists():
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


def _sage_attention_probe(runtime: dict, install_dir: Path) -> bool:
    sage = dict(runtime.get("sage_attention", {}) or {})
    expected = str(sage.get("version", "") or "").strip()
    if not expected:
        return False
    if "smooth_k" not in sage or not isinstance(sage["smooth_k"], bool):
        raise RuntimeError("runtime_versions.yaml sage_attention.smooth_k must be boolean.")
    try:
        if _register_sage_checkout(install_dir) is None:
            return False
    except Exception:
        return False
    code = r"""import os, torch, sageattention
from pathlib import Path
from sageattention import core
from sageattention import _qattn_sm75
expected = os.environ['H3_EXPECTED_SAGE_VERSION']
root = Path(os.environ['H3_SAGE_ROOT']).resolve()
package = Path(sageattention.__file__).resolve()
assert sageattention.__version__ == expected, sageattention.__version__
assert package.is_relative_to(root / 'sageattention'), package
assert sageattention.SM75_CUDA_ENABLED and core.SM75_ENABLED and core.FUSED_ENABLED
assert callable(getattr(_qattn_sm75, 'qk_int8_sv_f16_accum_f32_attn_sm75', None))
assert torch.cuda.is_available() and torch.cuda.device_count() == 2
assert all(torch.cuda.get_device_capability(i) == (7, 5) for i in range(2))
from sageattention import sageattn
smooth_k = os.environ['H3_EXPECTED_SAGE_SMOOTH_K'] == 'true'
qk_quant_gran = os.environ['H3_EXPECTED_SAGE_QK_GRAN']
for gpu in (0, 1):
    torch.cuda.set_device(gpu)
    q = torch.randn((1, 56, 64, 64), device=f'cuda:{gpu}', dtype=torch.float16)
    k = torch.randn((1, 56, 128, 64), device=f'cuda:{gpu}', dtype=torch.float16)
    v = torch.randn_like(k)
    out = sageattn(q, k, v, tensor_layout='HND', is_causal=False,
                   smooth_k=smooth_k, qk_quant_gran=qk_quant_gran)
    torch.cuda.synchronize(gpu)
    assert out.shape == q.shape and torch.isfinite(out).all()
print('SageAttention SM75 runtime: PASS on both T4 GPUs')"""
    env = dict(os.environ)
    env.update({
        "H3_EXPECTED_SAGE_VERSION": expected,
        "H3_EXPECTED_SAGE_SMOOTH_K": "true" if sage["smooth_k"] else "false",
        "H3_EXPECTED_SAGE_QK_GRAN": str(sage.get("qk_quant_gran", "per_warp")).strip().lower(),
        "H3_SAGE_ROOT": str(install_dir),
        "PYTHONPATH": str(install_dir) + os.pathsep + env.get("PYTHONPATH", ""),
    })
    result = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(ROOT), capture_output=True, text=True, check=False)
    if result.returncode != 0:
        if result.stderr:
            print("[SAGE PROBE]", result.stderr[-2000:], flush=True)
        return False
    print(result.stdout.strip(), flush=True)
    return True


def _locate_sage_wheel(runtime: dict) -> tuple[Path, str]:
    """Find the single prebuilt SM75 wheel and verify its SHA-256 sidecar (no compilation happens in bootstrap)."""
    asset_cfg = _BOOTSTRAP_SAGE_WHEEL_ASSET
    wheel_dir_value = str(asset_cfg.get("path", "") or "").strip()
    wheel_pattern = str(asset_cfg.get("wheel_glob", "sageattention-*.whl") or "").strip()
    checksum_suffix = str(asset_cfg.get("checksum_suffix", ".sha256") or "").strip()
    if not wheel_dir_value or not Path(wheel_dir_value).is_absolute():
        raise RuntimeError("model_paths.yaml runtime_assets.sageattention_sm75_wheel.path must be absolute.")
    if not wheel_pattern or not checksum_suffix:
        raise RuntimeError("model_paths.yaml SageAttention wheel_glob/checksum_suffix configuration is incomplete.")
    wheel_dir = Path(wheel_dir_value).expanduser()
    wheels = sorted(wheel_dir.glob(wheel_pattern)) if wheel_dir.is_dir() else []
    if len(wheels) != 1:
        raise FileNotFoundError(
            f"Expected exactly one prebuilt SageAttention wheel in {wheel_dir}; found {len(wheels)}. "
            "Build it once with scripts/build_sageattention_sm75_wheel.py and attach that output as the "
            "Kaggle Dataset configured by model_paths.yaml runtime_assets.sageattention_sm75_wheel.path."
        )
    wheel = wheels[0]
    checksum_file = wheel.with_suffix(wheel.suffix + checksum_suffix)
    if not checksum_file.is_file():
        raise FileNotFoundError(f"SageAttention wheel SHA-256 file is missing: {checksum_file}")
    expected_hash = checksum_file.read_text(encoding="utf-8").split()[0].strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash) or _sha256_file(wheel) != expected_hash:
        raise RuntimeError(f"SageAttention wheel SHA-256 verification failed: {wheel}")
    if "cp312" not in wheel.name or "linux_x86_64" not in wheel.name:
        raise RuntimeError(f"SageAttention wheel must target CPython 3.12/Linux x86_64: {wheel.name}")
    return wheel, expected_hash


def install_sageattention_sm75(runtime: dict) -> None:
    """Install the prebuilt, pinned SM75 wheel. Compilation belongs in the one-time builder script."""
    cfg = dict(runtime.get("sage_attention", {}) or {})
    expected = str(cfg.get("version", "") or "").strip()
    directory = str(_BOOTSTRAP_SAGE_WHEEL_ASSET.get("install_directory", "") or "").strip()
    if not all((expected, directory, str(_BOOTSTRAP_SAGE_WHEEL_ASSET.get("path", "") or "").strip())):
        raise RuntimeError(
            "runtime_versions.yaml sage_attention.version and model_paths.yaml "
            "runtime_assets.sageattention_sm75_wheel.path/install_directory are required."
        )
    if Path(directory).name != directory or directory in {".", ".."}:
        raise RuntimeError("model_paths.yaml SageAttention install_directory must be one safe directory name.")
    install_dir = CUSTOM / directory
    install_dir.mkdir(parents=True, exist_ok=True)
    if _sage_attention_probe(runtime, install_dir):
        print(f"[BOOTSTRAP WARM] reusing SageAttention SM75={expected}", flush=True)
        return

    wheel, expected_hash = _locate_sage_wheel(runtime)

    # Remove only the previous Python package payload; leave the directory itself and any unrelated files untouched.
    for path in list(install_dir.glob("sageattention")) + list(install_dir.glob("sageattention-*.dist-info")):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()
    run(
        sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
        "--disable-pip-version-check", "--no-deps", "--upgrade", "--target", str(install_dir), str(wheel),
    )
    if _register_sage_checkout(install_dir) is None:
        raise RuntimeError("Could not register the installed SageAttention package in Python site-packages.")
    if not _sage_attention_probe(runtime, install_dir):
        raise RuntimeError("Installed SageAttention wheel failed its SM75 import/kernel smoke test on the two T4 GPUs.")
    print(f"[SAGE] installed verified wheel {wheel.name}", flush=True)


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
    started = time.perf_counter()
    status = "failed"
    director_executor = None
    director_degraded = ""
    try:
        _enforce_no_restart()
        _warn_if_torch_already_imported()
        runtime = load_yaml(RUNTIME_MANIFEST)
        os.environ["PIP_NO_CACHE_DIR"] = "1"
        os.environ["UV_NO_CACHE"] = "1"
        print(f"[BOOTSTRAP] ComfyUI directory: {COMFY}", flush=True)
        print(f"[BOOTSTRAP] vLLM cache directory: {_BOOTSTRAP_RUNTIME_PATHS.get('director_vllm_cache_root')}", flush=True)

        _timed_call("ensure_kaggle_startup_wrapt", ensure_kaggle_startup_wrapt, runtime)
        qwen_enabled = str(os.getenv("H3_INSTALL_LOCAL_QWEN", "1")).strip().lower() not in {"0", "false", "no", "off"}
        director_model = None
        if qwen_enabled:
            try:
                director_model = _resolve_director_checkpoint()
                print(f"[DIRECTOR MODEL] {director_model}", flush=True)
            except (OSError, RuntimeError) as exc:
                print(f"[DIRECTOR] local Qwen unavailable: {exc}; Groq and JSON modes remain active.", flush=True)
        else:
            print("[DIRECTOR] local Qwen disabled; Groq and JSON modes remain active.", flush=True)

        # Fail in seconds, not after ~9 minutes of installs, when the prebuilt Sage wheel is not attached.
        sage_dir = CUSTOM / str(_BOOTSTRAP_SAGE_WHEEL_ASSET.get("install_directory", "") or "")
        if not (sage_dir / "sageattention" / "__init__.py").is_file():
            wheel_path, _ = _locate_sage_wheel(runtime)
            print(f"[SAGE] prebuilt wheel verified up front: {wheel_path.name}", flush=True)

        # Torch is the root of the dependency graph (Director venv, SageAttention and ComfyUI all use it), so it
        # goes first. The Director venv shares this one Torch, which lets the vLLM install overlap the slow
        # ComfyUI/base-requirement pip installs instead of running after them.
        _timed_call("install_pytorch_runtime", install_pytorch_runtime, runtime)
        _timed_call("verify_cuda_library_pins", verify_cuda_library_pins, runtime)

        director = dict(runtime.get("director", {}) or {})
        director_env = Path(str(_BOOTSTRAP_RUNTIME_PATHS.get("director_vllm_env_dir", "") or "")).expanduser()
        director_future = None
        director_ready = bool(director_model and _probe_director_venv(runtime, director_env))
        if director_ready:
            print(f"[BOOTSTRAP WARM] reusing vLLM={director.get('vllm_version')} with shared Torch", flush=True)
        elif director_model:
            from concurrent.futures import ThreadPoolExecutor
            director_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-vllm")
            director_future = director_executor.submit(
                _timed_call, "install_director_runtime", install_director_runtime, runtime
            )
            print("[BOOTSTRAP PARALLEL] Director vLLM install started", flush=True)

        _timed_call("install_comfyui", install_comfyui, runtime)
        _timed_call("install_custom_nodes", install_nodes)
        _timed_call("remove_legacy_context_ir_node", remove_legacy_context_ir_node)
        _timed_call("install_base_requirements", install_base_requirements)
        _timed_call("install_storyboard_runtime", install_storyboard_runtime, runtime)
        # No-op when still locked (one short probe); repairs any Torch drift caused by the requirement installs above.
        _timed_call("recheck_pytorch_runtime", install_pytorch_runtime, runtime)
        _timed_call("install_and_verify_pillow_runtime", install_and_verify_pillow_runtime, runtime)

        _timed_call("install_sageattention_sm75", install_sageattention_sm75, runtime)
        _timed_call("prepare_h3_optimization_source", prepare_locked_h3_optimization_source, runtime)
        _timed_call("patch_h3_bounded_qkv", patch_h3_bounded_qkv)
        _timed_call("patch_h3_qkv_binding_lifetime", patch_h3_qkv_binding_lifetime)
        _timed_call("patch_h3_sage_attention", patch_h3_sage_attention, runtime)
        _timed_call("apply_embedded_h3_runtime_overlay", apply_embedded_h3_runtime_overlay)
        _timed_call("patch_h3_embedding_memory_compatibility", patch_h3_embedding_memory_compatibility, runtime)

        if director_future is not None:
            try:
                director_future.result()
            except Exception as exc:
                director_degraded = f"{type(exc).__name__}: {exc}"
                print(f"[DIRECTOR] local Qwen install failed; Groq and JSON modes remain active: {director_degraded}", flush=True)
        _timed_call("verify_h3_optimization_runtime", verify_h3_optimization_runtime, runtime)
        _timed_call("install_models", install_models)
        _timed_call("verify_inventory", verify_inventory)
        _timed_call("verify_runtime_files", verify_runtime_files, runtime)
        if director_degraded:
            print(
                "MiniMax H3 Kaggle bootstrap PASSED with DEGRADED local Qwen "
                f"(Groq/JSON modes remain active): {director_degraded}",
                flush=True,
            )
        else:
            print("MiniMax H3 Kaggle bootstrap PASSED.", flush=True)
        status = "passed" if not director_degraded else "passed_degraded"
    finally:
        if director_executor is not None:
            director_executor.shutdown(wait=True, cancel_futures=False)
        _print_bootstrap_summary(started, status)


if __name__ == "__main__":
    main()
