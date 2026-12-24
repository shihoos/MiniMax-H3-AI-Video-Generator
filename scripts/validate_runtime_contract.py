from __future__ import annotations

import ast
import json
import re
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Version consistency: configs/runtime_versions.yaml + requirements.txt own every
# version. Code derives from them; these checks never repeat a version literal.
# ---------------------------------------------------------------------------
_LOCK_SEMVER = re.compile(r"\d+\.\d+\.\d+")
_LOCK_CUDA_TAG = re.compile(r"cu(\d{2})(\d)")
_LOCK_STRATEGIES = {"eager", "lazy", "prefetch", "torchao"}

# Code that must read versions from the manifests instead of embedding them.
_LOCK_DERIVED_SOURCES = (
    "kaggle/bootstrap.py",
    "kaggle/preflight_h3.py",
    "kaggle/verify_kaggle_layout.py",
    "kaggle/verify_live_runtime.py",
    "planner/config.py",
    "planner/qwen_director_runtime.py",
    "scripts/validate_runtime_contract.py",
    "scripts/validate_enhancements.py",
)


def _lock_load_runtime(root: Path) -> dict:
    return yaml.safe_load((Path(root) / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8")) or {}


def _lock_requirement_pins(root: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    text = (Path(root) / "requirements.txt").read_text(encoding="utf-8")
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if "==" not in line:
            continue
        name, version = [part.strip() for part in line.split("==", 1)]
        if name and version:
            pins[name.lower().replace("_", "-")] = version.split(";", 1)[0].strip()
    return pins


def _lock_compact(version: str, parts: int | None = None) -> str:
    items = str(version).split(".")
    return "".join(items[:parts] if parts else items)


def _lock_expected_director_env_name(runtime: dict, pins: dict[str, str]) -> str:
    director = runtime.get("director", {}) or {}
    return (
        f"h3_qwen_vllm_{_lock_compact(director.get('vllm_version', ''), 2)}"
        f"_torch{_lock_compact(director.get('vllm_torch_version', ''), 2)}"
        f"_tf{_lock_compact(pins.get('transformers', ''), 2)}"
        f"_tok{_lock_compact(pins.get('tokenizers', ''))}"
    )


def _lock_check_manifests(root: Path, runtime: dict | None = None) -> list[str]:
    """Return a list of inconsistencies between runtime_versions.yaml and requirements.txt."""
    root = Path(root)
    runtime = runtime if runtime is not None else _lock_load_runtime(root)
    pins = _lock_requirement_pins(root)
    problems: list[str] = []

    pytorch = runtime.get("pytorch", {}) or {}
    cuda = str(pytorch.get("cuda", "")).strip().lower()
    if not _LOCK_CUDA_TAG.fullmatch(cuda):
        problems.append(f"pytorch.cuda must be a cuNNN wheel tag, got {cuda!r}")
    if not _LOCK_SEMVER.fullmatch(str(pytorch.get("version", ""))):
        problems.append(f"pytorch.version must be X.Y.Z, got {pytorch.get('version')!r}")
    index = str(pytorch.get("index", "")).rstrip("/")
    if not index.endswith(f"/{cuda}"):
        problems.append(f"pytorch.index must end with /{cuda}, got {index!r}")
    for key in ("torchvision_version", "torchaudio_version"):
        value = str(pytorch.get(key, ""))
        if not re.fullmatch(rf"\d+\.\d+\.\d+\+{re.escape(cuda)}", value):
            problems.append(f"pytorch.{key} must be X.Y.Z+{cuda} (same CUDA build as torch), got {value!r}")
    driver = str(pytorch.get("minimum_driver_version", ""))
    if not re.fullmatch(r"\d+(\.\d+)*", driver):
        problems.append(f"pytorch.minimum_driver_version must be numeric, got {driver!r}")

    cuda_cfg = runtime.get("cuda_runtime", {}) or {}
    tag_match = _LOCK_CUDA_TAG.fullmatch(cuda)
    if tag_match:
        digits = cuda[2:]
        tag_major, tag_minor = digits[:2], digits[2:]
        runtime_version = str(cuda_cfg.get("runtime_version", ""))
        if not re.fullmatch(rf"{tag_major}\.{int(tag_minor)}\.\d+", runtime_version):
            problems.append(
                f"cuda_runtime.runtime_version must be a {tag_major}.{int(tag_minor)}.x release "
                f"(the CUDA library build PyTorch {cuda} depends on), got {runtime_version!r}"
            )
        cublas_version = str(cuda_cfg.get("cublas_version", ""))
        if not re.fullmatch(rf"{tag_major}\.\d+(\.\d+)+", cublas_version):
            problems.append(f"cuda_runtime.cublas_version must start with CUDA major {tag_major}, got {cublas_version!r}")

    director = runtime.get("director", {}) or {}
    for key in ("vllm_version", "vllm_torch_version"):
        if not _LOCK_SEMVER.fullmatch(str(director.get(key, ""))):
            problems.append(f"director.{key} must be X.Y.Z, got {director.get(key)!r}")
    if not _LOCK_CUDA_TAG.fullmatch(str(director.get("vllm_cuda", "")).strip().lower()):
        problems.append(f"director.vllm_cuda must be a cuNNN wheel tag, got {director.get('vllm_cuda')!r}")
    if not _LOCK_CUDA_TAG.fullmatch(str(director.get("vllm_wheel_build_cuda", "")).strip().lower()):
        problems.append("director.vllm_wheel_build_cuda must be a cuNNN tag")
    if str(director.get("vllm_install_mode", "")).strip().lower() != "stable_abi_no_deps":
        problems.append("director.vllm_install_mode must be stable_abi_no_deps (one clean install, no older torch)")
    pytorch_lock = runtime.get("pytorch", {}) or {}
    if (
        str(director.get("vllm_torch_version", "")) != str(pytorch_lock.get("version", ""))
        or str(director.get("vllm_cuda", "")).strip().lower() != str(pytorch_lock.get("cuda", "")).strip().lower()
    ):
        problems.append(
            "the Director must run the same torch build as ComfyUI: director.vllm_torch_version/vllm_cuda must equal "
            "pytorch.version/pytorch.cuda"
        )
    strategy = str(director.get("safetensors_load_strategy", "")).strip().lower()
    if strategy not in _LOCK_STRATEGIES:
        problems.append(
            f"director.safetensors_load_strategy must be one of {sorted(_LOCK_STRATEGIES)}, got {strategy!r}"
        )

    for name in ("transformers", "tokenizers", "psutil", "pyyaml", "gradio"):
        if not _LOCK_SEMVER.fullmatch(pins.get(name, "")):
            problems.append(f"requirements.txt must contain one exact {name}==X.Y.Z pin")
    model_paths_file = Path(root) / "configs" / "model_paths.yaml"
    model_paths = yaml.safe_load(model_paths_file.read_text(encoding="utf-8")) or {}
    runtime_paths = dict(model_paths.get("runtime_paths", {}) or {})
    env_dir = str(runtime_paths.get("director_vllm_env_dir", "")).strip()
    if pins.get("transformers") and pins.get("tokenizers") and _LOCK_SEMVER.fullmatch(str(director.get("vllm_version", ""))):
        expected_name = _lock_expected_director_env_name(runtime, pins)
        if Path(env_dir).name != expected_name:
            problems.append(
                f"model_paths.yaml runtime_paths.director_vllm_env_dir must be named {expected_name} (encodes vLLM/transformers/tokenizers "
                f"versions so a version change always creates a fresh environment), got {Path(env_dir).name!r}"
            )

    storyboard = runtime.get("storyboard", {}) or {}
    if str(storyboard.get("gradio_version", "")) != pins.get("gradio", ""):
        problems.append(
            f"storyboard.gradio_version={storyboard.get('gradio_version')!r} must equal "
            f"requirements.txt gradio=={pins.get('gradio')!r}"
        )
    if not _LOCK_SEMVER.fullmatch(str(storyboard.get("pillow_version", ""))):
        problems.append(f"storyboard.pillow_version must be X.Y.Z, got {storyboard.get('pillow_version')!r}")
    if "pillow" in pins and pins["pillow"] != str(storyboard.get("pillow_version", "")):
        problems.append("requirements.txt Pillow pin must equal storyboard.pillow_version (or be omitted)")

    comfy = runtime.get("comfyui", {}) or {}
    if not _LOCK_SEMVER.fullmatch(str(comfy.get("expected_version", ""))):
        problems.append(f"comfyui.expected_version must be X.Y.Z, got {comfy.get('expected_version')!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", str(comfy.get("revision", ""))):
        problems.append("comfyui.revision must be a full 40-character commit SHA")
    return problems


def _lock_manifest_literals(root: Path, runtime: dict | None = None) -> dict[str, str]:
    """Every version string owned by the manifests, mapped to where it is defined."""
    runtime = runtime if runtime is not None else _lock_load_runtime(root)
    pins = _lock_requirement_pins(root)
    pytorch = runtime.get("pytorch", {}) or {}
    director = runtime.get("director", {}) or {}
    storyboard = runtime.get("storyboard", {}) or {}
    found = {
        str(pytorch.get("version", "")): "pytorch.version",
        str(pytorch.get("cuda", "")): "pytorch.cuda",
        str(pytorch.get("torchvision_version", "")): "pytorch.torchvision_version",
        str(pytorch.get("torchaudio_version", "")): "pytorch.torchaudio_version",
        str(director.get("vllm_version", "")): "director.vllm_version",
        str(director.get("vllm_torch_version", "")): "director.vllm_torch_version",
        str(director.get("vllm_cuda", "")): "director.vllm_cuda",
        str(storyboard.get("gradio_version", "")): "storyboard.gradio_version",
        str(storyboard.get("pillow_version", "")): "storyboard.pillow_version",
    }
    for name in ("transformers", "tokenizers", "psutil", "pydantic", "python-dotenv"):
        if pins.get(name):
            found[pins[name]] = f"requirements.txt {name}"
    return {value: origin for value, origin in found.items() if value}


def _lock_check_no_repinned_versions(root: Path, runtime: dict | None = None) -> list[str]:
    """Fail when code repeats a manifest version instead of reading it."""
    root = Path(root)
    literals = _lock_manifest_literals(root, runtime)
    problems: list[str] = []
    for relative in _LOCK_DERIVED_SOURCES:
        path = root / relative
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in literals:
                problems.append(
                    f"{relative}:{node.lineno} hard-codes {node.value!r}; read {literals[node.value]} instead"
                )
        for match in re.finditer(r"torch\.version\.cuda == '\d+\.\d+'", source):
            line = source.count("\n", 0, match.start()) + 1
            problems.append(f"{relative}:{line} hard-codes a CUDA runtime version; derive it from the cu tag")
    return problems


def _lock_check_no_repinned_shas(root: Path, runtime: dict) -> list[str]:
    """Fail when code repeats a manifest-owned repository revision SHA."""
    root = Path(root)
    problems: list[str] = []
    h3_opt = dict(runtime.get("h3_optimization", {}) or {})
    if "revision" in h3_opt:
        problems.append(
            "runtime_versions.yaml h3_optimization.revision duplicates custom_nodes.yaml; "
            "custom_nodes.yaml owns repository revisions"
        )
    if "repository" in h3_opt:
        problems.append(
            "runtime_versions.yaml h3_optimization.repository duplicates custom_nodes.yaml; "
            "custom_nodes.yaml owns repository URLs"
        )
    manifest_path = root / "configs" / "custom_nodes.yaml"
    custom_manifest = (
        yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        if manifest_path.is_file()
        else {}
    )
    locked: dict[str, str] = {}
    comfy = dict(runtime.get("comfyui", {}) or {})
    if str(comfy.get("revision", "") or "").strip():
        locked[str(comfy["revision"]).strip()] = "runtime_versions.yaml comfyui.revision"
    sage = dict(runtime.get("sage_attention", {}) or {})
    if str(sage.get("revision", "") or "").strip():
        locked[str(sage["revision"]).strip()] = "runtime_versions.yaml sage_attention.revision"
    for group in (custom_manifest.get("custom_nodes", {}) or {}).values():
        for node in group or []:
            if not isinstance(node, dict):
                continue
            revision = str(node.get("revision", "") or "").strip()
            if revision:
                locked.setdefault(revision, f"custom_nodes.yaml {node.get('name')!r}")
    sources = tuple(dict.fromkeys((*_LOCK_DERIVED_SOURCES, "kaggle/verify_kaggle_layout.py")))
    for relative in sources:
        path = root / relative
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        for sha, origin in locked.items():
            if sha and sha in source:
                problems.append(
                    f"{relative} hard-codes hardware lock SHA {sha} owned by {origin}; "
                    "derive it from the manifest instead"
                )
    return problems


def _lock_require_consistent(root: Path, runtime: dict | None = None) -> None:
    resolved_runtime = runtime if runtime is not None else _lock_load_runtime(root)
    problems = (
        _lock_check_manifests(root, runtime)
        + _lock_check_no_repinned_versions(root, runtime)
        + _lock_check_no_repinned_shas(root, resolved_runtime)
    )
    if problems:
        raise RuntimeError("Runtime version lock is inconsistent:\n- " + "\n- ".join(problems))




def _validate_custom_node_contract(manifest: dict, model_inventory: dict) -> None:
    custom = dict(manifest.get("custom_nodes", {}) or {})
    required = list(custom.get("required", []) or [])
    supporting = list(custom.get("supporting", []) or [])
    nodes = required + supporting
    if not nodes:
        raise RuntimeError("custom_nodes.yaml contains no custom nodes.")

    policy = dict(manifest.get("policy", {}) or {})
    expected_policy = {
        "vendor_source_code": False,
        "clone_at_runtime": True,
        "third_party_models": False,
        "locked_project_model_inventory": True,
        "pin_revisions": True,
    }
    for key, expected in expected_policy.items():
        if policy.get(key) is not expected:
            raise RuntimeError(
                f"custom_nodes.yaml policy.{key} must be {expected!r}."
            )

    names = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise RuntimeError("custom_nodes.yaml node entries must be mappings.")
        name = str(node.get("name", "") or "").strip()
        repository = str(node.get("repository", "") or "").strip()
        revision = str(node.get("revision", "") or "").strip()
        if not name or not repository:
            raise RuntimeError("Every custom node requires name and repository.")
        if name in names:
            raise RuntimeError(f"Duplicate custom node declaration: {name}")
        names[name] = node
        if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise RuntimeError(
                f"Custom node {name!r} must use a full 40-character revision SHA."
            )
        deps = node.get("depends_on", []) or []
        if not isinstance(deps, list) or any(not str(value).strip() for value in deps):
            raise RuntimeError(f"Custom node {name!r} depends_on must be a list of names.")
        model_directory = str(node.get("model_directory", "") or "").strip()
        if model_directory:
            declared_dirs = {
                str(item.get("directory", "") or "").strip()
                for item in (model_inventory.get("models", {}) or {}).values()
                if isinstance(item, dict)
            }
            if model_directory not in declared_dirs:
                raise RuntimeError(
                    f"Custom node {name!r} references undeclared model directory {model_directory!r}."
                )

    indegree = {name: 0 for name in names}
    dependents = {name: [] for name in names}
    for name, node in names.items():
        for dependency in (str(value).strip() for value in node.get("depends_on", []) or []):
            if dependency not in names:
                raise RuntimeError(
                    f"Custom node {name!r} depends on unknown node {dependency!r}."
                )
            indegree[name] += 1
            dependents[dependency].append(name)
    ready = sorted(name for name, degree in indegree.items() if degree == 0)
    visited = []
    while ready:
        name = ready.pop(0)
        visited.append(name)
        for dependent in sorted(dependents[name]):
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
                ready.sort()
    if len(visited) != len(names):
        cyclic = sorted(name for name, degree in indegree.items() if degree > 0)
        raise RuntimeError(
            "Custom-node dependency cycle detected: " + ", ".join(cyclic)
        )


def _validate_control_plane_requirements() -> None:
    requirements_path = ROOT / "requirements.txt"
    requirements = {}
    for raw in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "==" not in line:
            continue
        name, version = [part.strip() for part in line.split("==", 1)]
        if name and version:
            requirements[name.lower().replace("_", "-")] = version.split(";", 1)[0].strip()

    # requirements.txt owns these versions; they only have to be exact pins here.
    # _lock_require_consistent() checks them against runtime_versions.yaml.
    for name in ("transformers", "tokenizers", "psutil", "pydantic", "python-dotenv"):
        if not _LOCK_SEMVER.fullmatch(requirements.get(name, "")):
            raise RuntimeError(f"requirements.txt must contain one exact {name}==X.Y.Z pin; got {requirements.get(name)!r}.")

    # The warm probe must enforce the same package pins as the cold install.
    bootstrap_source = (ROOT / "kaggle/bootstrap.py").read_text(encoding="utf-8")
    probe_start = bootstrap_source.index("def _probe_director_venv(")
    probe_end = bootstrap_source.index("def _register_sage_checkout(", probe_start)
    warm_probe = bootstrap_source[probe_start:probe_end]
    required = (
        '_exact_requirement_pin("transformers")',
        '_exact_requirement_pin("tokenizers")',
        "transformers.__version__",
        "tokenizers.__version__",
        "from transformers import Qwen3Config",
        "sys.version_info[:2] == (3, 12)",
        "torch.__version__",
        "torch.version.cuda ==",
        "from vllm.config.load import LoadConfig",
        "safetensors_load_strategy",
        "include-system-site-packages = true",
        "Path(torch.__file__).resolve().is_relative_to(Path(",
    )
    if any(item not in warm_probe for item in required):
        raise RuntimeError("Bootstrap warm vLLM reuse must verify Python 3.12, vLLM load API, Torch/CUDA, Transformers/tokenizers and Qwen3 imports.")

def _bootstrap_main_call_names(main: ast.FunctionDef) -> list[tuple[int, str]]:
    """Return recognized main() call targets in lexical source order.

    The production bootstrap wraps stage calls in _run_timed(...), so the
    validator must inspect wrapped calls instead of requiring bare
    install_*() expression statements.
    """
    recognized: list[tuple[int, str]] = []
    for node in ast.walk(main):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue

        if node.func.id in {"_run_timed", "_timed_call"} and len(node.args) >= 2:
            target = node.args[1]
            if isinstance(target, ast.Name):
                recognized.append((node.lineno, target.id))
            continue

        recognized.append((node.lineno, node.func.id))

    return sorted(recognized, key=lambda item: item[0])


def _validate_bootstrap_order() -> None:
    bootstrap_path = ROOT / "kaggle/bootstrap.py"
    tree = ast.parse(bootstrap_path.read_text(encoding="utf-8"), filename=str(bootstrap_path))
    main = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"),
        None,
    )
    if main is None:
        raise RuntimeError("kaggle/bootstrap.py main() is missing.")

    calls = _bootstrap_main_call_names(main)
    call_names = [name for _, name in calls]
    try:
        nodes_index = call_names.index("install_nodes")
        base_index = call_names.index("install_base_requirements")
        torch_indices = [i for i, name in enumerate(call_names) if name == "install_pytorch_runtime"]
        comfy_index = call_names.index("install_comfyui")
        director_index = call_names.index("install_director_runtime") if "install_director_runtime" in call_names else None
    except ValueError as exc:
        raise RuntimeError(
            "Bootstrap dependency/Torch install calls are missing. "
            "The validator recognizes both direct calls and _run_timed(...) wrappers."
        ) from exc

    # Torch is installed first (the Director venv and SageAttention both depend on it) and is re-verified after the
    # pip requirement installs, which can drift it; the re-verification is a no-op when the lock still holds.
    if len(torch_indices) < 2 or not torch_indices[0] < comfy_index < nodes_index < base_index < torch_indices[-1]:
        raise RuntimeError(
            "Bootstrap must install locked PyTorch first and re-verify it after the control-plane dependency install."
        )
    if director_index is not None and not torch_indices[0] < director_index < base_index:
        raise RuntimeError(
            "The Director vLLM install must start after PyTorch and overlap the ComfyUI/base requirement installs."
        )


def _validate_model_policy_contract(model_inventory: dict) -> None:
    policy = dict(model_inventory.get("policy", {}) or {})
    expected = {
        "exact_inventory": True,
        "allow_extra_production_models": False,
        "allow_q4_models": False,
        "allow_director_qwen": True,
        "allow_additional_qwen_models": False,
    }
    for key, value in expected.items():
        if policy.get(key) is not value:
            raise RuntimeError(
                f"model_paths.yaml policy.{key} must be {value!r}."
            )


def _validate_custom_node_ordering() -> None:
    from kaggle.bootstrap import _ordered_custom_nodes

    manifest = {
        "custom_nodes": {
            "required": [
                {"name": "consumer", "depends_on": ["provider"]},
                {"name": "independent", "depends_on": []},
            ],
            "supporting": [
                {"name": "provider", "depends_on": []},
            ],
        }
    }
    ordered = [item["name"] for item in _ordered_custom_nodes(manifest)]
    if ordered != ["independent", "provider", "consumer"]:
        raise RuntimeError(
            "Custom-node dependency ordering is not deterministic or dependency-safe."
        )

    cyclic = {
        "custom_nodes": {
            "required": [
                {"name": "a", "depends_on": ["b"]},
                {"name": "b", "depends_on": ["a"]},
            ]
        }
    }
    try:
        _ordered_custom_nodes(cyclic)
    except RuntimeError as exc:
        if "cycle" not in str(exc).lower():
            raise RuntimeError(
                "Custom-node cycle detection failed with the wrong error."
            ) from exc
    else:
        raise RuntimeError("Custom-node dependency cycles must fail closed.")


def _validate_runtime_configuration_contract(runtime: dict, model_paths: dict) -> None:
    comfy = dict(runtime.get("comfyui", {}) or {})
    director = dict(runtime.get("director", {}) or {})
    python = dict(runtime.get("python", {}) or {})
    cuda_runtime = dict(runtime.get("cuda_runtime", {}) or {})
    h3_optimization = dict(runtime.get("h3_optimization", {}) or {})
    retired_config = {
        "comfyui.h3_t4_value_clone_workaround": "h3_t4_value_clone_workaround" in comfy,
        "cuda_runtime.runtime_package": "runtime_package" in cuda_runtime,
        "cuda_runtime.cublas_package": "cublas_package" in cuda_runtime,
        "h3_optimization.sparse_attention": "sparse_attention" in h3_optimization,
        "h3_optimization.revision": "revision" in h3_optimization,
        "h3_optimization.repository": "repository" in h3_optimization,
    }
    active_retired = [name for name, present in retired_config.items() if present]
    if active_retired:
        raise RuntimeError(
            "Runtime manifest contains retired, unconsumed configuration fields: "
            + ", ".join(active_retired)
        )
    if comfy.get("h3_vae_decoder_dtype_patch") is not True:
        raise RuntimeError("The H3 VAE dtype guard must remain enabled.")
    # Versions live ONLY in runtime_versions.yaml + requirements.txt. Check that those agree with each
    # other (torch/torchvision/torchaudio CUDA build, index URL, gradio, Pillow, env-dir name, loader
    # strategy) and that no source file re-pins them, instead of repeating literals in this validator.
    _lock_require_consistent(ROOT, runtime)
    if str(python.get("kaggle", "")) != "3.12":
        raise RuntimeError("Kaggle runtime Python must be 3.12.")
    if director.get("tensor_parallel_size") != 2 or director.get("gpu_memory_utilization") != 0.82 or director.get("max_num_seqs") != 1:
        raise RuntimeError("Director TP=2, GPU memory=0.82 (torch 2.15/cu132 start-up overhead), max_num_seqs=1 must be preserved.")
    if director.get("context") != 10240:
        raise RuntimeError("Local Qwen context ceiling must be preserved.")
    conversion = dict(director.get("conversion", {}) or {})
    overview_cap = int(conversion.get("overview_max_completion", 0) or 0)
    shot_batch_cap = int(conversion.get("shot_batch_max_completion", 0) or 0)
    if not (1200 <= overview_cap < int(director["context"])):
        raise RuntimeError("Director overview completion cap must be a bounded positive value below the model context.")
    if not (1200 <= shot_batch_cap < int(director["context"])):
        raise RuntimeError("Director four-scene shot-batch completion cap must be a bounded positive value below the model context.")
    if int((runtime.get("groq", {}).get("conversion", {}) or {}).get("max_completion_tokens", 0) or 0) < shot_batch_cap:
        raise RuntimeError("Groq fallback conversion cap must be at least the configured shot-batch cap.")
    # Filesystem paths are centralized in model_paths.yaml.
    # The version/runtime manifest must not grow a second path inventory.
    sage = dict(runtime.get("sage_attention", {}) or {})
    path_fields = {
        "director.vllm_env_dir": "vllm_env_dir" in director,
        "director.vllm_cache_root": "vllm_cache_root" in director,
        "director.vllm_log_path": "vllm_log_path" in director,
        "director.vllm_lease_path": "vllm_lease_path" in director,
        "sage_attention.wheel_dir": "wheel_dir" in sage,
        "sage_attention.directory": "directory" in sage,
    }
    duplicated = [name for name, present in path_fields.items() if present]
    if duplicated:
        raise RuntimeError(
            "Filesystem paths must be owned by model_paths.yaml, not runtime_versions.yaml: "
            + ", ".join(duplicated)
        )

    dataset_roots = dict(model_paths.get("dataset_roots", {}) or {})
    kaggle_input = str(dataset_roots.get("kaggle_input", "") or "").strip()
    if not kaggle_input or not Path(kaggle_input).is_absolute():
        raise RuntimeError("model_paths.yaml dataset_roots.kaggle_input must be an absolute path.")
    runtime_paths = dict(model_paths.get("runtime_paths", {}) or {})
    sage_install = str(runtime_paths.get("sageattention_install_dir", "") or "").strip()
    sage_install_path = Path(sage_install)
    if not sage_install or sage_install_path.is_absolute() or sage_install_path.as_posix() != "ComfyUI/custom_nodes/SageAttention-T4":
        raise RuntimeError("model_paths.yaml runtime_paths.sageattention_install_dir must be ComfyUI/custom_nodes/SageAttention-T4.")
    comfyui_directory = str(runtime_paths.get("comfyui_directory", "") or "").strip()
    if not comfyui_directory or Path(comfyui_directory).is_absolute() or Path(comfyui_directory).as_posix() != "ComfyUI":
        raise RuntimeError("model_paths.yaml runtime_paths.comfyui_directory must be the repository-relative ComfyUI directory.")
    env_dir = str(runtime_paths.get("director_vllm_env_dir", "") or "").strip()
    if not env_dir or not Path(env_dir).is_absolute():
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir must be absolute.")
    if Path(env_dir).resolve().is_relative_to(ROOT.resolve()):
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir must remain outside the repository.")
    expected_repository_runtime_files = {
        "director_vllm_cache_root": "vllm_cache",
        "director_vllm_log_path": "qwen3_vllm_server.log",
    }
    for key, expected in expected_repository_runtime_files.items():
        configured_path = str(runtime_paths.get(key, "") or "").strip()
        configured = Path(configured_path).expanduser() if configured_path else Path()
        resolved = (ROOT / configured).resolve() if configured_path else ROOT
        if (
            configured_path != expected or configured.is_absolute()
            or not resolved.is_relative_to(ROOT.resolve())
            or resolved.parent != ROOT.resolve()
        ):
            raise RuntimeError(
                f"model_paths.yaml runtime_paths.{key} must be the repository-root path {expected!r}."
            )
    for key, expected in {
        "director_vllm_lease_path": "/kaggle/working/qwen_vllm_owner.json",
        "director_vllm_startup_lock_path": "/kaggle/working/qwen_vllm_startup.lock",
    }.items():
        configured_path = str(runtime_paths.get(key, "") or "").strip()
        configured = Path(configured_path).expanduser() if configured_path else Path()
        if (
            configured_path != expected or not configured.is_absolute()
            or configured.resolve().is_relative_to(ROOT.resolve())
        ):
            raise RuntimeError(
                f"model_paths.yaml runtime_paths.{key} must be the session-shared path {expected!r}."
            )
    production = dict(runtime.get("production", {}) or {})
    groq_story = dict(runtime.get("groq", {}) or {}).get("story_generation", {}) or {}
    if production.get("scene_count") != 12 or production.get("shots_per_scene") != 3:
        raise RuntimeError("12 scenes x 3 shots production topology must be preserved.")
    if int(groq_story.get("minimum_words", 0) or 0) < 1400:
        raise RuntimeError("Groq story generation must keep the 1,400-word minimum.")
    if runtime.get("generation", {}).get("frames_per_shot") != 124:
        raise RuntimeError("The 124-frame H3 baseline must be preserved.")


def _validate_director_runtime_source(runtime: dict) -> None:
    path = ROOT / "planner/qwen_director_runtime.py"
    source = path.read_text(encoding="utf-8")
    for marker in (
        "DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY",
        "--safetensors-load-strategy",
        "DIRECTOR_VLLM_VERSION",
        '"/version"',
        "def _resolve_safetensors_strategy(",
        "def available(self) -> bool:",
        "apply_chat_template(",
    ):
        if marker not in source:
            raise RuntimeError(f"Director runtime source is missing required vLLM Director contract: {marker}")
    for forbidden in ("_stage_to_local_scratch", "_parallel_copy_file", "prestage_director_checkpoints", "/tmp/staged_models"):
        if forbidden in source:
            raise RuntimeError(f"Stale pre-refactor staging code remains in the Director runtime: {forbidden}")
    if "DIRECTOR_MODEL_PATH" not in source or "resolve_launch_path(" not in source:
        raise RuntimeError("Director runtime must resolve its launch path from the model_paths.yaml path via resolve_launch_path.")
    stage_cfg = dict(runtime.get("director", {}).get("local_stage", {}) or {})
    if not stage_cfg.get("root") or int(stage_cfg.get("threads", 0) or 0) < 1:
        raise RuntimeError("director.local_stage requires root and threads >= 1.")
    if str(stage_cfg.get("root", "")).startswith("/kaggle/working"):
        raise RuntimeError("director.local_stage.root must not be under /kaggle/working.")
    if '"weight_shards_identity"' not in source:
        raise RuntimeError("Large immutable Kaggle weight shards must not be fully re-hashed for request-cache identity.")


def _validate_single_pass_story_writer(runtime: dict) -> None:
    """Lock the requested 1,400-word, 12-scene single-author-call contract.

    The legacy Architect/Author stack is archived. Story generation is one Groq
    request; local Qwen may only interpret an existing story into production JSON.
    """
    director = dict(runtime.get("director", {}) or {})
    production = dict(runtime.get("production", {}) or {})
    groq_story = dict(runtime.get("groq", {}) or {}).get("story_generation", {}) or {}
    if int(groq_story.get("minimum_words", 0) or 0) < 1400:
        raise RuntimeError("Groq story generation must enforce the 1,400-word minimum.")
    if int(production.get("scene_count", 0) or 0) != 12 or int(production.get("shots_per_scene", 0) or 0) != 3:
        raise RuntimeError("Production topology must remain exactly 12 scenes x 3 shots.")
    if any(key in director for key in ("story_contract", "story_sampling", "story_architecture")):
        raise RuntimeError("Legacy Architect/Author story configuration must not remain under director.")
    schema_path = ROOT / "planner/production_schema.py"
    director_path = ROOT / "planner/story_director.py"
    groq_path = ROOT / "planner/groq_provider.py"
    for path in (schema_path, director_path, groq_path):
        if not path.is_file():
            raise RuntimeError(f"Simplified story mode module is missing: {path.name}")
    director_source = director_path.read_text(encoding="utf-8")
    for forbidden in ("def critique(", "def repair(", "semantic_audit("):
        if forbidden in director_source:
            raise RuntimeError("Story conversion must not contain a critic/repair/audit loop.")
    print("PASS story contract: 1,400-word floor, 12x3 topology, single story request, no critic/repair")


def _validate_bootstrap_upgrade_source() -> None:
    path = ROOT / "kaggle/bootstrap.py"
    source = path.read_text(encoding="utf-8")
    for forbidden in (
        "condition_proj(text_states.to(torch.float32))",
        "low_precision_attention=False",
        "# H3-T4-WORKAROUND: removed redundant V clone for SM75",
        "MINIMAX_H3_PROJECT_T4_MEMORY_COMPAT_V3",
    ):
        if forbidden in source:
            raise RuntimeError(f"Bootstrap contains obsolete H3 compatibility logic: {forbidden}")
    if "import re\n" not in source:
        raise RuntimeError("Bootstrap uses regular expressions and must import re explicitly.")
    if "def _validate_h3_vae_decoder_source" not in source:
        raise RuntimeError("Bootstrap is missing the AST-level H3 VAE decoder postcondition.")
    # One clean Director install: project torch first, vLLM with --no-deps, its other requirements under constraints.
    # The old two-install route (vLLM with an older torch backend, then a torch swap) must not come back.
    # The pip package nvidia-cuda-nvcc has no nvcc driver at the assumed path; the real compiler is NVIDIA's apt cuda-nvcc-<MM>.
    if "nvidia-cuda-nvcc" in source or "cuda_nvcc/bin" in source:
        raise RuntimeError("Bootstrap must not use the nvidia-cuda-nvcc pip wheel as the CUDA compiler.")
    if "--torch-backend" in source:
        raise RuntimeError("Bootstrap must not install an older torch backend for vLLM and swap it afterwards.")
    for marker in (
        "stable_abi_no_deps",
        "_read_installed_vllm_requirements",
        '"--constraints"',
        '"--no-deps"',
        "--index-strategy",
        "--override",
        "vLLM Stable ABI compiled CUDA op: PASS",
        "--system-site-packages",
        "include-system-site-packages = true",
        "Path(torch.__file__).resolve().is_relative_to(Path(",
        "_sage_attention_probe(runtime, install_dir)",
        "_apply_sage_sm75_source_corrections",
        "_patch_sage_cxx_standard",
        "_sage_build_artifacts_match(runtime, install_dir)",
        "def install_locked_cuda_toolkit(runtime: dict)",
        "install_locked_cuda_toolkit, runtime",
        "pip",
        "vllm=={vllm_version}",
        "from vllm.config.load import LoadConfig",
        "safetensors_load_strategy",
        "_locked_custom_node_revision(\"H3-Optimizations\")",
        "memory_usage_factor = 0.17",
        "supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]",
        "# H3-T4-VAE-DTYPE: decoder input matches decoder parameters",
        '"self._embed_and_pack(" not in inspect.getsource(MiniMaxH3Model._forward)',
        "from sageattention import _qattn_sm75 as _sage_sm75",
        "from sageattention import core as _sage_core",
        'getattr(_sage_core, "SM75_ENABLED", False)',
        'getattr(_sage_core, "FUSED_ENABLED", False)',
        "qk_int8_sv_f16_accum_f32_attn_sm75",
        "per_warp_int8_cuda",
    ):
        if marker not in source:
            raise RuntimeError(f"Bootstrap is missing required runtime upgrade contract: {marker}")

    for marker in (
        "_apply_sage_sm75_source_corrections",
        "_patch_sage_cxx_standard",
        "H3-T4-SM75-KERNEL-FIX",
        "H3-T4-SM75-PV-FRAGMENT-FIX",
        "CUDA_VISIBLE_DEVICES",
        "MAX_JOBS",
        "TORCH_CUDA_ARCH_LIST",
        "_sage_build_stamp_path",
        "_sage_install_is_reusable",
    ):
        if marker not in source:
            raise RuntimeError(f"Inline SageAttention source-build contract is missing: {marker}")
    if "_locate_sage_wheel" in source or "sageattention_sm75_wheel" in source:
        raise RuntimeError("Bootstrap must compile and install SageAttention from its pinned source; no wheel dataset is required.")


def _validate_bootstrap_restore_after_gpu_toggle() -> None:
    """A GPU toggle resets the image but keeps /kaggle/working: a valid Sage checkout must be re-registered, not rebuilt."""
    import importlib.util
    import subprocess
    import tempfile

    spec = importlib.util.spec_from_file_location("h3_bootstrap_under_test", ROOT / "kaggle/bootstrap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        checkout = tmp_path / "SageAttention-T4"
        (checkout / "sageattention").mkdir(parents=True)
        (checkout / "sageattention" / "__init__.py").write_text('__version__ = "9.9"\n', encoding="utf-8")
        site_dir = tmp_path / "site"
        site_dir.mkdir()
        pth = module._register_sage_checkout(checkout, site_dir)
        if pth is None or not pth.is_file():
            raise RuntimeError("Sage checkout registration did not create a .pth file.")
        probe = subprocess.run(
            [sys.executable, "-I", "-c", f"import site; site.addsitedir({str(site_dir)!r}); import sageattention; print(sageattention.__version__)"],
            capture_output=True, text=True, check=False,
        )
        if probe.returncode != 0 or probe.stdout.strip() != "9.9":
            raise RuntimeError(f"A registered Sage checkout must import without rebuilding: {probe.stderr[-300:]}")
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        if module._register_sage_checkout(checkout, blocker) is not None:
            raise RuntimeError("Registration must report failure instead of raising when site-packages is unwritable.")


def _validate_kaggle_layout_planner_contract() -> None:
    """Run the Kaggle layout planner verifier so it cannot drift from source."""
    from kaggle.verify_kaggle_layout import verify_planner

    verify_planner()


def main() -> int:
    runtime_path = ROOT / "configs" / "runtime_versions.yaml"
    manifest_path = ROOT / "configs" / "custom_nodes.yaml"
    model_path = ROOT / "configs" / "model_paths.yaml"

    for path in (runtime_path, manifest_path, model_path):
        if not path.is_file():
            raise RuntimeError(f"Missing manifest: {path}")
        yaml.safe_load(path.read_text(encoding="utf-8"))

    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    model_inventory = yaml.safe_load(model_path.read_text(encoding="utf-8"))
    _validate_custom_node_contract(manifest, model_inventory)
    _validate_model_policy_contract(model_inventory)
    _validate_custom_node_ordering()
    _validate_control_plane_requirements()
    _validate_bootstrap_order()
    _validate_runtime_configuration_contract(runtime, model_inventory)
    _validate_single_pass_story_writer(runtime)
    _validate_director_runtime_source(runtime)
    _validate_bootstrap_upgrade_source()
    _validate_bootstrap_restore_after_gpu_toggle()
    _validate_kaggle_layout_planner_contract()
    director = dict(runtime.get("director", {}) or {})
    model_paths = yaml.safe_load((ROOT / "configs" / "model_paths.yaml").read_text(encoding="utf-8"))
    director_model = dict(model_paths.get("director_model", {}) or {})
    if str(director_model.get("runtime", "") or "").strip().lower() != "vllm":
        raise RuntimeError("model_paths.yaml director_model.runtime must be vllm.")
    if not str(director_model.get("path", "") or "").strip():
        raise RuntimeError("model_paths.yaml director_model.path is required.")
    configured_model_path = Path(str(director_model.get("path", "") or "").strip()).expanduser()
    if not configured_model_path.is_absolute():
        raise RuntimeError("model_paths.yaml director_model.path must be one explicit absolute path.")
    if "dataset" in director_model:
        raise RuntimeError("Director dataset owner/slug must not duplicate model_paths.yaml director_model.path.")

    # The Director checkpoint path must be consumed exactly as authored in the inventory.
    # Prevent path overrides and recursive/direct-mount fallback logic from returning.
    director_path_sources = (
        ROOT / ".env.example",
        ROOT / "planner/config.py",
        ROOT / "planner/qwen_director_runtime.py",
        ROOT / "kaggle/bootstrap.py",
        ROOT / "kaggle/preflight_h3.py",
        ROOT / "kaggle/verify_live_runtime.py",
        ROOT / "scripts/validate_project.py",
        ROOT / "scripts/validate_story_modes.py",
    )
    for source_path in director_path_sources:
        source = source_path.read_text(encoding="utf-8")
        if "H3_DIRECTOR_MODEL_PATH" in source:
            raise RuntimeError(f"{source_path.relative_to(ROOT)} must not override the Director path from model_paths.yaml.")

    # Guard the exact resolver functions against recursive discovery. Other parts of
    # bootstrap may still scan for unrelated runtime assets, so inspect function ASTs.
    resolver_functions = (
        (ROOT / "planner/qwen_director_runtime.py", "_find_model"),
        (ROOT / "kaggle/bootstrap.py", "_resolve_director_checkpoint"),
        (ROOT / "kaggle/preflight_h3.py", "find_director_model"),
    )
    for source_path, function_name in resolver_functions:
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        function_nodes = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name
        ]
        if len(function_nodes) != 1:
            raise RuntimeError(f"Expected one {function_name}() in {source_path.relative_to(ROOT)}.")
        has_recursive_search = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"glob", "rglob"}
            for node in ast.walk(function_nodes[0])
        )
        if has_recursive_search:
            raise RuntimeError(
                f"{source_path.relative_to(ROOT)}:{function_name}() must validate only the configured Director path; fallback search is forbidden."
            )
    if any(key in director for key in ("model_path", "backend", "format")):
        raise RuntimeError("runtime_versions.yaml must not duplicate model asset path/backend/format metadata.")
    if not str(director.get("vllm_version", "") or "").strip():
        raise RuntimeError("Director vllm_version is required in runtime_versions.yaml.")
    if int(director.get("tensor_parallel_size", 0) or 0) <= 0:
        raise RuntimeError("Director tensor_parallel_size must be positive in runtime_versions.yaml.")
    runtime_paths = dict(model_inventory.get("runtime_paths", {}) or {})
    if not str(runtime_paths.get("director_vllm_env_dir", "") or "").strip():
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir is required.")
    if not str(director.get("generation_config", "") or "").strip():
        raise RuntimeError("Director generation_config is required in runtime_versions.yaml.")
    comfy = runtime.get("comfyui", {})
    required = ("repository", "revision", "expected_version")
    missing = [key for key in required if not str(comfy.get(key, "") or "").strip()]
    if missing:
        raise RuntimeError("Missing ComfyUI runtime fields: " + ", ".join(missing))

    workflows = [
        ROOT / "workflows/generation/H3_Ref2VA_Production.json",
        ROOT / "workflows/generation/H3_Turbo_Ref2VA_Production.json",
        ROOT / "workflows/postprocess/H3_Ref2VA_UltimateUpscale_Production.json",
    ]
    for workflow in workflows:
        data = json.loads(workflow.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data.get("nodes"):
            raise RuntimeError(f"Invalid workflow root: {workflow}")

    qwen_runtime_path = ROOT / "planner/qwen_director_runtime.py"
    qwen_runtime_source = qwen_runtime_path.read_text(encoding="utf-8")

    bootstrap_path = ROOT / "kaggle/bootstrap.py"
    bootstrap_source = bootstrap_path.read_text(encoding="utf-8")
    bootstrap_tree = ast.parse(bootstrap_source, filename=str(bootstrap_path))
    for forbidden in ("--disable-log-requests", "--no-enable-log-requests"):
        if forbidden in qwen_runtime_source:
            raise RuntimeError(f"Pinned vLLM runtime must not pass obsolete flag {forbidden}.")
    bootstrap_defs = {
        node.name
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for required_function in ("install_comfyui", "verify_runtime_files"):
        if required_function not in bootstrap_defs:
            raise RuntimeError(
                f"bootstrap contract missing function definition: {required_function}"
            )
    for required_token in ("git", "checkout"):
        if required_token not in bootstrap_source:
            raise RuntimeError(f"bootstrap contract missing: {required_token}")

    print("Runtime install contract PASSED.")
    print(f"ComfyUI lock: {comfy['revision']} ({comfy['expected_version']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
