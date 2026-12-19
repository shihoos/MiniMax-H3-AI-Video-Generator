from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from planner.text_ops import (
    cuda_tag_digits, is_hex_string, read_numeric_version, read_semver,
)

# ---------------------------------------------------------------------------
# Version consistency: configs/runtime_versions.yaml + requirements.txt own every
# version. Code derives from them; these checks never repeat a version literal.
# ---------------------------------------------------------------------------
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


def _lock_cuda_runtime_from_tag(tag: str) -> str:
    digits = cuda_tag_digits(tag)
    if digits is None or len(digits) != 3:
        raise RuntimeError(f"CUDA wheel tag must look like cu132, got {tag!r}.")
    return f"{digits[:2]}.{digits[2]}"


def _semver_with_cuda(value: str, cuda: str) -> bool:
    text = str(value)
    if "+" not in text:
        return False
    base, suffix = text.rsplit("+", 1)
    return suffix == cuda and read_semver(base)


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
    if cuda_tag_digits(cuda) is None:
        problems.append(f"pytorch.cuda must be a cuNNN wheel tag, got {cuda!r}")
    if not read_semver(pytorch.get("version", "")):
        problems.append(f"pytorch.version must be X.Y.Z, got {pytorch.get('version')!r}")
    index = str(pytorch.get("index", "")).rstrip("/")
    if not index.endswith(f"/{cuda}"):
        problems.append(f"pytorch.index must end with /{cuda}, got {index!r}")
    for key in ("torchvision_version", "torchaudio_version"):
        value = str(pytorch.get(key, ""))
        if not _semver_with_cuda(value, cuda):
            problems.append(f"pytorch.{key} must be X.Y.Z+{cuda} (same CUDA build as torch), got {value!r}")
    driver = str(pytorch.get("minimum_driver_version", ""))
    if not read_numeric_version(driver):
        problems.append(f"pytorch.minimum_driver_version must be numeric, got {driver!r}")

    cuda_cfg = runtime.get("cuda_runtime", {}) or {}
    digits = cuda_tag_digits(cuda)
    if digits is not None and len(digits) == 3:
        tag_major, tag_minor = digits[:2], digits[2:]
        runtime_version = str(cuda_cfg.get("runtime_version", ""))
        runtime_parts = runtime_version.split(".")
        if not (
            len(runtime_parts) == 3
            and runtime_parts[0] == tag_major
            and runtime_parts[1].isdigit()
            and int(runtime_parts[1]) == int(tag_minor)
            and runtime_parts[2].isdigit()
        ):
            problems.append(
                f"cuda_runtime.runtime_version must be a {tag_major}.{int(tag_minor)}.x release "
                f"(the CUDA library build PyTorch {cuda} depends on), got {runtime_version!r}"
            )
        cublas_version = str(cuda_cfg.get("cublas_version", ""))
        cublas_parts = cublas_version.split(".")
        if not (
            len(cublas_parts) >= 3
            and cublas_parts[0] == tag_major
            and all(part.isdigit() and part for part in cublas_parts[1:])
        ):
            problems.append(f"cuda_runtime.cublas_version must start with CUDA major {tag_major}, got {cublas_version!r}")

    director = runtime.get("director", {}) or {}
    for key in ("vllm_version", "vllm_torch_version"):
        if not read_semver(director.get(key, "")):
            problems.append(f"director.{key} must be X.Y.Z, got {director.get(key)!r}")
    if cuda_tag_digits(str(director.get("vllm_cuda", "")).strip().lower()) is None:
        problems.append(f"director.vllm_cuda must be a cuNNN wheel tag, got {director.get('vllm_cuda')!r}")
    if cuda_tag_digits(str(director.get("vllm_wheel_build_cuda", "")).strip().lower()) is None:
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
        if not read_semver(pins.get(name, "")):
            problems.append(f"requirements.txt must contain one exact {name}==X.Y.Z pin")
    env_dir = str(director.get("vllm_env_dir", "")).strip()
    if pins.get("transformers") and pins.get("tokenizers") and read_semver(director.get("vllm_version", "")):
        expected_name = _lock_expected_director_env_name(runtime, pins)
        if Path(env_dir).name != expected_name:
            problems.append(
                f"director.vllm_env_dir must be named {expected_name} (encodes vLLM/transformers/tokenizers "
                f"versions so a version change always creates a fresh environment), got {Path(env_dir).name!r}"
            )

    storyboard = runtime.get("storyboard", {}) or {}
    if str(storyboard.get("gradio_version", "")) != pins.get("gradio", ""):
        problems.append(
            f"storyboard.gradio_version={storyboard.get('gradio_version')!r} must equal "
            f"requirements.txt gradio=={pins.get('gradio')!r}"
        )
    if not read_semver(storyboard.get("pillow_version", "")):
        problems.append(f"storyboard.pillow_version must be X.Y.Z, got {storyboard.get('pillow_version')!r}")
    if "pillow" in pins and pins["pillow"] != str(storyboard.get("pillow_version", "")):
        problems.append("requirements.txt Pillow pin must equal storyboard.pillow_version (or be omitted)")

    comfy = runtime.get("comfyui", {}) or {}
    if not read_semver(comfy.get("expected_version", "")):
        problems.append(f"comfyui.expected_version must be X.Y.Z, got {comfy.get('expected_version')!r}")
    if not is_hex_string(comfy.get("revision", ""), 40):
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
    for name in ("transformers", "tokenizers", "psutil"):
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
        needle = "torch.version.cuda == '"
        for line_number, line in enumerate(source.splitlines(), 1):
            search_from = 0
            while True:
                position = line.find(needle, search_from)
                if position < 0:
                    break
                rest = line[position + len(needle):]
                digits = ""
                dots = 0
                for char in rest:
                    if char.isdigit():
                        digits += char
                    elif char == "." and digits and not digits.endswith("."):
                        digits += char
                        dots += 1
                    else:
                        break
                if dots == 1 and digits.endswith("'") is False and rest[len(digits):len(digits) + 1] == "'":
                    problems.append(
                        f"{relative}:{line_number} hard-codes a CUDA runtime version; derive it from the cu tag"
                    )
                    break
                search_from = position + 1
    return problems


def _lock_require_consistent(root: Path, runtime: dict | None = None) -> None:
    problems = _lock_check_manifests(root, runtime) + _lock_check_no_repinned_versions(root, runtime)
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
        if not is_hex_string(revision, 40, allow_upper=True):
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
    for name in ("transformers", "tokenizers", "psutil"):
        if not read_semver(requirements.get(name, "")):
            raise RuntimeError(f"requirements.txt must contain one exact {name}==X.Y.Z pin; got {requirements.get(name)!r}.")

    # The warm probe must enforce the same package pins as the cold install.
    bootstrap_source = (ROOT / "kaggle/bootstrap.py").read_text(encoding="utf-8")
    probe_start = bootstrap_source.index("def _probe_director_venv(")
    probe_end = bootstrap_source.index("def _sage_build_stamp_path(", probe_start)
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
        torch_index = call_names.index("install_pytorch_runtime")
    except ValueError as exc:
        raise RuntimeError(
            "Bootstrap dependency/Torch install calls are missing. "
            "The validator recognizes both direct calls and _run_timed(...) wrappers."
        ) from exc

    if not nodes_index < base_index < torch_index:
        raise RuntimeError(
            "Bootstrap must run the final control-plane dependency install after custom nodes and before locked PyTorch."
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
                f"model_inventory.yaml policy.{key} must be {value!r}."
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


def _validate_runtime_configuration_contract(runtime: dict) -> None:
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
    if director.get("speculative_method") != "eagle3" or director.get("speculative_tokens") != 2:
        raise RuntimeError("Director EAGLE-3 speculative settings must be preserved.")
    if director.get("context") != 10240 or director.get("story_max_tokens") != 6500:
        raise RuntimeError("Director context/story global ceilings must be preserved.")
    story = dict(director.get("story_contract", {}) or {})
    writing = dict(director.get("story_sampling", {}).get("writing", {}) or {})
    if story.get("minimum_words", 0) < 1400 or story.get("accept_min_words") != story.get("minimum_words"):
        raise RuntimeError("The 1,400+ word single-pass story contract must be preserved.")
    if writing.get("max_tokens") != 3000:
        raise RuntimeError("Director story Writer token ceiling must remain 3,000.")
    if story.get("scene_count") != 12 or story.get("shots_per_scene") != 3:
        raise RuntimeError("12 scenes x 3 shots story topology must be preserved.")
    if runtime.get("generation", {}).get("frames_per_shot") != 141:
        raise RuntimeError("Current 141-frame shot topology must be preserved; do not revert to 124.")


def _validate_director_runtime_source() -> None:
    path = ROOT / "planner/qwen_director_runtime.py"
    source = path.read_text(encoding="utf-8")
    for marker in (
        "DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY",
        "--safetensors-load-strategy",
        "DIRECTOR_VLLM_VERSION",
        '"/version"',
        "def _stage_to_local_scratch(",
        "def _parallel_copy_file(",
        "def _resolve_safetensors_strategy(",
        "def prestage_director_checkpoints(",
        "def prewarm_director_server(",
        "apply_chat_template(",
    ):
        if marker not in source:
            raise RuntimeError(f"Director runtime source is missing required vLLM Director contract: {marker}")
    # Staging is the fast path: /kaggle/input is GCSFUSE and direct loading took 6+ minutes per shard.
    if 'os.getenv("H3_DIRECTOR_STAGE_LOCAL", "auto")' not in source:
        raise RuntimeError("Model staging must default to auto (H3_DIRECTOR_STAGE_LOCAL=0 forces direct loading).")


def _validate_single_pass_story_writer(runtime: dict) -> None:
    """Lock the requested 1,400-word, 12-scene, one-author-call contract."""
    director = dict(runtime.get("director", {}) or {})
    contract = dict(director.get("story_contract", {}) or {})
    sampling = dict(director.get("story_sampling", {}) or {})
    writing = dict(sampling.get("writing", {}) or {})
    architecture = dict(director.get("story_architecture", {}) or {})
    if int(director.get("story_max_tokens", 0) or 0) != 6500:
        raise RuntimeError("Global Director story ceiling must remain 6,500 tokens.")
    if int(architecture.get("max_tokens", 0) or 0) != 5400:
        raise RuntimeError("Story Architect ceiling must remain 5,400 tokens.")
    if int(writing.get("max_tokens", 0) or 0) != 3000:
        raise RuntimeError("Single-pass Story Author ceiling must be 3,000 tokens.")
    if int(contract.get("minimum_words", 0) or 0) < 1400 or int(contract.get("accept_min_words", 0) or 0) != int(contract.get("minimum_words", 0) or 0):
        raise RuntimeError("Story acceptance must enforce the 1,400-word minimum with no lower secondary floor.")
    if int(contract.get("scene_count", 0) or 0) != 12 or int(contract.get("shots_per_scene", 0) or 0) != 3:
        raise RuntimeError("Story topology must remain exactly 12 scenes x 3 shots.")
    if int(contract.get("target_words", 0) or 0) != int(contract.get("scene_count", 0) or 0) * int(contract.get("words_per_scene", 0) or 0):
        raise RuntimeError("Story target must equal scene count multiplied by per-scene guidance.")
    if int(contract.get("author_revision_retries", 0) or 0) != 0:
        raise RuntimeError("Author prose revision retries must remain 0 (single story-writing call).")

    director_paths = sorted((ROOT / "planner").glob("qwen_director*.py"))
    trees = []
    for path in director_paths:
        source = path.read_text(encoding="utf-8")
        trees.append(ast.parse(source, filename=str(path)))

    def _method(name: str):
        for tree in trees:
            found = next(
                (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name),
                None,
            )
            if found is not None:
                return found
        return None

    author = _method("_generate_story_once_impl")
    part = _method("_author_write_part")
    if author is None or part is None:
        raise RuntimeError("Story author methods are missing.")

    def _attr_calls(node, names):
        return [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in names]

    if len(_attr_calls(part, {"_chat_text"})) != 1 or _attr_calls(author, {"_chat_text"}):
        raise RuntimeError("Only _author_write_part may issue the Author model request, exactly once.")
    if len(_attr_calls(author, {"_author_write_part"})) != 1:
        raise RuntimeError("The Story Author draft must make exactly one model request.")
    # No model request may sit inside a loop (that would be a hidden retry or repair).
    model_request_names = {"_chat_text", "_chat_json", "_post_chat", "_generate_story_once", "_author_write_part"}
    for fn in (author, part):
        for loop in (n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))):
            if _attr_calls(loop, model_request_names):
                raise RuntimeError("Story author must not loop to retry or repair a model request.")

    runtime_path = ROOT / "planner/qwen_director_runtime.py"
    runtime_source = runtime_path.read_text(encoding="utf-8")
    runtime_tree = ast.parse(runtime_source, filename=str(runtime_path))
    post = next((node for node in ast.walk(runtime_tree) if isinstance(node, ast.FunctionDef) and node.name == "_post_chat"), None)
    if post is None:
        raise RuntimeError("Qwen runtime _post_chat method is missing.")
    requests = [
        node for node in ast.walk(post)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "post"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "_vllm_session"
    ]
    if len(requests) != 1:
        raise RuntimeError(f"One model completion must issue exactly one HTTP POST; found {len(requests)}.")
    if "sampling_extra_fallback" in runtime_source:
        raise RuntimeError("Qwen runtime still retries with weakened sampling parameters.")
    print("PASS story author contract: 1,400-word floor, 12x3 topology, 3,000-token Author parts, one HTTP request each")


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
    bootstrap_tree = ast.parse(source, filename=str(path))
    for node in ast.walk(bootstrap_tree):
        if isinstance(node, ast.Import) and any(alias.name == "re" for alias in node.names):
            raise RuntimeError("Bootstrap must not use regular expressions.")
        if isinstance(node, ast.ImportFrom) and node.module == "re":
            raise RuntimeError("Bootstrap must not use regular expressions.")
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "re":
            raise RuntimeError("Bootstrap must not use regular expressions.")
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
        "vLLM Stable ABI compiled CUDA op: PASS",
        "_patch_sage_cxx_standard(install_dir)",
        "install_locked_cuda_toolkit",
        "activate_locked_cuda_toolkit",
        '"cuda-nvcc-{mm}"',
        '"-std=c++20"',
        "vllm=={vllm_version}",
        "from vllm.config.load import LoadConfig",
        "safetensors_load_strategy",
        "fb5f03bf629f7e359afcaa609d041de790beb2c1",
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
    model_path = ROOT / "configs" / "model_inventory.yaml"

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
    _validate_runtime_configuration_contract(runtime)
    _validate_single_pass_story_writer(runtime)
    _validate_director_runtime_source()
    _validate_bootstrap_upgrade_source()
    _validate_bootstrap_restore_after_gpu_toggle()
    _validate_kaggle_layout_planner_contract()
    director = dict(runtime.get("director", {}) or {})
    if str(director.get("backend", "") or "").strip().lower() != "vllm":
        raise RuntimeError("Director backend must be vllm.")
    if not str(director.get("model_path", "") or "").strip():
        raise RuntimeError("Director model_path is required in runtime_versions.yaml.")
    if not str(director.get("vllm_version", "") or "").strip():
        raise RuntimeError("Director vllm_version is required in runtime_versions.yaml.")
    if int(director.get("tensor_parallel_size", 0) or 0) <= 0:
        raise RuntimeError("Director tensor_parallel_size must be positive in runtime_versions.yaml.")
    if not str(director.get("vllm_env_dir", "") or "").strip():
        raise RuntimeError("Director vllm_env_dir is required in runtime_versions.yaml.")
    speculative_method = str(director.get("speculative_method", "") or "").strip().lower()
    if speculative_method != "eagle3":
        raise RuntimeError("Director speculative_method must be eagle3 in runtime_versions.yaml.")
    speculative_model_path = str(director.get("speculative_model_path", "") or "").strip()
    if speculative_model_path != "/kaggle/input/eagle-3":
        raise RuntimeError("Director speculative_model_path must be /kaggle/input/eagle-3 in runtime_versions.yaml.")
    if int(director.get("speculative_tokens", 0) or 0) <= 0:
        raise RuntimeError("Director speculative_tokens must be positive in runtime_versions.yaml.")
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
