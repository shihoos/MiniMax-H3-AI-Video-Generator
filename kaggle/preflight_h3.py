from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import re
import subprocess
import sys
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

_PREFLIGHT_MODEL_PATHS = yaml.safe_load(MODEL_MANIFEST.read_text(encoding="utf-8")) or {}
_preflight_comfy_directory = str(
    (_PREFLIGHT_MODEL_PATHS.get("runtime_paths", {}) or {}).get("comfyui_directory", "") or ""
).strip()
if not _preflight_comfy_directory or Path(_preflight_comfy_directory).is_absolute():
    raise RuntimeError(
        "model_paths.yaml runtime_paths.comfyui_directory must be repository-relative."
    )
COMFY = (ROOT / _preflight_comfy_directory).resolve()
if COMFY.parent != ROOT.resolve():
    raise RuntimeError(
        "model_paths.yaml runtime_paths.comfyui_directory must remain directly under the repository root."
    )

PRODUCTION_WORKFLOWS = [
    (
        ROOT
        / "workflows"
        / "generation"
        / "H3_Ref2VA_Production.json"
    ),
    (
        ROOT
        / "workflows"
        / "generation"
        / "H3_Turbo_Ref2VA_Production.json"
    ),
    (
        ROOT
        / "workflows"
        / "postprocess"
        / "H3_Ref2VA_UltimateUpscale_Production.json"
    ),
]

SOURCE_WORKFLOWS = [
    (
        ROOT
        / "workflows"
        / "sources"
        / "H3_Turbo_Reference_Source.json"
    ),
    (
        ROOT
        / "workflows"
        / "sources"
        / "H3_LatentUpscaler_Source.json"
    ),
]


def load_yaml(
    path: Path,
) -> dict:

    if not path.is_file():
        raise RuntimeError(
            f"Missing YAML manifest: {path}"
        )

    data = yaml.safe_load(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        data,
        dict,
    ):
        raise RuntimeError(
            f"Invalid YAML mapping: {path}"
        )

    return data


def load_json(
    path: Path,
) -> dict:

    if not path.is_file():
        raise RuntimeError(
            f"Missing workflow: {path}"
        )

    try:
        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON in {path}: {exc}"
        ) from exc

    if not isinstance(
        data,
        dict,
    ):
        raise RuntimeError(
            f"Workflow root must be an object: {path}"
        )

    return data


# ============================================================
# MAIN COMFYUI PYTORCH RUNTIME
# ============================================================

def check_main_pytorch() -> None:
    runtime = load_yaml(RUNTIME_MANIFEST)
    config = runtime.get("pytorch", {}) or {}
    version = str(config.get("version", "") or "").strip()
    cuda_tag = str(config.get("cuda", "") or "").strip().lower()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version) or not re.fullmatch(r"cu\d{3}", cuda_tag):
        raise RuntimeError("runtime_versions.yaml pytorch.version must be X.Y.Z and pytorch.cuda a cuNNN tag.")
    for key in ("torchvision_version", "torchaudio_version"):
        if not str(config.get(key, "") or "").strip().endswith(f"+{cuda_tag}"):
            raise RuntimeError(f"runtime_versions.yaml pytorch.{key} must use the same {cuda_tag} build as torch.")
    expected_torch = f"{version}+{cuda_tag}"
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError("Unable to import the main ComfyUI PyTorch runtime.") from exc
    actual_torch = str(torch.__version__)
    expected_cuda = f"{cuda_tag[2:4]}.{cuda_tag[4:]}"
    if actual_torch != expected_torch or str(torch.version.cuda) != expected_cuda:
        raise RuntimeError(
            "Main ComfyUI PyTorch runtime mismatch: "
            f"expected={expected_torch}/{expected_cuda}, "
            f"actual={actual_torch}/{torch.version.cuda}."
        )
    expected_tv = str(config.get("torchvision_version", "") or "").strip()
    expected_ta = str(config.get("torchaudio_version", "") or "").strip()
    if importlib_metadata.version("torchvision") != expected_tv:
        raise RuntimeError("Main ComfyUI torchvision version does not match runtime_versions.yaml.")
    if importlib_metadata.version("torchaudio") != expected_ta:
        raise RuntimeError("Main ComfyUI torchaudio version does not match runtime_versions.yaml.")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("Main H3 runtime requires both configured Tesla T4 GPUs to be visible.")
    capabilities = [torch.cuda.get_device_capability(index) for index in range(torch.cuda.device_count())]
    if any(capability != (7, 5) for capability in capabilities):
        raise RuntimeError(f"Main H3 runtime expects SM75 Tesla T4 GPUs; got {capabilities}.")
    print(f"MAIN PYTORCH: PASS torch={actual_torch} cuda={torch.version.cuda} GPUs={capabilities}")


# ============================================================
# DIRECTOR
# ============================================================

def find_director_model() -> Path:
    """Validate the exact Director checkpoint directory declared in model_paths.yaml."""
    model_paths = load_yaml(MODEL_MANIFEST)
    director = dict(model_paths.get("director_model", {}) or {})
    if str(director.get("runtime", "") or "").strip().lower() != "vllm":
        raise RuntimeError("model_paths.yaml director_model.runtime must be vllm.")

    configured = str(director.get("path", "") or "").strip()
    if not configured:
        raise RuntimeError("model_paths.yaml director_model.path is empty.")
    model_path = Path(configured).expanduser()
    if not model_path.is_absolute():
        raise RuntimeError("model_paths.yaml director_model.path must be an absolute path.")
    model_path = model_path.resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(
            "The Director checkpoint directory configured in model_paths.yaml does not exist: "
            f"{model_path}. No alternate-path search or environment override is performed."
        )

    checkpoint = dict(director.get("checkpoint", {}) or {})
    index_name = str(checkpoint.get("index_file", "model.safetensors.index.json"))
    required = tuple(str(name) for name in checkpoint.get("required_files", ("config.json", "tokenizer.json"))) + (index_name,)
    missing = [name for name in required if not (model_path / name).is_file()]
    if missing:
        raise RuntimeError(f"Configured Qwen3-14B-AWQ checkpoint is incomplete: {', '.join(missing)}")

    index = json.loads((model_path / index_name).read_text(encoding="utf-8"))
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError(f"Qwen checkpoint index has no non-empty weight_map: {model_path / index_name}")
    shards = sorted({str(name).strip() for name in weight_map.values() if str(name).strip()})
    if not shards:
        raise RuntimeError("Qwen checkpoint index must reference safetensors shards.")
    for name in shards:
        shard = Path(name)
        if shard.is_absolute() or len(shard.parts) != 1 or shard.name != name or not name.endswith(".safetensors"):
            raise RuntimeError(f"Unsafe or invalid shard name in Qwen index: {name!r}")
        if not (model_path / shard).is_file():
            raise RuntimeError(f"Qwen checkpoint has a missing index-referenced shard: {name}")
    return model_path


def _exact_requirement_pin(package_name: str) -> str:
    """Read one exact package pin from the project requirements file."""
    requirements_path = ROOT / "requirements.txt"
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


def check_director() -> None:
    model = find_director_model()
    print("DIRECTOR MODEL:", model)
    runtime = load_yaml(RUNTIME_MANIFEST)
    model_paths = load_yaml(MODEL_MANIFEST)
    director = runtime.get("director", {}) or {}
    version = str(director.get("vllm_version", "") or "").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise RuntimeError(f"runtime_versions.yaml director.vllm_version must be X.Y.Z, got {version!r}.")
    loader_strategy = str(director.get("safetensors_load_strategy", "") or "").strip().lower()
    if loader_strategy not in {"eager", "lazy", "prefetch", "torchao"}:
        raise RuntimeError(
            "runtime_versions.yaml director.safetensors_load_strategy must be eager/lazy/prefetch/torchao, "
            f"got {loader_strategy!r}."
        )
    transformers_version = _exact_requirement_pin("transformers")
    tokenizers_version = _exact_requirement_pin("tokenizers")
    runtime_paths = dict(model_paths.get("runtime_paths", {}) or {})
    env_dir_value = str(runtime_paths.get("director_vllm_env_dir", "") or "").strip()
    if not version:
        raise RuntimeError("runtime_versions.yaml director.vllm_version is required.")
    if not env_dir_value:
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir is required.")
    env_dir = Path(env_dir_value).expanduser()
    if not env_dir.is_absolute():
        raise RuntimeError("model_paths.yaml runtime_paths.director_vllm_env_dir must be absolute.")
    venv_python = env_dir / "bin" / "python"
    pyvenv_cfg = env_dir / "pyvenv.cfg"
    if not version or not venv_python.is_file() or not pyvenv_cfg.is_file():
        raise RuntimeError("Pinned isolated vLLM environment is missing; run bootstrap first.")
    pyvenv_text = pyvenv_cfg.read_text(encoding="utf-8", errors="replace").lower()
    if director.get("system_site_packages") is not True:
        raise RuntimeError("runtime_versions.yaml director.system_site_packages must be true.")
    if not re.search(r"(?m)^\s*include-system-site-packages\s*=\s*true\s*$", pyvenv_text):
        raise RuntimeError("Director venv must share the project site-packages Torch stack.")
    pytorch = runtime.get("pytorch", {}) or {}
    torch_version = str(director.get("vllm_torch_version", "") or "").strip()
    cuda_tag = str(director.get("vllm_cuda", "") or "").strip().lower()
    wheel_build_cuda = str(director.get("vllm_wheel_build_cuda", "") or "").strip().lower()
    install_mode = str(director.get("vllm_install_mode", "") or "").strip().lower()
    if torch_version != str(pytorch.get("version", "") or "").strip() or cuda_tag != str(pytorch.get("cuda", "") or "").strip().lower():
        raise RuntimeError("Director final Torch/CUDA pins must match the main pytorch.version/pytorch.cuda pins.")
    if not re.fullmatch(r"cu\d{3}", wheel_build_cuda):
        raise RuntimeError("Director vLLM wheel-build CUDA tag is missing or invalid.")
    if install_mode != "stable_abi_no_deps":
        raise RuntimeError("Director vLLM install mode must be stable_abi_no_deps (no temporary Torch 2.14 stack).")
    expected_torch = f"{torch_version}+{cuda_tag}"
    expected_cuda_runtime = f"{cuda_tag[2:4]}.{cuda_tag[4:]}"
    expected_torchvision = str(pytorch.get("torchvision_version", "") or "").strip()
    expected_torchaudio = str(pytorch.get("torchaudio_version", "") or "").strip()
    tensor_parallel = int(director.get("tensor_parallel_size", 0) or 0)
    if not re.fullmatch(r"cu\d{3}", cuda_tag) or not torch_version:
        raise RuntimeError("runtime_versions.yaml must lock director.vllm_torch_version and a cuNNN director.vllm_cuda tag.")
    if not expected_torchvision.endswith(f"+{cuda_tag}") or not expected_torchaudio.endswith(f"+{cuda_tag}"):
        raise RuntimeError("Director TorchVision/TorchAudio locks must match the configured main CUDA stack.")
    if str(load_yaml(RUNTIME_MANIFEST).get("python", {}).get("kaggle", "")) != "3.12":
        raise RuntimeError("Kaggle runtime must use Python 3.12 for the pinned vLLM environment.")
    probe = (
        "import importlib, importlib.metadata as md, inspect, pathlib, sys, vllm, torch, transformers, tokenizers; "
        f"assert not pathlib.Path(torch.__file__).resolve().is_relative_to(pathlib.Path({str(env_dir.resolve())!r}).resolve()), 'Director installed a duplicate Torch'; "
        "from transformers import Qwen3Config; "
        "from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM; "
        "from vllm.config.load import LoadConfig; "
        f"assert torch.__version__ == {expected_torch!r}, torch.__version__; "
        f"assert torch.version.cuda == {expected_cuda_runtime!r}, torch.version.cuda; "
        f"assert md.version('torchvision') == {expected_torchvision!r}; "
        f"assert md.version('torchaudio') == {expected_torchaudio!r}; "
        "assert 'safetensors_load_strategy' in inspect.signature(LoadConfig).parameters; "
        f"assert torch.cuda.is_available() and torch.cuda.device_count() == {tensor_parallel}; "
        "assert all(torch.cuda.get_device_capability(i) == (7, 5) for i in range(torch.cuda.device_count())); "
        "importlib.import_module('vllm._C_stable_libtorch'); "
        "x=torch.randn(4,256,device='cuda:0',dtype=torch.float16); y=torch.empty(4,128,device='cuda:0',dtype=torch.float16); "
        "torch.ops._C.silu_and_mul(y,x); torch.cuda.synchronize(0); "
        "ref=torch.nn.functional.silu(x[:,:128])*x[:,128:]; "
        "assert torch.allclose(y,ref,atol=1e-2,rtol=1e-2), 'Stable ABI CUDA op mismatch'; "
        "print('vLLM version:', vllm.__version__); "
        "print('Director Torch version:', torch.__version__); "
        "print('Director CUDA runtime:', torch.version.cuda); "
        "print('TorchVision:', md.version('torchvision')); print('TorchAudio:', md.version('torchaudio')); "
        "print('vLLM Stable ABI compiled CUDA op: PASS'); "
        "print('safetensors loader API: PASS'); "
        "print('Transformers version:', transformers.__version__); "
        "print('tokenizers version:', tokenizers.__version__); "
        "print('Qwen3 imports: PASS')"
    )
    probe_env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
        probe_env.pop(key, None)
    result = subprocess.run([str(venv_python), "-c", probe], capture_output=True, text=True,
                            check=False, env=probe_env)
    if result.returncode != 0:
        raise RuntimeError("vLLM Director runtime is unavailable.\n" + (result.stderr or result.stdout))
    print(result.stdout.strip())
    observed_versions = {}
    for line in result.stdout.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            observed_versions[key.strip()] = value.strip()
    observed = observed_versions.get("vLLM version", "")
    observed_transformers = observed_versions.get("Transformers version", "")
    observed_tokenizers = observed_versions.get("tokenizers version", "")
    if observed != version:
        raise RuntimeError(f"Director vLLM version mismatch: observed={observed}, expected={version}")
    if observed_transformers != transformers_version:
        raise RuntimeError(
            "Director Transformers version mismatch: "
            f"observed={observed_transformers}, expected={transformers_version}"
        )
    if observed_tokenizers != tokenizers_version:
        raise RuntimeError(
            "Director tokenizers version mismatch: "
            f"observed={observed_tokenizers}, expected={tokenizers_version}"
        )
    if bool(director.get("allow_transformers_vllm_constraint_override", False)):
        print("DIRECTOR COMPATIBILITY: EXPERIMENTAL override enabled")
    print("DIRECTOR RUNTIME: PASS")
    print("DIRECTOR VLLM:", observed, "expected:", version)
    print("DIRECTOR TRANSFORMERS:", observed_transformers, "expected:", transformers_version)
    print("DIRECTOR TOKENIZERS:", observed_tokenizers, "expected:", tokenizers_version)


# ============================================================
# COMFYUI RUNTIME
# ============================================================

def check_comfyui() -> None:
    runtime = load_yaml(RUNTIME_MANIFEST)
    config = runtime.get("comfyui", {}) or {}
    main_py = COMFY / "main.py"
    if not main_py.is_file():
        raise RuntimeError(f"ComfyUI is not installed: {main_py}")
    expected_version = str(config.get("expected_version", "") or "").strip()
    revision = str(config.get("revision", "") or "").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", expected_version) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError("Runtime manifest must lock a ComfyUI release version to its exact 40-character commit.")
    if not (COMFY / ".git").is_dir():
        raise RuntimeError(f"ComfyUI is not a git checkout: {COMFY}")
    head = subprocess.run(["git", "-C", str(COMFY), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    expected_head = subprocess.run(["git", "-C", str(COMFY), "rev-list", "-n", "1", revision], capture_output=True, text=True, check=True).stdout.strip()
    if head != expected_head:
        raise RuntimeError(f"ComfyUI revision mismatch: {head} != {expected_head}")
    tagged = subprocess.run(["git", "-C", str(COMFY), "describe", "--tags", "--exact-match", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if tagged not in {expected_version, f"v{expected_version}"}:
        raise RuntimeError(f"ComfyUI release tag mismatch: expected=v{expected_version}, actual={tagged or 'untagged'}")

    model_source = (COMFY / "comfy/ldm/minimax/model.py").read_text(encoding="utf-8")
    vae_source = (COMFY / "comfy/ldm/minimax/vae.py").read_text(encoding="utf-8")
    supported_block = re.search(
        r"(?ms)^class MiniMaxH3\(.*?(?=^class |\Z)",
        (COMFY / "comfy/supported_models.py").read_text(encoding="utf-8"),
    )
    supported_source = supported_block.group(0) if supported_block else ""
    required_model = ("class MiniMaxH3Model", "def _embed_and_pack(", "preferred_attention=self.comfy_attention")
    missing = [marker for marker in required_model if marker not in model_source]
    if missing:
        raise RuntimeError("ComfyUI H3 model.py source contract mismatch: " + ", ".join(missing))
    if "v = v.clone()" in model_source:
        raise RuntimeError("Obsolete H3 value clone is present in ComfyUI 0.49.3 model.py")
    if "# H3-T4-VAE-DTYPE: decoder input matches decoder parameters" not in vae_source:
        raise RuntimeError("H3 VAE decoder dtype patch marker is missing")
    if "decoder_parameter.dtype" not in vae_source:
        raise RuntimeError("H3 VAE decoder dtype guard is incomplete")
    if "memory_usage_factor = 0.17" not in supported_source:
        raise RuntimeError("MiniMax H3 memory_usage_factor must be 0.17 for the T4 runtime")
    if "supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]" not in supported_source:
        raise RuntimeError("MiniMax H3 FP16 inference dtype is not registered")
    print("COMFYUI RUNTIME: PASS", tagged, head)

def check_models() -> None:

    manifest = load_yaml(
        MODEL_MANIFEST
    )

    for model in manifest[
        "models"
    ].values():

        filename = model[
            "filename"
        ]

        path = (
            COMFY
            / "models"
            / model[
                "directory"
            ]
            / filename
        )

        if not path.is_file():

            raise RuntimeError(
                f"Missing H3 model: {path}"
            )

        if path.stat().st_size <= 0:

            raise RuntimeError(
                f"H3 model is empty: {path}"
            )

        print(
            "MODEL OK:",
            filename,
        )


# ============================================================
# WORKFLOWS
# ============================================================

def check_workflows() -> None:

    for path in (
        PRODUCTION_WORKFLOWS
        + SOURCE_WORKFLOWS
    ):

        graph = load_json(
            path
        )

        nodes = graph.get(
            "nodes"
        )

        if not isinstance(
            nodes,
            list,
        ):

            raise RuntimeError(
                f"Workflow has invalid nodes list: {path}"
            )

        print(
            "WORKFLOW OK:",
            path.relative_to(
                ROOT
            ),
        )


# ============================================================
# UPSCALE CONTRACT
# ============================================================

def check_upscale_contract() -> None:

    model_manifest = load_yaml(MODEL_MANIFEST)
    latent_upscaler = dict(
        dict(model_manifest.get("models", {}) or {}).get("latent_upscaler", {}) or {}
    )
    upscaler_filename = str(latent_upscaler.get("filename", "") or "").strip()
    if not upscaler_filename:
        raise RuntimeError(
            "model_paths.yaml models.latent_upscaler.filename is required."
        )
    runtime_config = load_yaml(RUNTIME_MANIFEST)
    upscale_cfg = dict(runtime_config.get("upscale", {}) or {})
    upscale_width = int(upscale_cfg.get("width", 0) or 0)
    upscale_height = int(upscale_cfg.get("height", 0) or 0)
    if upscale_width <= 0 or upscale_height <= 0:
        raise RuntimeError("runtime_versions.yaml upscale width/height are required.")

    graph = load_json(
        PRODUCTION_WORKFLOWS[
            2
        ]
    )

    types = {
        node.get(
            "type"
        )
        for node
        in graph.get(
            "nodes",
            [],
        )
    }

    required = {
        "MMH3LatentUpscaleWithModelParams",
        "MMH3TemporalSplitParams",
        "MMH3SpatialSplitParams",
        "MMH3UltimateUpscale",
    }

    missing = (
        required
        - types
    )

    if missing:

        raise RuntimeError(
            "Upscale workflow missing nodes: "
            + ", ".join(
                sorted(
                    missing
                )
            )
        )

    text = json.dumps(
        graph
    )

    if (
        upscaler_filename
        not in text
    ):

        raise RuntimeError(
            "Upscale workflow does not reference "
            "the locked H3 2D Conv v1 latent upscaler."
        )

    params = [
        node
        for node in graph.get("nodes", [])
        if node.get("type") == "MMH3LatentUpscaleWithModelParams"
    ]
    if len(params) != 1 or params[0].get("widgets_values") != [
        upscaler_filename,
        upscale_width,
        upscale_height,
        "cuda",
        "fp16",
        True,
        1,
        -1.0,
        0,
        22,
    ]:
        raise RuntimeError(
            "MMH3LatentUpscaleWithModelParams must have exactly the 10 widgets of the pinned "
            "UltimateUpscale revision (Steppe frame pass disabled)."
        )

    source = load_json(
        ROOT
        / "workflows"
        / "sources"
        / "H3_LatentUpscaler_Source.json"
    )
    source_text = json.dumps(source)
    source_types = [
        node.get("type")
        for node in source.get("nodes", [])
        if str(node.get("type", "")).startswith("MinimaxH3LatentUpscaler")
    ]
    if (
        source_types != ["MinimaxH3LatentUpscalerNode2D"]
        or upscaler_filename not in source_text
        or "upscaler_3d" in source_text
        or "LatentUpscaler3D" in source_text
    ):
        raise RuntimeError(
            "Standalone upscaler source workflow must use MinimaxH3LatentUpscalerNode2D "
            "with the 2D Conv v1 checkpoint and no 3D reference."
        )

    print(
        "UPSCALE CONTRACT: PASS"
    )


# ============================================================
# CUSTOM NODES
# ============================================================

def check_custom_nodes() -> None:

    manifest = load_yaml(
        NODE_MANIFEST
    )

    groups = (
        manifest[
            "custom_nodes"
        ][
            "required"
        ],
        manifest[
            "custom_nodes"
        ][
            "supporting"
        ],
    )

    for group in groups:

        for node in group:

            path = (
                COMFY
                / "custom_nodes"
                / node[
                    "name"
                ]
            )

            if not path.is_dir():

                raise RuntimeError(
                    f"Missing custom node: {path}"
                )

            expected_revision = str(
                node.get(
                    "revision",
                    "",
                )
                or ""
            ).strip()

            if expected_revision:

                result = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(path),
                        "rev-parse",
                        "HEAD",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )

                if result.returncode != 0:

                    raise RuntimeError(
                        "Unable to determine custom-node "
                        f"revision for {node['name']}:\n"
                        f"{result.stderr.strip()}"
                    )

                actual_revision = (
                    result.stdout.strip()
                )

                if actual_revision != expected_revision:

                    raise RuntimeError(
                        "Custom node revision mismatch:\n"
                        f"Node: {node['name']}\n"
                        f"Expected: {expected_revision}\n"
                        f"Actual: {actual_revision}"
                    )

            print(
                "NODE OK:",
                node[
                    "name"
                ],
            )


# ============================================================
# DELIVERY CONTRACT
# ============================================================

def check_delivery() -> None:

    runtime = load_yaml(
        RUNTIME_MANIFEST
    )

    generation = runtime[
        "generation"
    ]

    upscale = runtime[
        "upscale"
    ]

    delivery = runtime[
        "delivery"
    ]

    if (
        generation[
            "width"
        ],
        generation[
            "height"
        ],
        generation[
            "fps"
        ],
    ) != (
        1344,
        768,
        24,
    ):

        raise RuntimeError(
            "Invalid H3 generation contract."
        )

    if (
        generation[
            "turbo_steps"
        ]
    ) != 8:

        raise RuntimeError(
            "Turbo must use 8 steps."
        )

    if (
        upscale[
            "width"
        ],
        upscale[
            "height"
        ],
    ) != (
        2016,
        1152,
    ):

        raise RuntimeError(
            "Invalid H3 upscale contract."
        )

    if (
        delivery[
            "width"
        ],
        delivery[
            "height"
        ],
        delivery[
            "fps"
        ],
    ) != (
        1280,
        720,
        24,
    ):

        raise RuntimeError(
            "Invalid final delivery contract."
        )

    print(
        "DELIVERY CONTRACT: PASS"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    check_main_pytorch()

    # Local Qwen is optional: Groq and imported JSON must preflight without it.
    local_qwen_preflight = os.getenv("H3_PREFLIGHT_LOCAL_QWEN", "auto").strip().lower()
    if local_qwen_preflight not in {"auto", "0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise RuntimeError("H3_PREFLIGHT_LOCAL_QWEN must be auto/0/1.")
    if local_qwen_preflight in {"1", "true", "yes", "on"}:
        check_director()
    elif local_qwen_preflight == "auto":
        try:
            check_director()
        except Exception as exc:
            print(f"LOCAL QWEN: unavailable ({exc}); Groq and imported JSON modes remain available.")
    else:
        print("LOCAL QWEN: preflight skipped by H3_PREFLIGHT_LOCAL_QWEN=0.")

    check_comfyui()

    check_models()

    check_workflows()

    check_upscale_contract()

    check_custom_nodes()

    check_delivery()

    print(
        "=" * 80
    )

    print(
        "MiniMax H3 PRE-FLIGHT PASSED."
    )


if __name__ == "__main__":
    main()
