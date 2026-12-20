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

COMFY = ROOT / "ComfyUI"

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
    / "model_inventory.yaml"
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
        import torch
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
    director = runtime.get("director", {}) or {}
    director_env = Path(str(director.get("vllm_env_dir", ""))).expanduser().resolve()
    main_python = Path(sys.executable).resolve()
    director_python = director_env / "bin" / "python"
    if director_python.resolve() == main_python:
        raise RuntimeError("vLLM Director must not share the ComfyUI Python environment.")
    print(f"MAIN PYTORCH: PASS torch={actual_torch} cuda={torch.version.cuda} GPUs={capabilities}")


# ============================================================
# DIRECTOR
# ============================================================

def _resolve_kaggle_asset(configured: str) -> Path:
    """Resolve a logical Kaggle input path, including nested dataset mounts."""
    configured_path = Path(str(configured or "").strip()).expanduser()
    candidates = [configured_path, KAGGLE_INPUT / configured_path.name]
    if KAGGLE_INPUT.is_dir():
        try:
            candidates.extend(p for p in KAGGLE_INPUT.rglob(configured_path.name) if p.is_dir())
        except OSError:
            pass
    seen = set()
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if str(candidate) in seen or not candidate.is_dir():
            continue
        seen.add(str(candidate))
        return candidate
    raise FileNotFoundError(f"Kaggle asset directory was not found: {configured}")

def find_director_model() -> Path:
    runtime = load_yaml(RUNTIME_MANIFEST)
    director = dict(runtime.get("director", {}) or {})
    if str(director.get("backend", "") or "").strip().lower() != "vllm":
        raise RuntimeError("Director backend must be vllm.")
    configured = str(director.get("model_path", "") or "").strip()
    if not configured:
        raise RuntimeError("runtime_versions.yaml director.model_path is empty.")
    try:
        candidate = _resolve_kaggle_asset(configured)
    except FileNotFoundError:
        candidate = None
    required = ("config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenizer.json")
    if candidate is not None and all((candidate / name).is_file() for name in required):
        return candidate
    raise RuntimeError("Complete Qwen3-14B-AWQ checkpoint was not found at " + configured)


def find_director_speculator() -> Path:
    runtime = load_yaml(RUNTIME_MANIFEST)
    director = dict(runtime.get("director", {}) or {})
    configured = str(director.get("speculative_model_path", "") or "").strip()
    if configured != "/kaggle/input/eagle-3":
        raise RuntimeError(
            "runtime_versions.yaml director.speculative_model_path must be /kaggle/input/eagle-3 for the locked Eagle-3 Kaggle dataset."
        )

    try:
        resolved_candidate = _resolve_kaggle_asset(configured)
    except FileNotFoundError:
        resolved_candidate = None
    for candidate in ([resolved_candidate] if resolved_candidate is not None else []):
        config_path = candidate / "config.json"
        if not (candidate.is_dir() and config_path.is_file()):
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Invalid Eagle-3 config: {config_path}") from exc
        spec = config.get("speculators_config", {}) or {}
        verifier = spec.get("verifier", {}) or {}
        if str(spec.get("algorithm", "")).strip().lower() != "eagle3":
            raise RuntimeError(
                f"Eagle-3 checkpoint has unexpected algorithm: {spec.get('algorithm')!r}."
            )
        if str(verifier.get("name_or_path", "")).strip() != "Qwen/Qwen3-14B":
            raise RuntimeError(
                "Eagle-3 checkpoint is not paired with Qwen/Qwen3-14B."
            )

        index_files = tuple(candidate.glob("*.index.json"))
        for index_path in index_files:
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            weight_map = index.get("weight_map") if isinstance(index, dict) else None
            if isinstance(weight_map, dict) and weight_map:
                missing = sorted({str(name) for name in weight_map.values() if not (candidate / str(name)).is_file()})
                if missing:
                    raise RuntimeError(
                        "Eagle-3 checkpoint is incomplete; missing indexed weight files: "
                        + ", ".join(missing)
                    )
                return candidate

        if any(any(candidate.glob(pattern)) for pattern in ("*.safetensors", "*.bin", "*.pt", "*.pth")):
            return candidate

        raise RuntimeError(
            f"Eagle-3 checkpoint has config.json but no model weight files: {candidate}"
        )

    raise RuntimeError(
        "Complete Eagle-3 checkpoint was not found at /kaggle/input/eagle-3. "
        "Attach the Kaggle dataset named 'eagle-3'."
    )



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
    method = str((load_yaml(RUNTIME_MANIFEST).get("director", {}) or {}).get("speculative_method", "") or "").strip().lower()
    tokens = int((load_yaml(RUNTIME_MANIFEST).get("director", {}) or {}).get("speculative_tokens", 0) or 0)
    speculator = find_director_speculator() if method == "eagle3" and tokens > 0 else None
    print("DIRECTOR MODEL:", model)
    print("DIRECTOR SPECULATOR:", speculator or "disabled (standard Qwen decoding)")
    runtime = load_yaml(RUNTIME_MANIFEST)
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
    env_dir_value = str(director.get("vllm_env_dir", "") or "").strip()
    env_dir_value = os.getenv("H3_DIRECTOR_VLLM_ENV_DIR", "").strip() or env_dir_value
    method = str(director.get("speculative_method", "") or "").strip().lower()
    tokens = int(director.get("speculative_tokens", 0) or 0)
    if not version:
        raise RuntimeError("runtime_versions.yaml director.vllm_version is required.")
    if not env_dir_value:
        raise RuntimeError("runtime_versions.yaml director.vllm_env_dir is required.")
    if method not in {"", "eagle3"}:
        raise RuntimeError("runtime_versions.yaml director.speculative_method must be empty or eagle3.")
    if method == "eagle3" and tokens <= 0:
        raise RuntimeError("runtime_versions.yaml director.speculative_tokens must be positive when EAGLE-3 is enabled.")
    env_dir = Path(env_dir_value).expanduser()
    venv_python = env_dir / "bin" / "python"
    pyvenv_cfg = env_dir / "pyvenv.cfg"
    if not version or not venv_python.is_file() or not pyvenv_cfg.is_file():
        raise RuntimeError("Pinned isolated vLLM environment is missing; run bootstrap first.")
    pyvenv_text = pyvenv_cfg.read_text(encoding="utf-8", errors="replace").lower()
    if not re.search(r"(?m)^\s*include-system-site-packages\s*=\s*false\s*$", pyvenv_text):
        raise RuntimeError("Director venv must set include-system-site-packages=false.")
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
        "from transformers import Qwen3Config; "
        "from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM; "
        "from vllm.config.load import LoadConfig; "
        "from vllm.config import SpeculativeConfig; "
        f"assert torch.__version__ == {expected_torch!r}, torch.__version__; "
        f"assert torch.version.cuda == {expected_cuda_runtime!r}, torch.version.cuda; "
        f"assert md.version('torchvision') == {expected_torchvision!r}; "
        f"assert md.version('torchaudio') == {expected_torchaudio!r}; "
        "assert 'safetensors_load_strategy' in inspect.signature(LoadConfig).parameters; "
        "assert 'eagle3' in str(inspect.signature(SpeculativeConfig)); "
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
    print("DIRECTOR SPECULATION: PASS", f"method={method}", f"tokens={tokens}", f"speculator={speculator}")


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
    supported_source = (COMFY / "comfy/supported_models.py").read_text(encoding="utf-8")
    required_model = ("class MiniMaxH3Model", "def _embed_and_pack(", "preferred_attention=self.comfy_attention")
    missing = [marker for marker in required_model if marker not in model_source]
    if missing:
        raise RuntimeError("ComfyUI H3 model.py source contract mismatch: " + ", ".join(missing))
    if "v = v.clone()" in model_source:
        raise RuntimeError("Obsolete H3 value clone is present in ComfyUI 0.47.5 model.py")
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
        "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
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
        "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
        2016,
        1152,
        "cuda",
        "fp16",
        True,
        1,
    ]:
        raise RuntimeError(
            "MMH3LatentUpscaleWithModelParams must have exactly the 7 widgets of the pinned "
            "UltimateUpscale revision (no Steppe fields)."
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
        or "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors" not in source_text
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
            find_director_model()
        except Exception:
            print("LOCAL QWEN: unavailable; Groq and imported JSON modes remain available.")
        else:
            check_director()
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
