from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr


PROJECT_ROOT = (
    Path(__file__)
).resolve().parents[1]

CONFIG_ROOT = (
    PROJECT_ROOT / "configs"
)

RUNTIME_CONFIG_PATH = CONFIG_ROOT / "runtime_versions.yaml"
MODEL_PATHS_CONFIG_PATH = CONFIG_ROOT / "model_paths.yaml"

class _RuntimeSectionModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class _ProductionTopologyModel(_RuntimeSectionModel):
    scene_count: int = Field(default=12, ge=1)
    shots_per_scene: int = Field(default=3, ge=1)


class _GroqStoryRuntimeModel(_RuntimeSectionModel):
    target_words: int = Field(default=1920, ge=1)
    minimum_words: int = Field(default=1400, ge=1)
    max_tokens: int = Field(default=5000, ge=1)


class _GroqConversionRuntimeModel(_RuntimeSectionModel):
    max_completion_tokens: int = Field(default=5400, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class _GroqRuntimeModel(_RuntimeSectionModel):
    story_generation: _GroqStoryRuntimeModel = Field(default_factory=_GroqStoryRuntimeModel)
    conversion: _GroqConversionRuntimeModel = Field(default_factory=_GroqConversionRuntimeModel)


class _DirectorRuntimeModel(_RuntimeSectionModel):
    context: int = Field(gt=0)
    tensor_parallel_size: int = Field(gt=0)
    conversion: dict[str, Any] = Field(default_factory=dict)


class _RuntimeVersionsModel(_RuntimeSectionModel):
    director: _DirectorRuntimeModel
    production: _ProductionTopologyModel = Field(default_factory=_ProductionTopologyModel)
    groq: _GroqRuntimeModel = Field(default_factory=_GroqRuntimeModel)
    generation: dict[str, Any] = Field(default_factory=dict)
    pytorch: dict[str, Any] = Field(default_factory=dict)
    sage_attention: dict[str, Any] = Field(default_factory=dict)
    comfyui: dict[str, Any] = Field(default_factory=dict)
    features: dict[str, Any] = Field(default_factory=dict)


def validate_runtime_config(config: dict[str, Any]) -> _RuntimeVersionsModel:
    """Validate the pinned runtime manifest before any component consumes it."""
    return _RuntimeVersionsModel.model_validate(config)


try:
    from kaggle.env import load_project_env
except Exception:  # pragma: no cover - direct script/module loading fallback
    import sys as _sys
    if str(PROJECT_ROOT) not in _sys.path:
        _sys.path.insert(0, str(PROJECT_ROOT))
    from kaggle.env import load_project_env

# Load project-root .env into os.environ so every os.getenv() runtime reader and
# Pydantic Settings see the same values. Existing process env always wins.
load_project_env(PROJECT_ROOT)


def _load_runtime_config() -> dict:
    if not RUNTIME_CONFIG_PATH.is_file():
        raise RuntimeError(
            f"Missing runtime configuration: "
            f"{RUNTIME_CONFIG_PATH}"
        )

    with RUNTIME_CONFIG_PATH.open(
        "r",
        encoding="utf-8",
    ) as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise RuntimeError(
            "runtime_versions.yaml must contain a mapping."
        )
    validate_runtime_config(data)
    return data


RUNTIME = _load_runtime_config()


def _load_model_paths_config() -> dict[str, Any]:
    if not MODEL_PATHS_CONFIG_PATH.is_file():
        raise RuntimeError(f"Missing model paths configuration: {MODEL_PATHS_CONFIG_PATH}")
    with MODEL_PATHS_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise RuntimeError("model_paths.yaml must contain a mapping.")
    director = data.get("director_model")
    if not isinstance(director, dict) or not str(director.get("path", "")).strip():
        raise RuntimeError("model_paths.yaml director_model.path is required.")
    return data


MODEL_PATHS = _load_model_paths_config()
DIRECTOR_MODEL_CONFIG = dict(MODEL_PATHS.get("director_model", {}) or {})


# ============================================================
# DIRECTORIES
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"
STORIES_DIR = DATA_DIR / "stories"
CHARACTERS_DIR = DATA_DIR / "characters"
GENERATED_CHARACTERS_DIR = CHARACTERS_DIR / "generated"
SCENES_DIR = DATA_DIR / "scenes"
SHOTS_DIR = DATA_DIR / "shots"
PRODUCTION_DIR = DATA_DIR / "production"
CONTINUITY_DIR = PRODUCTION_DIR / "continuity"
IDENTITY_DIR = PRODUCTION_DIR / "identity"


def ensure_directories() -> None:
    for directory in (
        STORIES_DIR,
        CHARACTERS_DIR,
        GENERATED_CHARACTERS_DIR,
        SCENES_DIR,
        SHOTS_DIR,
        PRODUCTION_DIR,
        CONTINUITY_DIR,
        IDENTITY_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# ============================================================
# MODEL INVENTORY
# ============================================================

def _model_filename(model_key: str) -> str:
    models = dict(MODEL_PATHS.get("models", {}) or {})
    entry = dict(models.get(model_key, {}) or {})
    filename = str(entry.get("filename", "") or "").strip()
    if not filename:
        raise RuntimeError(
            f"model_paths.yaml models.{model_key}.filename is required."
        )
    return filename


# Model filenames are owned by configs/model_paths.yaml; never duplicate them here.
H3_REF2VA_MODEL = _model_filename("diffusion_model")
H3_TEXT_ENCODER = _model_filename("text_encoder")
H3_TURBO_LORA = _model_filename("turbo_lora")
H3_VIDEO_VAE = _model_filename("video_vae")
H3_AUDIO_VAE = _model_filename("audio_vae")
H3_LATENT_UPSCALER_2D = _model_filename("latent_upscaler")
H3_UPSCALE_SHARPNESS = 1

DIRECTOR_ENABLED_ENV = "H3_DIRECTOR_ENABLED"

_configured_director_path = str(DIRECTOR_MODEL_CONFIG.get("path", "")).strip()
if not _configured_director_path:
    raise RuntimeError("model_paths.yaml director_model.path is empty.")

DIRECTOR_MODEL_PATH = Path(_configured_director_path).expanduser()
if not DIRECTOR_MODEL_PATH.is_absolute():
    raise RuntimeError("model_paths.yaml director_model.path must be an absolute path.")
DIRECTOR_MODEL_PATH = DIRECTOR_MODEL_PATH.resolve()

# Kept as compatibility aliases for existing diagnostics; the Director runtime
# now loads a sharded AWQ checkpoint directory rather than a GGUF file.

# Authoritative Director generation defaults and context ceiling. These are
# pinned to the runtime manifest; environment variables must not silently
# change completion/context budgets or sampling behind a production run.
DIRECTOR_N_CTX = int(RUNTIME["director"]["context"])
DIRECTOR_MAX_TOKENS = int(RUNTIME["director"]["max_tokens"])
DIRECTOR_TEMPERATURE = float(RUNTIME["director"]["temperature"])
DIRECTOR_TOP_P = float(RUNTIME["director"]["top_p"])

# Story generation configuration is owned by configs/runtime_versions.yaml.
# Do not read story sampler/budget/topology overrides from environment variables:
# runtime_versions.yaml is the single authoritative production source of truth.
_production = dict(RUNTIME.get("production", {}) or {})
_groq_config = dict(RUNTIME.get("groq", {}) or {})
_groq_story = dict(_groq_config.get("story_generation", {}) or {})
_groq_conversion = dict(_groq_config.get("conversion", {}) or {})
_conversion = dict(RUNTIME.get("director", {}).get("conversion", {}) or {})

# Fixed production topology and the Groq-only story-length contract. User-supplied
# stories and imported JSON are never rejected by the Groq word floor.
DIRECTOR_STORY_SCENES = int(_production.get("scene_count", 12))
DIRECTOR_SHOTS_PER_SCENE = int(_production.get("shots_per_scene", 3))
STORY_TARGET_WORDS = int(_groq_story.get("target_words", 1920))
STORY_MIN_WORDS = int(_groq_story.get("minimum_words", 1400))
GROQ_STORY_MAX_TOKENS = int(_groq_story.get("max_tokens", 5000))
GROQ_STORY_TEMPERATURE = float(_groq_story.get("temperature", 0.75))
GROQ_CONVERSION_MAX_COMPLETION_TOKENS = int(
    _groq_conversion.get("max_completion_tokens", 5400)
)
GROQ_CONVERSION_TEMPERATURE = float(_groq_conversion.get("temperature", 0.2))

# Optional Groq credentials and transport settings are read here, alongside all
# other application environment configuration. Model/budget defaults remain
# owned by configs/runtime_versions.yaml where applicable.
_groq_api_key_value = os.getenv("GROQ_API_KEY", "").strip()
GROQ_API_KEY = SecretStr(_groq_api_key_value) if _groq_api_key_value else None
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_BASE_URL = os.getenv(
    "GROQ_BASE_URL",
    "https://api.groq.com/openai/v1",
).strip().rstrip("/")
try:
    GROQ_TIMEOUT = float(os.getenv("GROQ_TIMEOUT", "120"))
except ValueError as exc:
    raise RuntimeError("GROQ_TIMEOUT must be a number of seconds.") from exc
if GROQ_TIMEOUT < 5.0:
    raise RuntimeError("GROQ_TIMEOUT must be at least 5 seconds.")


def groq_available(api_key: str | None = None) -> bool:
    """Return whether the configured Groq transport has the required values."""
    effective_key = (
        GROQ_API_KEY.get_secret_value() if GROQ_API_KEY is not None
        else ""
    ) if api_key is None else str(api_key).strip()
    return bool(
        effective_key
        and GROQ_MODEL
        and GROQ_BASE_URL.startswith(("http://", "https://"))
    )


def groq_public_config() -> dict[str, Any]:
    """Return safe Groq configuration diagnostics without exposing credentials."""
    return {
        "available": groq_available(),
        "model_configured": bool(GROQ_MODEL),
        "api_key_configured": bool(GROQ_API_KEY and GROQ_API_KEY.get_secret_value()),
    }

# Local Qwen conversion budgets/sampling. These are hard upper bounds, not
# target lengths: Qwen should emit only the compact production JSON required
# by the next pipeline stage. Separate caps prevent an overview from consuming
# the shot-direction budget (or vice versa).
DIRECTOR_OVERVIEW_MAX_TOKENS = int(_conversion.get("overview_max_completion", 6000))
DIRECTOR_SHOT_BATCH_MAX_TOKENS = int(_conversion.get("shot_batch_max_completion", 4200))
DIRECTOR_SHOT_TEMPERATURE = float(_conversion.get("temperature", 0.2))
DIRECTOR_SHOT_TOP_P = float(_conversion.get("top_p", 0.85))
_parallel_env = os.getenv("H3_DIRECTOR_PARALLEL_SHOT_BATCHES", "").strip().lower()
if _parallel_env and _parallel_env not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
    raise RuntimeError("H3_DIRECTOR_PARALLEL_SHOT_BATCHES must be a boolean value.")
DIRECTOR_PARALLEL_SHOT_BATCHES = (
    _parallel_env in {"1", "true", "yes", "on"}
    if _parallel_env
    else bool(_conversion.get("parallel_shot_batches", False))
)

_configured_runtime_paths = dict(MODEL_PATHS.get("runtime_paths", {}) or {})
_configured_dataset_roots = dict(MODEL_PATHS.get("dataset_roots", {}) or {})

_comfyui_directory_value = str(
    _configured_runtime_paths.get("comfyui_directory", "") or ""
).strip()
if not _comfyui_directory_value:
    raise RuntimeError("model_paths.yaml runtime_paths.comfyui_directory is required.")
_comfyui_directory_path = Path(_comfyui_directory_value).expanduser()
if _comfyui_directory_path.is_absolute():
    raise RuntimeError(
        "model_paths.yaml runtime_paths.comfyui_directory must be repository-relative."
    )
COMFYUI_DIRECTORY = _comfyui_directory_path.as_posix()
COMFYUI_ROOT = (PROJECT_ROOT / _comfyui_directory_path).resolve()
if COMFYUI_ROOT.parent != PROJECT_ROOT.resolve():
    raise RuntimeError(
        "model_paths.yaml runtime_paths.comfyui_directory must remain directly under the repository root."
    )

_kaggle_input_root_value = str(_configured_dataset_roots.get("kaggle_input", "") or "").strip()
if not _kaggle_input_root_value or not Path(_kaggle_input_root_value).is_absolute():
    raise RuntimeError("model_paths.yaml dataset_roots.kaggle_input must be an absolute path.")
KAGGLE_INPUT_ROOT = Path(_kaggle_input_root_value).expanduser().resolve()


def _required_model_path_config(key: str) -> Path:
    value = str(_configured_runtime_paths.get(key, "") or "").strip()
    if not value:
        raise RuntimeError(f"model_paths.yaml runtime_paths.{key} is required.")
    path = Path(value).expanduser()
    if key in {
        "director_vllm_env_dir",
        "director_vllm_lease_path",
        "director_vllm_startup_lock_path",
    }:
        if not path.is_absolute():
            raise RuntimeError(f"model_paths.yaml runtime_paths.{key} must be absolute.")
        resolved = path.resolve()
        if key != "director_vllm_env_dir" and resolved.is_relative_to(PROJECT_ROOT.resolve()):
            raise RuntimeError(
                f"model_paths.yaml runtime_paths.{key} must be shared outside the repository "
                "so sibling checkouts use the same Qwen process lease/lock."
            )
        return resolved
    if path.is_absolute():
        raise RuntimeError(f"model_paths.yaml runtime_paths.{key} must be repository-relative.")
    resolved = (PROJECT_ROOT / path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT.resolve()):
        raise RuntimeError(f"model_paths.yaml runtime_paths.{key} must remain inside the repository.")
    return resolved


DIRECTOR_VLLM_CACHE_ROOT = _required_model_path_config("director_vllm_cache_root")
DIRECTOR_VLLM_LOG_PATH = _required_model_path_config("director_vllm_log_path")
DIRECTOR_VLLM_LEASE_PATH = _required_model_path_config("director_vllm_lease_path")
DIRECTOR_VLLM_STARTUP_LOCK_PATH = _required_model_path_config("director_vllm_startup_lock_path")

if DIRECTOR_STORY_SCENES != 12 or DIRECTOR_SHOTS_PER_SCENE != 3:
    raise RuntimeError("Production topology must remain exactly 12 scenes x 3 shots.")
if STORY_MIN_WORDS != 1400 or STORY_TARGET_WORDS < STORY_MIN_WORDS:
    raise RuntimeError("Groq story generation must keep the 1,400-word floor and 1,920-word target.")


DIRECTOR_VLLM_TENSOR_PARALLEL_SIZE = int(
    os.getenv(
        "H3_DIRECTOR_VLLM_TENSOR_PARALLEL_SIZE",
        str(RUNTIME["director"].get("tensor_parallel_size", 2)),
    )
)

DIRECTOR_VLLM_GPU_MEMORY_UTILIZATION = float(
    os.getenv(
        "H3_DIRECTOR_VLLM_GPU_MEMORY_UTILIZATION",
        str(RUNTIME["director"].get("gpu_memory_utilization", 0.82)),
    )
)

DIRECTOR_VLLM_MAX_MODEL_LEN = int(RUNTIME["director"]["context"])
_prefix_cache_value = RUNTIME["director"].get("enable_prefix_caching", True)
if not isinstance(_prefix_cache_value, bool):
    raise RuntimeError("runtime_versions.yaml director.enable_prefix_caching must be true or false.")
DIRECTOR_VLLM_ENABLE_PREFIX_CACHING = _prefix_cache_value

# vLLM safetensors loader is an explicit runtime contract. The environment
# override exists for controlled A/B testing (for example, prefetch vs eager).
_director_loader_default = str(
    RUNTIME["director"].get("safetensors_load_strategy", "lazy")
).strip().lower()
DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY = os.getenv(
    "H3_DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY",
    _director_loader_default,
).strip().lower()
if DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY not in {"eager", "lazy", "prefetch", "torchao"}:
    raise RuntimeError(
        "Director safetensors_load_strategy must be one of eager/lazy/prefetch/torchao; "
        f"got {DIRECTOR_VLLM_SAFETENSORS_LOAD_STRATEGY!r}."
    )
_local_stage = dict(RUNTIME["director"].get("local_stage", {}) or {})
_stage_env = os.getenv("H3_DIRECTOR_STAGE_LOCAL", "").strip().lower()
if _stage_env and _stage_env not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
    raise RuntimeError("H3_DIRECTOR_STAGE_LOCAL must be a boolean value.")
DIRECTOR_STAGE_LOCAL = (
    _stage_env in {"1", "true", "yes", "on"} if _stage_env else bool(_local_stage.get("enabled", False))
)
DIRECTOR_STAGE_THREADS = max(1, min(int(_local_stage.get("threads", 8) or 8), 32))
DIRECTOR_STAGE_ROOT = Path(
    os.getenv("H3_DIRECTOR_STAGE_ROOT", "").strip() or str(_local_stage.get("root", "") or "/tmp/h3_staged_models")
).expanduser()
# enforce_eager skips torch.compile, CUDA-graph capture and vLLM's Triton JIT warmup: ~2 minutes shorter
# Director start, at the cost of slower token generation. Environment override: H3_DIRECTOR_VLLM_ENFORCE_EAGER.
_enforce_eager_env = os.getenv("H3_DIRECTOR_VLLM_ENFORCE_EAGER", "").strip().lower()
if _enforce_eager_env:
    if _enforce_eager_env not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise RuntimeError("H3_DIRECTOR_VLLM_ENFORCE_EAGER must be a boolean value.")
    DIRECTOR_VLLM_ENFORCE_EAGER = _enforce_eager_env in {"1", "true", "yes", "on"}
else:
    _enforce_eager_yaml = RUNTIME["director"].get("enforce_eager", False)
    if not isinstance(_enforce_eager_yaml, bool):
        raise RuntimeError("runtime_versions.yaml director.enforce_eager must be true or false.")
    DIRECTOR_VLLM_ENFORCE_EAGER = _enforce_eager_yaml
# jit_warmup=false keeps torch.compile and CUDA graphs (fast generation) but skips vLLM's up-front Triton kernel
# warmup (~50 s); the kernels compile lazily the first time a request needs them.
_jit_warmup_env = os.getenv("H3_DIRECTOR_VLLM_JIT_WARMUP", "").strip().lower()
if _jit_warmup_env:
    if _jit_warmup_env not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise RuntimeError("H3_DIRECTOR_VLLM_JIT_WARMUP must be a boolean value.")
    DIRECTOR_VLLM_JIT_WARMUP = _jit_warmup_env in {"1", "true", "yes", "on"}
else:
    _jit_warmup_yaml = RUNTIME["director"].get("jit_warmup", True)
    if not isinstance(_jit_warmup_yaml, bool):
        raise RuntimeError("runtime_versions.yaml director.jit_warmup must be true or false.")
    DIRECTOR_VLLM_JIT_WARMUP = _jit_warmup_yaml
DIRECTOR_VLLM_VERSION = str(RUNTIME["director"].get("vllm_version", "")).strip()
DIRECTOR_VLLM_TORCH_VERSION = str(RUNTIME["director"].get("vllm_torch_version", "")).strip()
DIRECTOR_VLLM_CUDA = str(RUNTIME["director"].get("vllm_cuda", "")).strip().lower()
if not DIRECTOR_VLLM_VERSION or not DIRECTOR_VLLM_TORCH_VERSION or not re.fullmatch(r"cu\d{3}", DIRECTOR_VLLM_CUDA):
    raise RuntimeError("Director vLLM version/PyTorch/CUDA runtime lock is incomplete.")

DIRECTOR_VLLM_HOST = os.getenv(
    "H3_DIRECTOR_VLLM_HOST",
    str(RUNTIME["director"].get("host", "127.0.0.1")),
)

DIRECTOR_VLLM_PORT = int(
    os.getenv(
        "H3_DIRECTOR_VLLM_PORT",
        str(RUNTIME["director"].get("port", 8000)),
    )
)

DIRECTOR_VLLM_ENV_DIR = _required_model_path_config("director_vllm_env_dir")

DIRECTOR_VLLM_MAX_NUM_SEQS = int(
    os.getenv(
        "H3_DIRECTOR_VLLM_MAX_NUM_SEQS",
        str(RUNTIME["director"].get("max_num_seqs", 1)),
    )
)
if DIRECTOR_PARALLEL_SHOT_BATCHES:
    # One decode slot for each of the three concurrent shot batches.
    DIRECTOR_VLLM_MAX_NUM_SEQS = max(DIRECTOR_VLLM_MAX_NUM_SEQS, 3)

_director_generation_config = str(RUNTIME["director"].get("generation_config", "") or "").strip()
if not _director_generation_config:
    raise RuntimeError("runtime_versions.yaml director.generation_config is required.")
DIRECTOR_VLLM_GENERATION_CONFIG = str(
    os.getenv("H3_DIRECTOR_VLLM_GENERATION_CONFIG", _director_generation_config)
).strip()


# ============================================================
# H3 RUNTIME / DELIVERY CONTRACT
# ============================================================
# These values are defaults from runtime_versions.yaml. Explicit environment
# overrides remain supported for controlled development/diagnostic runs, but
# normal production callers do not need to pass these settings around.
_runtime_cfg = dict(RUNTIME.get("runtime", {}) or {})
_assembly_cfg = dict(RUNTIME.get("assembly", {}) or {})
delivery_cfg = dict(RUNTIME.get("delivery", {}) or {})


def _resolve_env_default(name: str, default: object) -> str:
    return os.getenv(name, str(default)).strip()


def _resolve_bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "on"}


H3_COMFY_LOWVRAM = _resolve_bool_env(
    "H3_COMFY_LOWVRAM",
    bool(_runtime_cfg.get("lowvram", True)),
)

# cpu_vae intentionally remains tri-state because the VRAM profile resolver
# owns the meaning of `auto` and can evaluate it per physical GPU.
H3_COMFY_CPU_VAE_POLICY = _resolve_env_default(
    "H3_COMFY_CPU_VAE",
    _runtime_cfg.get("cpu_vae", "auto"),
).lower()
if H3_COMFY_CPU_VAE_POLICY not in {"auto", "1", "true", "yes", "on", "0", "false", "no", "off"}:
    raise RuntimeError(
        "H3_COMFY_CPU_VAE must be one of auto/true/false when provided. "
        f"Got {H3_COMFY_CPU_VAE_POLICY!r}."
    )

H3_ASSEMBLY_VIDEO_CODEC = _resolve_env_default(
    "H3_FFMPEG_VIDEO_CODEC",
    _assembly_cfg.get("video_codec", "libx264"),
)
H3_ASSEMBLY_PRESET = _resolve_env_default(
    "H3_FFMPEG_PRESET",
    _assembly_cfg.get("preset", "medium"),
)
try:
    H3_ASSEMBLY_CRF = int(
        _resolve_env_default("H3_FFMPEG_CRF", _assembly_cfg.get("crf", 17))
    )
except ValueError as exc:
    raise RuntimeError("H3_FFMPEG_CRF must be an integer.") from exc
H3_ASSEMBLY_AUDIO_CODEC = _resolve_env_default(
    "H3_FFMPEG_AUDIO_CODEC",
    _assembly_cfg.get("audio_codec", "aac"),
)
H3_ASSEMBLY_AUDIO_BITRATE = _resolve_env_default(
    "H3_FFMPEG_AUDIO_BITRATE",
    _assembly_cfg.get("audio_bitrate", "192k"),
)

if H3_ASSEMBLY_CRF < 0 or H3_ASSEMBLY_CRF > 51:
    raise RuntimeError(
        f"Configured assembly CRF must be between 0 and 51, got {H3_ASSEMBLY_CRF}."
    )

# Production delivery defaults come from runtime_versions.yaml. Callers may
# still provide explicit dimensions/fps for a deliberate per-run override.
DELIVERY_DEFAULT_WIDTH = int(delivery_cfg.get("width", 1280))
DELIVERY_DEFAULT_HEIGHT = int(delivery_cfg.get("height", 720))
DELIVERY_DEFAULT_FPS = int(delivery_cfg.get("fps", 24))
if min(DELIVERY_DEFAULT_WIDTH, DELIVERY_DEFAULT_HEIGHT, DELIVERY_DEFAULT_FPS) <= 0:
    raise RuntimeError("Configured delivery width/height/fps must be positive.")

# Storage behavior is runtime configuration, not documentation-only metadata.
_storage_cfg = dict(RUNTIME.get("storage", {}) or {})
for _storage_key, _storage_default in (
    ("keep_worker_logs", True),
    ("keep_concat_file", False),
):
    _storage_value = _storage_cfg.get(_storage_key, _storage_default)
    if not isinstance(_storage_value, bool):
        raise RuntimeError(
            f"runtime_versions.yaml storage.{_storage_key} must be a YAML boolean."
        )
STORAGE_KEEP_WORKER_LOGS = _resolve_bool_env(
    "H3_KEEP_WORKER_LOGS",
    _storage_cfg.get("keep_worker_logs", True),
)
STORAGE_KEEP_CONCAT_FILE = _resolve_bool_env(
    "H3_KEEP_CONCAT_FILE",
    _storage_cfg.get("keep_concat_file", False),
)

# Story topology and length constants are defined above from runtime_versions.yaml.

# Prompt-compaction limits are production behavior, so they are also owned by
# runtime_versions.yaml instead of environment defaults in this module.


def director_enabled() -> bool:
    value = os.getenv(
        DIRECTOR_ENABLED_ENV,
        "1",
    ).strip().lower()

    return value not in {
        "0",
        "false",
        "no",
        "off",
    }


# ============================================================
# GENERATION
# ============================================================

H3_FPS = int(RUNTIME["generation"]["fps"])

H3_WIDTH = int(
    os.getenv(
        "H3_WIDTH",
        str(RUNTIME["generation"]["width"]),
    )
)

H3_HEIGHT = int(
    os.getenv(
        "H3_HEIGHT",
        str(RUNTIME["generation"]["height"]),
    )
)

H3_FRAMES_PER_SHOT = int(RUNTIME["generation"]["frames_per_shot"])

H3_STEPS = int(RUNTIME["generation"]["normal_steps"])
TURBO_STEPS = int(RUNTIME["generation"]["turbo_steps"])
H3_REF_IMAGE_SIZE = str(
    RUNTIME["generation"]["ref_image_size"]
).strip()
H3_REF2VA_SCHEDULER = str(
    RUNTIME["generation"].get("ref2va_scheduler", "beta")
).strip()
H3_TURBO_SCHEDULER = str(
    RUNTIME["generation"].get("turbo_scheduler", "simple")
).strip()
if H3_REF_IMAGE_SIZE not in {"match", "max"}:
    raise RuntimeError("runtime_versions.yaml generation.ref_image_size must be 'match' or 'max'.")
if not H3_REF2VA_SCHEDULER or not H3_TURBO_SCHEDULER:
    raise RuntimeError("runtime_versions.yaml generation schedulers must be non-empty.")


# ============================================================
# REFERENCES
# ============================================================

H3_MAX_REFERENCE_IMAGES = 9
H3_MAX_REFERENCE_VIDEOS = 3
H3_MAX_REFERENCE_AUDIO = 3
H3_MAX_REFERENCE_FILES = 12


# ============================================================
# UPSCALE
# ============================================================

UPSCALE_WIDTH = int(
    os.getenv(
        "H3_UPSCALE_WIDTH",
        str(RUNTIME["upscale"]["width"]),
    )
)

UPSCALE_HEIGHT = int(
    os.getenv(
        "H3_UPSCALE_HEIGHT",
        str(RUNTIME["upscale"]["height"]),
    )
)


UPSCALE_REFINE_SIGMAS = str(RUNTIME["upscale"]["refine_sigmas"]).strip()


# ============================================================
# FINAL DELIVERY
# ============================================================

DELIVERY_WIDTH = int(RUNTIME["delivery"]["width"])
DELIVERY_HEIGHT = int(RUNTIME["delivery"]["height"])
DELIVERY_FPS = int(RUNTIME["delivery"]["fps"])


# ============================================================
# STORYBOARD SERVER
# ============================================================

STORYBOARD_HOST = str(
    os.getenv(
        "H3_STORYBOARD_HOST",
        str(RUNTIME["storyboard"]["host"]),
    )
).strip()

STORYBOARD_PORT = int(
    os.getenv(
        "H3_STORYBOARD_PORT",
        str(RUNTIME["storyboard"]["port"]),
    )
)

GRADIO_SHARE_ENV = "H3_GRADIO_SHARE"


def storyboard_share_enabled() -> bool:
    value = os.getenv(
        GRADIO_SHARE_ENV,
        "1",
    ).strip().lower()

    return value in {
        "1",
        "true",
        "yes",
        "on",
    }


# Optional quality/UX features. Explicit environment variables override
# manifest defaults; no Kaggle-specific detection is used.
def feature_enabled(name: str, default: bool = False) -> bool:
    env_name = "H3_" + str(name).upper()
    value = os.getenv(env_name)
    if value is None:
        features = RUNTIME.get("features", {})
        configured = features.get(name)
        return bool(default if configured is None else configured)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


H3_LIVE_PREVIEW = feature_enabled("live_preview", True)
H3_CONTEXT_IR_VERSION = int(os.getenv("H3_CONTEXT_IR_VERSION", str(RUNTIME.get("features", {}).get("context_ir_version", 2))))
H3_VLM_ENABLED = feature_enabled("vlm_enabled", True)
H3_QA_ENABLED = feature_enabled("qa_enabled", True)
H3_VLM_REFERENCE_ANALYSIS = feature_enabled("vlm_reference_analysis", False)
H3_VLM_VISUAL_QA = feature_enabled("vlm_visual_qa", True)
H3_VLM_QA_REQUIRED = feature_enabled("vlm_qa_required", False)
# Resolved execution-policy flags. YAML plus H3_* environment overrides are
# resolved exactly once here; ExecutionPolicy, ProductionRunner, visual QA and
# runtime diagnostics must all consume these values instead of reading the
# raw YAML mapping.
H3_AUTO_RETAKE = feature_enabled("auto_retake", True)
H3_SELECTIVE_RETAKE = feature_enabled("selective_retake", True)
H3_PREVIEW_EXECUTION_MODE = feature_enabled("preview_execution_mode", True)
H3_DIAGNOSTIC_EXECUTION_MODE = feature_enabled("diagnostic_execution_mode", True)
H3_RETAKE_EXECUTION_MODE = feature_enabled("retake_execution_mode", True)
H3_CONTEXT_IR_REQUIRED = feature_enabled("context_ir_required", True)
try:
    H3_MAX_AUTO_RETAKES_PER_SHOT = max(
        0,
        int(RUNTIME.get("features", {}).get("max_auto_retakes_per_shot", 1) or 0),
    )
except (TypeError, ValueError) as exc:
    raise RuntimeError("runtime_versions.yaml features.max_auto_retakes_per_shot must be an integer.") from exc

# Optional VLM endpoint settings are part of this same central configuration.
# The feature-enabled flag is resolved above from H3_VLM_ENABLED first, then
# configs/runtime_versions.yaml; credentials/endpoints are never stored in YAML.
H3_VLM_ENDPOINT = os.getenv("H3_VLM_ENDPOINT", "").strip()
H3_VLM_MODEL = os.getenv("H3_VLM_MODEL", "").strip()
_vlm_api_key_value = os.getenv("H3_VLM_API_KEY", "").strip()
H3_VLM_API_KEY = SecretStr(_vlm_api_key_value) if _vlm_api_key_value else None
_vlm_timeout_seconds_override = os.getenv("H3_VLM_TIMEOUT_SECONDS", "").strip()
_vlm_timeout_value = _vlm_timeout_seconds_override or os.getenv("H3_VLM_TIMEOUT", "90")
try:
    H3_VLM_TIMEOUT_SECONDS = float(_vlm_timeout_value)
except ValueError as exc:
    raise RuntimeError("H3_VLM_TIMEOUT/H3_VLM_TIMEOUT_SECONDS must be numeric seconds.") from exc
if H3_VLM_TIMEOUT_SECONDS < 5.0:
    raise RuntimeError("H3_VLM_TIMEOUT/H3_VLM_TIMEOUT_SECONDS must be at least 5 seconds.")
try:
    H3_VLM_MAX_IMAGE_BYTES = int(os.getenv("H3_VLM_MAX_IMAGE_BYTES", str(12 * 1024 * 1024)))
except ValueError as exc:
    raise RuntimeError("H3_VLM_MAX_IMAGE_BYTES must be an integer.") from exc
if H3_VLM_MAX_IMAGE_BYTES < 1_000_000:
    raise RuntimeError("H3_VLM_MAX_IMAGE_BYTES must be at least 1,000,000 bytes.")
H3_VLM_CACHE_DIR = os.getenv("H3_VLM_CACHE_DIR", "").strip()


def vlm_endpoint_is_valid_http(value: str) -> bool:
    endpoint = str(value or "").strip()
    if not endpoint:
        return False
    try:
        parsed = urlsplit(endpoint)
        hostname = parsed.hostname
        _port = parsed.port  # Raises ValueError for malformed/out-of-range ports.
    except ValueError:
        return False
    if not hostname or any(char.isspace() for char in hostname):
        return False
    if hostname.startswith((".", "-")) or hostname.endswith((".", "-")):
        return False
    return parsed.scheme in {"http", "https"}


def vlm_available() -> bool:
    return bool(
        H3_VLM_ENABLED
        and vlm_endpoint_is_valid_http(H3_VLM_ENDPOINT)
        and H3_VLM_MODEL
    )


def vlm_public_config() -> dict[str, Any]:
    """Return safe VLM configuration diagnostics without exposing credentials."""
    return {
        "enabled": bool(H3_VLM_ENABLED),
        "endpoint_configured": bool(H3_VLM_ENDPOINT),
        "endpoint_valid": vlm_endpoint_is_valid_http(H3_VLM_ENDPOINT),
        "model_configured": bool(H3_VLM_MODEL),
        "api_key_configured": bool(H3_VLM_API_KEY and H3_VLM_API_KEY.get_secret_value()),
        "available": vlm_available(),
        "timeout_seconds": H3_VLM_TIMEOUT_SECONDS,
    }


# ============================================================
# BASIC RUNTIME VALIDATION
# ============================================================

def validate_runtime_values() -> None:
    positive = (
        ("H3_FPS", H3_FPS),
        ("H3_WIDTH", H3_WIDTH),
        ("H3_HEIGHT", H3_HEIGHT),
        ("H3_FRAMES_PER_SHOT", H3_FRAMES_PER_SHOT),
        ("H3_STEPS", H3_STEPS),
        ("TURBO_STEPS", TURBO_STEPS),
        ("UPSCALE_WIDTH", UPSCALE_WIDTH),
        ("UPSCALE_HEIGHT", UPSCALE_HEIGHT),
        ("DELIVERY_WIDTH", DELIVERY_WIDTH),
        ("DELIVERY_HEIGHT", DELIVERY_HEIGHT),
        ("DELIVERY_FPS", DELIVERY_FPS),
        ("DIRECTOR_N_CTX", DIRECTOR_N_CTX),
        ("DIRECTOR_MAX_TOKENS", DIRECTOR_MAX_TOKENS),
        ("DIRECTOR_SHOTS_PER_SCENE", DIRECTOR_SHOTS_PER_SCENE),
        ("STORYBOARD_PORT", STORYBOARD_PORT),
    )

    invalid = [
        f"{name}={value}"
        for name, value in positive
        if value <= 0
    ]

    if invalid:
        raise RuntimeError(
            "Runtime configuration contains non-positive values: "
            + ", ".join(invalid)
        )

    if DIRECTOR_SHOTS_PER_SCENE < 1:
        raise RuntimeError(
            "DIRECTOR_SHOTS_PER_SCENE must be >= 1."
        )

    if not 0.0 <= DIRECTOR_TOP_P <= 1.0:
        raise RuntimeError(
            f"DIRECTOR_TOP_P must be between 0 and 1: {DIRECTOR_TOP_P}"
        )

    if DIRECTOR_TEMPERATURE < 0.0:
        raise RuntimeError(
            f"DIRECTOR_TEMPERATURE must be >= 0: {DIRECTOR_TEMPERATURE}"
        )

    sigmas = [float(value) for value in UPSCALE_REFINE_SIGMAS.split(",")]
    if (
        len(sigmas) < 2
        or not 0.0 < sigmas[0] < 1.0
        or sigmas[-1] != 0.0
        or any(a <= b for a, b in zip(sigmas, sigmas[1:]))
    ):
        raise RuntimeError(
            "upscale.refine_sigmas must start below 1.0, decrease, and end at 0.0: "
            f"{UPSCALE_REFINE_SIGMAS!r}"
        )

    for name, width, height in (
        ("generation", H3_WIDTH, H3_HEIGHT),
        ("upscale", UPSCALE_WIDTH, UPSCALE_HEIGHT),
        ("delivery", DELIVERY_WIDTH, DELIVERY_HEIGHT),
    ):
        if width / height <= 0:
            raise RuntimeError(
                f"{name} dimensions are invalid: {width}x{height}"
            )

    if STORYBOARD_HOST == "":
        raise RuntimeError(
            "Storyboard host cannot be empty."
        )

    comfy_startup = float(os.getenv("H3_COMFY_STARTUP_TIMEOUT", "300"))
    comfy_job = float(os.getenv("H3_COMFY_JOB_TIMEOUT", "14400"))
    comfy_poll = float(os.getenv("H3_COMFY_POLL_INTERVAL", "2"))
    comfy_retries = int(os.getenv("H3_COMFY_REQUEST_RETRIES", "3"))
    if comfy_startup <= 0 or comfy_job <= 0 or comfy_poll <= 0:
        raise RuntimeError("ComfyUI timeouts/intervals must be positive.")
    if comfy_retries < 0:
        raise RuntimeError("H3_COMFY_REQUEST_RETRIES must be >= 0.")


validate_runtime_values()


# ============================================================
# STORY MODES
# ============================================================

LOCAL_QWEN_MODE = "local_qwen"
GROQ_MODE = "groq"
IMPORTED_JSON_MODE = "imported_json"


# Workflow/profile identifiers are imported by the planner and production runner.
WORKFLOW_AUTO = "auto"
WORKFLOW_REF2VA = "ref2va"
WORKFLOW_TURBO_REF2VA = "turbo_ref2va"

PROFILE_BASE = "base"
PROFILE_TURBO = "turbo"
PROFILE_UPSCALE = "upscale"

# Local-Qwen conversion sampling settings.
DIRECTOR_CONVERSION_TOP_K = 20
DIRECTOR_CONVERSION_MIN_P = 0.0
DIRECTOR_CONVERSION_PRESENCE_PENALTY = 0.0
