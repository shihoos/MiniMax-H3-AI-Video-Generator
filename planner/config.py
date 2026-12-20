from __future__ import annotations

import os
import re
from pathlib import Path

import yaml


PROJECT_ROOT = (
    Path(__file__)
).resolve().parents[1]

CONFIG_ROOT = (
    PROJECT_ROOT / "configs"
)

RUNTIME_CONFIG_PATH = (
    CONFIG_ROOT / "runtime_versions.yaml"
)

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
    from planner.settings import validate_runtime_config
    validate_runtime_config(data)
    return data


RUNTIME = _load_runtime_config()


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

H3_REF2VA_MODEL = (
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
)

H3_TEXT_ENCODER = (
    "qwen3vl_32b_minimax_h3_int4_convrot.safetensors"
)

H3_TURBO_LORA = (
    "minimax_h3_turbo_v4_step600_ema.safetensors"
)

H3_VIDEO_VAE = (
    "minimax_h3_video_vae_fp16.safetensors"
)

H3_AUDIO_VAE = (
    "minimax_h3_audio_vae_fp32.safetensors"
)

H3_LATENT_UPSCALER_2D = (
    "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
)
H3_UPSCALE_SHARPNESS = 1

DIRECTOR_MODEL_ENV = "H3_DIRECTOR_MODEL_PATH"
DIRECTOR_ENABLED_ENV = "H3_DIRECTOR_ENABLED"

_configured_director_path = os.getenv(
    DIRECTOR_MODEL_ENV,
    str(RUNTIME["director"].get("model_path", "")).strip(),
).strip()

if not _configured_director_path:
    raise RuntimeError(
        "runtime_versions.yaml director.model_path is empty."
    )

DIRECTOR_MODEL_PATH = Path(
    _configured_director_path
).expanduser().resolve()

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
_story_sampling = RUNTIME["director"]["story_sampling"]
_story_thinking_sampling = _story_sampling["thinking"]
_story_shot_sampling = _story_sampling["shots"]
_story_writing_sampling = _story_sampling["writing"]
_story_architecture = RUNTIME["director"]["story_architecture"]
_story_contract = RUNTIME["director"]["story_contract"]

DIRECTOR_STORY_MAX_TOKENS = int(RUNTIME["director"]["story_max_tokens"])
DIRECTOR_STORY_PLAN_MAX_TOKENS = int(_story_architecture["max_tokens"])
DIRECTOR_STORY_PLAN_THINKING_BUDGET = int(_story_architecture["thinking_token_budget"])
# Architect output is always JSON enforced by a vLLM schema (see planner/story_blueprint_schema.py).
# At most this many revision attempts, used only after a hard-gate rejection (0 disables).
STORY_ARCHITECT_REVISION_RETRIES = int(_story_architecture["revision_retries"])
STORY_AUTHOR_REVISION_RETRIES = int(_story_contract["author_revision_retries"])
STORY_PLAN_BEAT_MIN_WORDS = int(_story_architecture["beat_words_min"])
STORY_PLAN_BEAT_MAX_WORDS = int(_story_architecture["beat_words_max"])
DIRECTOR_STORY_WRITER_MAX_TOKENS = int(_story_writing_sampling["max_tokens"])
DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS = int(
    _story_writing_sampling["minimum_output_tokens"]
)
DIRECTOR_SHOT_TEMPERATURE = float(_story_shot_sampling["temperature"])
DIRECTOR_SHOT_TOP_P = float(_story_shot_sampling["top_p"])
DIRECTOR_STORY_THINKING_TEMPERATURE = float(_story_thinking_sampling["temperature"])
DIRECTOR_STORY_THINKING_TOP_P = float(_story_thinking_sampling["top_p"])
DIRECTOR_STORY_THINKING_TOP_K = int(_story_thinking_sampling["top_k"])
DIRECTOR_STORY_THINKING_MIN_P = float(_story_thinking_sampling["min_p"])
DIRECTOR_STORY_WRITER_TEMPERATURE = float(_story_writing_sampling["temperature"])
DIRECTOR_STORY_WRITER_TOP_P = float(_story_writing_sampling["top_p"])
DIRECTOR_STORY_WRITER_TOP_K = int(_story_writing_sampling["top_k"])
DIRECTOR_STORY_WRITER_MIN_P = float(_story_writing_sampling["min_p"])
DIRECTOR_STORY_PRESENCE_PENALTY = float(_story_writing_sampling["presence_penalty"])

# Runtime values describe the story target, the minimum accepted length, and fixed scene topology.
# STORY_MIN_WORDS is a lower acceptance boundary; STORY_TARGET_WORDS remains guidance.
DIRECTOR_STORY_SCENES = int(_story_contract["scene_count"])
DIRECTOR_SHOTS_PER_SCENE = int(_story_contract["shots_per_scene"])
STORY_WORDS_PER_SCENE = int(_story_contract["words_per_scene"])
STORY_TARGET_WORDS = int(_story_contract["target_words"])
STORY_MIN_WORDS = int(_story_contract["minimum_words"])
# Firm per-scene drafting ceiling; words_per_scene remains the average target used to
# allocate the overall story target. This value is NOT multiplied by scene_count as a total-word quota.
STORY_WRITER_WORDS_PER_SCENE = int(
    _story_contract.get("writer_words_per_scene", STORY_WORDS_PER_SCENE)
)

# The acceptance floor is explicit and must match minimum_words.
STORY_ACCEPT_MIN_WORDS = int(_story_contract.get("accept_min_words", STORY_MIN_WORDS))
# A scene below this many words is starved (too thin to film) however long the whole story is. Per-scene
# lengths above it are guidance only: a model that writes 95 words instead of 100 has not written a bad scene,
# and the total-length floor above already bounds the story. Per-scene counts are kept in the diagnostics.
STORY_SCENE_HARD_FLOOR_WORDS = int(_story_contract.get("scene_hard_floor_words", 70))
# Cast count is a narrative decision, not a numeric runtime contract.
DIRECTOR_STORY_CAST_SIZE_POLICY = str(_story_contract.get("cast_size_policy", "")).strip().lower()

if DIRECTOR_STORY_MAX_TOKENS < 1:
    raise RuntimeError("runtime_versions.yaml director.story_max_tokens must be positive.")
if DIRECTOR_STORY_PLAN_MAX_TOKENS < 1:
    raise RuntimeError("runtime_versions.yaml story planning completion ceiling must be positive.")
if DIRECTOR_STORY_PLAN_THINKING_BUDGET >= DIRECTOR_STORY_PLAN_MAX_TOKENS:
    raise RuntimeError("runtime_versions.yaml story thinking budget must be below the planning completion ceiling.")
if not 1 <= STORY_PLAN_BEAT_MIN_WORDS <= STORY_PLAN_BEAT_MAX_WORDS <= 120:
    raise RuntimeError("runtime_versions.yaml story architecture beat word bounds are invalid.")
if DIRECTOR_STORY_WRITER_MAX_TOKENS < 1:
    raise RuntimeError("runtime_versions.yaml story writing ceiling must be positive.")
if not 0 <= DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS <= min(
    DIRECTOR_STORY_MAX_TOKENS, DIRECTOR_STORY_WRITER_MAX_TOKENS
):
    raise RuntimeError(
        "runtime_versions.yaml story_sampling.writing.minimum_output_tokens must be "
        "between 0 and the effective writer completion ceiling."
    )
if not 0.0 <= DIRECTOR_SHOT_TEMPERATURE <= 2.0:
    raise RuntimeError("Shot temperature must be in [0, 2].")
if not 0.0 < DIRECTOR_SHOT_TOP_P <= 1.0:
    raise RuntimeError("Shot top_p must be in (0, 1].")
if STORY_WRITER_WORDS_PER_SCENE < STORY_WORDS_PER_SCENE or STORY_ACCEPT_MIN_WORDS != STORY_MIN_WORDS:
    raise RuntimeError(
        "runtime_versions.yaml story_contract must set the writer target at or above "
        "the per-scene minimum and accept_min_words exactly to minimum_words."
    )
if DIRECTOR_STORY_SCENES < 4 or DIRECTOR_SHOTS_PER_SCENE < 1 or STORY_WORDS_PER_SCENE < 1:
    raise RuntimeError("runtime_versions.yaml story_contract topology values are invalid.")
if STORY_TARGET_WORDS != DIRECTOR_STORY_SCENES * STORY_WORDS_PER_SCENE:
    raise RuntimeError("runtime_versions.yaml story_contract target_words must equal scene_count * words_per_scene.")
if STORY_WORDS_PER_SCENE * DIRECTOR_STORY_SCENES < STORY_MIN_WORDS:
    raise RuntimeError("runtime_versions.yaml per-scene target does not support the hard minimum story length.")
if STORY_MIN_WORDS < 1400 or STORY_ACCEPT_MIN_WORDS < 1400:
    raise RuntimeError("AI/Expand story_contract minimum_words and accept_min_words must both be at least 1,400.")
if not 1400 <= STORY_MIN_WORDS <= STORY_TARGET_WORDS:
    raise RuntimeError("runtime_versions.yaml story_contract minimum_words must be between 1,400 and target_words.")
if DIRECTOR_STORY_CAST_SIZE_POLICY != "plot_driven":
    raise RuntimeError(
        "runtime_versions.yaml story_contract cast_size_policy must be 'plot_driven'; "
        "fixed numeric character-count quotas are not supported."
    )
if not 0.0 <= DIRECTOR_STORY_THINKING_TEMPERATURE <= 2.0:
    raise RuntimeError("Story thinking temperature must be in [0, 2].")
if not 0.0 < DIRECTOR_STORY_THINKING_TOP_P <= 1.0:
    raise RuntimeError("Story thinking top_p must be in (0, 1].")
if DIRECTOR_STORY_THINKING_TOP_K < 1:
    raise RuntimeError("Story thinking top_k must be >= 1.")
if not 0.0 <= DIRECTOR_STORY_THINKING_MIN_P <= 1.0:
    raise RuntimeError("Story thinking min_p must be in [0, 1].")
if not 0.0 <= DIRECTOR_STORY_WRITER_TEMPERATURE <= 2.0:
    raise RuntimeError("Story writer temperature must be in [0, 2].")
if not 0.0 < DIRECTOR_STORY_WRITER_TOP_P <= 1.0:
    raise RuntimeError("Story writer top_p must be in (0, 1].")
if DIRECTOR_STORY_WRITER_TOP_K < 1:
    raise RuntimeError("Story writer top_k must be >= 1.")
if not 0.0 <= DIRECTOR_STORY_WRITER_MIN_P <= 1.0:
    raise RuntimeError("Story writer min_p must be in [0, 1].")
if not -2.0 <= DIRECTOR_STORY_PRESENCE_PENALTY <= 2.0:
    raise RuntimeError("Story presence_penalty must be in [-2, 2].")


def story_scene_word_allocations(scene_count: int | None = None, target_words: int | None = None) -> list[int]:
    """Return the canonical per-scene word allocation derived from runtime config.

    Prompts, validation and telemetry all read this same schedule. The schedule is a
    drafting guidance allocation only; it never replaces the story minimum/acceptance gate.
    """
    n = int(DIRECTOR_STORY_SCENES if scene_count is None else scene_count)
    target = int(STORY_TARGET_WORDS if target_words is None else target_words)
    if n < 1:
        raise ValueError("scene_count must be positive")
    base_schedule = [120, 125, 125, 130, 130, 130, 130, 130, 135, 135, 135, 135]
    if n == len(base_schedule):
        raw_total = sum(base_schedule)
        scaled = [value * target / raw_total for value in base_schedule]
        allocations = [int(value) for value in scaled]
        remainder = target - sum(allocations)
        order = sorted(range(n), key=lambda i: (scaled[i] - allocations[i], -i), reverse=True)
        for index in order[:max(0, remainder)]:
            allocations[index] += 1
        if remainder < 0:
            order = sorted(range(n), key=lambda i: (scaled[i] - allocations[i], i))
            for index in order[:abs(remainder)]:
                allocations[index] = max(0, allocations[index] - 1)
        return allocations
    allocations = [target // n for _ in range(n)]
    for index in range(target - sum(allocations)):
        allocations[index] += 1
    return allocations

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

_director_vllm_env_dir = str(RUNTIME["director"].get("vllm_env_dir", "") or "").strip()
if not _director_vllm_env_dir:
    raise RuntimeError("runtime_versions.yaml director.vllm_env_dir is required.")
DIRECTOR_VLLM_ENV_DIR = Path(
    os.getenv("H3_DIRECTOR_VLLM_ENV_DIR", _director_vllm_env_dir)
).expanduser()

DIRECTOR_VLLM_MAX_NUM_SEQS = int(
    os.getenv(
        "H3_DIRECTOR_VLLM_MAX_NUM_SEQS",
        str(RUNTIME["director"].get("max_num_seqs", 1)),
    )
)

_director_speculative_method = str(RUNTIME["director"].get("speculative_method", "") or "").strip().lower()
if not _director_speculative_method:
    raise RuntimeError("runtime_versions.yaml director.speculative_method is required.")
DIRECTOR_VLLM_SPECULATIVE_METHOD = str(
    os.getenv("H3_DIRECTOR_VLLM_SPECULATIVE_METHOD", _director_speculative_method)
).strip().lower()

DIRECTOR_VLLM_SPECULATIVE_MODEL_PATH = Path(
    os.getenv(
        "H3_DIRECTOR_VLLM_SPECULATIVE_MODEL_PATH",
        str(RUNTIME["director"].get("speculative_model_path", "")),
    )
).expanduser()

_director_speculative_tokens = RUNTIME["director"].get("speculative_tokens")
if _director_speculative_tokens is None:
    raise RuntimeError("runtime_versions.yaml director.speculative_tokens is required.")
DIRECTOR_VLLM_SPECULATIVE_TOKENS = int(
    os.getenv("H3_DIRECTOR_VLLM_SPECULATIVE_TOKENS", str(_director_speculative_tokens))
)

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

# Explicit override is opt-in so a production run cannot silently switch to an
# unrelated EAGLE-3 checkpoint while the repository is pinned to /kaggle/input/eagle-3.
DIRECTOR_VLLM_ALLOW_SPECULATIVE_MODEL_OVERRIDE = _resolve_bool_env(
    "H3_DIRECTOR_VLLM_ALLOW_SPECULATIVE_MODEL_OVERRIDE",
    False,
)

# Story topology and length constants are defined above from runtime_versions.yaml.

# Prompt-compaction limits are production behavior, so they are also owned by
# runtime_versions.yaml instead of environment defaults in this module.
_prompt_limits = RUNTIME["director"]["prompt_limits"]
DIRECTOR_SHOT_STORY_CONTEXT_CHARS = int(_prompt_limits["shot_story_context_chars"])
DIRECTOR_SHOT_SCENE_DESCRIPTION_CHARS = int(_prompt_limits["shot_scene_description_chars"])
DIRECTOR_SHOT_SCENE_OBJECTIVE_CHARS = int(_prompt_limits["shot_scene_objective_chars"])
DIRECTOR_SHOT_SCENE_CONTINUITY_CHARS = int(_prompt_limits["shot_scene_continuity_chars"])
DIRECTOR_SHOT_SCENE_ATMOSPHERE_CHARS = int(_prompt_limits["shot_scene_atmosphere_chars"])
DIRECTOR_STORY_CONTEXT_CHARS = int(_prompt_limits["story_context_chars"])
DIRECTOR_CRITIC_STORY_CONTEXT_CHARS = int(_prompt_limits["critic_story_context_chars"])


_configured_input_root = os.getenv("H3_INPUT_ROOT", "").strip()
if _configured_input_root:
    DIRECTOR_KAGGLE_INPUT_ROOT = Path(_configured_input_root).expanduser().resolve()
elif Path("/kaggle/input").is_dir():
    DIRECTOR_KAGGLE_INPUT_ROOT = Path("/kaggle/input").resolve()
else:
    DIRECTOR_KAGGLE_INPUT_ROOT = (
        Path(__file__).resolve().parents[1] / "input"
    ).resolve()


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


def director_critic_enabled() -> bool:
    """Director plan critique is a mandatory production verification gate.

    The runtime manifest controls the configured feature; no environment switch may
    silently disable mandatory review. An explicit runtime false fails closed in the
    critic instead of skipping.
    """
    return feature_enabled("director_critic", True)


H3_LIVE_PREVIEW = feature_enabled("live_preview", True)
H3_CONTEXT_IR_VERSION = int(os.getenv("H3_CONTEXT_IR_VERSION", str(RUNTIME.get("features", {}).get("context_ir_version", 2))))
H3_VLM_ENABLED = feature_enabled("vlm_enabled", True)
H3_QA_ENABLED = feature_enabled("qa_enabled", True)
H3_DIRECTOR_CRITIC = director_critic_enabled()
H3_VLM_REFERENCE_ANALYSIS = feature_enabled("vlm_reference_analysis", True)
H3_VLM_VISUAL_QA = feature_enabled("vlm_visual_qa", True)
H3_VLM_QA_REQUIRED = feature_enabled("vlm_qa_required", False)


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
        ("DIRECTOR_STORY_CONTEXT_CHARS", DIRECTOR_STORY_CONTEXT_CHARS),
        ("DIRECTOR_CRITIC_STORY_CONTEXT_CHARS", DIRECTOR_CRITIC_STORY_CONTEXT_CHARS),
        ("DIRECTOR_SHOT_STORY_CONTEXT_CHARS", DIRECTOR_SHOT_STORY_CONTEXT_CHARS),
        ("DIRECTOR_SHOT_SCENE_DESCRIPTION_CHARS", DIRECTOR_SHOT_SCENE_DESCRIPTION_CHARS),
        ("DIRECTOR_SHOT_SCENE_OBJECTIVE_CHARS", DIRECTOR_SHOT_SCENE_OBJECTIVE_CHARS),
        ("DIRECTOR_SHOT_SCENE_CONTINUITY_CHARS", DIRECTOR_SHOT_SCENE_CONTINUITY_CHARS),
        ("DIRECTOR_SHOT_SCENE_ATMOSPHERE_CHARS", DIRECTOR_SHOT_SCENE_ATMOSPHERE_CHARS),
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

AI_STORY_MODE = "ai_story"
PRESERVE_USER_STORY_MODE = "preserve_user_story"
EXPAND_USER_STORY_MODE = "expand_user_story"

VALID_STORY_MODES = {
    AI_STORY_MODE,
    PRESERVE_USER_STORY_MODE,
    EXPAND_USER_STORY_MODE,
}


# Workflow/profile identifiers are imported by the planner and production runner.
WORKFLOW_AUTO = "auto"
WORKFLOW_REF2VA = "ref2va"
WORKFLOW_TURBO_REF2VA = "turbo_ref2va"

PROFILE_BASE = "base"
PROFILE_TURBO = "turbo"
PROFILE_UPSCALE = "upscale"
