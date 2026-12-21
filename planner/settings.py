"""Typed runtime YAML validation and grouped pydantic-settings environment models."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_CONFIG_PATH = PROJECT_ROOT / "configs" / "runtime_versions.yaml"
ENV_FILE = PROJECT_ROOT / ".env"

try:
    from kaggle.env import load_project_env
except Exception:  # pragma: no cover
    import sys as _sys
    if str(PROJECT_ROOT) not in _sys.path:
        _sys.path.insert(0, str(PROJECT_ROOT))
    from kaggle.env import load_project_env
load_project_env(PROJECT_ROOT)


class RuntimeSectionModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class ProductionTopologyModel(RuntimeSectionModel):
    scene_count: int = Field(default=12, ge=1)
    shots_per_scene: int = Field(default=3, ge=1)


class GroqStoryModel(RuntimeSectionModel):
    target_words: int = Field(default=1920, ge=1)
    minimum_words: int = Field(default=1400, ge=1)
    max_tokens: int = Field(default=5000, ge=1)


class GroqConversionModel(RuntimeSectionModel):
    max_completion_tokens: int = Field(default=5400, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class GroqConfigModel(RuntimeSectionModel):
    story_generation: GroqStoryModel = Field(default_factory=GroqStoryModel)
    conversion: GroqConversionModel = Field(default_factory=GroqConversionModel)


class DirectorConfigModel(RuntimeSectionModel):
    context: int = Field(gt=0)
    tensor_parallel_size: int = Field(gt=0)
    conversion: dict[str, Any] = Field(default_factory=dict)


class RuntimeVersionsModel(RuntimeSectionModel):
    director: DirectorConfigModel
    production: ProductionTopologyModel = Field(default_factory=ProductionTopologyModel)
    groq: GroqConfigModel = Field(default_factory=GroqConfigModel)
    generation: dict[str, Any] = Field(default_factory=dict)
    pytorch: dict[str, Any] = Field(default_factory=dict)
    sage_attention: dict[str, Any] = Field(default_factory=dict)
    comfyui: dict[str, Any] = Field(default_factory=dict)
    features: dict[str, Any] = Field(default_factory=dict)


def validate_runtime_config(config: dict[str, Any]) -> RuntimeVersionsModel:
    return RuntimeVersionsModel.model_validate(config)


@lru_cache(maxsize=1)
def load_runtime_config(path: str | Path | None = None) -> RuntimeVersionsModel:
    target = Path(path) if path is not None else RUNTIME_CONFIG_PATH
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Runtime configuration must be a mapping: {target}")
    return validate_runtime_config(raw)


class BaseEnvSettings(BaseSettings):
    """Base environment settings loading optional project-root .env values."""

    model_config = SettingsConfigDict(
        extra="ignore",
        case_sensitive=False,
        env_prefix="",
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
    )


class AppEnvSettings(BaseEnvSettings):
    h3_director_enabled: bool = True
    h3_gradio_share: bool = True
    h3_profile: str = ""

    def as_public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class DirectorEnvSettings(BaseEnvSettings):
    h3_director_model_path: str = ""
    h3_director_vllm_host: str = ""
    h3_director_vllm_port: int | None = None
    h3_director_vllm_env_dir: str = ""
    h3_director_vllm_request_timeout: float = Field(default=1800.0, gt=0)
    h3_director_vllm_keep_alive: bool = True
    h3_director_vllm_seed: int = 0
    h3_director_prewarm: bool | None = None


class VLMSettings(BaseEnvSettings):
    h3_vlm_enabled: bool = True
    h3_vlm_endpoint: str = ""
    h3_vlm_model: str = ""
    h3_vlm_api_key: SecretStr | None = None
    h3_vlm_timeout: float = Field(default=90.0, ge=5.0)
    h3_vlm_timeout_seconds: float | None = Field(default=None, ge=5.0)
    h3_vlm_max_image_bytes: int = Field(default=12 * 1024 * 1024, ge=1_000_000)
    h3_vlm_cache_dir: str = ""

    @property
    def timeout_seconds(self) -> float:
        if self.h3_vlm_timeout_seconds is not None:
            return float(self.h3_vlm_timeout_seconds)
        return float(self.h3_vlm_timeout)

    @property
    def effective_timeout(self) -> float:
        return max(5.0, float(self.timeout_seconds))

    @staticmethod
    def endpoint_is_valid_http(value: str) -> bool:
        endpoint = str(value or "").strip()
        if not endpoint:
            return False
        try:
            parsed = urlsplit(endpoint)
            hostname = parsed.hostname
            _port = parsed.port  # raises ValueError for an invalid/out-of-range port
        except ValueError:
            return False
        if not hostname or any(char.isspace() for char in hostname):
            return False
        if hostname.startswith((".", "-")) or hostname.endswith((".", "-")):
            return False
        return parsed.scheme in {"http", "https"}

    @property
    def available(self) -> bool:
        return bool(
            self.h3_vlm_enabled
            and self.endpoint_is_valid_http(self.h3_vlm_endpoint)
            and self.h3_vlm_model.strip()
        )

    def public_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.h3_vlm_enabled),
            "endpoint_configured": bool(self.h3_vlm_endpoint.strip()),
            "endpoint_valid": self.endpoint_is_valid_http(self.h3_vlm_endpoint),
            "model_configured": bool(self.h3_vlm_model.strip()),
            "api_key_configured": bool(self.h3_vlm_api_key and self.h3_vlm_api_key.get_secret_value()),
            "available": self.available,
            "timeout_seconds": self.timeout_seconds,
        }


class GroqSettings(BaseEnvSettings):
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_timeout: float = Field(default=120.0, ge=5.0)

    @property
    def available(self) -> bool:
        return bool(
            self.groq_api_key is not None
            and self.groq_api_key.get_secret_value().strip()
            and self.groq_model.strip()
            and self.groq_base_url.strip().startswith(("http://", "https://"))
        )

    def public_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "model_configured": bool(self.groq_model.strip()),
            "api_key_configured": bool(
                self.groq_api_key and self.groq_api_key.get_secret_value().strip()
            ),
        }


class ComfyUISettings(BaseEnvSettings):
    h3_comfyui_url: str = "http://127.0.0.1:8188"
    h3_comfyui_startup_timeout_seconds: float = Field(default=300.0, gt=0)
    h3_comfyui_request_timeout_seconds: float = Field(default=60.0, gt=0)
    h3_comfyui_job_timeout_seconds: float = Field(default=14400.0, gt=0)
    h3_comfyui_request_retries: int = Field(default=3, ge=0)


class Settings(BaseModel):
    """Aggregated non-secret settings view for startup diagnostics and components."""
    model_config = ConfigDict(extra="forbid")

    app: AppEnvSettings = Field(default_factory=AppEnvSettings)
    director: DirectorEnvSettings = Field(default_factory=DirectorEnvSettings)
    vlm: VLMSettings = Field(default_factory=VLMSettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    comfyui: ComfyUISettings = Field(default_factory=ComfyUISettings)


def get_settings() -> Settings:
    return Settings()


def get_vlm_settings() -> VLMSettings:
    return get_settings().vlm


def get_director_env_settings() -> DirectorEnvSettings:
    return get_settings().director


def get_groq_settings() -> GroqSettings:
    return get_settings().groq


def get_comfyui_settings() -> ComfyUISettings:
    return get_settings().comfyui
