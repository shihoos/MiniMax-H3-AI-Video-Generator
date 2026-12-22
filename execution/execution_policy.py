from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from pipeline.vram_profile import VRAMProfile, resolve_vram_profile, vram_config_from_runtime

ExecutionMode = Literal["production", "preview", "retake", "diagnostic"]


@dataclass(frozen=True)
class ExecutionPolicy:
    """Single immutable execution contract for every H3 execution mode."""

    mode: ExecutionMode = "production"
    turbo: bool = False
    upscale: bool = False
    live_preview: bool = True
    require_context_ir: bool = True
    run_visual_qa: bool = True
    auto_retake: bool = True
    max_auto_retries: int = 1
    vram_profile: VRAMProfile | None = None
    allow_preview_mode: bool = True
    allow_diagnostic_mode: bool = True
    allow_retake_mode: bool = True

    @classmethod
    def from_runtime(
        cls,
        *,
        mode: ExecutionMode = "production",
        turbo: bool = False,
        upscale: bool = False,
        gpu_id: int | None = None,
    ) -> "ExecutionPolicy":
        # Resolved once in planner.config: runtime_versions.yaml defaults plus
        # explicit H3_* environment overrides. Never re-read the raw YAML here.
        from planner.config import (
            H3_AUTO_RETAKE,
            H3_CONTEXT_IR_REQUIRED,
            H3_DIAGNOSTIC_EXECUTION_MODE,
            H3_LIVE_PREVIEW,
            H3_MAX_AUTO_RETAKES_PER_SHOT,
            H3_PREVIEW_EXECUTION_MODE,
            H3_QA_ENABLED,
            H3_RETAKE_EXECUTION_MODE,
            H3_SELECTIVE_RETAKE,
            H3_VLM_VISUAL_QA,
            RUNTIME,
        )

        max_retries = H3_MAX_AUTO_RETAKES_PER_SHOT
        allow_retake = bool(H3_RETAKE_EXECUTION_MODE)
        auto_retake = bool(
            H3_AUTO_RETAKE
            and H3_SELECTIVE_RETAKE
            and H3_QA_ENABLED
            and allow_retake
        )
        vram_profile = resolve_vram_profile(
            vram_config_from_runtime(RUNTIME),
            gpu_id=gpu_id,
        )
        return cls(
            mode=mode,
            turbo=bool(turbo),
            upscale=bool(upscale),
            live_preview=bool(H3_LIVE_PREVIEW),
            require_context_ir=bool(H3_CONTEXT_IR_REQUIRED),
            run_visual_qa=bool(H3_VLM_VISUAL_QA and H3_QA_ENABLED),
            auto_retake=auto_retake,
            max_auto_retries=max_retries if auto_retake else 0,
            vram_profile=vram_profile,
            allow_preview_mode=bool(H3_PREVIEW_EXECUTION_MODE),
            allow_diagnostic_mode=bool(H3_DIAGNOSTIC_EXECUTION_MODE),
            allow_retake_mode=allow_retake,
        ).for_mode(mode)

    def for_mode(self, mode: ExecutionMode) -> "ExecutionPolicy":
        requested = str(mode)
        if requested not in {"production", "preview", "retake", "diagnostic"}:
            raise ValueError(f"Unsupported execution mode: {requested!r}")
        if requested == "preview" and not self.allow_preview_mode:
            raise RuntimeError("Preview execution mode is disabled by runtime configuration.")
        if requested == "diagnostic" and not self.allow_diagnostic_mode:
            raise RuntimeError("Diagnostic execution mode is disabled by runtime configuration.")
        if requested == "retake" and not self.allow_retake_mode:
            raise RuntimeError("Retake execution mode is disabled by runtime configuration.")
        if requested == "preview":
            return replace(self, mode="preview", upscale=False, auto_retake=False, max_auto_retries=0)
        if requested == "diagnostic":
            return replace(self, mode="diagnostic", upscale=False, live_preview=False, run_visual_qa=False, auto_retake=False, max_auto_retries=0)
        if requested == "retake":
            return replace(self, mode="retake", auto_retake=False, max_auto_retries=0)
        return replace(self, mode="production")

    def visual_qa_enabled(self) -> bool:
        """Authoritative runtime gate for all visual QA and retake decisions."""
        return bool(self.run_visual_qa and self.mode != "diagnostic")

    def as_dict(self) -> dict:
        """Return the resolved immutable execution contract for diagnostics/manifests."""
        profile = self.vram_profile
        return {
            "mode": self.mode,
            "turbo": self.turbo,
            "upscale": self.upscale,
            "live_preview": self.live_preview,
            "require_context_ir": self.require_context_ir,
            "run_visual_qa": self.run_visual_qa,
            "visual_qa_enabled": self.visual_qa_enabled(),
            "auto_retake": self.auto_retake,
            "max_auto_retries": self.max_auto_retries,
            "allow_preview_mode": self.allow_preview_mode,
            "allow_diagnostic_mode": self.allow_diagnostic_mode,
            "allow_retake_mode": self.allow_retake_mode,
            "vram_profile": ({
                "name": profile.name,
                "cpu_vae": profile.cpu_vae,
                "async_offload_streams": profile.async_offload_streams,
                "disable_pinned_memory": profile.disable_pinned_memory,
                "fast_disk": profile.fast_disk,
            } if profile is not None else None),
        }
