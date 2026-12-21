"""Local-Qwen story interpretation into the shared production JSON.

Qwen reads a supplied story and returns the same production plan used by Groq and
manual JSON import. It does not write a new story, critique itself or run a
semantic repair loop.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, model_validator

from planner.config import (
    DIRECTOR_SHOT_TEMPERATURE,
    DIRECTOR_SHOT_TOP_P,
    DIRECTOR_CONVERSION_MAX_TOKENS,
)
from planner.production_schema import (
    PRODUCTION_SHOTS_PER_SCENE,
    PRODUCTION_SCENE_COUNT,
    ProductionCharacter,
    ProductionPlan,
    ProductionScene,
    ProductionShot,
    clean_provider_schema,
)


class ProductionOverview(BaseModel):
    """First conversion call: identities and scene breakdown; shots are separate."""
    title: str = ""
    story: str = ""
    characters: list[ProductionCharacter] = Field(default_factory=list)
    scenes: list[ProductionScene] = Field(default_factory=list)


class ProductionShotBatch(BaseModel):
    shots: list[ProductionShot] = Field(default_factory=list)

    @model_validator(mode="after")
    def batch_shape(self):
        if len(self.shots) != PRODUCTION_SHOTS_PER_SCENE * 4:
            raise ValueError("each shot batch must contain exactly 12 shots (four scenes x three shots)")
        return self


class StoryDirector:
    """Convert an existing story using local Qwen through the existing vLLM runtime."""

    BATCHES = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12))

    def __init__(self, backend: Any | None = None):
        self.backend = backend

    def _backend(self):
        if self.backend is None:
            from planner.qwen_director_runtime import LocalQwenClient

            self.backend = LocalQwenClient(Path(__file__).resolve().parents[1])
        return self.backend

    @staticmethod
    def _overview_system_prompt() -> str:
        return (
            "You are a cinematic story interpreter, not a story writer. Read the supplied completed "
            "story and convert it into production JSON. Preserve the supplied story verbatim in `story`. "
            "Identify only characters explicitly present in the story; give each a stable character_id. "
            "Create exactly 12 ordered scenes with scene_number 1..12, preserving locations, chronology and "
            "dialogue meaning. Do not add, remove or rewrite story events. Return JSON matching the schema."
        )

    @staticmethod
    def _shot_system_prompt() -> str:
        return (
            "You are a cinematic shot director, not a story writer. For the supplied four scenes, create "
            "exactly three production shots per scene (12 total). Preserve the supplied story, characters, "
            "scene order, dialogue and continuity. Use stable character_ids from the supplied roster. "
            "action_character_ids must be a subset of character_ids and may be empty when nobody acts; "
            "use [] for a truly character-free environment/object shot. Camera direction is allowed; do not "
            "invent plot events. Return JSON matching the schema."
        )

    @staticmethod
    def _call_json(backend: Any, system: str, user: str, schema: dict, call_name: str) -> dict:
        if not hasattr(backend, "_chat_json"):
            raise RuntimeError("Local Qwen story director backend does not expose _chat_json.")
        if getattr(backend, "_vllm_session", None) is None and hasattr(backend, "load"):
            backend.load()
        return backend._chat_json(
            system,
            user,
            temperature=DIRECTOR_SHOT_TEMPERATURE,
            top_p=DIRECTOR_SHOT_TOP_P,
            call_name=call_name,
            max_completion=DIRECTOR_CONVERSION_MAX_TOKENS,
            json_mode=True,
            disable_thinking=True,
            response_schema=schema,
        )

    def convert_story(
        self,
        story: str,
        *,
        title: str = "",
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> ProductionPlan:
        story = str(story or "").strip()
        if not story:
            raise ValueError("A completed story is required for local-Qwen conversion.")
        backend = self._backend()

        def progress(stage: str, detail: str = "") -> None:
            if callable(progress_callback):
                progress_callback(stage, detail)

        progress("Interpreting story", "characters, scenes and continuity")
        overview_raw = self._call_json(
            backend,
            self._overview_system_prompt(),
            json.dumps({"story": story}, ensure_ascii=False),
            clean_provider_schema(ProductionOverview.model_json_schema()),
            "story_director_overview",
        )
        overview = ProductionOverview.model_validate(overview_raw)
        if len(overview.scenes) != PRODUCTION_SCENE_COUNT:
            raise ValueError(f"Qwen scene conversion must return exactly {PRODUCTION_SCENE_COUNT} scenes.")
        overview.scenes = sorted(overview.scenes, key=lambda item: int(item.scene_number))
        if [item.scene_number for item in overview.scenes] != list(range(1, PRODUCTION_SCENE_COUNT + 1)):
            raise ValueError("Qwen scene conversion must return scene_number values 1..12.")
        # Preserve the user's exact story; Qwen may not rewrite or replace it.
        overview.story = story
        if title:
            overview.title = title

        all_shots: list[ProductionShot] = []
        for batch_index, scene_numbers in enumerate(self.BATCHES, 1):
            progress("Planning shots", f"scenes {scene_numbers[0]:02d}-{scene_numbers[-1]:02d}")
            scenes = [
                scene.model_dump(mode="python")
                for number in scene_numbers
                for scene in [overview.scenes[number - 1]]
            ]
            payload = {
                "story": story,
                "characters": [item.model_dump(mode="python") for item in overview.characters],
                "scenes": scenes,
            }
            batch_raw = self._call_json(
                backend,
                self._shot_system_prompt(),
                json.dumps(payload, ensure_ascii=False),
                clean_provider_schema(ProductionShotBatch.model_json_schema()),
                f"story_director_shots_{batch_index}",
            )
            batch = ProductionShotBatch.model_validate(batch_raw)
            expected_scene_ids = {scene["scene_id"] for scene in scenes}
            for shot in batch.shots:
                if shot.scene_id not in expected_scene_ids:
                    raise ValueError(f"Qwen shot references scene_id outside the requested batch: {shot.scene_id!r}")
            counts = {scene_id: 0 for scene_id in expected_scene_ids}
            for shot in batch.shots:
                counts[shot.scene_id] += 1
            if set(counts.values()) != {PRODUCTION_SHOTS_PER_SCENE}:
                raise ValueError("Qwen must return exactly three shots for each requested scene.")
            all_shots.extend(batch.shots)

        scene_order = {scene.scene_id: int(scene.scene_number) for scene in overview.scenes}
        all_shots.sort(key=lambda shot: (scene_order.get(shot.scene_id, 0), int(shot.shot_number)))
        plan = ProductionPlan(
            title=overview.title or title,
            story=story,
            characters=overview.characters,
            scenes=overview.scenes,
            shots=all_shots,
        )
        progress("Production JSON ready", f"{len(plan.scenes)} scenes, {len(plan.shots)} shots")
        return plan
