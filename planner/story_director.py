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
    ProductionDialogue,
    ProductionPlan,
    ProductionScene,
    ProductionShot,
    clean_provider_schema,
)


class ProductionOverview(BaseModel):
    """First conversion call: identities and scene breakdown; shots are separate."""
    title: str = ""
    characters: list[ProductionCharacter] = Field(default_factory=list)
    scenes: list[ProductionScene] = Field(default_factory=list)


class ShotDraft(BaseModel):
    """Lean shot the LLM must write; remaining ProductionShot fields default or are inherited
    from the scene by the compiler. Keeps 12-shot responses inside the local context window."""
    shot_id: str = Field(min_length=1)
    scene_id: str = Field(min_length=1)
    shot_number: int = Field(ge=1, le=PRODUCTION_SHOTS_PER_SCENE)
    character_ids: list[str] = Field(default_factory=list)
    action_character_ids: list[str] = Field(default_factory=list)
    action: str = ""
    visual_prompt: str = ""
    camera_shot: str = ""
    camera_angle: str = ""
    camera_movement: str = ""
    lens_and_depth_of_field: str = ""
    lighting: str = ""
    mood: str = ""
    dialogue_events: list[ProductionDialogue] = Field(default_factory=list)
    continuity_notes: str = ""


class ProductionShotBatch(BaseModel):
    shots: list[ShotDraft] = Field(default_factory=list)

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
            "story and convert it into production JSON. "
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
            "invent plot events. Keep every spoken line verbatim and short enough for one 5.17 second shot "
            "(about 10 words at most for one event); split a longer line across consecutive shots and set "
            "continues_to_next_shot / continues_from_previous_shot. Every shot must fill camera_shot, "
            "camera_movement, lens_and_depth_of_field, lighting and mood. Only name a speaker who is a "
            "registered character_id unless the line is voice_over, remote or recorded. Return JSON matching the schema."
        )

    @staticmethod
    def _resolver(characters: list[ProductionCharacter]):
        table: dict[str, str] = {}
        ambiguous: dict[str, set[str]] = {}
        for item in characters:
            for key in [item.character_id, item.name, *item.aliases]:
                raw = str(key).strip()
                if not raw:
                    continue
                normalized = raw.lower()
                existing = table.get(normalized)
                if existing and existing != item.character_id:
                    ambiguous.setdefault(normalized, {existing}).add(item.character_id)
                else:
                    table[normalized] = item.character_id

        def resolve(value: str) -> str:
            normalized = str(value).strip().lower()
            if normalized in ambiguous:
                ids = sorted(ambiguous[normalized])
                raise ValueError(
                    f"Ambiguous character name/alias {value!r} maps to multiple characters: {ids}"
                )
            return table.get(normalized, str(value).strip())

        return resolve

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
            creative=True,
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
        try:
            return self._convert(backend, story, title, progress_callback)
        finally:
            unload = getattr(backend, "unload", None) or getattr(backend, "close", None)
            if callable(unload):
                try:
                    unload()
                except Exception:
                    pass

    def _convert(self, backend, story, title, progress_callback) -> ProductionPlan:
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
        resolve = self._resolver(overview.characters)
        for scene in overview.scenes:
            scene.character_ids = list(dict.fromkeys(resolve(c) for c in scene.character_ids))
        overview.scenes = sorted(overview.scenes, key=lambda item: int(item.scene_number))
        if [item.scene_number for item in overview.scenes] != list(range(1, PRODUCTION_SCENE_COUNT + 1)):
            raise ValueError("Qwen scene conversion must return scene_number values 1..12.")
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
                "dialogue_limit": "about 10 words per dialogue event (124-frame / 5.17s baseline)",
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
            scene_by_id = {scene.scene_id: scene for scene in overview.scenes}
            for draft in batch.shots:
                data = draft.model_dump(mode="python")
                data["character_ids"] = list(dict.fromkeys(resolve(c) for c in data["character_ids"]))
                resolved_action_ids = list(dict.fromkeys(resolve(c) for c in data["action_character_ids"]))
                not_visible = [c for c in resolved_action_ids if c not in data["character_ids"]]
                if not_visible:
                    raise ValueError(
                        f"Qwen shot {data['shot_id']} assigns action to character(s) not visible: {not_visible}"
                    )
                data["action_character_ids"] = resolved_action_ids
                for event in data["dialogue_events"]:
                    event["speaker_id"] = resolve(event["speaker_id"])
                known = {c.character_id for c in overview.characters}
                scene = scene_by_id[data["scene_id"]]
                # A visible, registered character implies scene presence.
                for cid in data["character_ids"]:
                    if cid not in known:
                        raise ValueError(f"Qwen shot {data['shot_id']} references unregistered character {cid!r}.")
                    if cid not in scene.character_ids:
                        scene.character_ids.append(cid)
                all_shots.append(ProductionShot.model_validate(data))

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
