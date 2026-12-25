"""Canonical production-plan JSON shared by every input mode.

The schema is the boundary between story providers (Groq/local Qwen/manual JSON)
and the existing H3 renderer. It intentionally contains no story-generation
workflow, critic, semantic repair or duplicate blueprint hierarchy.
"""
from __future__ import annotations

import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from planner.config import DIRECTOR_SHOTS_PER_SCENE, DIRECTOR_STORY_SCENES

PRODUCTION_SCHEMA_VERSION = "1.0"
# runtime_versions.yaml (production.scene_count / shots_per_scene) is the
# single source of truth; planner.config resolves and validates it.
PRODUCTION_SCENE_COUNT = int(DIRECTOR_STORY_SCENES)
PRODUCTION_SHOTS_PER_SCENE = int(DIRECTOR_SHOTS_PER_SCENE)
PRODUCTION_SHOT_COUNT = PRODUCTION_SCENE_COUNT * PRODUCTION_SHOTS_PER_SCENE


def clean_provider_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip keywords rejected by the pinned vLLM structured-output backend."""
    import copy
    cleaned = copy.deepcopy(schema)

    def clean(node: Any) -> Any:
        if isinstance(node, dict):
            node.pop("uniqueItems", None)
            if isinstance(node.get("title"), str):
                node.pop("title")  # auto-generated labels only cost prompt tokens
            for value in list(node.values()):
                clean(value)
        elif isinstance(node, list):
            for item in node:
                clean(item)
        return node

    return clean(cleaned)


class DeliveryType(str, Enum):
    IN_PERSON = "in_person"
    REMOTE = "remote"
    VOICE_OVER = "voice_over"
    RECORDED = "recorded"
    INNER_MONOLOGUE = "inner_monologue"


class ProductionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    @classmethod
    def json_schema_for_vllm(cls) -> dict[str, Any]:
        """Return a provider-compatible schema (no vLLM-unsupported keywords)."""
        return clean_provider_schema(cls.model_json_schema())


class ProductionCharacter(ProductionModel):
    character_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    role: str = "story character"
    personality: str = ""
    voice_profile: dict[str, Any] = Field(default_factory=dict)
    embodiment: str = ""
    appearance: dict[str, Any] = Field(default_factory=dict)
    clothing: dict[str, Any] = Field(default_factory=dict)
    distinctive_features: list[str] = Field(default_factory=list)
    continuity_rules: list[str] = Field(default_factory=list)

    @field_validator("character_id", "name")
    @classmethod
    def strip_identity(cls, value: str) -> str:
        value = str(value).strip()
        if not value:
            raise ValueError("character identity fields must not be empty")
        return value


class ProductionScene(ProductionModel):
    scene_id: str = Field(min_length=1)
    scene_number: int = Field(ge=1, le=PRODUCTION_SCENE_COUNT)
    location: str = ""
    time_of_day: str = ""
    weather: str = ""
    description: str = ""
    character_ids: list[str] = Field(default_factory=list)
    continuity_notes: str = ""
    atmosphere: str = ""
    mood: str = ""
    transition_from_previous: str = ""
    environment_details: list[str] = Field(default_factory=list)
    key_props: list[str] = Field(default_factory=list)


class ProductionDialogue(ProductionModel):
    dialogue_id: str = ""
    source_dialogue_id: str = ""
    speaker_id: str = Field(min_length=1)
    speaker: str = ""
    text: str = Field(min_length=1)
    delivery: DeliveryType = DeliveryType.IN_PERSON
    continues_from_previous_shot: bool = False
    continues_to_next_shot: bool = False


class ProductionShot(ProductionModel):
    shot_id: str = Field(min_length=1)
    scene_id: str = Field(min_length=1)
    shot_number: int = Field(ge=1, le=PRODUCTION_SHOTS_PER_SCENE)
    character_ids: list[str] = Field(default_factory=list)
    action_character_ids: list[str] = Field(default_factory=list)
    action: str = Field(min_length=1)
    camera_shot: str = Field(min_length=1)
    camera_angle: str = Field(min_length=1)
    camera_movement: str = Field(min_length=1)
    lens_and_depth_of_field: str = Field(min_length=1)
    composition_notes: str = ""
    lighting: str = Field(min_length=1)
    color_temperature: str = ""
    mood: str = Field(min_length=1)
    visual_prompt: str = Field(min_length=1)
    background_description: str = Field(min_length=1)
    dialogue_events: list[ProductionDialogue] = Field(default_factory=list)
    continuity_notes: str = ""
    continuity_character_ids: list[str] = Field(default_factory=list)
    continuity_environment_refs: list[str] = Field(default_factory=list)
    continuity_props_start: list[str] = Field(default_factory=list)
    continuity_props_end: list[str] = Field(default_factory=list)
    source_event_ids: list[str] = Field(default_factory=list)
    continuity_start_state: dict[str, Any]
    continuity_end_state: dict[str, Any]
    duration_seconds: float = Field(default=124 / 24, gt=0)
    time_of_day: str = ""
    weather: str = ""
    location: str = ""
    negative_prompt: str = ""
    overall_soundscape: str = Field(min_length=1)
    non_diegetic_music: str = Field(min_length=1)

    @field_validator(
        "action", "camera_shot", "camera_angle", "camera_movement", "lens_and_depth_of_field",
        "lighting", "mood", "visual_prompt", "background_description", "overall_soundscape",
        "non_diegetic_music",
    )
    @classmethod
    def require_nonblank_creative_text(cls, value: str) -> str:
        value = str(value).strip()
        if not value:
            raise ValueError("required H3 creative fields must not be empty; use an explicit value such as 'None' when applicable")
        return value

    @model_validator(mode="after")
    def require_render_fields(self):
        if not self.continuity_start_state:
            raise ValueError(f"shot {self.shot_id} is missing provider-authored continuity_start_state")
        if not self.continuity_end_state:
            raise ValueError(f"shot {self.shot_id} is missing provider-authored continuity_end_state")
        return self


class ProductionSourceEvent(ProductionModel):
    """Ordered story event extracted from the source story for coverage review."""

    event_id: str = Field(min_length=1)
    order: int = Field(ge=1)
    summary: str = Field(min_length=1)
    source_passage: str = ""
    scene_id: str = ""
    character_ids: list[str] = Field(default_factory=list)
    props: list[str] = Field(default_factory=list)


class ProductionPlan(ProductionModel):
    schema_version: str = PRODUCTION_SCHEMA_VERSION
    title: str = ""
    story: str = ""
    characters: list[ProductionCharacter] = Field(default_factory=list)
    scenes: list[ProductionScene] = Field(default_factory=list)
    shots: list[ProductionShot] = Field(default_factory=list)
    source_events: list[ProductionSourceEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_production_graph(self):
        if str(self.schema_version) != PRODUCTION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported production schema_version {self.schema_version!r}; "
                f"expected {PRODUCTION_SCHEMA_VERSION!r}"
            )
        character_ids = [item.character_id for item in self.characters]
        if len(character_ids) != len(set(character_ids)):
            raise ValueError("character_ids must be unique")
        known_characters = set(character_ids)
        scene_ids = [item.scene_id for item in self.scenes]
        if len(scene_ids) != len(set(scene_ids)):
            raise ValueError("scene_ids must be unique")
        shot_ids = [item.shot_id for item in self.shots]
        if len(shot_ids) != len(set(shot_ids)):
            raise ValueError("shot_ids must be unique")
        if len(self.scenes) != PRODUCTION_SCENE_COUNT:
            raise ValueError(f"production plan must contain exactly {PRODUCTION_SCENE_COUNT} scenes")
        if len(self.shots) != PRODUCTION_SHOT_COUNT:
            raise ValueError(f"production plan must contain exactly {PRODUCTION_SHOT_COUNT} shots")
        scene_order = [item.scene_number for item in self.scenes]
        if sorted(scene_order) != list(range(1, PRODUCTION_SCENE_COUNT + 1)):
            raise ValueError("scene_number values must be exactly 1..12")
        known_scenes = set(scene_ids)
        character_by_id = {character.character_id: character for character in self.characters}
        scene_by_id = {scene.scene_id: scene for scene in self.scenes}
        voice_only_ids = {
            cid
            for cid, character in character_by_id.items()
            if str(character.embodiment or "").strip().lower() == "voice_only"
        }
        for scene in self.scenes:
            unknown = [cid for cid in scene.character_ids if cid not in known_characters]
            if unknown:
                raise ValueError(f"scene {scene.scene_id} references unknown character_ids {unknown}")
        event_ids = [event.event_id for event in self.source_events]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("source event_ids must be unique")
        for event in self.source_events:
            if event.scene_id and event.scene_id not in known_scenes:
                raise ValueError(
                    f"source event {event.event_id} references unknown scene_id {event.scene_id}"
                )
            unknown_event_characters = [
                cid for cid in event.character_ids if cid not in known_characters
            ]
            if unknown_event_characters:
                raise ValueError(
                    f"source event {event.event_id} references unknown character_ids {unknown_event_characters}"
                )
        known_event_ids = set(event_ids)
        per_scene: dict[str, set[int]] = {sid: set() for sid in scene_ids}
        for shot in self.shots:
            if shot.scene_id not in known_scenes:
                raise ValueError(f"shot {shot.shot_id} references unknown scene_id {shot.scene_id}")
            unknown = [cid for cid in shot.character_ids if cid not in known_characters]
            if unknown:
                raise ValueError(f"shot {shot.shot_id} references unknown character_ids {unknown}")
            unknown_action = [cid for cid in shot.action_character_ids if cid not in known_characters]
            if unknown_action:
                raise ValueError(f"shot {shot.shot_id} action_character_ids reference unknown characters {unknown_action}")
            unknown_continuity = [cid for cid in shot.continuity_character_ids if cid not in known_characters]
            if unknown_continuity:
                raise ValueError(f"shot {shot.shot_id} continuity_character_ids reference unknown characters {unknown_continuity}")
            if shot.shot_number in per_scene[shot.scene_id]:
                raise ValueError(f"scene {shot.scene_id} repeats shot_number {shot.shot_number}")
            per_scene[shot.scene_id].add(shot.shot_number)

            visible_voice_only = [cid for cid in shot.character_ids if cid in voice_only_ids]
            if visible_voice_only:
                raise ValueError(
                    f"shot {shot.shot_id} lists voice_only characters as visible: {visible_voice_only}"
                )
            action_voice_only = [cid for cid in shot.action_character_ids if cid in voice_only_ids]
            if action_voice_only:
                raise ValueError(
                    f"shot {shot.shot_id} lists voice_only characters as action actors: {action_voice_only}"
                )
            action_outside_visible = [
                cid for cid in shot.action_character_ids if cid not in shot.character_ids
            ]
            if action_outside_visible:
                raise ValueError(
                    f"shot {shot.shot_id} action_character_ids must be included in character_ids: "
                    f"{action_outside_visible}"
                )
            scene_cast = set(scene_by_id[shot.scene_id].character_ids)
            cast_missing_from_scene = [
                cid for cid in shot.character_ids if cid not in scene_cast
            ]
            if cast_missing_from_scene:
                raise ValueError(
                    f"shot {shot.shot_id} visible characters are missing from scene "
                    f"{shot.scene_id} character_ids: {cast_missing_from_scene}"
                )
            unknown_events = [
                event_id for event_id in shot.source_event_ids if event_id not in known_event_ids
            ]
            if unknown_events:
                raise ValueError(
                    f"shot {shot.shot_id} references unknown source_event_ids {unknown_events}"
                )
        for scene_id, numbers in per_scene.items():
            if numbers != {1, 2, 3}:
                raise ValueError(f"scene {scene_id} must have shot_number values 1,2,3")
        return self

    def to_runtime_plan(self) -> dict[str, Any]:
        """Convert the canonical production JSON to the existing H3 runtime shape."""
        payload = self.model_dump(mode="json")
        payload["characters"] = [
            {
                **dict(character),
                "character_id": character["character_id"],
                "name": character["name"],
                "aliases": list(character.get("aliases", []) or []),
            }
            for character in payload["characters"]
        ]
        for scene in payload["scenes"]:
            scene.setdefault("characters", [])
        for shot in payload["shots"]:
            shot.setdefault("characters", [])
            shot.setdefault("dialogue_events", [])
        payload["production_schema_version"] = self.schema_version
        payload["story"] = self.story
        return payload


def parse_production_json(raw: str | bytes) -> ProductionPlan:
    """Parse and validate pasted/provided production JSON."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    text = str(raw).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Production JSON is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Production JSON root must be an object.")
    return ProductionPlan.model_validate(data)


def production_json_schema() -> dict[str, Any]:
    return ProductionPlan.json_schema_for_vllm()
