"""Canonical production-plan JSON shared by every input mode.

The schema is the boundary between story providers (Groq/local Qwen/manual JSON)
and the existing H3 renderer. It intentionally contains no story-generation
workflow, critic, semantic repair or duplicate blueprint hierarchy.
"""
from __future__ import annotations

import json
import re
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


# Shot vocabulary, taken from MiniMax's H3 prompt guide. Story providers pick from these lists and the H3
# prompt compiler turns each pick into a sentence; imported JSON may also use free text for framing.
CAMERA_SHOTS = (
    "extreme close-up", "close-up", "medium close-up", "medium shot", "medium-wide shot", "full shot",
    "wide shot", "extreme wide shot", "over-the-shoulder shot", "two-shot", "point-of-view shot",
)
CAMERA_ANGLES = ("eye level", "low angle", "high angle", "overhead", "ground level", "dutch angle")
CAMERA_MOVES = (
    "static shot", "push in", "pull out", "zoom in", "zoom out", "pan left", "pan right", "truck left",
    "truck right", "tilt up", "tilt down", "pedestal up", "pedestal down", "arc shot", "tracking shot",
    "shake slightly", "shake strongly", "roll clockwise", "roll counterclockwise",
)
CAMERA_AMPLITUDES = ("normal", "small", "large")
CAMERA_SPEEDS = ("normal", "slow", "fast")
PLAYBACK_SPEEDS = ("normal", "slow motion", "fast motion")
TRANSITIONS = ("cut", "dissolve", "fade")
CONTINUITY_MODES = ("chained", "anchored", "hard_cut", "independent", "scene_reset")
SCREEN_POSITIONS = ("left", "center-left", "center", "center-right", "right")
SCREEN_DEPTHS = ("foreground", "midground", "background")
SCREEN_FACINGS = ("toward camera", "away from camera", "screen left", "screen right")
SCREEN_MOVEMENTS = (
    "still", "moving screen left", "moving screen right", "toward camera", "away from camera",
    "entering from left", "entering from right", "exiting left", "exiting right",
)
_CHOICE_ALIASES = {
    "slowmo": "slow motion", "slowmotion": "slow motion", "fastmo": "fast motion",
    "fastmotion": "fast motion", "crossdissolve": "dissolve", "fadein": "fade", "fadetoblack": "fade",
}


def normalize_choice(value: Any, allowed: tuple[str, ...], default: str = "") -> str:
    """The listed spelling of a choice; "" for the default or for anything not listed."""
    def key(text: Any) -> str:
        return re.sub(r"[^a-z0-9]", "", str(text or "").casefold())

    wanted = key(_CHOICE_ALIASES.get(key(value), value))
    found = next((item for item in allowed if key(item) == wanted), "")
    return "" if found == default else found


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


def _validate_source_paragraph_ids(value: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in value or []:
        pid = str(item or "").strip()
        if not pid:
            continue
        if not (pid.startswith("P") and pid[1:].isdigit()) or int(pid[1:]) < 1:
            raise ValueError(f"invalid source paragraph id {pid!r}; expected P1, P2, ...")
        if pid not in cleaned:
            cleaned.append(pid)
    return cleaned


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


class ProductionProp(ProductionModel):
    """One physical object with a stable id, so two wordings never become two props."""

    prop_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)


class ProductionBlocking(ProductionModel):
    """Where one on-screen character is in the frame, so screen direction holds from shot to shot."""

    character_id: str = Field(min_length=1)
    position: str = ""
    depth: str = ""
    facing: str = ""
    movement: str = ""


class ProductionStateChange(ProductionModel):
    """What the story says changes during a shot, and the passage that says so."""

    entity: str = Field(min_length=1)
    state: str = Field(min_length=1)
    source_paragraph: str = ""


def prop_key(value: Any) -> str:
    """Comparable form of a prop name: every word except articles and possessives."""
    words = re.findall(r"[a-z0-9]+", str(value or "").casefold())
    return " ".join(word for word in words if word not in {"the", "a", "an", "her", "his", "their"})


class PropRegistry:
    """Resolves any wording of a registered prop (id, name, alias) to its one canonical name."""

    def __init__(self, props: Any = None):
        self.names: dict[str, str] = {}
        self.wordings: dict[str, set[str]] = {}
        for item in props or []:
            data = item if isinstance(item, dict) else item.model_dump()
            name = str(data.get("name", "") or "").strip()
            canonical = prop_key(name)
            if not canonical:
                continue
            for value in (data.get("prop_id"), name, *(data.get("aliases") or [])):
                key = prop_key(value)
                if key:
                    self.names.setdefault(key, name)
                    self.wordings.setdefault(canonical, set()).add(key)

    def name(self, value: Any) -> str:
        """Canonical name, or the value unchanged when it is not a registered prop."""
        key = prop_key(value)
        if key in self.names:
            return self.names[key]
        # "mug" means "chipped blue mug" only when no other registered prop could be meant.
        matches = {name for known, name in self.names.items() if key and known.endswith(" " + key)}
        return matches.pop() if len(matches) == 1 else str(value or "").strip()

    def key(self, value: Any) -> str:
        return prop_key(self.name(value))

    def state_entry(self, raw: Any) -> str:
        """Rewrite 'wording:state' to use the canonical prop name."""
        name, separator, state = str(raw or "").strip().partition(":")
        return f"{self.name(name)}:{state.strip()}" if separator else self.name(name)

    def states(self, values: Any) -> dict[str, str]:
        result: dict[str, str] = {}
        for raw in values or []:
            name, separator, state = str(raw or "").strip().partition(":")
            key = self.key(name)
            if key:
                result[key] = state.strip().casefold() if separator else "present"
        return result

    def mentioned(self, key: str, text: str) -> bool:
        """True when any wording of the prop, or its head noun, occurs in the text."""
        words = " " + " ".join(re.findall(r"[a-z0-9]+", str(text or "").casefold())) + " "
        return any(
            f" {wording} " in words or wording.split()[-1] in words
            for wording in (self.wordings.get(key) or {key}) if wording
        )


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
    wardrobe: dict[str, str] = Field(
        default_factory=dict,
        description="Outfit worn in this scene, keyed by character_id; only for characters whose clothes differ from their usual clothing.",
    )
    environment_details: list[str] = Field(default_factory=list)
    key_props: list[str] = Field(default_factory=list)
    source_paragraphs: list[str] = Field(default_factory=list)

    @field_validator("source_paragraphs")
    @classmethod
    def validate_source_paragraphs(cls, value: list[str]) -> list[str]:
        return _validate_source_paragraph_ids(value)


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
    camera_shot: str = ""
    camera_angle: str = ""
    camera_movement: str = ""
    lens_and_depth_of_field: str = ""
    composition_notes: str = ""
    lighting: str = ""
    color_temperature: str = ""
    mood: str = ""
    visual_prompt: str = Field(min_length=1)
    background_description: str = ""
    dialogue_events: list[ProductionDialogue] = Field(default_factory=list)
    continuity_notes: str = ""
    continuity_character_ids: list[str] = Field(default_factory=list)
    continuity_environment_refs: list[str] = Field(default_factory=list)
    continuity_props_start: list[str] = Field(default_factory=list)
    continuity_props_end: list[str] = Field(default_factory=list)
    source_paragraphs: list[str] = Field(default_factory=list)

    @field_validator("source_paragraphs")
    @classmethod
    def validate_source_paragraphs(cls, value: list[str]) -> list[str]:
        return _validate_source_paragraph_ids(value)
    continuity_start_state: dict[str, Any] = Field(default_factory=dict)
    continuity_end_state: dict[str, Any] = Field(default_factory=dict)
    state_changes: list[ProductionStateChange] = Field(default_factory=list)
    duration_seconds: float = Field(default=124 / 24, gt=0)
    time_of_day: str = ""
    weather: str = ""
    location: str = ""
    negative_prompt: str = ""
    overall_soundscape: str = ""
    non_diegetic_music: str = ""
    # Optional direction. Blank means the H3 default, so older plans load unchanged.
    camera_amplitude: str = ""
    camera_speed: str = ""
    camera_target: str = ""
    playback_speed: str = ""
    blocking: list[ProductionBlocking] = Field(default_factory=list)
    on_screen_text: str = ""
    continuity_mode: str = ""
    transition_in: str = ""

    @field_validator("camera_amplitude")
    @classmethod
    def normalize_amplitude(cls, value: str) -> str:
        return normalize_choice(value, CAMERA_AMPLITUDES, "normal")

    @field_validator("camera_speed")
    @classmethod
    def normalize_camera_speed(cls, value: str) -> str:
        return normalize_choice(value, CAMERA_SPEEDS, "normal")

    @field_validator("playback_speed")
    @classmethod
    def normalize_playback_speed(cls, value: str) -> str:
        return normalize_choice(value, PLAYBACK_SPEEDS, "normal")

    @field_validator("transition_in")
    @classmethod
    def normalize_transition(cls, value: str) -> str:
        return normalize_choice(value, TRANSITIONS, "cut")

    @field_validator("continuity_mode")
    @classmethod
    def normalize_continuity(cls, value: str) -> str:
        return normalize_choice(value, CONTINUITY_MODES)

    @field_validator("action", "visual_prompt")
    @classmethod
    def require_nonblank_creative_text(cls, value: str) -> str:
        value = str(value).strip()
        if not value:
            raise ValueError("action and visual_prompt must not be empty")
        return value


class ProductionPlan(ProductionModel):
    schema_version: str = PRODUCTION_SCHEMA_VERSION
    title: str = ""
    story: str = ""
    visual_style: str = Field(default="", description="One art style for the whole film, for example '2D anime, cel shading'.")
    characters: list[ProductionCharacter] = Field(default_factory=list)
    scenes: list[ProductionScene] = Field(default_factory=list)
    shots: list[ProductionShot] = Field(default_factory=list)
    props: list[ProductionProp] = Field(default_factory=list)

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
            if shot.source_paragraphs:
                scene_paragraphs = set(scene_by_id[shot.scene_id].source_paragraphs or [])
                unknown_paragraphs = [
                    pid for pid in shot.source_paragraphs if pid not in scene_paragraphs
                ]
                if unknown_paragraphs:
                    raise ValueError(
                        f"shot {shot.shot_id} references source paragraphs outside its scene: "
                        f"{unknown_paragraphs}"
                    )
            cast_missing_from_scene = [
                cid for cid in shot.character_ids if cid not in scene_cast
            ]
            if cast_missing_from_scene:
                raise ValueError(
                    f"shot {shot.shot_id} visible characters are missing from scene "
                    f"{shot.scene_id} character_ids: {cast_missing_from_scene}"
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
    if data.get("preview_ready") and data.get("production_id"):
        data = _from_preview(data)
    return ProductionPlan.model_validate(data)


def _from_preview(data: dict[str, Any]) -> dict[str, Any]:
    """Reduce an exported story_preview.json back to the input contract, so it can be imported again.

    The compiler's render fields are dropped and rebuilt on import; pasted JSON
    from anywhere else stays strictly validated.
    """
    def keep(item: Any, model: type[BaseModel]) -> Any:
        if not isinstance(item, dict):
            return item
        return {key: value for key, value in item.items() if key in model.model_fields}

    plan = keep(data, ProductionPlan)
    plan["characters"] = [keep(item, ProductionCharacter) for item in data.get("characters", []) or []]
    plan["scenes"] = [keep(item, ProductionScene) for item in data.get("scenes", []) or []]
    shots, counts = [], {}
    for raw in data.get("shots", []) or []:
        shot = keep(raw, ProductionShot)
        scene_id = shot.get("scene_id")
        counts[scene_id] = counts.get(scene_id, 0) + 1
        shot.setdefault("shot_number", counts[scene_id])
        shot["dialogue_events"] = [keep(e, ProductionDialogue) for e in shot.get("dialogue_events", []) or []]
        shot["state_changes"] = [keep(e, ProductionStateChange) for e in shot.get("state_changes", []) or []]
        # Reference files belong to the old production; new ones are built on import.
        for key in ("reference_images", "reference_videos", "reference_audio", "reference_audio_paths"):
            shot.pop(key, None)
        shots.append(shot)
    plan["shots"] = shots
    plan["props"] = [keep(item, ProductionProp) for item in data.get("props", []) or []]
    return plan


def production_json_schema() -> dict[str, Any]:
    return ProductionPlan.json_schema_for_vllm()
