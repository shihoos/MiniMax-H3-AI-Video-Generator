"""Convert a supplied story into the shared 12-scene / 36-shot production JSON.

The story is authored upstream (Groq or manual input). Local Qwen only performs
bounded structural conversion: one compact cast/scene extraction, followed by
three small shot-direction batches. It never rewrites the story, reviews itself,
or runs a repair/retry agent.
"""
from __future__ import annotations

import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Callable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from planner.config import (
    DIRECTOR_OVERVIEW_MAX_TOKENS,
    DIRECTOR_PARALLEL_SHOT_BATCHES,
    DIRECTOR_SHOT_BATCH_MAX_TOKENS,
    DIRECTOR_SHOT_TEMPERATURE,
    DIRECTOR_SHOT_TOP_P,
    setting,
)
from planner.production_schema import (
    CAMERA_AMPLITUDES,
    CAMERA_ANGLES,
    CAMERA_MOVES,
    CAMERA_SHOTS,
    CAMERA_SPEEDS,
    PLAYBACK_SPEEDS,
    SCREEN_DEPTHS,
    SCREEN_FACINGS,
    SCREEN_MOVEMENTS,
    SCREEN_POSITIONS,
    TRANSITIONS,
    PRODUCTION_SHOTS_PER_SCENE,
    PRODUCTION_SCENE_COUNT,
    DeliveryType,
    PropRegistry,
    ProductionCharacter,
    ProductionPlan,
    ProductionProp,
    ProductionScene,
    ProductionShot,
    clean_provider_schema,
    prop_key,
)


AI_SHOT_SECONDS = tuple(int(value) for value in setting("production.ai_shot_seconds"))


class _DirectorResponseModel(BaseModel):
    """Strict, compact intermediate model for Groq and local Qwen structured output."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _text(limit: int, *, required: bool = False) -> Any:
    """A text field with a length hint for the provider's decoder.

    The limit keeps a response inside its token budget (local Qwen's grammar
    enforces it while writing). Python never truncates or rejects longer text.
    """
    if required:
        return Field(min_length=1, json_schema_extra={"maxLength": limit})
    return Field(default="", json_schema_extra={"maxLength": limit})


def _items(count: int) -> Any:
    return Field(default_factory=list, json_schema_extra={"maxItems": count})


_Name = Annotated[str, Field(json_schema_extra={"maxLength": 48})]
_Line = Annotated[str, Field(json_schema_extra={"maxLength": 120})]


_SENTENCE_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc", "eg", "ie",
    "no", "fig", "mt", "capt", "lt", "sgt", "col", "gen", "rev", "hon",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "am", "pm", "u.s", "u.k", "e.g", "i.e",
}


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking common abbreviations, initials, decimals or times."""
    value = str(text or "").strip()
    if not value:
        return []
    sentences: list[str] = []
    start = 0
    index = 0
    length = len(value)
    while index < length:
        char = value[index]
        if char not in ".!?":
            index += 1
            continue
        terminal = index
        while terminal + 1 < length and value[terminal + 1] in ".!?":
            terminal += 1
        end = terminal + 1
        while end < length and value[end] in "\"'\u201d\u2019":
            end += 1
        if end >= length or not value[end].isspace():
            index = terminal + 1
            continue
        boundary = True
        if char == ".":
            prefix = value[max(start, index - 24):index + 1]
            token_match = re.search(r"([A-Za-z0-9]+(?:\.[A-Za-z])*\.)$", prefix)
            token = token_match.group(1) if token_match else ""
            normalized = token.rstrip(".").replace(".", "").lower()
            if token and normalized in _SENTENCE_ABBREVIATIONS:
                boundary = False
            elif token and re.fullmatch(r"[A-Za-z]\.", token):
                boundary = False
            elif token and re.fullmatch(r"(?:[A-Za-z]\.)+", token):
                boundary = False
            elif index > 0 and index + 1 < length and value[index - 1].isdigit() and value[index + 1].isdigit():
                boundary = False
        if boundary:
            piece = value[start:end].strip()
            if piece:
                sentences.append(piece)
            start = end
            while start < length and value[start].isspace():
                start += 1
            index = start
        else:
            index = terminal + 1
    tail = value[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [value]


_MAX_SOURCE_PASSAGES = 48


_QUOTED = re.compile(r'[“"]([^“”"]{1,320}?)[”"]')
_FOREIGN_SCRIPT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef]+")
_SAID = r"(?:said|says|asked|asks|replied|replies|whispered|whispers|answered|answers|shouted|called|warned|added|continued)"


def _spoken_key(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).casefold()).split())


def quoted_lines(paragraphs: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Every line spoken in double quotes, as (paragraph id, exact words, the narration around it)."""
    lines: list[tuple[str, str, str]] = []
    for pid, block in paragraphs:
        for row in block.split("\n"):
            spoken = [part.strip() for part in _QUOTED.findall(row)]
            spoken = [part for part in spoken if len(part) > 1 and part[-1] in ".?!,…—-"]
            if not spoken:
                continue
            spoken = [f"{part[:-1]}." if part.endswith(",") else part for part in spoken]
            narration = _QUOTED.sub(" ", row)
            # Quotes sharing one line are one speaker's turn, unless that makes too long a line.
            joined = " ".join(spoken)
            for part in [joined] if len(joined) <= 180 else spoken:
                lines.append((pid, part, narration))
    return lines


def _name_pattern(names: list[str]) -> str:
    return "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True) if name.strip())


def _attributed_speaker(narration: str, names_by_id: dict[str, list[str]]) -> str:
    """The speaker only when the narration says so outright ("Nila replied", "asked Joseph")."""
    for character_id, names in names_by_id.items():
        pattern = _name_pattern(names)
        if pattern and re.search(rf"\b(?:{pattern})\s+{_SAID}\b|\b{_SAID}\s+(?:{pattern})\b", narration, re.I):
            return character_id
    return ""


def _named_in(text: str, names_by_id: dict[str, list[str]]) -> list[str]:
    return [
        character_id for character_id, names in names_by_id.items()
        if _name_pattern(names) and re.search(rf"\b(?:{_name_pattern(names)})\b", text, re.I)
    ]


def map_paragraphs(scenes: list, paragraph_ids: list[str]) -> bool:
    """Give every scene a continuous stretch of the story, so no passage is ever skipped.

    The model says where each scene's stretch lies; Python only fills in between. Returns False when
    that leaves one scene with most of the story, which is worth asking the model about again.
    """
    order = sorted(scenes, key=lambda item: int(item.scene_number))
    if not order or not paragraph_ids:
        return True
    index = {pid: number for number, pid in enumerate(paragraph_ids)}
    total = len(paragraph_ids)
    spans: list[list[int]] = []
    previous = 0
    for scene in order:
        listed = [index[pid] for pid in scene.source_paragraphs if pid in index]
        start = max(min(listed), previous) if listed else previous
        end = max(max(listed), start) if listed else start
        spans.append([start, end])
        previous = end
    spans[0][0] = 0
    for position, span in enumerate(spans):
        following = spans[position + 1][0] if position + 1 < len(spans) else total
        span[1] = max(span[1], following - 1)
    for scene, (start, end) in zip(order, spans):
        scene.source_paragraphs = paragraph_ids[start:end + 1]
    return len(order) < 3 or max(end - start + 1 for start, end in spans) <= max(3, total // 2)


def spread_paragraphs(scenes: list, paragraph_ids: list[str]) -> None:
    """Last resort for an unusable mapping: equal stretches in story order."""
    order = sorted(scenes, key=lambda item: int(item.scene_number))
    total, count = len(paragraph_ids), len(order)
    for position, scene in enumerate(order):
        start = position * total // count
        scene.source_paragraphs = paragraph_ids[start:max(start + 1, (position + 1) * total // count)]


def place_dialogue(drafts: list, lines: list[dict]) -> list[str]:
    """Make a scene's spoken events exactly the story's quoted lines, in story order.

    The model chooses the speaker and the shot; Python restores dropped lines and removes narration
    that was turned into speech. Returns the lines nobody could be named for.
    """
    drafts = sorted(drafts, key=lambda item: item.shot_number)
    offered = [(number, event) for number, draft in enumerate(drafts) for event in draft.dialogue_events]
    placed: list[list] = [[] for _ in drafts]
    unnamed: list[str] = []
    capacity = max(2, -(-len(lines) // max(1, len(drafts))))
    cursor = 0
    for position, line in enumerate(lines):
        key = _spoken_key(line["text"])
        match = None
        for entry in offered:
            said = _spoken_key(entry[1].text)
            if said and (key in said or (said in key and len(said) >= min(12, len(key)))):
                match = entry
                break
        if match:
            offered.remove(match)
        speaker = match[1].speaker_id if match else line["speaker_id"]
        if not speaker:
            unnamed.append(line["text"])
            continue
        target = match[0] if match else next(
            (number for number, draft in enumerate(drafts) if line["pid"] in draft.source_paragraphs), cursor
        )
        target = max(target, cursor)
        while len(placed[target]) >= capacity and target + 1 < len(drafts):
            target += 1
        # Leave room for the lines still to come.
        while target > cursor and (len(drafts) - target) * capacity - len(placed[target]) < len(lines) - position:
            target -= 1
        base = match[1] if match else DirectorDialogueDraft(speaker_id=speaker, text=line["text"])
        placed[target].append(base.model_copy(update={
            "text": line["text"], "speaker_id": speaker,
            "continues_from_previous_shot": False, "continues_to_next_shot": False,
        }))
        cursor = target
    for draft, events in zip(drafts, placed):
        draft.dialogue_events = events
    return unnamed


def split_story_paragraphs(story: str) -> list[tuple[str, str]]:
    """Split the original story into stable, numbered source passages.

    Blank-line paragraphs are preferred. When a story has fewer paragraphs than
    the 12-scene topology, abbreviation-aware sentences are used as additional
    source passages so the mapping does not require an arbitrary minimum.
    """
    text = str(story or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    raw = [part.strip() for part in text.split("\n\n") if part.strip()]
    if len(raw) == 1:
        raw = [part.strip() for part in text.split("\n") if part.strip()] or raw
    if len(raw) < PRODUCTION_SCENE_COUNT:
        sentence_parts: list[str] = []
        for part in raw:
            sentences = split_sentences(part)
            sentence_parts.extend(sentences or [part])
        if len(sentence_parts) > len(raw):
            raw = sentence_parts
    if len(raw) > _MAX_SOURCE_PASSAGES:
        # A story written one line per paragraph would spend a hosted model's quota on passage ids,
        # in the request and again in every scene's mapping. Neighbouring lines are joined, never cut.
        target = sum(len(part) for part in raw) / _MAX_SOURCE_PASSAGES
        joined: list[str] = []
        for part in raw:
            if joined and len(joined[-1]) < target:
                joined[-1] = f"{joined[-1]}\n{part}"
            else:
                joined.append(part)
        raw = joined
    return [(f"P{index}", part) for index, part in enumerate(raw, start=1)]


class DirectorCharacterOverview(_DirectorResponseModel):
    """Identity, look and voice facts needed to compile the canonical cast."""

    character_id: str = _text(48, required=True)
    name: str = _text(72, required=True)
    aliases: list[_Name] = _items(3)
    role: str = Field(default="story character", json_schema_extra={"maxLength": 48})
    description: str = _text(160)
    personality: str = _text(80)
    voice: str = _text(100)
    embodiment: str = _text(12)  # "physical" or "voice_only"
    age_range: str = _text(24)
    facial_features: str = _text(80)
    hair: str = _text(48)
    body_build: str = _text(48)
    skin_tone: str = _text(32)
    appearance_summary: str = _text(160)
    clothing_summary: str = _text(120)
    distinctive_features: list[_Line] = _items(2)
    continuity_rules: list[_Line] = _items(2)


class DirectorOutfit(_DirectorResponseModel):
    # Both keys are asked for; an empty one is dropped later rather than failing the whole outline.
    model_config = ConfigDict(json_schema_extra={"required": ["character_id", "outfit"]})

    character_id: str = _text(48)
    outfit: str = _text(100)


class DirectorSceneOverview(_DirectorResponseModel):
    """A compact scene record plus the source material for its later shot batch."""

    # "wardrobe" is always written so a change of clothes is considered in every scene; [] keeps the default.
    model_config = ConfigDict(json_schema_extra={"required": ["scene_id", "scene_number", "wardrobe"]})

    scene_id: str = _text(48, required=True)
    scene_number: int = Field(ge=1, le=PRODUCTION_SCENE_COUNT)
    location: str = _text(100)
    time_of_day: str = _text(40)
    weather: str = _text(48)
    description: str = _text(180)
    character_ids: list[_Name] = _items(12)
    wardrobe: list[DirectorOutfit] = _items(6)
    continuity_notes: str = _text(120)
    atmosphere: str = _text(80)
    mood: str = _text(48)
    transition_from_previous: str = _text(80)
    environment_details: list[_Line] = _items(2)
    key_props: list[_Name] = _items(3)
    source_beats: list[_Line] = _items(3)
    dialogue_quotes: list[Annotated[str, Field(json_schema_extra={"maxLength": 320})]] = _items(6)
    source_paragraphs: list[_Name] = _items(40)


class DirectorPropOverview(_DirectorResponseModel):
    """Python numbers the props, so the model never has to keep ids unique."""

    name: str = _text(48)
    aliases: list[_Name] = _items(2)


class ProductionOverview(_DirectorResponseModel):
    """First conversion call: compact cast and scene records, never full plans."""

    title: str = _text(120)
    characters: list[DirectorCharacterOverview] = _items(24)
    scenes: list[DirectorSceneOverview] = Field(default_factory=list, min_length=PRODUCTION_SCENE_COUNT,
                                                max_length=PRODUCTION_SCENE_COUNT)
    props: list[DirectorPropOverview] = _items(8)

    @model_validator(mode="after")
    def validate_overview_graph(self):
        if len(self.scenes) != PRODUCTION_SCENE_COUNT:
            raise ValueError(f"overview must contain exactly {PRODUCTION_SCENE_COUNT} scenes")
        scene_ids = [scene.scene_id for scene in self.scenes]
        scene_numbers = [scene.scene_number for scene in self.scenes]
        character_ids = [character.character_id for character in self.characters]
        if len(scene_ids) != len(set(scene_ids)):
            raise ValueError("overview scene_id values must be unique")
        if sorted(scene_numbers) != list(range(1, PRODUCTION_SCENE_COUNT + 1)):
            raise ValueError("overview scene_number values must be exactly 1..12")
        if len(character_ids) != len(set(character_ids)):
            raise ValueError("overview character_id values must be unique")
        # Qwen may report a scene roster using a canonical id, exact name or
        # declared alias. The compiler resolves names/aliases immediately
        # after validation; rejecting them here would contradict that contract.
        known = {value.casefold() for value in character_ids}
        for character in self.characters:
            known.add(character.name.casefold())
            known.update(alias.casefold() for alias in character.aliases)
        for scene in self.scenes:
            unknown = [cid for cid in scene.character_ids if cid.casefold() not in known]
            if unknown:
                raise ValueError(f"scene {scene.scene_id} references unknown character_ids: {unknown}")
        return self


class DirectorDialogueDraft(_DirectorResponseModel):
    """One spoken event; text is copied into the canonical event model."""

    dialogue_id: str = _text(64)
    source_dialogue_id: str = _text(64)
    speaker_id: str = _text(72, required=True)
    speaker: str = _text(72)
    text: str = _text(180, required=True)
    delivery: DeliveryType = DeliveryType.IN_PERSON
    continues_from_previous_shot: bool = False
    continues_to_next_shot: bool = False


class DirectorStateChange(_DirectorResponseModel):
    entity: str = _text(48)
    state: str = _text(60)
    source_paragraph: str = _text(8)


def _choice(values: tuple[str, ...]) -> Any:
    """A listed pick: local Qwen's grammar enforces the list; Python accepts whatever arrives."""
    return Field(default="", json_schema_extra={"enum": list(values)})


class DirectorBlocking(_DirectorResponseModel):
    # Where a character is, which way it faces and whether it moves apply to every on-screen character;
    # depth does not, so it stays optional.
    model_config = ConfigDict(json_schema_extra={"required": ["character_id", "position", "facing", "movement"]})

    character_id: str = _text(48, required=True)
    position: str = _choice(SCREEN_POSITIONS)
    depth: str = _choice(SCREEN_DEPTHS)
    facing: str = _choice(SCREEN_FACINGS)
    movement: str = _choice(SCREEN_MOVEMENTS)


class ShotDraft(_DirectorResponseModel):
    """Lean shot direction. Renderer-owned defaults are filled by ProductionShot."""

    # The decoder must write these keys; Python still accepts a reply without them.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, json_schema_extra={"required": [
        "shot_id", "scene_id", "shot_number", "character_ids", "dialogue_events", "action", "visual_prompt",
        "camera_shot",
        "camera_movement", "lens_and_depth_of_field", "lighting", "mood", "camera_angle",
        "background_description", "overall_soundscape",
        "non_diegetic_music", "start_state", "end_state", "state_changes",
        "blocking", "continuity_mode",
    ]})

    shot_id: str = _text(72, required=True)
    scene_id: str = _text(48, required=True)
    shot_number: int = Field(ge=1, le=PRODUCTION_SHOTS_PER_SCENE)
    character_ids: list[_Name] = _items(16)
    action_character_ids: list[_Name] = _items(16)
    action: str = _text(260, required=True)
    visual_prompt: str = _text(620, required=True)
    background_description: str = _text(120)
    composition_notes: str = _text(80)
    color_temperature: str = _text(32)
    start_state: str = _text(100)
    camera_shot: str = _choice(CAMERA_SHOTS)
    camera_angle: str = _choice(CAMERA_ANGLES)
    camera_movement: str = _choice(CAMERA_MOVES)
    camera_amplitude: str = _choice(CAMERA_AMPLITUDES)
    camera_speed: str = _choice(CAMERA_SPEEDS)
    camera_target: str = _text(48)
    blocking: list[DirectorBlocking] = _items(4)
    continuity_mode: str = _choice(("chained", "anchored", "hard_cut"))
    playback_speed: str = _choice(PLAYBACK_SPEEDS)
    transition_in: str = _choice(TRANSITIONS)
    shot_seconds: float = Field(default=5, json_schema_extra={"enum": list(AI_SHOT_SECONDS)})
    on_screen_text: str = _text(60)
    lens_and_depth_of_field: str = _text(100)
    lighting: str = _text(110)
    mood: str = _text(64)
    overall_soundscape: str = _text(140)
    non_diegetic_music: str = _text(100)
    dialogue_events: list[DirectorDialogueDraft] = _items(2)
    continuity_notes: str = _text(160)
    end_state: str = _text(100)
    source_paragraphs: list[_Name] = _items(40)
    state_changes: list[DirectorStateChange] = _items(3)
    props_start: list[_Line] = _items(8)
    props_end: list[_Line] = _items(8)
    location: str = _text(100)
    time_of_day: str = _text(40)
    weather: str = _text(48)

    @field_validator("shot_seconds", mode="before")
    @classmethod
    def read_shot_seconds(cls, value: Any) -> Any:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 5


class ProductionShotBatch(_DirectorResponseModel):
    shots: list[ShotDraft] = Field(min_length=PRODUCTION_SHOTS_PER_SCENE * 4,
                                   max_length=PRODUCTION_SHOTS_PER_SCENE * 4)

    @model_validator(mode="after")
    def batch_shape(self):
        expected = PRODUCTION_SHOTS_PER_SCENE * 4
        if len(self.shots) != expected:
            raise ValueError(f"each shot batch must contain exactly {expected} shots (four scenes x three shots)")
        shot_ids = [shot.shot_id for shot in self.shots]
        if len(shot_ids) != len(set(shot_ids)):
            raise ValueError("shot_id values must be unique within a batch")
        return self


def _needs_smaller_request(exc: BaseException) -> bool:
    """A reply cut off at the output limit, or a request over a quota; asking for less can still succeed."""
    return getattr(exc, "code", "") in {"OUTPUT_TRUNCATED", "REQUEST_TOO_LARGE"}


def _fits(backend, system: str, user: str, schema: dict, completion: int) -> bool:
    """False when the provider already knows this request cannot be served whole."""
    check = getattr(backend, "fits", None)
    return True if check is None else bool(check(system, user, schema, completion))


# One request, else the story in this many parts; each divides the 12 scenes evenly.
_OVERVIEW_PARTS = (1, 2, 3, 4, 6, 12)


def _short_brief(backend: Any, brief: str, attribute: str) -> str:
    """The author brief, cut at a sentence end for providers that pay for it in every request."""
    text = str(brief or "").strip()
    limit = int(getattr(backend, attribute, 0) or 0)
    if not limit or len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(mark) for mark in (". ", "! ", "? ", "\n"))
    print(f"[DIRECTOR] the brief is long; sending its first {limit} characters with each request", flush=True)
    return cut[:end + 1].strip() if end > limit // 2 else cut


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
    @staticmethod
    def _write_raw_responses(
        overview_raw: dict,
        batch_responses: list[tuple[str, dict]],
        backend: Any,
    ) -> None:
        """Best-effort audit artifact for diagnosing provider-side content errors."""
        try:
            root = (
                Path(__file__).resolve().parents[1]
                / "data"
                / "production"
                / "raw_provider"
            )
            folder = root / (
                datetime.now().strftime("%Y%m%d_%H%M%S")
                + "_"
                + uuid.uuid4().hex[:8]
            )
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "overview.json").write_text(
                json.dumps(overview_raw, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            for name, payload in batch_responses:
                (folder / f"{name}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            (folder / "meta.json").write_text(
                json.dumps(
                    {"backend": type(backend).__name__, "created_at": datetime.now().isoformat()},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            # Raw-response persistence must never break conversion.
            pass

    @staticmethod
    def _overview_payload(story: str, brief: str) -> dict:
        """Keep the complete story (with paragraph IDs) and the author brief as constraints."""
        brief = str(brief or "").strip()
        paragraphs = split_story_paragraphs(story)
        numbered_story = (
            "\n\n".join(f"[{pid}] {text}" for pid, text in paragraphs)
            if paragraphs
            else str(story or "")
        )
        payload = {"story": numbered_story}
        if brief:
            payload["author_brief"] = brief
        return payload

    @staticmethod
    def _overview_system_prompt() -> str:
        return (
            "You convert an already-written story into a compact production outline. You are NOT the story writer, "
            "critic, reviewer, or summarizer for the user. Return only the required JSON. Extract the complete named "
            "cast and exactly 12 chronological scenes. Preserve the story's events and character identity; do not "
            "invent, remove, combine, or reorder events. Keep every field concise and within its schema limit; "
            "do not repeat the same fact across description, beats, and continuity. "
            "For each scene, provide 1-3 concise source_beats (maximum 120 characters each), using more only for distinct story actions. "
            "When author_brief is present, obey its facts about who exists, ages, appearance and who is only a voice. "
            "Copy every spoken line, up to 6 per scene, into dialogue_quotes as 'Name: words said' "
            "(maximum 320 characters each), with no quotation marks and no narration such as 'she said'; "
            "use [] when the scene has no spoken dialogue. Never summarize dialogue or invent quotes. A voice heard "
            "from a radio, speaker or recording is its own voice_only character, never the person listening. "
            "Write every field in English and give each scene its time_of_day. "
            "Use stable character_id values "
            "throughout. Visual appearance and clothing summaries should be short reusable identity anchors, not prose. "
            "Give the story a short title. For every character who speaks, including a narrator, describe the voice "
            "(human or AI, tone, accent) in voice. Set embodiment to voice_only for anyone never seen (an AI, radio "
            "or recorded voice) and physical otherwise; for physical characters fill age_range, facial_features, "
            "hair, body_build, skin_tone and clothing_summary. For each scene give its location, weather, environment_details, "
            "key_props and, after the first scene, transition_from_previous. "
            "In props, register once each physical object the story handles or follows across shots (at most 8): one "
            "name, and in aliases any other wording the story uses for that same object. "
            "Use those names in key_props. "
            "The story is numbered as paragraphs [P1], [P2], ... Each scene adapts one continuous stretch of them: in "
            "source_paragraphs give the first and the last paragraph ID of that stretch. Stretches follow story order, "
            "each starting where the one before it ended, and together they run from the first paragraph to the last. "
            "When there are fewer paragraphs than scenes, neighbouring scenes may share one. Never invent paragraph IDs. "
            "distinctive_features must contain only permanent physical traits (scar, tattoo, glasses, etc.); "
            "never put a held or temporary prop such as a mug, journal or tool there. continuity_rules must be stable, "
            "story-wide rules only. "
            "clothing_summary is the character's usual outfit; appearance_summary, distinctive_features and "
            "continuity_rules never mention clothing. In each scene's wardrobe, give character_id and outfit for "
            "every character the story dresses differently from their usual outfit there, and repeat that entry in "
            "each later scene where they still wear it. Use [] when everyone wears their usual outfit; never "
            "invent a change of clothes the story does not support."
        )

    @staticmethod
    def _shot_system_prompt() -> str:
        return (
            "You are a cinematic shot director converting supplied scene evidence into production shots. You are NOT "
            "writing or reviewing the story. The input contains scenes, compact source beats, exact source dialogue quotes, "
            "the actual original story passages for those scenes, and the canonical cast. Return exactly three shots per scene (12 total). "
            "Use only supplied story facts; do not invent plot events, dialogue, props, or characters. Keep dialogue "
            "verbatim from the supplied quotes: text holds only the words said aloud, never quotation marks, the "
            "speaker's name or 'she said'. Use every line in dialogue_quotes once, in order; where a line has no "
            "name, take the speaker from source_passages. A voice from a radio, speaker or recording belongs to "
            "that voice_only character, not to the listener. action and visual_prompt say what is seen now, in "
            "present tense, never copied narration. Write every field in English. Every shot needs both action and visual_prompt, and they must agree with "
            "character_ids: list everyone visible, and never list a voice_only character as visible. start_state "
            "continues the previous shot's end_state inside a scene. Narration is never dialogue: when a scene has no dialogue_quotes, "
            "every one of its dialogue_events lists must be []. Use stable character_ids. character_ids lists who is on screen "
            "and action_character_ids who performs the action; use [] for a character-free environment/object shot. "
            "A shot is about 5 seconds (shot_seconds 5): keep a dialogue event to about 10 spoken words and at most two "
            "short events. Set shot_seconds longer only when one continuous action or line truly needs it. If a source "
            "line is longer, divide the exact text across consecutive shots and set the continuation flags. "
            "Fill camera_shot, camera_movement, lens_and_depth_of_field, lighting, and mood. "
            "camera_angle is eye level unless the moment calls for another. Use static shot only when nothing "
            "moves: push in on a discovery or reaction, tracking shot when someone walks, pan or tilt to reveal. "
            "The three shots of a scene differ in framing. "
            "visual_prompt is 40 to 60 words of what is seen: each visible character by name with appearance, "
            "clothing, pose and action, then the place and its light. Keep camera directions out of action and "
            "visual_prompt; the camera fields carry them. Where the scene's wardrobe lists a character, they wear that "
            "outfit instead of their usual clothing. Vary shot sizes to tell the scene, with one camera move "
            "per shot; add camera_amplitude or camera_speed only when the story calls for a small, large, slow or "
            "fast move. Every shot must have camera_shot, camera_angle, camera_movement, continuity_mode and blocking "
            "(position, facing and movement for each visible character; static shot and still are real values). "
            "camera_amplitude, camera_speed, playback_speed, transition_in, shot_seconds, camera_target and "
            "on_screen_text are only for shots that need them: leave them out otherwise. "
            "camera_target names what the camera moves toward or follows. "
            "blocking has one entry for each visible character: side of frame, depth, facing and movement. Inside "
            "a scene keep every character on the same side and facing the same way from shot to shot (180-degree "
            "rule) unless the action shows them moving; someone who exits right next enters from the left. "
            "continuity_mode is anchored when the shot carries on the previous shot's action from the same framing, "
            "chained for the same scene, hard_cut for a new viewpoint. playback_speed is slow motion or fast motion "
            "only where the story wants that effect, never on a shot with dialogue. transition_in is cut unless the "
            "story asks for a dissolve or fade (time passing, memory, dream, ending). on_screen_text holds the exact "
            "words of a sign, screen or note that must be readable, otherwise leave it out. "
            "overall_soundscape is the ambient sound and effects, without speech; non_diegetic_music names "
            "instruments, tempo and loudness rather than feelings. "
            "Also fill background_description (what is behind the subject, consistent within the scene), "
            "camera_angle, composition_notes, color_temperature, "
            "overall_soundscape, non_diegetic_music, start_state and end_state (positions, held objects and condition when the "
            "shot ends). If no non-diegetic music is intended, write the explicit value 'None' rather than leaving it blank. "
            "Use the supplied source_passages as the primary source of story facts. Every shot must list in "
            "source_paragraphs the paragraph IDs (from its scene's source_paragraphs) it depicts; together the "
            "scene's three shots must cover all of that scene's source_paragraphs. If a shot takes place somewhere "
            "different from its scene (for example an inserted reveal), set location, time_of_day and weather for that "
            "shot; otherwise leave them blank. props_start and props_end are short structured prop states such as "
            "'mug:on_console' or 'detector:in_hand'; carry held or stowed props forward across shots and do not invent "
            "prop teleportation. Name registered props exactly as in props. In state_changes list only what the story "
            "says changes during this shot, for a character or prop: entity (its character_id or prop name), the new "
            "state, and the source_paragraph ID that says so; use [] when nothing changes. If continuity_from_previous_batch is present, the first shot of this batch "
            "must continue from it: preserve the supplied character and prop states at the start of the shot. "
            "Do not reset or teleport characters or props; location, weather, time and lighting come from each new scene. If the original story explicitly describes a "
            "state change, depict that transition in the shot's action and record the original state in start_state "
            "and the resulting state in end_state. The original story always takes precedence over continuity "
            "assumptions. A prop absent from the handoff was not destroyed or removed from the story. "
            "previous_scene, when present, is context only: do not make shots for it. "
            "Keep every text field concise and directly grounded in the supplied scene."
        )

    @staticmethod
    def _resolver(characters: list[DirectorCharacterOverview]):
        table: dict[str, str] = {}
        ambiguous: dict[str, set[str]] = {}
        for item in characters:
            for key in [item.character_id, item.name, *item.aliases]:
                raw = str(key).strip()
                if not raw:
                    continue
                normalized = raw.casefold()
                existing = table.get(normalized)
                if existing and existing != item.character_id:
                    ambiguous.setdefault(normalized, {existing}).add(item.character_id)
                else:
                    table[normalized] = item.character_id

        def resolve(value: str) -> str:
            normalized = str(value).strip().casefold()
            if normalized in ambiguous:
                ids = sorted(ambiguous[normalized])
                raise ValueError(
                    f"Ambiguous character name/alias {value!r} maps to multiple characters: {ids}"
                )
            return table.get(normalized, str(value).strip())

        return resolve

    @staticmethod
    def _payload_cast(backend: Any, characters: list, scene_payloads: list[dict]) -> list[dict]:
        """The cast sent with a shot request; hosted providers get only those the scenes can use."""
        if not getattr(backend, "compact_payloads", False):
            return [item.model_dump(mode="json") for item in characters]
        text = json.dumps(scene_payloads, ensure_ascii=False).casefold()

        def present(item: Any) -> bool:
            return item.embodiment == "voice_only" or any(
                re.search(rf"\b{re.escape(name.casefold())}\b", text)
                for name in (item.character_id, item.name, *item.aliases) if name.strip()
            )

        cast = [item for item in characters if present(item)] or list(characters)
        return [item.model_dump(mode="json", exclude_defaults=True) for item in cast]

    def _batches(self, backend: Any) -> tuple[tuple[int, ...], ...]:
        """Four scenes per request, unless the provider needs smaller requests (Groq's per-minute quota)."""
        size = int(getattr(backend, "scenes_per_shot_batch", 0) or 0)
        if not size:
            return self.BATCHES
        numbers = range(1, PRODUCTION_SCENE_COUNT + 1)
        return tuple(tuple(numbers[start:start + size]) for start in range(0, PRODUCTION_SCENE_COUNT, size))

    @staticmethod
    def _batch_model(scene_count: int) -> type[ProductionShotBatch]:
        if scene_count == 4:
            return ProductionShotBatch
        count = scene_count * PRODUCTION_SHOTS_PER_SCENE

        class SizedShotBatch(ProductionShotBatch):
            shots: list[ShotDraft] = Field(min_length=count, max_length=count)

            @model_validator(mode="after")
            def batch_shape(self):
                if len({shot.shot_id for shot in self.shots}) != len(self.shots):
                    raise ValueError("shot_id values must be unique within a batch")
                return self

        return SizedShotBatch

    @staticmethod
    def _ensure_backend_ready(backend: Any, progress: Callable[[str, str], None]) -> None:
        """Load the local model before reporting that story extraction has begun."""
        load = getattr(backend, "load", None)
        if getattr(backend, "_vllm_session", None) is None and callable(load):
            progress("Loading local Qwen", "starting vLLM and waiting for model readiness")
            load()

    @staticmethod
    def _call_json(
        backend: Any,
        system: str,
        user: str,
        schema: dict,
        call_name: str,
        max_completion: int,
        minimum_completion: int = 1024,
    ) -> dict:
        if not hasattr(backend, "_chat_json"):
            raise RuntimeError("Local Qwen story director backend does not expose _chat_json.")
        if getattr(backend, "_vllm_session", None) is None and hasattr(backend, "load"):
            backend.load()
        ask = lambda: backend._chat_json(
            system,
            user,
            temperature=DIRECTOR_SHOT_TEMPERATURE,
            top_p=DIRECTOR_SHOT_TOP_P,
            call_name=call_name,
            max_completion=int(max_completion),
            minimum_completion=int(minimum_completion),
            json_mode=True,
            disable_thinking=True,
            creative=True,
            response_schema=schema,
        )
        raw = ask()
        # Qwen sometimes slips a few Chinese words into English text, which the video model cannot use.
        if _FOREIGN_SCRIPT.search(user) or not _FOREIGN_SCRIPT.search(json.dumps(raw, ensure_ascii=False)):
            return raw
        print(f"[DIRECTOR] {call_name} mixed in another script; asking again", flush=True)
        raw = ask()
        return json.loads(_FOREIGN_SCRIPT.sub("", json.dumps(raw, ensure_ascii=False)))

    def _overview(self, backend, story: str, brief: str, progress) -> tuple[dict, "ProductionOverview"]:
        """The outline in one request, or in as many story parts as the provider's limits need."""
        paragraphs = split_story_paragraphs(story)
        brief = _short_brief(backend, brief, "outline_brief_limit")
        options = [count for count in _OVERVIEW_PARTS if count == 1 or count <= len(paragraphs)]
        for count in options:
            chunks = self._story_chunks(paragraphs, count)
            scenes = PRODUCTION_SCENE_COUNT // count
            # Rough reply size: the cast and props, then one record per scene.
            expected = 800 + 400 * scenes
            longest = max(chunks, key=lambda chunk: sum(len(text) for _pid, text in chunk), default=[])
            body = self._overview_payload(story, brief) if count == 1 else {
                "story": "\n\n".join(f"[{pid}] {text}" for pid, text in longest), "author_brief": brief,
            }
            schema = clean_provider_schema(ProductionOverview.model_json_schema())
            if count != options[-1] and not _fits(
                backend, self._overview_system_prompt(), json.dumps(body, ensure_ascii=False), schema, expected
            ):
                continue
            try:
                if count == 1:
                    return self._whole_overview(backend, story, brief, paragraphs)
                return self._split_overview(backend, chunks, brief, progress)
            except Exception as exc:
                if not _needs_smaller_request(exc) or count == options[-1]:
                    raise
                print("[DIRECTOR] outline request was too large; asking for it in smaller parts", flush=True)
        raise ValueError("The story is empty.")

    def _whole_overview(self, backend, story: str, brief: str, paragraphs) -> tuple[dict, "ProductionOverview"]:
        tries: list[int] = []

        def single():
            raw = self._call_json(
                backend,
                self._overview_system_prompt(),
                json.dumps(self._overview_payload(story, brief), ensure_ascii=False),
                clean_provider_schema(ProductionOverview.model_json_schema()),
                "story_director_overview",
                max_completion=DIRECTOR_OVERVIEW_MAX_TOKENS,
                minimum_completion=1200,
            )
            overview = ProductionOverview.model_validate(raw)
            self._check_mapping(backend, overview.scenes, [pid for pid, _text in paragraphs], tries)
            return raw, overview

        return self._ask(backend, single)

    @staticmethod
    def _story_chunks(paragraphs, count: int) -> list[list[tuple[str, str]]]:
        """Consecutive passages in ``count`` groups of about equal length, none of them empty."""
        if count <= 1:
            return [list(paragraphs)]
        total = sum(len(text) for _pid, text in paragraphs)
        chunks: list[list[tuple[str, str]]] = [[]]
        running = 0
        for index, (pid, text) in enumerate(paragraphs):
            left = len(paragraphs) - index
            missing = count - len(chunks)
            if chunks[-1] and missing and (running >= total * len(chunks) / count or left <= missing):
                chunks.append([])
            chunks[-1].append((pid, text))
            running += len(text)
        return chunks

    def _split_overview(self, backend, chunks, brief: str, progress) -> tuple[dict, "ProductionOverview"]:
        count = len(chunks)
        size = PRODUCTION_SCENE_COUNT // count

        class PartOverview(_DirectorResponseModel):
            title: str = _text(120)
            characters: list[DirectorCharacterOverview] = _items(24)
            scenes: list[DirectorSceneOverview] = Field(min_length=size, max_length=size)
            props: list[DirectorPropOverview] = _items(8)

        characters: dict[str, DirectorCharacterOverview] = {}
        by_name: dict[str, str] = {}
        scenes: list[dict] = []
        props: list[dict] = []
        title = ""
        for part, chunk in enumerate(chunks, 1):
            progress("Extracting production outline", f"long story: part {part} of {count}")
            body: dict[str, Any] = {"story": "\n\n".join(f"[{pid}] {text}" for pid, text in chunk)}
            if brief:
                body["author_brief"] = brief
            if part > 1:
                body["known_characters"] = [
                    {"character_id": c.character_id, "name": c.name, "embodiment": c.embodiment}
                    for c in characters.values()
                ]
                body["known_props"] = [item["name"] for item in props if item["name"]]
                body["outfits_in_previous_scene"] = [
                    item for item in scenes[-1]["wardrobe"]
                ]
            system = self._overview_system_prompt().replace(
                "exactly 12 chronological scenes", f"exactly {size} chronological scenes"
            ) + (
                f" This is part {part} of {count} of one story: cover only the paragraphs supplied, "
                f"with scene_number 1-{size}. "
                "Reuse the character_id of every character listed in known_characters and the name of every prop in known_props, "
                "and list in characters and props only those not already known."
            )

            def one(system=system, body=body, part=part, chunk=chunk, tries: list[int] = []):  # noqa: B006 - per part
                raw = self._call_json(
                    backend, system, json.dumps(body, ensure_ascii=False),
                    clean_provider_schema(PartOverview.model_json_schema()),
                    f"story_director_overview_{part}",
                    max_completion=DIRECTOR_OVERVIEW_MAX_TOKENS,
                    minimum_completion=1200,
                )
                outline = PartOverview.model_validate(raw)
                self._check_mapping(backend, outline.scenes, [pid for pid, _text in chunk], tries)
                return raw, outline

            outline = self._ask(backend, one)[1]
            title = title or outline.title
            rename: dict[str, str] = {}
            for item in outline.characters:
                existing = by_name.get(item.name.casefold())
                if existing:
                    rename[item.character_id.casefold()] = existing
                    continue
                new_id, number = item.character_id, 1
                while new_id in characters:
                    number += 1
                    new_id = f"{item.character_id}_{number}"
                rename[item.character_id.casefold()] = new_id
                characters[new_id] = item.model_copy(update={"character_id": new_id})
                by_name[item.name.casefold()] = new_id
            for scene in sorted(outline.scenes, key=lambda item: item.scene_number):
                data = scene.model_dump()
                data["character_ids"] = [rename.get(c.casefold(), c) for c in data["character_ids"]]
                for item in data["wardrobe"]:
                    item["character_id"] = rename.get(item["character_id"].casefold(), item["character_id"])
                number = len(scenes) + 1
                data["scene_id"], data["scene_number"] = f"s{number}", number
                scenes.append(data)
            props.extend(item.model_dump() for item in outline.props)
        raw = {
            "title": title,
            "characters": [c.model_dump() for c in characters.values()],
            "scenes": scenes,
            "props": props,
        }
        return raw, ProductionOverview.model_validate(raw)

    @staticmethod
    def _ask(backend, request):
        """Ask again when a hosted model's reply is unusable (best-effort JSON can miss a field)."""
        attempts = max(1, int(getattr(backend, "reply_attempts", 1) or 1))
        for _attempt in range(1, attempts):
            try:
                return request()
            except ValueError as exc:
                print(f"[DIRECTOR] unusable reply, asking again: {str(exc)[:200]}", flush=True)
        return request()

    @staticmethod
    def _check_mapping(backend: Any, scenes: list, paragraph_ids: list[str], tries: list[int]) -> None:
        """Ask a hosted model once more for a lopsided mapping; never fail the story over it."""
        tries.append(1)
        if map_paragraphs(scenes, paragraph_ids):
            return
        attempts = int(getattr(backend, "reply_attempts", 1) or 1)
        if attempts < 2 or len(tries) < attempts:
            raise ValueError("The outline's paragraph mapping left most of the story to one scene.")
        print("[DIRECTOR] outline paragraph mapping was unusable; spreading the story evenly", flush=True)
        spread_paragraphs(scenes, paragraph_ids)

    @staticmethod
    def _scene_lines(scenes, source_by_scene, paragraphs, names_by_id, resolve) -> dict[str, list[dict]] | None:
        """Each scene's quoted lines with any known speaker; None when the story does not quote its speech."""
        quoted = quoted_lines(paragraphs)
        every_name = [name for names in names_by_id.values() for name in names]
        script_rows = sum(
            len(re.findall(rf"(?mi)^\s*(?:{_name_pattern(every_name)})\s*:", text)) for _pid, text in paragraphs
        ) if _name_pattern(every_name) else 0
        if not quoted or script_rows > len(quoted):
            return None
        hints: dict[str, str] = {}
        for source in source_by_scene.values():
            for entry in source.dialogue_quotes:
                name, separator, words = entry.partition(":")
                speaker = resolve(name)
                if separator and speaker in names_by_id:
                    hints[_spoken_key(words)] = speaker
        lines: dict[str, list[dict]] = {scene.scene_id: [] for scene in scenes}
        for pid, text, narration in quoted:
            owner = next((scene for scene in scenes if pid in scene.source_paragraphs), None)
            if owner is None:
                continue
            key = _spoken_key(text)
            speaker = _attributed_speaker(narration, names_by_id) or next(
                (who for words, who in hints.items() if words and (words in key or key in words)), ""
            )
            lines[owner.scene_id].append({"pid": pid, "text": text, "speaker_id": speaker})
        return lines

    @staticmethod
    def _canonical_characters(items: list[DirectorCharacterOverview]) -> list[ProductionCharacter]:
        result = []
        for item in items:
            result.append(ProductionCharacter(
                character_id=item.character_id,
                name=item.name,
                aliases=list(dict.fromkeys(value.strip() for value in item.aliases if value.strip())),
                description=item.description,
                role=item.role,
                personality=item.personality,
                voice_profile={"description": item.voice} if item.voice else {},
                embodiment="voice_only" if "voice" in item.embodiment.lower() else "physical",
                appearance={key: value for key, value in (
                    ("summary", item.appearance_summary), ("age_range", item.age_range),
                    ("facial_features", item.facial_features), ("hair", item.hair),
                    ("body_build", item.body_build), ("skin_tone", item.skin_tone),
                ) if value},
                clothing={"summary": item.clothing_summary} if item.clothing_summary else {},
                distinctive_features=item.distinctive_features,
                continuity_rules=item.continuity_rules,
            ))
        return result

    @staticmethod
    def _canonical_props(items: list[DirectorPropOverview]) -> list[dict[str, Any]]:
        """One entry per object, numbered in story order; entries sharing any wording are merged."""
        merged: list[dict[str, Any]] = []
        for item in items:
            if not prop_key(item.name):
                continue
            wordings = [item.name, *(alias for alias in item.aliases if prop_key(alias))]
            keys = {prop_key(value) for value in wordings}
            same = next((
                prop for prop in merged
                if keys & {prop_key(value) for value in (prop["name"], *prop["aliases"])}
            ), None)
            if same is None:
                same = {"prop_id": "", "name": item.name, "aliases": []}
                same["prop_id"] = f"prop_{len(merged) + 1}"
                merged.append(same)
            known = {prop_key(value) for value in (same["name"], *same["aliases"])}
            for value in wordings:
                if prop_key(value) not in known:
                    same["aliases"].append(value)
                    known.add(prop_key(value))
        return merged

    @staticmethod
    def _canonical_scenes(items: list[DirectorSceneOverview]) -> list[ProductionScene]:
        result = []
        for item in items:
            result.append(ProductionScene(
                scene_id=item.scene_id,
                scene_number=item.scene_number,
                location=item.location,
                time_of_day=item.time_of_day,
                weather=item.weather,
                description=item.description,
                character_ids=item.character_ids,
                wardrobe={entry.character_id: entry.outfit for entry in item.wardrobe if entry.character_id and entry.outfit},
                continuity_notes=item.continuity_notes,
                atmosphere=item.atmosphere,
                mood=item.mood,
                transition_from_previous=item.transition_from_previous,
                environment_details=item.environment_details,
                key_props=item.key_props,
                source_paragraphs=list(item.source_paragraphs),
            ))
        return sorted(result, key=lambda scene: int(scene.scene_number))

    def convert_story(
        self,
        story: str,
        *,
        title: str = "",
        progress_callback: Callable[[str, str], None] | None = None,
        brief: str = "",
    ) -> ProductionPlan:
        story = str(story or "").strip()
        if not story:
            raise ValueError("A completed story is required for local-Qwen conversion.")
        backend = self._backend()
        try:
            return self._convert(backend, story, title, progress_callback, brief)
        finally:
            unload = getattr(backend, "unload", None) or getattr(backend, "close", None)
            if callable(unload):
                try:
                    unload()
                except Exception:
                    pass

    def _convert(self, backend, story, title, progress_callback, brief: str = "") -> ProductionPlan:
        def progress(stage: str, detail: str = "") -> None:
            if callable(progress_callback):
                progress_callback(stage, detail)

        # The original story is sent once, for structural extraction. It is not
        # redundantly repeated in each shot batch. Model startup is a separate
        # stage so the UI never claims extraction has begun while vLLM is loading.
        self._ensure_backend_ready(backend, progress)
        progress("Extracting production outline", "cast, 12 scenes, backgrounds, dialogue and continuity")
        overview_raw, overview = self._overview(backend, story, brief, progress)
        characters = self._canonical_characters(overview.characters)
        scenes = self._canonical_scenes(overview.scenes)
        props = self._canonical_props(overview.props)
        registry = PropRegistry(props)
        for scene in scenes:
            scene.key_props = list(dict.fromkeys(registry.name(prop) for prop in scene.key_props))
        resolve = self._resolver(overview.characters)
        for scene in scenes:
            scene.character_ids = list(dict.fromkeys(resolve(cid) for cid in scene.character_ids))
            scene.wardrobe = {resolve(cid): outfit for cid, outfit in scene.wardrobe.items()}
        if title:
            overview.title = str(title).strip()

        source_by_scene = {item.scene_id: item for item in overview.scenes}
        known_character_ids = {item.character_id for item in characters}
        embodiment_by_id = {
            item.character_id: str(item.embodiment or "").strip().lower()
            for item in characters
        }
        def resolve_entity(value: str) -> str:
            character_id = resolve(value)
            return character_id if character_id in known_character_ids else registry.name(value)

        story_paragraphs = split_story_paragraphs(story)
        paragraph_text = {pid: text for pid, text in story_paragraphs}
        map_paragraphs(overview.scenes, [pid for pid, _text_value in story_paragraphs])
        for scene in scenes:
            scene.source_paragraphs = list(source_by_scene[scene.scene_id].source_paragraphs)
        scene_paragraph_map = {
            scene.scene_id: [
                str(pid).strip()
                for pid in (scene.source_paragraphs or [])
                if str(pid).strip()
            ]
            for scene in scenes
        }
        seen_paragraphs: dict[str, str] = {}
        previous_max = 0
        for scene in sorted(scenes, key=lambda item: int(item.scene_number)):
            ids = scene_paragraph_map.get(scene.scene_id, [])
            if not ids:
                raise ValueError(f"Scene {scene.scene_id} has no source paragraph assignment.")
            if len(ids) != len(set(ids)):
                raise ValueError(f"Scene {scene.scene_id} repeats a source paragraph id.")
            numbers: list[int] = []
            for pid in ids:
                if not (pid.startswith("P") and pid[1:].isdigit()) or int(pid[1:]) < 1:
                    raise ValueError(
                        f"Scene {scene.scene_id} has invalid source paragraph id {pid!r}."
                    )
                numbers.append(int(pid[1:]))
                seen_paragraphs.setdefault(pid, scene.scene_id)
            if numbers != sorted(numbers):
                raise ValueError(
                    f"Scene {scene.scene_id} source paragraphs are not in story order."
                )
            if previous_max and numbers[0] < previous_max:
                raise ValueError(
                    f"Scene {scene.scene_id} source paragraphs are out of chronological order "
                    "relative to earlier scenes."
                )
            previous_max = max(previous_max, max(numbers))
        missing_paragraphs = [
            pid for pid, _text_value in story_paragraphs if pid not in seen_paragraphs
        ]
        if missing_paragraphs:
            raise ValueError(
                "Overview did not assign every story paragraph to a scene: "
                + ", ".join(missing_paragraphs[:12])
            )
        all_shots: list[ProductionShot] = []
        tracked_props: dict[str, str] = {}
        tracked_entities: dict[str, str] = {}
        previous_handoff: dict[str, Any] | None = None

        names_by_id = {
            item.character_id: [item.name, item.character_id, *item.aliases] for item in characters
        }
        visible_names = {
            cid: names for cid, names in names_by_id.items() if embodiment_by_id.get(cid) != "voice_only"
        }
        scene_lines = self._scene_lines(scenes, source_by_scene, story_paragraphs, names_by_id, resolve)

        # The batches cover different scenes and only read the overview, so they can be requested together.
        batch_specs = []
        for batch_index, scene_numbers in enumerate(self._batches(backend), 1):
            scene_payloads = []
            for number in scene_numbers:
                scene = scenes[number - 1]
                source = source_by_scene[scene.scene_id]
                scene_payload = scene.model_dump(mode="json")
                scene_payload["source_beats"] = source.source_beats
                scene_payload["dialogue_quotes"] = source.dialogue_quotes if scene_lines is None else [
                    f"{line['speaker_id']}: {line['text']}" if line["speaker_id"] else line["text"]
                    for line in scene_lines[scene.scene_id]
                ]
                scene_payload["source_passages"] = [
                    {"id": pid, "text": paragraph_text.get(pid, "")}
                    for pid in source.source_paragraphs
                ]
                scene_payloads.append(scene_payload)

            payload = {
                "dialogue_limit": "about 10 spoken words per event in a 5 second shot",
                "author_brief": _short_brief(backend, brief, "shot_brief_limit"),
                "characters": self._payload_cast(backend, characters, scene_payloads),
                "scenes": scene_payloads,
                "props": [{"name": prop["name"], "aliases": prop["aliases"]} for prop in props],
            }
            if scene_numbers[0] > 1:
                # Context only, so a batch can continue the story across its first scene boundary.
                previous = scenes[scene_numbers[0] - 2]
                payload["previous_scene"] = {
                    "description": previous.description,
                    "continuity_notes": previous.continuity_notes,
                    "source_beats": source_by_scene[previous.scene_id].source_beats,
                }
            batch_specs.append((batch_index, scene_numbers, scene_payloads, payload))

        def request_batch(spec):
            batch_index, scene_numbers, _scene_payloads, payload = spec
            model = self._batch_model(len(scene_numbers))
            system = self._shot_system_prompt()
            budget = DIRECTOR_SHOT_BATCH_MAX_TOKENS
            if len(scene_numbers) != len(self.BATCHES[0]):
                count = len(scene_numbers) * PRODUCTION_SHOTS_PER_SCENE
                system = system.replace("four consecutive scenes", f"{len(scene_numbers)} consecutive scenes")
                system = system.replace("(12 total)", f"({count} total)")
                # A smaller batch asks for less, which matters where the provider counts the cap against a quota.
                # A single scene cannot be split again, so it gets extra room.
                spare = 2200 if len(scene_numbers) == 1 else 800
                budget = min(budget, budget * len(scene_numbers) // len(self.BATCHES[0]) + spare)
            def one():
                raw = self._call_json(
                    backend,
                    system,
                    json.dumps(payload, ensure_ascii=False),
                    clean_provider_schema(model.model_json_schema()),
                    f"story_director_shots_{batch_index}",
                    max_completion=budget,
                    minimum_completion=1200,
                )
                shots = model.model_validate(raw).shots
                wanted = {(scene["scene_id"], number) for scene in _scene_payloads for number in (1, 2, 3)}
                if {(shot.scene_id, shot.shot_number) for shot in shots} != wanted:
                    raise ValueError(f"Shot batch {batch_index} must return shots 1,2,3 of each requested scene.")
                return raw

            try:
                if len(scene_numbers) > 1 and not _fits(
                    backend, system, json.dumps(payload, ensure_ascii=False),
                    clean_provider_schema(model.model_json_schema()), budget,
                ):
                    print(f"[DIRECTOR] shot batch {batch_index} is over the request limit; "
                          "asking for it in two halves", flush=True)
                else:
                    return self._ask(backend, one)
            except Exception as exc:
                if not _needs_smaller_request(exc) or len(scene_numbers) < 2:
                    raise
                print(
                    f"[DIRECTOR] shot batch {batch_index} was too large; asking for it in two halves",
                    flush=True,
                )
            middle = len(scene_numbers) // 2
            shots: list[Any] = []
            for suffix, part in (("a", slice(None, middle)), ("b", slice(middle, None))):
                smaller = {**payload, "scenes": _scene_payloads[part]}
                if suffix == "b":
                    previous = _scene_payloads[middle - 1]
                    smaller["previous_scene"] = {
                        key: previous.get(key) for key in ("description", "continuity_notes", "source_beats")
                    }
                shots += request_batch(
                    (f"{batch_index}{suffix}", scene_numbers[part], _scene_payloads[part], smaller)
                )["shots"]
            return {"shots": shots}

        parallel_results = None
        if DIRECTOR_PARALLEL_SHOT_BATCHES and getattr(backend, "supports_parallel_batches", True):
            slots = min(len(batch_specs), len(self.BATCHES))
            progress("Planning shots", f"scenes 01-12, {slots} requests at once")
            with ThreadPoolExecutor(max_workers=slots, thread_name_prefix="h3-shot-batch") as pool:
                parallel_results = list(pool.map(request_batch, batch_specs))

        use_handoff = (
            bool(getattr(backend, "supports_sequential_continuity", False))
            and parallel_results is None
        )
        raw_batches: list[tuple[str, dict]] = []
        for position, spec in enumerate(batch_specs):
            batch_index, scene_numbers, scene_payloads, batch_payload = spec
            if parallel_results is None:
                if use_handoff and previous_handoff is not None:
                    batch_payload["continuity_from_previous_batch"] = previous_handoff
                progress("Planning shots", f"scenes {scene_numbers[0]:02d}-{scene_numbers[-1]:02d}")
                batch_raw = request_batch(spec)
            else:
                batch_raw = parallel_results[position]
            raw_batches.append((f"shots_{batch_index}", batch_raw))
            batch = self._batch_model(len(scene_numbers)).model_validate(batch_raw)
            expected_scene_ids = {scene["scene_id"] for scene in scene_payloads}
            counts = {scene_id: 0 for scene_id in expected_scene_ids}
            shot_numbers = {scene_id: set() for scene_id in expected_scene_ids}
            for shot in batch.shots:
                if shot.scene_id not in expected_scene_ids:
                    raise ValueError(
                        f"Qwen shot references scene_id outside the requested batch: {shot.scene_id!r}"
                    )
                counts[shot.scene_id] += 1
                if shot.shot_number in shot_numbers[shot.scene_id]:
                    raise ValueError(
                        f"Qwen repeated shot_number {shot.shot_number} for scene {shot.scene_id!r}."
                    )
                shot_numbers[shot.scene_id].add(shot.shot_number)
            expected_numbers = {1, 2, 3}
            for scene_id in expected_scene_ids:
                if counts[scene_id] != PRODUCTION_SHOTS_PER_SCENE or shot_numbers[scene_id] != expected_numbers:
                    raise ValueError(
                        f"Qwen must return shot_number 1,2,3 exactly once for scene {scene_id!r}."
                    )

            if scene_lines is not None:
                for draft in batch.shots:
                    for event in draft.dialogue_events:
                        event.speaker_id = resolve(event.speaker_id)
                for scene_id in sorted(expected_scene_ids):
                    unnamed = place_dialogue(
                        [draft for draft in batch.shots if draft.scene_id == scene_id], scene_lines[scene_id]
                    )
                    for text in unnamed:
                        print(f"[DIRECTOR] {scene_id}: no speaker found for the line: {text[:90]}", flush=True)

            batch_shots: list[ProductionShot] = []
            for draft in batch.shots:
                data = draft.model_dump(mode="python")
                resolved_visible = [resolve(cid) for cid in data["character_ids"]]
                resolved_action = [resolve(cid) for cid in data["action_character_ids"]]
                visible = [
                    cid
                    for cid in dict.fromkeys(resolved_visible)
                    if embodiment_by_id.get(cid, "") != "voice_only"
                ]
                for cid in resolved_action:
                    if embodiment_by_id.get(cid, "") == "voice_only":
                        continue
                    if cid not in visible:
                        visible.append(cid)
                action = [
                    cid
                    for cid in dict.fromkeys(resolved_action)
                    if embodiment_by_id.get(cid, "") != "voice_only" and cid in visible
                ]
                if not visible:
                    # An empty cast renders as "no person on screen" with no identity lock.
                    visible = _named_in(f"{data['action']} {data['visual_prompt']}", visible_names)
                    visible += [
                        cid for cid in dict.fromkeys(
                            resolve(event["speaker_id"]) for event in data["dialogue_events"]
                            if str(getattr(event["delivery"], "value", event["delivery"])) == "in_person"
                        )
                        if cid in visible_names and cid not in visible
                    ]
                data["character_ids"] = visible
                data["action_character_ids"] = action
                data["continuity_props_start"] = [
                    registry.state_entry(prop)
                    for prop in (data.pop("props_start", []) or [])
                    if str(prop).strip()
                ]
                data["continuity_props_end"] = [
                    registry.state_entry(prop)
                    for prop in (data.pop("props_end", []) or [])
                    if str(prop).strip()
                ]
                allowed_shot_paragraphs = scene_paragraph_map.get(data["scene_id"], [])
                shot_paragraphs = list(dict.fromkeys(
                    str(pid).strip()
                    for pid in (data.get("source_paragraphs", []) or [])
                    if str(pid).strip()
                ))
                shot_paragraphs = [pid for pid in shot_paragraphs if pid in allowed_shot_paragraphs]
                data["source_paragraphs"] = shot_paragraphs
                data["state_changes"] = [
                    {**change, "entity": resolve_entity(change["entity"])}
                    for change in data.get("state_changes", []) or []
                    if change["entity"] and change["state"]
                ]
                spoken = []
                for event in data["dialogue_events"]:
                    event["speaker_id"] = resolve(event["speaker_id"])
                    # Dialogue is model-authored source content. Preserve it verbatim;
                    # structural validation already rejects empty text.
                    spoken.append(event)
                data["dialogue_events"] = spoken
                seconds = min(max(AI_SHOT_SECONDS), max(min(AI_SHOT_SECONDS), data.pop("shot_seconds")))
                if seconds > min(AI_SHOT_SECONDS):
                    data["duration_seconds"] = float(seconds)
                placed: dict[str, dict] = {}
                for item in data["blocking"]:
                    cid = resolve(item["character_id"])
                    if cid in visible:
                        placed[cid] = {**item, "character_id": cid}
                data["blocking"] = list(placed.values())
                start_state = data.pop("start_state")
                if start_state:
                    data["continuity_start_state"] = {"state_description": start_state}
                end_state = data.pop("end_state")
                if end_state:
                    data["continuity_end_state"] = {"state_description": end_state}
                unknown = [cid for cid in data["character_ids"] if cid not in known_character_ids]
                if unknown:
                    raise ValueError(f"Shot {data['shot_id']} references unregistered characters: {unknown}")
                validated_shot = ProductionShot.model_validate(data)
                all_shots.append(validated_shot)
                batch_shots.append(validated_shot)

            if use_handoff:
                for shot in batch_shots:
                    tracked_props.update(registry.states(shot.continuity_props_start))
                    tracked_props.update(registry.states(shot.continuity_props_end))
                scene_numbers_map = {
                    scene.scene_id: int(scene.scene_number) for scene in scenes
                }
                batch_shots.sort(
                    key=lambda shot: (
                        scene_numbers_map.get(shot.scene_id, 0),
                        int(shot.shot_number),
                    )
                )
                last_shot = batch_shots[-1] if batch_shots else None
                for shot in batch_shots:
                    for change in shot.state_changes:
                        tracked_entities.pop(change.entity, None)  # keep most recently changed last
                        tracked_entities[change.entity] = change.state
                previous_handoff = {
                    "last_shot_id": last_shot.shot_id if last_shot else "",
                    "end_state": str(
                        ((last_shot.continuity_end_state or {}).get("state_description", ""))
                        if last_shot else ""
                    ),
                    "character_ids": list(last_shot.character_ids) if last_shot else [],
                    "blocking": [item.model_dump(exclude_defaults=True) for item in last_shot.blocking]
                    if last_shot else [],
                    "prop_states": [
                        f"{key}:{state}" for key, state in sorted(tracked_props.items())
                    ],
                    # Bounded, so the handoff stays small under a per-minute token quota.
                    "entity_states": dict(list(tracked_entities.items())[-16:]),
                    "boundary_note": (
                        "Missing props are not destroyed or removed; preserve last-known states "
                        "unless the original story explicitly changes them."
                    ),
                }

        scene_order = {scene.scene_id: int(scene.scene_number) for scene in scenes}
        all_shots.sort(key=lambda shot: (scene_order.get(shot.scene_id, 0), int(shot.shot_number)))
        shots_by_scene: dict[str, list[ProductionShot]] = {}
        for shot in all_shots:
            shots_by_scene.setdefault(shot.scene_id, []).append(shot)
        for scene in scenes:
            cast = list(scene.character_ids)
            for shot in shots_by_scene.get(scene.scene_id, []):
                for cid in (*shot.character_ids, *shot.action_character_ids):
                    if cid in known_character_ids and cid not in cast:
                        cast.append(cid)
            scene.character_ids = list(dict.fromkeys(cast))
        self._write_raw_responses(overview_raw, raw_batches, backend)
        plan = ProductionPlan(
            title=overview.title or title or " ".join(story.split()[:6]),
            story=story,
            characters=characters,
            scenes=scenes,
            shots=all_shots,
            props=[ProductionProp(**prop) for prop in props],
        )
        progress("Production JSON ready", f"{len(plan.scenes)} scenes, {len(plan.shots)} shots")
        return plan
