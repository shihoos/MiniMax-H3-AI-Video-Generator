"""Convert a supplied story into the shared 12-scene / 36-shot production JSON.

The story is authored upstream (Groq or manual input). Local Qwen only performs
bounded structural conversion: one compact cast/scene extraction, followed by
three small shot-direction batches. It never rewrites the story, reviews itself,
or runs a repair/retry agent.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any, Callable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from planner.config import (
    DIRECTOR_OVERVIEW_MAX_TOKENS,
    DIRECTOR_PARALLEL_SHOT_BATCHES,
    DIRECTOR_SHOT_BATCH_MAX_TOKENS,
    DIRECTOR_SHOT_TEMPERATURE,
    DIRECTOR_SHOT_TOP_P,
)
from planner.production_schema import (
    PRODUCTION_SHOTS_PER_SCENE,
    PRODUCTION_SCENE_COUNT,
    DeliveryType,
    ProductionCharacter,
    ProductionPlan,
    ProductionScene,
    ProductionShot,
    clean_provider_schema,
)


class _DirectorResponseModel(BaseModel):
    """Strict, compact intermediate model for Qwen structured output."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DirectorCharacterOverview(_DirectorResponseModel):
    """Only identity and visual facts needed to compile the canonical cast."""

    character_id: str = Field(min_length=1, max_length=48)
    name: str = Field(min_length=1, max_length=72)
    aliases: list[Annotated[str, Field(max_length=48)]] = Field(default_factory=list, max_length=3)
    role: str = Field(default="story character", max_length=48)
    description: str = Field(default="", max_length=160)
    personality: str = Field(default="", max_length=80)
    appearance_summary: str = Field(default="", max_length=160)
    clothing_summary: str = Field(default="", max_length=120)
    distinctive_features: list[Annotated[str, Field(max_length=80)]] = Field(default_factory=list, max_length=2)
    continuity_rules: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=2)


class DirectorSceneOverview(_DirectorResponseModel):
    """A compact scene record plus source-grounding for its later shot batch."""

    scene_id: str = Field(min_length=1, max_length=48)
    scene_number: int = Field(ge=1, le=PRODUCTION_SCENE_COUNT)
    location: str = Field(default="", max_length=100)
    time_of_day: str = Field(default="", max_length=40)
    weather: str = Field(default="", max_length=48)
    description: str = Field(default="", max_length=180)
    character_ids: list[Annotated[str, Field(max_length=48)]] = Field(default_factory=list, max_length=12)
    continuity_notes: str = Field(default="", max_length=120)
    atmosphere: str = Field(default="", max_length=80)
    mood: str = Field(default="", max_length=48)
    environment_details: list[Annotated[str, Field(max_length=80)]] = Field(default_factory=list, max_length=2)
    key_props: list[Annotated[str, Field(max_length=48)]] = Field(default_factory=list, max_length=3)
    source_beats: list[Annotated[str, Field(max_length=120)]] = Field(default_factory=list, min_length=1, max_length=3)
    dialogue_quotes: list[Annotated[str, Field(max_length=320)]] = Field(default_factory=list, max_length=3)


class ProductionOverview(_DirectorResponseModel):
    """First conversion call: compact cast and scene records, never full plans."""

    title: str = Field(default="", max_length=120)
    characters: list[DirectorCharacterOverview] = Field(default_factory=list, max_length=24)
    scenes: list[DirectorSceneOverview] = Field(default_factory=list, min_length=PRODUCTION_SCENE_COUNT,
                                                max_length=PRODUCTION_SCENE_COUNT)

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
    """Bounded dialogue event; text is copied into the canonical event model."""

    dialogue_id: str = Field(default="", max_length=64)
    source_dialogue_id: str = Field(default="", max_length=64)
    speaker_id: str = Field(min_length=1, max_length=72)
    speaker: str = Field(default="", max_length=72)
    text: str = Field(min_length=1, max_length=180)
    delivery: DeliveryType = DeliveryType.IN_PERSON
    continues_from_previous_shot: bool = False
    continues_to_next_shot: bool = False


class ShotDraft(_DirectorResponseModel):
    """Lean shot direction. Renderer-owned defaults are filled by ProductionShot."""

    shot_id: str = Field(min_length=1, max_length=72)
    scene_id: str = Field(min_length=1, max_length=48)
    shot_number: int = Field(ge=1, le=PRODUCTION_SHOTS_PER_SCENE)
    character_ids: list[Annotated[str, Field(max_length=48)]] = Field(default_factory=list, max_length=16)
    action_character_ids: list[Annotated[str, Field(max_length=48)]] = Field(default_factory=list, max_length=16)
    action: str = Field(default="", max_length=260)
    visual_prompt: str = Field(default="", max_length=620)
    camera_shot: str = Field(min_length=1, max_length=56)
    camera_angle: str = Field(default="", max_length=56)
    camera_movement: str = Field(min_length=1, max_length=72)
    lens_and_depth_of_field: str = Field(min_length=1, max_length=100)
    lighting: str = Field(min_length=1, max_length=110)
    mood: str = Field(min_length=1, max_length=64)
    dialogue_events: list[DirectorDialogueDraft] = Field(default_factory=list, max_length=2)
    continuity_notes: str = Field(default="", max_length=160)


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
            "You convert an already-written story into a compact production outline. You are NOT the story writer, "
            "critic, reviewer, or summarizer for the user. Return only the required JSON. Extract the complete named "
            "cast and exactly 12 chronological scenes. Preserve the story's events and character identity; do not "
            "invent, remove, combine, or reorder events. Keep every field concise and within its schema limit; "
            "do not repeat the same fact across description, beats, and continuity. "
            "For each scene, provide 1-3 concise source_beats (maximum 120 characters each), using more only for distinct story actions. "
            "Copy up to 3 important spoken lines verbatim into dialogue_quotes (maximum 320 characters each); "
            "use [] when the scene has no spoken dialogue. Never summarize dialogue or invent quotes. "
            "Use stable character_id values "
            "throughout. Visual appearance and clothing summaries should be short reusable identity anchors, not prose."
        )

    @staticmethod
    def _shot_system_prompt() -> str:
        return (
            "You are a cinematic shot director converting supplied scene evidence into production shots. You are NOT "
            "writing or reviewing the story. The input contains only four consecutive scenes, compact source beats, "
            "exact source dialogue quotes, and the canonical cast. Return exactly three shots per scene (12 total). "
            "Use only supplied story facts; do not invent plot events, dialogue, props, or characters. Keep dialogue "
            "verbatim from the supplied quotes. Narration is never dialogue: when a scene has no dialogue_quotes, "
            "every one of its dialogue_events lists must be []. Use stable character_ids. action_character_ids must be a subset of "
            "character_ids; it may be empty when nobody acts. Use [] for a truly character-free environment/object shot. "
            "A shot is 124 frames / about 5.17 seconds: keep a dialogue event to about 10 spoken words and at most two "
            "short events. If a source line is longer, divide the exact text across consecutive shots and set the "
            "continuation flags. Fill camera_shot, camera_movement, lens_and_depth_of_field, lighting, and mood. "
            "Keep action, visual_prompt, and continuity_notes concise and directly grounded in the supplied scene."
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
        return backend._chat_json(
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

    @staticmethod
    def _comparable(text: str) -> str:
        """Ignore typography only: curly/straight quotes, surrounding quote marks, spacing and letter case."""
        value = str(text).translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))
        return " ".join(value.split()).strip("\"' ").casefold()

    @staticmethod
    def _drop_ungrounded_dialogue(shot: ShotDraft, scene: DirectorSceneOverview) -> ShotDraft:
        """Remove lines the story never said (usually narration put into dialogue) instead of losing the run."""
        kept = []
        for event in shot.dialogue_events:
            try:
                StoryDirector._validate_dialogue_sources(shot.model_copy(update={"dialogue_events": [event]}), scene)
            except ValueError:
                print(
                    f"[DIRECTOR] shot {shot.shot_id}: removed a line that is not one of the story's quotes: "
                    f"{event.text!r}",
                    flush=True,
                )
                continue
            kept.append(event)
        if len(kept) == len(shot.dialogue_events):
            return shot
        return shot.model_copy(update={"dialogue_events": kept})

    @staticmethod
    def _validate_dialogue_sources(shot: ShotDraft, scene: DirectorSceneOverview) -> None:
        """Reject invented/reworded dialogue; allow exact contiguous fragments for shot-length splits."""
        if not shot.dialogue_events:
            return
        source_quotes = [StoryDirector._comparable(quote) for quote in scene.dialogue_quotes if str(quote).strip()]
        for event in shot.dialogue_events:
            dialogue = StoryDirector._comparable(event.text)
            if not dialogue or not any(dialogue in quote for quote in source_quotes):
                raise ValueError(
                    f"Qwen shot {shot.shot_id!r} contains dialogue not copied from a supplied source quote: "
                    f"{event.text!r}"
                )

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
                appearance={"summary": item.appearance_summary} if item.appearance_summary else {},
                clothing={"summary": item.clothing_summary} if item.clothing_summary else {},
                distinctive_features=item.distinctive_features,
                continuity_rules=item.continuity_rules,
            ))
        return result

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
                continuity_notes=item.continuity_notes,
                atmosphere=item.atmosphere,
                mood=item.mood,
                environment_details=item.environment_details,
                key_props=item.key_props,
            ))
        return sorted(result, key=lambda scene: int(scene.scene_number))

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

        # The original story is sent once, for structural extraction. It is not
        # redundantly repeated in each shot batch. Model startup is a separate
        # stage so the UI never claims extraction has begun while vLLM is loading.
        self._ensure_backend_ready(backend, progress)
        progress("Extracting production outline", "cast, 12 scenes, source beats and dialogue quotes")
        overview_raw = self._call_json(
            backend,
            self._overview_system_prompt(),
            json.dumps({"story": story}, ensure_ascii=False),
            clean_provider_schema(ProductionOverview.model_json_schema()),
            "story_director_overview",
            max_completion=DIRECTOR_OVERVIEW_MAX_TOKENS,
            minimum_completion=1200,
        )
        overview = ProductionOverview.model_validate(overview_raw)
        characters = self._canonical_characters(overview.characters)
        scenes = self._canonical_scenes(overview.scenes)
        resolve = self._resolver(overview.characters)
        for scene in scenes:
            scene.character_ids = list(dict.fromkeys(resolve(cid) for cid in scene.character_ids))
        if title:
            overview.title = str(title).strip()

        source_by_scene = {item.scene_id: item for item in overview.scenes}
        scene_by_id = {item.scene_id: item for item in scenes}
        known_character_ids = {item.character_id for item in characters}
        all_shots: list[ProductionShot] = []

        # The batches cover different scenes and only read the overview, so they can be requested together.
        batch_specs = []
        for batch_index, scene_numbers in enumerate(self.BATCHES, 1):
            scene_payloads = []
            for number in scene_numbers:
                scene = scenes[number - 1]
                source = source_by_scene[scene.scene_id]
                scene_payload = scene.model_dump(mode="json")
                scene_payload["source_beats"] = source.source_beats
                scene_payload["dialogue_quotes"] = source.dialogue_quotes
                scene_payloads.append(scene_payload)

            payload = {
                "dialogue_limit": "about 10 spoken words per event; 124 frames / approximately 5.17 seconds per shot",
                "characters": [item.model_dump(mode="json") for item in characters],
                "scenes": scene_payloads,
            }
            batch_specs.append((batch_index, scene_numbers, scene_payloads, payload))

        def request_batch(spec):
            batch_index, _scene_numbers, _scene_payloads, payload = spec
            return self._call_json(
                backend,
                self._shot_system_prompt(),
                json.dumps(payload, ensure_ascii=False),
                clean_provider_schema(ProductionShotBatch.model_json_schema()),
                f"story_director_shots_{batch_index}",
                max_completion=DIRECTOR_SHOT_BATCH_MAX_TOKENS,
                minimum_completion=1200,
            )

        parallel_results = None
        if DIRECTOR_PARALLEL_SHOT_BATCHES:
            progress("Planning shots", "scenes 01-12, three batches at once")
            with ThreadPoolExecutor(max_workers=len(batch_specs), thread_name_prefix="h3-shot-batch") as pool:
                parallel_results = list(pool.map(request_batch, batch_specs))

        for position, spec in enumerate(batch_specs):
            batch_index, scene_numbers, scene_payloads, _payload = spec
            if parallel_results is None:
                progress("Planning shots", f"scenes {scene_numbers[0]:02d}-{scene_numbers[-1]:02d}")
                batch_raw = request_batch(spec)
            else:
                batch_raw = parallel_results[position]
            batch = ProductionShotBatch.model_validate(batch_raw)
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

            for draft in batch.shots:
                source_scene = source_by_scene.get(draft.scene_id)
                if source_scene is None:
                    raise ValueError(f"Qwen shot references unknown source scene {draft.scene_id!r}.")
                draft = self._drop_ungrounded_dialogue(draft, source_scene)
                data = draft.model_dump(mode="python")
                data["character_ids"] = list(dict.fromkeys(resolve(cid) for cid in data["character_ids"]))
                resolved_action_ids = list(dict.fromkeys(resolve(cid) for cid in data["action_character_ids"]))
                not_visible = [cid for cid in resolved_action_ids if cid not in data["character_ids"]]
                if not_visible:
                    raise ValueError(
                        f"Qwen shot {data['shot_id']} assigns action to character(s) not visible: {not_visible}"
                    )
                data["action_character_ids"] = resolved_action_ids
                for event in data["dialogue_events"]:
                    event["speaker_id"] = resolve(event["speaker_id"])
                unknown = [cid for cid in data["character_ids"] if cid not in known_character_ids]
                if unknown:
                    raise ValueError(f"Qwen shot {data['shot_id']} references unregistered characters: {unknown}")
                scene = scene_by_id[data["scene_id"]]
                for character_id in data["character_ids"]:
                    if character_id not in scene.character_ids:
                        scene.character_ids.append(character_id)
                all_shots.append(ProductionShot.model_validate(data))

        scene_order = {scene.scene_id: int(scene.scene_number) for scene in scenes}
        all_shots.sort(key=lambda shot: (scene_order.get(shot.scene_id, 0), int(shot.shot_number)))
        plan = ProductionPlan(
            title=overview.title or title,
            story=story,
            characters=characters,
            scenes=scenes,
            shots=all_shots,
        )
        progress("Production JSON ready", f"{len(plan.scenes)} scenes, {len(plan.shots)} shots")
        return plan
