from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pipeline.identity_continuity import (
    IdentityContinuity,
)
from pipeline.reference_manager import (
    ReferenceManager,
)
from planner.entity_resolver import (
    EntityResolver,
)
from planner.config import (
    H3_FPS,
    H3_FRAMES_PER_SHOT,
    H3_HEIGHT,
    H3_MAX_REFERENCE_AUDIO,
    H3_MAX_REFERENCE_FILES,
    H3_MAX_REFERENCE_IMAGES,
    H3_MAX_REFERENCE_VIDEOS,
    H3_STEPS,
    H3_WIDTH,
    TURBO_STEPS,
    VALID_STORY_MODES,
    WORKFLOW_AUTO,
    WORKFLOW_REF2VA,
    WORKFLOW_TURBO_REF2VA,
    director_enabled,
    DIRECTOR_STORY_SCENES,
)
from schemas.character import Character
from schemas.scene import Scene
from schemas.shot import Shot
from pipeline.seed_lineage import semantic_content_digest


@dataclass
class StoryUnit:
    order: int
    text: str


LOGGER = logging.getLogger(__name__)


class ProductionPlanner:
    """
    Production validation and H3 binding layer.

    With the Qwen Director enabled, this class must not choose the creative
    cast. Its legacy deterministic character detector is available only to
    explicit Director-disabled/offline callers. The live Director build starts
    without guessed characters; Qwen's completed-story extraction supplies the
    canonical roster, which this class validates and canonicalizes.

    The planner never rewrites the story by injecting instructions or inferred
    prose. It handles production structure, safe identity/reference binding,
    and H3 constraints. Reference media is attached when available.
    """

    def __init__(
        self,
        project_root: Path | str,
    ):
        self.project_root = Path(
            project_root
        )

        self.references = ReferenceManager(
            self.project_root
        )

    # ============================================================
    # TEXT NORMALIZATION
    # ============================================================

    @staticmethod
    def _clean_text(
        text: str,
    ) -> str:

        text = str(
            text or ""
        )

        text = text.replace(
            "\r\n",
            "\n",
        ).replace(
            "\r",
            "\n",
        )

        text = re.sub(
            r"[ \t]+",
            " ",
            text,
        )

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text,
        )

        return text.strip()

    def _split_story(
        self,
        story: str,
    ) -> list[StoryUnit]:

        story = self._clean_text(
            story
        )

        if not story:
            return []

        paragraphs = [
            self._clean_text(
                paragraph
            )
            for paragraph
            in re.split(
                r"\n\s*\n+",
                story,
            )
            if self._clean_text(
                paragraph
            )
        ]

        if not paragraphs:
            paragraphs = [story]

        # AI Story / Expand Story deliberately emit one scene-sized paragraph per scene (DIRECTOR_STORY_SCENES).
        # Preserve those paragraph boundaries as production topology instead of
        # re-splitting them into sentence beats. This is deterministic and source-safe.
        if 4 <= len(paragraphs) <= DIRECTOR_STORY_SCENES:
            return [
                StoryUnit(
                    order=index,
                    text=paragraph,
                )
                for index, paragraph in enumerate(
                    paragraphs,
                    start=1,
                )
            ]

        units: list[str] = []

        for paragraph in paragraphs:

            # Protect common honorifics/abbreviations before sentence
            # splitting so names such as "Dr. Elara Voss" remain intact.
            protected = paragraph
            abbreviation_patterns = (
                r"\bDr\.",
                r"\bMr\.",
                r"\bMrs\.",
                r"\bMs\.",
                r"\bMiss\.",
                r"\bProf\.",
                r"\bCapt\.",
                r"\bCmdr\.",
                r"\bLt\.",
                r"\bCol\.",
                r"\bGen\.",
                r"\bSgt\.",
                r"\bSt\.",
                r"\bJr\.",
                r"\bSr\.",
                r"\bVs\.",
                r"\bEtc\.",
                r"\bE\.g\.",
                r"\bI\.e\.",
            )
            for pattern in abbreviation_patterns:
                protected = re.sub(
                    pattern,
                    lambda match: match.group(0).replace(
                        ".",
                        "<dot>",
                    ),
                    protected,
                    flags=re.IGNORECASE,
                )

            sentences = []
            for sentence in re.split(
                r"(?<=[.!?])\s+",
                protected,
            ):
                sentence = sentence.replace("<dot>", ".")
                sentence = self._clean_text(sentence)
                if sentence:
                    sentences.append(sentence)

            if len(sentences) <= 2:
                units.append(paragraph)
                continue

            # A long single paragraph is divided into small
            # narrative beats. Two sentences per beat gives the
            # deterministic fallback useful scene granularity
            # without pretending to be the creative director.
            # Pair adjacent sentences deterministically. Semantic transition words
            # are not reliable scene boundaries across genres or languages; the
            # final prose's paragraph boundaries are preferred whenever available.
            for start in range(0, len(sentences), 2):
                units.append(" ".join(sentences[start:start + 2]))

        if not units:
            units = [story]

        return [
            StoryUnit(
                order=index,
                text=text,
            )
            for index, text
            in enumerate(
                units,
                start=1,
            )
        ]

    def _rebalance_story_units(
        self,
        units: list[StoryUnit],
        *,
        minimum_units: int = 4,
    ) -> list[StoryUnit]:
        """
        Deterministically normalize story units into the production
        scene budget when the source contains enough narrative material.

        This is a topology/budget step, not a creative rewrite:
        source text is preserved, no model call is made, and short
        stories are never padded with invented events.
        """
        if not units:
            return []

        if 4 <= len(units) <= DIRECTOR_STORY_SCENES:
            return [
                StoryUnit(
                    order=index,
                    text=unit.text,
                )
                for index, unit in enumerate(
                    units,
                    start=1,
                )
            ]

        pieces: list[str] = []

        abbreviation_patterns = (
            r"\bDr\.",
            r"\bMr\.",
            r"\bMrs\.",
            r"\bMs\.",
            r"\bMiss\.",
            r"\bProf\.",
            r"\bCapt\.",
            r"\bCmdr\.",
            r"\bLt\.",
            r"\bCol\.",
            r"\bGen\.",
            r"\bSgt\.",
            r"\bSt\.",
            r"\bJr\.",
            r"\bSr\.",
            r"\bVs\.",
            r"\bEtc\.",
            r"\bE\.g\.",
            r"\bI\.e\.",
        )

        for unit in units:
            protected = str(
                unit.text or ""
            ).strip()

            for pattern in abbreviation_patterns:
                protected = re.sub(
                    pattern,
                    lambda match: match.group(0).replace(
                        ".",
                        "<dot>",
                    ),
                    protected,
                    flags=re.IGNORECASE,
                )

            for sentence in re.split(
                r"(?<=[.!?])\s+",
                protected,
            ):
                sentence = (
                    sentence
                    .replace("<dot>", ".")
                    .strip()
                )

                if sentence:
                    pieces.append(sentence)

        if len(pieces) < minimum_units:
            # Preserve Story follows the source material; it must not duplicate a
            # one-sentence source into several fake scenes merely to meet topology.
            short_source = [piece for piece in pieces if piece]
            if not short_source:
                short_source = [
                    str(unit.text or "").strip()
                    for unit in units
                    if str(unit.text or "").strip()
                ]

            if not short_source:
                return []

            if minimum_units <= 1:
                return [
                    StoryUnit(order=index, text=piece)
                    for index, piece in enumerate(short_source, start=1)
                ]

            if len(short_source) == 1:
                groups = [
                    list(short_source),
                    list(short_source),
                    list(short_source),
                    list(short_source),
                ]
            elif len(short_source) == 2:
                # Four structural views without inventing facts:
                # establish the first event, preserve the complete source,
                # focus the second event, then close on the complete source.
                groups = [
                    [short_source[0]],
                    [short_source[0], short_source[1]],
                    [short_source[1]],
                    [short_source[0], short_source[1]],
                ]
            else:
                groups = [
                    [short_source[0]],
                    [short_source[0], short_source[1]],
                    [short_source[1], short_source[2]],
                    [short_source[2]],
                ]

            return [
                StoryUnit(
                    order=index,
                    text=" ".join(group).strip(),
                )
                for index, group in enumerate(
                    groups,
                    start=1,
                )
                if any(group)
            ]

        # Four-to-six source sentences are preserved one-to-one.
        if len(pieces) <= DIRECTOR_STORY_SCENES:
            return [
                StoryUnit(
                    order=index,
                    text=piece,
                )
                for index, piece in enumerate(
                    pieces,
                    start=1,
                )
            ]

        # More than six source sentences are compressed into exactly six
        # deterministic contiguous-ish groups without inventing content.
        buckets: list[list[str]] = [
            []
            for _ in range(DIRECTOR_STORY_SCENES)
        ]

        for index, piece in enumerate(pieces):
            bucket = min(
                DIRECTOR_STORY_SCENES - 1,
                int(
                    index * DIRECTOR_STORY_SCENES / len(pieces)
                ),
            )
            buckets[bucket].append(piece)

        return [
            StoryUnit(
                order=index,
                text=" ".join(bucket).strip(),
            )
            for index, bucket in enumerate(
                buckets,
                start=1,
            )
            if bucket
        ]

    # ============================================================
    # STORY MODES
    # ============================================================

    def normalize_story(
        self,
        mode: str,
        user_input: str,
    ) -> str:

        story = self._clean_text(
            user_input
        )

        if not story:
            raise ValueError(
                "Story cannot be empty."
            )

        if mode not in VALID_STORY_MODES:
            raise ValueError(
                f"Unsupported story mode: {mode}"
            )

        # IMPORTANT:
        # Never inject instructions into the user's story.
        #
        # Qwen is responsible for:
        #   - developing AI stories
        #   - expanding supplied stories
        #   - cinematic interpretation
        #
        # The deterministic planner must not introduce words
        # such as "Treat", "Develop", "Clarify", etc.
        return story

    # ============================================================
    # CHARACTER DISCOVERY
    # ============================================================




    def _make_character(
        self,
        name: str,
        index: int,
        story: str = "",
        metadata: dict | None = None,
    ) -> Character:
        metadata = dict(metadata or {})
        character_id = str(metadata.get("character_id", "") or "").strip()
        if not character_id:
            raise RuntimeError(
                f"Qwen semantic character candidate {name!r} is missing its required character_id."
            )
        role = str(metadata.get("role", "") or "").strip() or name or "story character"
        description = str(metadata.get("description", "") or "").strip() or f"Qwen-authored canonical character {name}."
        appearance = {
            "facial_features": f"stable facial identity for {name}",
            "hair": "stable hairstyle",
            "body_build": "natural consistent body structure",
            "body_proportions": "consistent proportions across every shot",
            "skin_tone": "preserve consistent skin tone",
            "age_range": "consistent age appropriate to the story",
            "stable_identity_marks": [],
            "story-derived": False,
            "clothing": {},
        }
        character = Character(
            character_id=character_id,
            name=name,
            role=role,
            description=description,
            personality=str(metadata.get("personality", "") or "Preserve behavior consistently across the story."),
            appearance=appearance,
            clothing={},
            distinctive_features=[],
            character_state={"origin": "qwen-authored canonical profile", "continuity": "preserve identity and state across all relevant shots"},
            continuity_rules=[
                "preserve face geometry", "preserve hair and hairline",
                "preserve body proportions", "preserve stable identity features",
                "preserve story-state continuity",
            ],
            kind=str(metadata.get("kind", "") or ""),
            embodiment=str(metadata.get("embodiment", "uncertain") or "uncertain"),
            fate_status=str(metadata.get("fate_status", "unknown") or "unknown"),
            death_scene=metadata.get("death_scene"),
            on_screen_scenes=list(metadata.get("on_screen_scenes", []) or []),
            appearances=[dict(item) for item in (metadata.get("appearances", []) or []) if isinstance(item, dict)],
        )
        character.build_identity_profile()
        character.build_story_state_profile()
        source = self.references.get_character_source(name)
        character.reference_mode = source["mode"]
        character.reference_paths = source["reference_paths"]
        character.reference_video_paths = source["reference_video_paths"]
        character.reference_audio_paths = source["reference_audio_paths"]
        character.reference_path = source["path"]
        character.reference_video_path = source["reference_video_path"]
        character.reference_audio_path = source["reference_audio_path"]
        if not (character.reference_paths or character.reference_video_paths or character.reference_audio_paths):
            character.reference_mode = "story_generated"
        return character





    @classmethod
    def _semantic_character_metadata(
        cls,
        story: str,
        canonical_names: list[str],
        semantic_result,
        relational_hints: list[dict] | None = None,
        descriptive_hints: list[str] | None = None,
    ) -> dict[str, dict]:
        """Preserve Qwen-authored identity metadata keyed by canonical name.

        For the Qwen creative path, every candidate's type, relationship and aliases
        are retained as authored. Deterministic hint fallbacks apply only when no
        semantic result exists.
        """
        result: dict[str, dict] = {}
        if isinstance(semantic_result, dict):
            candidates = list(semantic_result.get("candidates", []) or [])
            if not candidates:
                candidates = list(semantic_result.get("characters", []) or [])
            for raw in candidates:
                if isinstance(raw, str):
                    raw = {
                        "name": raw,
                        "entity_type": "CHARACTER",
                        "is_character": True,
                        "aliases": [],
                        "identity_type": "named_character",
                    }
                if not isinstance(raw, dict) or not bool(raw.get("is_character", False)):
                    continue
                name = str(raw.get("name", "") or "").strip()
                if not name:
                    continue
                identity_type = str(raw.get("identity_type", "named_character") or "named_character").strip().lower()
                aliases = list(dict.fromkeys(
                    str(alias).strip()
                    for alias in (raw.get("aliases", []) or [])
                    if str(alias or "").strip()
                ))
                result[EntityResolver.normalize(name)] = {
                    "character_id": str(raw.get("character_id", "") or "").strip(),
                    "identity_type": identity_type,
                    "relationship_to": str(raw.get("relationship_to", "") or "").strip() or None,
                    "relationship": str(raw.get("relationship", "") or "").strip() or None,
                    "semantic_aliases": aliases,
                    "kind": str(raw.get("kind", raw.get("entity_type", "")) or "").strip(),
                    "embodiment": str(raw.get("embodiment", "uncertain") or "uncertain").strip().lower(),
                    "fate_status": str(raw.get("fate_status", "unknown") or "unknown").strip().lower(),
                    "death_scene": raw.get("death_scene"),
                    "on_screen_scenes": list(raw.get("on_screen_scenes", []) or []),
                    "appearances": [dict(item) for item in (raw.get("appearances", []) or []) if isinstance(item, dict)],
                    "role": str(raw.get("role", raw.get("entity_type", "")) or "").strip(),
                    "description": str(raw.get("description", "") or "").strip(),
                }
            return result

        # Non-Qwen compatibility path only.
        for hint in descriptive_hints or []:
            canonical = str(hint or "").strip()
            if not canonical:
                continue
            result.setdefault(EntityResolver.normalize(canonical), {
                "identity_type": "descriptive_character",
                "relationship_to": None,
                "relationship": None,
                "semantic_aliases": [],
            })
        for hint in relational_hints or []:
            if not hint.get("strong"):
                continue
            canonical = str(hint.get("name", "") or "").strip()
            if not canonical:
                continue
            key = EntityResolver.normalize(canonical)
            existing = result.get(key)
            if not existing or existing.get("identity_type") != "relational_character":
                result[key] = {
                    "identity_type": "relational_character",
                    "relationship_to": str(hint.get("relationship_to", "") or "").strip() or None,
                    "relationship": str(hint.get("relationship", "") or "").strip() or None,
                    "semantic_aliases": list(dict.fromkeys(hint.get("aliases", []) or [])),
                }
            else:
                result[key]["semantic_aliases"] = list(dict.fromkeys(
                    (result[key].get("semantic_aliases", []) or []) + list(hint.get("aliases", []) or [])
                ))
        return result

    @classmethod
    def _normalize_qwen_candidate_identity_types(cls, story: str, semantic_result):
        """Preserve Qwen's identity decisions verbatim.

        Qwen owns candidate membership, canonical names, aliases, identity_type and
        relationship metadata. Python does not strip titles, rename AI labels, filter
        placeholder-looking surfaces, or rewrite relational identities.
        """
        if not isinstance(semantic_result, dict):
            return semantic_result
        result = dict(semantic_result)
        key = "candidates" if isinstance(result.get("candidates"), list) else "characters"
        candidates = result.get(key)
        if isinstance(candidates, list):
            result[key] = [dict(item) if isinstance(item, dict) else item for item in candidates]
        return result

    @classmethod
    def _reconcile_semantic_characters(
        cls,
        story: str,
        semantic_result,
    ) -> list[str]:
        """Use Qwen's accepted candidates as the roster without semantic re-filtering.

        Qwen's ``is_character`` decision and candidate names/aliases are authoritative.
        Python only removes empty names and exact duplicates, preserving Qwen's order.
        """
        if not isinstance(semantic_result, dict):
            return []

        candidates = list(semantic_result.get("candidates", []) or [])
        if not candidates:
            candidates = list(semantic_result.get("characters", []) or [])

        normalized: list[str] = []
        seen: set[str] = set()
        for raw in candidates:
            if isinstance(raw, str):
                name = raw.strip()
                accepted = bool(name)
            elif isinstance(raw, dict):
                accepted = bool(raw.get("is_character", False))
                name = str(raw.get("name", "") or "").strip()
            else:
                continue
            if not accepted or not name:
                continue
            key = EntityResolver.normalize(name)
            if key and key not in seen:
                seen.add(key)
                normalized.append(name)
        return normalized

    def create_characters(
        self,
        story: str,
        *,
        qwen_character_extractor=None,
        qwen_character_adjudicator=None,
    ) -> list[Character]:
        """Create the canonical roster from Qwen's semantic extraction only.

        Qwen is the sole authority for cast membership, count, character_id, aliases,
        identity type, on-screen scenes, fate and appearances. Python validates the
        returned structure and binds it to Character payloads; it never runs a
        deterministic name detector or invents candidate identities.
        """
        del qwen_character_adjudicator
        self._semantic_character_metadata_cache = {}
        story = self._clean_text(story)
        if not story:
            return []
        if qwen_character_extractor is None:
            raise RuntimeError("Qwen semantic character extraction is required; deterministic character detection is disabled.")
        semantic_result = qwen_character_extractor(story, [])
        semantic_result = self._normalize_qwen_candidate_identity_types(story, semantic_result)
        reconciled = self._reconcile_semantic_characters(story, semantic_result)
        descriptors = reconciled
        metadata = self._semantic_character_metadata(
            story,
            descriptors,
            semantic_result,
        )
        self._semantic_character_metadata_cache = metadata
        characters = []
        for index, descriptor in enumerate(descriptors, start=1):
            info = metadata.get(EntityResolver.normalize(descriptor), {})
            character = self._make_character(descriptor, index, story, metadata=info)
            identity_type = str(info.get("identity_type", "named_character") or "named_character").strip().lower()
            character.identity_type = identity_type or "named_character"
            character.relationship_to = str(info.get("relationship_to", "") or "").strip() or None
            character.relationship = str(info.get("relationship", "") or "").strip() or None
            character.semantic_aliases = list(dict.fromkeys(
                str(value).strip()
                for value in (info.get("semantic_aliases", []) or [])
                if str(value).strip()
            ))
            character.build_identity_profile()
            characters.append(character)
        self.references.resolve_characters(characters)
        self.references.validate(characters, require_images=False)
        return characters

    # ============================================================
    # SCENE EXTRACTION
    # ============================================================

    def create_scenes(
        self,
        story: str,
        characters: list[Character],
        *,
        minimum_scenes: int = 4,
        scene_character_names: list[list[str]] | None = None,
        scene_character_ids: list[list[str]] | None = None,
    ) -> list[Scene]:
        """Build scene topology; character presence comes only from Qwen-authored IDs."""
        units = self._split_story(story)
        units = self._rebalance_story_units(units, minimum_units=max(1, int(minimum_scenes)))
        valid_names = {str(character.name).strip() for character in characters if str(character.name or "").strip()}
        by_id = {
            str(character.character_id).strip(): character
            for character in characters
            if str(character.character_id or "").strip()
        }
        by_name = {
            str(character.name).strip(): character
            for character in characters
            if str(character.name or "").strip()
        }
        scenes = []
        for index, unit in enumerate(units, start=1):
            authored = []
            authored_ids = []
            if scene_character_ids is not None and index - 1 < len(scene_character_ids):
                for value in scene_character_ids[index - 1] or []:
                    cid = str(value or "").strip()
                    if not cid:
                        continue
                    character = by_id.get(cid)
                    if character is None:
                        raise RuntimeError(
                            f"Scene {index} references character_id {cid!r}, which is absent from the Qwen canonical roster."
                        )
                    if cid not in authored_ids:
                        authored_ids.append(cid)
                        authored.append(character.name)
            elif scene_character_names is not None and index - 1 < len(scene_character_names):
                for value in scene_character_names[index - 1] or []:
                    name = str(value or "").strip()
                    if not name:
                        continue
                    if name not in valid_names:
                        raise RuntimeError(
                            f"Scene {index} references character {name!r}, which is absent from the Qwen canonical roster."
                        )
                    if name not in authored:
                        authored.append(name)
                        character = by_name.get(name)
                        if character is not None and str(character.character_id or "").strip():
                            authored_ids.append(str(character.character_id).strip())
            scenes.append(
                Scene(
                    scene_id=f"scene_{index:03d}",
                    order=index,
                    location="",
                    time_of_day="",
                    weather="",
                    atmosphere="",
                    description=unit.text,
                    mood="",
                    lighting="",
                    color_temperature="",
                    environment_details=[],
                    key_props=[],
                    scene_objective=unit.text,
                    characters=authored,
                    character_ids=authored_ids,
                    story_summary=unit.text,
                    continuity_notes="",
                    shot_ids=[],
                )
            )
        return scenes

    # ============================================================
    # SHOT PLANNING
    # ============================================================

    @staticmethod
    def _camera(
        order: int,
    ) -> tuple[str, str]:

        choices = [
            (
                "wide establishing shot",
                "slow controlled push-in",
            ),
            (
                "medium cinematic shot",
                "subtle lateral tracking",
            ),
            (
                "close cinematic shot",
                "slow controlled forward movement",
            ),
            (
                "over-the-shoulder shot",
                "gentle cinematic follow",
            ),
        ]

        return choices[
            (order - 1)
            % len(choices)
        ]

    def _refs_for_characters(
        self,
        characters: list[Character],
        names: list[str],
    ):

        by_name = {
            character.name.lower():
                character
            for character in characters
        }

        images = []
        videos = []
        audio = []

        character_image_bindings = {}

        for name in names:

            character = by_name.get(
                name.lower()
            )

            if character is None:
                continue

            character_images = (
                character.normalized_reference_paths()
            )

            character_videos = (
                character.normalized_video_paths()
            )

            character_audio = (
                character.normalized_audio_paths()
            )

            character_image_bindings[
                character.name
            ] = character_images

            for path in character_images:
                if (
                    path not in images
                    and len(images)
                    < H3_MAX_REFERENCE_IMAGES
                ):
                    images.append(
                        path
                    )

            for path in character_videos:
                if (
                    path not in videos
                    and len(videos)
                    < H3_MAX_REFERENCE_VIDEOS
                ):
                    videos.append(
                        path
                    )

            for path in character_audio:
                if (
                    path not in audio
                    and len(audio)
                    < H3_MAX_REFERENCE_AUDIO
                ):
                    audio.append(
                        path
                    )

        return (
            images,
            videos,
            audio,
            character_image_bindings,
        )

    @staticmethod
    def _native_audio_instruction(
        scene: Scene,
    ) -> str:

        soundscape = (
            f" Soundscape: {scene.atmosphere}."
            if str(scene.atmosphere or "").strip() else ""
        )
        return (
            "Native H3 audio generation policy: "
            "generate suitable scene ambience natively."
            f"{soundscape} "
            "Do not require an external audio reference unless "
            "one is explicitly supplied."
        )

    def create_shots(
        self,
        story: str,
        characters: list[Character],
        scenes: list[Scene],
        workflow_mode: str = WORKFLOW_AUTO,
        profile: str = "base",
    ) -> list[Shot]:

        shots = []

        by_name = {
            character.name.lower():
                character
            for character in characters
        }

        for scene in scenes:

            selected_characters = list(
                scene.characters
            )

            (
                images,
                videos,
                audio,
                bindings,
            ) = self._refs_for_characters(
                characters,
                selected_characters,
            )

            locks = (
                IdentityContinuity.build_locks(
                    characters,
                    selected_characters,
                )
            )

            reference_bindings = (
                IdentityContinuity
                .build_reference_bindings(
                    images,
                    bindings,
                )
            )

            camera_shot, camera_movement = (
                self._camera(
                    len(shots) + 1
                )
            )

            scene_setting = [
                f"Location: {scene.location}" if scene.location else "",
                f"Time: {scene.time_of_day}" if scene.time_of_day else "",
                f"Weather: {scene.weather}" if scene.weather else "",
                f"Lighting: {scene.lighting}" if scene.lighting else "",
                f"Mood: {scene.mood}" if scene.mood else "",
                f"Environment: {', '.join(scene.environment_details)}" if scene.environment_details else "",
            ]
            detailed = " ".join(
                part for part in (scene.description, ". ".join(x for x in scene_setting if x),
                                  f"Camera: {camera_shot}; {camera_movement}.") if part
            ).strip()

            positive_prompt = (
                f"{detailed} "
                f"{self._native_audio_instruction(scene)}"
            )

            negative_prompt = (
                "identity drift, altered face geometry, "
                "different hairstyle, altered hairline, "
                "different body proportions, "
                "altered skin tone, facial deformation, "
                "extra limbs, duplicate person, "
                "inconsistent clothing, inconsistent props"
            )

            (
                positive_prompt,
                negative_prompt,
            ) = IdentityContinuity.merge(
                visual_prompt=positive_prompt,
                locks=locks,
                bindings=reference_bindings,
                negative_prompt=negative_prompt,
            )

            if (
                workflow_mode
                == WORKFLOW_TURBO_REF2VA
                or profile == "turbo"
            ):
                selected_workflow = (
                    WORKFLOW_TURBO_REF2VA
                )
                steps = TURBO_STEPS
            else:
                selected_workflow = (
                    WORKFLOW_REF2VA
                )
                steps = H3_STEPS

            shot = Shot(
                shot_id=(
                    f"shot_{len(shots) + 1:03d}"
                ),
                scene_id=scene.scene_id,
                order=len(shots) + 1,
                duration_seconds=5.2,
                characters=selected_characters,
                location=scene.location,
                time_of_day=scene.time_of_day,
                weather=scene.weather,
                action=scene.scene_objective,
                camera_shot=camera_shot,
                camera_movement=camera_movement,
                lighting=scene.lighting,
                mood=scene.mood,
                visual_prompt=positive_prompt,
                retention_analysis=(
                    "Maintain visual continuity, "
                    "clear subject readability and "
                    "cinematic progression."
                ),
                detailed_description=detailed,
                overall_soundscape=(
                    self._native_audio_instruction(
                        scene
                    )
                ),
                non_diegetic_music=(
                    "Subtle cinematic score when "
                    "appropriate to the story."
                ),
                negative_prompt=negative_prompt,
                continuity_notes=(
                    scene.continuity_notes
                ),
                seed=(
                    100000
                    + len(shots)
                ),
                reference_images=images,
                reference_videos=videos,
                reference_audio=(
                    audio[0]
                    if audio
                    else None
                ),
                reference_audio_paths=audio,
                reference_audio_by_character={
                    name: (
                        by_name[
                            name.lower()
                        ]
                        .normalized_audio_paths()
                    )
                    for name in selected_characters
                    if name.lower()
                    in by_name
                },
                reference_video_by_character={
                    name: (
                        by_name[
                            name.lower()
                        ]
                        .normalized_video_paths()
                    )
                    for name in selected_characters
                    if name.lower()
                    in by_name
                },
                speaking_characters=selected_characters,
                speech_text="",
                dialogue_events=[],
                is_scene_boundary=(len(shots) == 0 or shots[-1].scene_id != scene.scene_id),
                character_spatial_bboxes={},
                character_spatial_regions={},
                character_spatial_bboxes_start={},
                character_spatial_bboxes_end={},
                character_spatial_regions_start={},
                character_spatial_regions_end={},
                reference_bindings=reference_bindings,
                identity_locks=locks,
                workflow_mode=selected_workflow,
                keyframe_images=[],
                keyframe_positions=[],
                extend_take_source_video=None,
                width=H3_WIDTH,
                height=H3_HEIGHT,
                fps=H3_FPS,
                frames_per_shot=H3_FRAMES_PER_SHOT,
                steps=steps,
            )

            shots.append(
                shot
            )

        return shots

    # ============================================================
    # PLAN VALIDATION
    # ============================================================

    def _validate_plan(
        self,
        characters,
        shots,
    ):

        for shot in shots:

            if (
                shot.width,
                shot.height,
            ) != (
                H3_WIDTH,
                H3_HEIGHT,
            ):
                raise RuntimeError(
                    f"{shot.shot_id}: invalid H3 resolution."
                )

            if shot.fps != H3_FPS:
                raise RuntimeError(
                    f"{shot.shot_id}: invalid FPS."
                )

            images = len(
                shot.reference_images
            )

            videos = len(
                shot.reference_videos
            )

            audio = len(
                shot.reference_audio_paths
            )

            if images > H3_MAX_REFERENCE_IMAGES:
                raise RuntimeError(
                    f"{shot.shot_id}: too many image refs."
                )

            if videos > H3_MAX_REFERENCE_VIDEOS:
                raise RuntimeError(
                    f"{shot.shot_id}: too many video refs."
                )

            if audio > H3_MAX_REFERENCE_AUDIO:
                raise RuntimeError(
                    f"{shot.shot_id}: too many audio refs."
                )

            if (
                images
                + videos
                + audio
                > H3_MAX_REFERENCE_FILES
            ):
                raise RuntimeError(
                    f"{shot.shot_id}: too many total refs."
                )

            # Audio reference is optional.
            # H3 may generate native audio from the prompt.
            if not audio:
                if (
                    "Native H3 audio generation policy"
                    not in shot.overall_soundscape
                ):
                    raise RuntimeError(
                        f"{shot.shot_id}: missing native audio policy."
                    )

            if shot.characters:
                if not shot.identity_locks:
                    raise RuntimeError(
                        f"{shot.shot_id}: "
                        "character identity locks missing."
                    )

    # ============================================================
    # COMPLETE PLAN
    # ============================================================

    def build(
        self,
        *,
        mode: str,
        user_input: str,
        workflow_mode: str = WORKFLOW_AUTO,
        profile: str = "base",
    ) -> dict:

        story = self.normalize_story(
            mode,
            user_input,
        )

        # Do not run the word-list character detector in the live Qwen path.
        # It is only a legacy/offline fallback when the Director is disabled.
        # When Qwen is enabled, the final-story extractor owns cast identity and
        # count; an empty provisional roster is safer than guessed characters.
        characters = []

        scenes = self.create_scenes(
            story,
            characters,
        )

        shots = self.create_shots(
            story,
            characters,
            scenes,
            workflow_mode=workflow_mode,
            profile=profile,
        )

        scene_shot_ids = {}

        for shot in shots:
            shot.semantic_content_digest = semantic_content_digest(shot.to_dict())
            scene_shot_ids.setdefault(
                shot.scene_id,
                [],
            ).append(
                shot.shot_id
            )

        scene_dicts = []

        for scene in scenes:
            scene.shot_ids = list(
                scene_shot_ids.get(
                    scene.scene_id,
                    [],
                )
            )

            scene_dicts.append(
                scene.to_dict()
            )

        self._validate_plan(
            characters,
            shots,
        )

        character_dicts = [
            character.to_dict()
            for character in characters
        ]

        shot_dicts = [
            shot.to_dict()
            for shot in shots
        ]

        return {
            "story": story,
            "story_mode": mode,
            "profile": profile,
            "workflow_mode": workflow_mode,
            "preview_ready": not director_enabled(),
            "director_pending": director_enabled(),

            "character_count": len(
                character_dicts
            ),
            "scene_count": len(
                scene_dicts
            ),
            "shot_count": len(
                shot_dicts
            ),

            "characters": character_dicts,
            "scenes": scene_dicts,
            "shots": shot_dicts,
            "visual_language": {},

            "width": H3_WIDTH,
            "height": H3_HEIGHT,
            "fps": H3_FPS,
            "frames_per_shot": (
                H3_FRAMES_PER_SHOT
            ),
            "normal_steps": H3_STEPS,
            "turbo_steps": TURBO_STEPS,

            "audio_policy": (
                "Use supplied reference audio when present; "
                "otherwise request native H3 audio generation "
                "from the shot soundscape/dialogue prompt."
            ),
        }
