"""Shared compiler from canonical production JSON to the existing H3 runtime plan."""
from __future__ import annotations

from copy import deepcopy
import json

from typing import Any, Mapping

from planner.config import DIRECTOR_SHOTS_PER_SCENE, H3_FPS, H3_FRAMES_PER_SHOT
from planner.entity_resolver import EntityResolver
from planner.text_ops import collapse_ws
from planner.production_schema import ProductionPlan


class ProductionCompiler:
    """Prepare runtime Character/Scene/Shot structures without creative rewriting."""

    def compile(self, production: ProductionPlan | Mapping[str, Any], *, input_mode: str = "imported_json") -> dict[str, Any]:
        plan = (
            production
            if isinstance(production, ProductionPlan)
            else ProductionPlan.model_validate(dict(production))
        )
        runtime = plan.to_runtime_plan()
        character_names = {
            item["character_id"]: item["name"] for item in runtime["characters"]
        }
        scenes_by_id = {item["scene_id"]: item for item in runtime["scenes"]}
        default_duration = float(H3_FRAMES_PER_SHOT) / float(H3_FPS)

        for scene in runtime["scenes"]:
            order = int(scene.get("scene_number") or 0)
            scene["order"] = order
            scene["scene_number"] = order
            scene["characters"] = [
                character_names.get(cid, cid) for cid in scene.get("character_ids", []) or []
            ]
            scene["shot_ids"] = [
                shot.get("shot_id")
                for shot in runtime["shots"]
                if str(shot.get("scene_id", "")) == str(scene.get("scene_id", ""))
            ]

        for shot in runtime["shots"]:
            scene = scenes_by_id.get(str(shot.get("scene_id", "")), {})
            shot["order"] = int(shot.get("shot_number") or 0)
            shot["characters"] = [
                character_names.get(cid, cid) for cid in shot.get("character_ids", []) or []
            ]
            shot["character_ids"] = list(shot.get("character_ids", []) or [])
            shot["action_character_ids"] = [
                cid for cid in (shot.get("action_character_ids", []) or [])
                if cid in set(shot["character_ids"])
            ]
            shot["duration_seconds"] = float(shot.get("duration_seconds") or default_duration)
            shot["location"] = str(shot.get("location") or scene.get("location", "") or "")
            if not str(shot.get("time_of_day", "") or "").strip():
                shot["time_of_day"] = str(scene.get("time_of_day", "") or "")
            if not str(shot.get("weather", "") or "").strip():
                shot["weather"] = str(scene.get("weather", "") or "")
            events = []
            for event in shot.get("dialogue_events", []) or []:
                item = dict(event)
                speaker_id = str(item.get("speaker_id", "") or "").strip()
                if not speaker_id:
                    raise ValueError(f"Shot {shot.get('shot_id')} dialogue event is missing speaker_id.")
                item["speaker_id"] = speaker_id
                if not str(item.get("speaker", "") or "").strip():
                    item["speaker"] = character_names.get(speaker_id, speaker_id)
                events.append(item)
            shot["dialogue_events"] = events
            shot.setdefault("frames_per_shot", int(H3_FRAMES_PER_SHOT))
            shot.setdefault("h3_effective_frames", int(H3_FRAMES_PER_SHOT))
            shot.setdefault("h3_effective_duration_seconds", default_duration)
            shot.setdefault("workflow_mode", "auto")
            shot.setdefault("is_scene_boundary", int(shot.get("shot_number") or 0) == 1)

        runtime["production_schema_version"] = plan.schema_version
        runtime["production_source"] = str(input_mode or "imported_json")
        runtime["story"] = plan.story
        runtime["title"] = plan.title
        return runtime

    def compile_to_runtime_plan(self, production: ProductionPlan | Mapping[str, Any], *, input_mode: str = "imported_json") -> dict[str, Any]:
        return self.compile(production, input_mode=input_mode)


def compile_production_plan(production: ProductionPlan | Mapping[str, Any], *, input_mode: str = "imported_json") -> dict[str, Any]:
    return ProductionCompiler().compile(production, input_mode=input_mode)


# Camera vocabulary retained from the retired cinematic compiler.
CAMERA_SHOT_OPTIONS = (
    "extreme wide", "wide", "full", "medium wide", "medium", "medium close-up",
    "close-up", "extreme close-up", "over-the-shoulder", "two-shot", "pov", "insert",
)
CAMERA_MOVEMENT_OPTIONS = (
    "static", "pan", "tilt", "dolly", "tracking", "handheld", "crane", "push-in", "orbit",
)
DEFAULT_CAMERA_SHOT = "medium wide"
DEFAULT_CAMERA_MOVEMENT = "static"

def _camera_key(value: object) -> str:
    text = str(value or "").strip().casefold()
    text = text.replace("‐", "-").replace("‑", "-").replace("‒", "-")
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = collapse_ws(text)
    return text.rstrip(".!;, ").strip()



def normalize_camera_shot(value: object) -> tuple[str, str]:
    """Return (canonical value, status) where status is unchanged/normalized/fallback."""
    raw = _camera_key(value)
    aliases = {
        "wide establishing shot": "extreme wide",
        "establishing shot": "extreme wide",
        "extreme wide shot": "extreme wide",
        "wide shot": "wide",
        "full shot": "full",
        "medium wide shot": "medium wide",
        "medium shot": "medium",
        "medium close up": "medium close-up",
        "medium closeup": "medium close-up",
        "medium close-up shot": "medium close-up",
        "close up": "close-up",
        "closeup": "close-up",
        "close-up shot": "close-up",
        "close-up detail": "close-up",
        "extreme close up": "extreme close-up",
        "extreme closeup": "extreme close-up",
        "extreme close-up shot": "extreme close-up",
        "over the shoulder": "over-the-shoulder",
        "over-the-shoulder shot": "over-the-shoulder",
        "two shot": "two-shot",
        "two shot framing": "two-shot",
        "point of view": "pov",
        "p.o.v.": "pov",
        "insert shot": "insert",
    }
    candidate = aliases.get(raw, raw)
    # Remove a generic trailing word only when the remainder is itself canonical.
    if candidate.endswith(" shot") and candidate[:-5].strip() in CAMERA_SHOT_OPTIONS:
        candidate = candidate[:-5].strip()
    if candidate in CAMERA_SHOT_OPTIONS:
        return candidate, "unchanged" if candidate == raw else "normalized"
    return DEFAULT_CAMERA_SHOT, "fallback"



def normalize_camera_movement(value: object) -> tuple[str, str]:
    """Normalize clear camera-movement aliases; unknown values fail closed to static."""
    raw = _camera_key(value)
    aliases = {
        "static shot": "static",
        "no movement": "static",
        "locked off": "static",
        "locked-off": "static",
        "slow pan": "pan",
        "gentle pan": "pan",
        "slow tilt": "tilt",
        "tracking shot": "tracking",
        "camera tracking": "tracking",
        "dolly in": "push-in",
        "dolly forward": "push-in",
        "slow dolly in": "push-in",
        "slow dolly forward": "push-in",
        "slow push in": "push-in",
        "slow push-in": "push-in",
        "slow controlled push-in": "push-in",
        "gentle push-in": "push-in",
        "push in": "push-in",
        "dolly back": "dolly",
        "dolly out": "dolly",
        "slow dolly back": "dolly",
        "slow dolly out": "dolly",
        "pull back": "dolly",
        "camera orbit": "orbit",
        "crane shot": "crane",
        "hand-held": "handheld",
    }
    candidate = aliases.get(raw, raw)
    if candidate.endswith(" shot") and candidate[:-5].strip() in CAMERA_MOVEMENT_OPTIONS:
        candidate = candidate[:-5].strip()
    if candidate in CAMERA_MOVEMENT_OPTIONS:
        return candidate, "unchanged" if candidate == raw else "normalized"
    return DEFAULT_CAMERA_MOVEMENT, "fallback"




class CinematicCompiler:
    """
    Deterministic production compiler for Qwen cinematic shot blueprints.

    Qwen is responsible for creative decisions:
      - action
      - camera shot
      - camera movement
      - lens / depth of field
      - composition
      - lighting
      - color temperature
      - mood
      - visual prompt

    This compiler is responsible for:
      - preserving those creative decisions
      - filling mechanical production fields
      - enforcing scene / character contracts
      - preserving continuity
      - producing the complete downstream Shot dictionary

    No model or GPU work happens here.
    """

    DEFAULT_NEGATIVE_PROMPT = (
        "identity drift, duplicate character, face deformation, "
        "inconsistent clothing, inconsistent appearance, malformed hands"
    )

    DEFAULT_SOUND = (
        "Natural cinematic environmental sound appropriate to the scene."
    )

    DEFAULT_MUSIC = (
        "Subtle cinematic score supporting the scene without "
        "overpowering dialogue or sound effects."
    )

    ENVIRONMENT_ONLY_ACTION = (
        "Unoccupied environment detail of the established set; no characters are present or visible."
    )
    ENVIRONMENT_ONLY_PROMPT = (
        "Unoccupied environment detail of the established set; no visible characters, "
        "no character action, and stable motivated production lighting."
    )
    ENVIRONMENT_ONLY_CONTINUITY = (
        "Maintain unoccupied location, props, lighting direction and environment continuity; "
        "do not introduce visible characters."
    )
    ENVIRONMENT_ONLY_NEGATIVE = (
        "visible characters, people, faces, bodies, character action, identity drift, "
        "duplicate character, face deformation, inconsistent clothing, inconsistent appearance, malformed hands"
    )

    REQUIRED_CREATIVE_FIELDS = (
        "shot_id",
        "scene_id",
        "action",
        "camera_shot",
        "camera_movement",
        "lens_and_depth_of_field",
        "composition_notes",
        "lighting",
        "color_temperature",
        "mood",
        "visual_prompt",
    )

    def __init__(
        self,
        character_names: set[str] | None = None,
        characters: list[dict] | None = None,
    ) -> None:

        payloads = [item for item in (characters or []) if isinstance(item, dict)]
        if payloads:
            names_source = [
                str(item.get("name", "") or "").strip()
                for item in payloads if str(item.get("name", "") or "").strip()
            ]
        else:
            names_source = [str(name).strip() for name in (character_names or set()) if str(name or "").strip()]

        self.character_names = {
            EntityResolver.normalize(name)
            for name in names_source
            if EntityResolver.normalize(name)
        }

        self._character_display_names = {
            EntityResolver.normalize(name): str(name).strip()
            for name in names_source
            if EntityResolver.normalize(name)
        }
        self._character_ids_by_name = {
            EntityResolver.normalize(str(item.get("name", "") or "")): str(item.get("character_id", "") or "").strip()
            for item in payloads
            if EntityResolver.normalize(str(item.get("name", "") or ""))
            and str(item.get("character_id", "") or "").strip()
        }
        self._character_names_by_id = {
            str(item.get("character_id", "") or "").strip(): str(item.get("name", "") or "").strip()
            for item in payloads
            if str(item.get("character_id", "") or "").strip()
            and str(item.get("name", "") or "").strip()
        }

    # ============================================================
    # BASIC HELPERS
    # ============================================================

    @staticmethod
    def _string(
        value: Any,
        default: str = "",
    ) -> str:

        text = str(
            value
            or ""
        ).strip()

        return (
            text
            if text
            else default
        )

    @staticmethod
    def _list(
        value: Any,
    ) -> list[str]:

        if value is None:
            return []

        if isinstance(
            value,
            str,
        ):

            return [
                part.strip()
                for part
                in value.split(",")
                if part.strip()
            ]

        if isinstance(
            value,
            (list, tuple, set),
        ):

            return [
                str(item).strip()
                for item
                in value
                if str(item).strip()
            ]

        return [
            str(value).strip()
        ] if str(value).strip() else []

    @staticmethod
    def _float(
        value: Any,
        default: float,
    ) -> float:

        try:

            number = float(
                value
            )

        except (
            TypeError,
            ValueError,
        ):

            return default

        if number <= 0:
            return default

        return number

    # ============================================================
    # CHARACTER CONTRACT
    # ============================================================

    def _canonical_characters(
        self,
        values: Any,
        _scene_characters: list[str] | None = None,
    ) -> list[str]:

        canonical_names = [
            self._character_display_names[key]
            for key in sorted(self._character_display_names)
            if key
        ]

        allowed = {
            EntityResolver.normalize(name): name
            for name in canonical_names
        }

        result: list[str] = []
        seen: set[str] = set()

        for value in self._list(
            values
        ):

            key = EntityResolver.normalize(value)

            canonical = allowed.get(key)
            if canonical is None:
                continue

            canonical_key = EntityResolver.normalize(canonical)
            if canonical_key in seen:
                continue

            seen.add(
                canonical_key
            )

            # Preserve the input spelling when it is already an exact canonical
            # identity (case-insensitively). This keeps downstream continuity
            # keys such as ``Alex`` stable even when the compiler was initialized
            # from a normalized set such as ``{"alex"}``. Aliases still resolve
            # to the canonical display spelling.
            result.append(
                value.strip()
                if EntityResolver.normalize(value) == canonical_key
                else canonical
            )

        return result

    # ============================================================
    # DERIVED PRODUCTION FIELDS
    # ============================================================

    @classmethod
    def _derive_detailed_description(
        cls,
        scene: dict,
        shot: dict,
    ) -> str:

        description = cls._string(
            shot.get(
                "detailed_description"
            )
        )

        if description:
            return description

        action = cls._string(
            shot.get(
                "action"
            )
        )

        camera = cls._string(
            shot.get(
                "camera_shot"
            )
        )

        movement = cls._string(
            shot.get(
                "camera_movement"
            )
        )

        location = cls._string(
            shot.get(
                "location"
            )
            or scene.get(
                "location"
            )
        )

        parts = [
            part
            for part
            in (
                action,
                (
                    f"{camera} framing"
                    if camera
                    else ""
                ),
                (
                    f"{movement}"
                    if movement
                    else ""
                ),
                (
                    f"in {location}"
                    if location
                    else ""
                ),
            )
            if part
        ]

        if parts:
            return ". ".join(parts) + "."
        binding_declared = "character_ids" in shot or "characters" in shot
        if binding_declared and not shot.get("character_ids") and not shot.get("characters"):
            return cls.ENVIRONMENT_ONLY_PROMPT
        return cls._string(scene.get("description"))

    @classmethod
    def _derive_soundscape(
        cls,
        scene: dict,
        shot: dict,
    ) -> str:

        existing = cls._string(
            shot.get(
                "overall_soundscape"
            )
        )

        if existing:
            return existing

        atmosphere = cls._string(
            scene.get(
                "atmosphere"
            )
        )

        if atmosphere:
            return (
                f"{atmosphere}. "
                + cls.DEFAULT_SOUND
            )

        return cls.DEFAULT_SOUND

    @classmethod
    def _derive_music(
        cls,
        scene: dict,
        shot: dict,
    ) -> str:

        existing = cls._string(
            shot.get(
                "non_diegetic_music"
            )
        )

        if existing:
            return existing

        mood = cls._string(
            shot.get(
                "mood"
            )
            or scene.get(
                "mood"
            )
        )

        if mood:
            return (
                f"Score shaped around the "
                f"{mood.lower()} mood."
            )

        return cls.DEFAULT_MUSIC

    @classmethod
    def _continuity_state(
        cls,
        value: Any,
        field_name: str,
    ) -> dict:
        if value is None:
            return {}
        if isinstance(value, dict):
            return deepcopy(value)
        text = str(value).strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"state_description": text}
        return parsed if isinstance(parsed, dict) else {"state_description": str(parsed)}

    @classmethod
    def _derive_continuity(
        cls,
        scene: dict,
        shot: dict,
    ) -> str:

        binding_declared = "character_ids" in shot or "characters" in shot
        empty_binding = bool(
            binding_declared and not shot.get("character_ids") and not shot.get("characters")
        )
        if empty_binding:
            # Never let character-bearing continuity notes or inherited scene notes
            # reach an unbound, empty-character environment/detail shot.
            return cls.ENVIRONMENT_ONLY_CONTINUITY

        existing = cls._string(
            shot.get(
                "continuity_notes"
            )
        )

        if existing:
            return existing

        scene_notes = cls._string(
            scene.get(
                "continuity_notes"
            )
        )

        if scene_notes:
            return scene_notes

        return (
            "Maintain character identity, clothing, "
            "location, props, lighting direction, "
            "and visual style from the preceding shot."
        )

    @classmethod
    def _derive_negative_prompt(
        cls,
        shot: dict,
    ) -> str:

        binding_declared = "character_ids" in shot or "characters" in shot
        if binding_declared and not shot.get("character_ids") and not shot.get("characters"):
            return cls.ENVIRONMENT_ONLY_NEGATIVE
        existing = cls._string(
            shot.get(
                "negative_prompt"
            )
        )

        if existing:
            return existing

        return cls.DEFAULT_NEGATIVE_PROMPT

    # ============================================================
    # VALIDATION
    # ============================================================

    def _validate_creative_fields(
        self,
        shot: dict,
    ) -> None:

        missing = [
            field
            for field
            in self.REQUIRED_CREATIVE_FIELDS
            if not self._string(
                shot.get(
                    field
                )
            )
        ]

        if missing:

            raise ValueError(
                "Cinematic shot is missing required "
                "creative fields: "
                + ", ".join(
                    missing
                )
            )

    def _validate_characters(
        self,
        characters: list[str],
    ) -> None:

        if not self.character_names:
            return

        unknown = [
            name
            for name in characters
            if EntityResolver.normalize(name)
            not in self.character_names
        ]

        if unknown:

            raise ValueError(
                "Cinematic shot contains unknown "
                "characters: "
                + ", ".join(
                    unknown
                )
            )

    # ============================================================
    # SHOT COMPILATION
    # ============================================================

    def _fallback_shots_for_scene(
        self,
        scene: dict,
        count: int,
    ) -> list[dict]:

        scene_id = self._string(
            scene.get(
                "scene_id",
            )
        )

        if not scene_id:
            return []

        # Compiler fallback shots have no Qwen-authored shot identity binding.
        # Never reuse character-bearing Architect scene prose as their action or
        # visual prompt; use a strictly non-character environment/detail shot.
        fallback_action = self.ENVIRONMENT_ONLY_ACTION
        fallback_visual_prompt = self.ENVIRONMENT_ONLY_PROMPT

        location = self._string(
            scene.get(
                "location",
            ),
            "cinematic environment",
        )

        lighting = self._string(
            scene.get(
                "lighting",
            ),
            "cinematic naturalistic lighting",
        )

        color_temperature = self._string(
            scene.get(
                "color_temperature",
            ),
            "natural cinematic color temperature",
        )

        mood = self._string(
            scene.get(
                "mood",
            ),
            "cinematic",
        )

        templates = (
            {
                "camera_shot": "wide establishing shot",
                "camera_movement": "slow controlled push-in",
                "lens_and_depth_of_field": (
                    "wide-angle perspective with deep focus"
                ),
                "composition_notes": (
                    "rule of thirds with leading lines and layered depth"
                ),
                "retention_analysis": (
                    "Establish the location, scale, and immediate narrative situation."
                ),
            },
            {
                "camera_shot": "medium close-up",
                "camera_movement": "slow push-in",
                "lens_and_depth_of_field": (
                    "normal perspective with shallow depth of field"
                ),
                "composition_notes": (
                    "subject isolation with environmental context"
                ),
                "retention_analysis": (
                    "Move attention to the primary action or emotional beat."
                ),
            },
            {
                "camera_shot": "close-up detail",
                "camera_movement": "gentle drift",
                "lens_and_depth_of_field": (
                    "short telephoto with shallow depth of field"
                ),
                "composition_notes": (
                    "tight framing on the telling detail or reaction"
                ),
                "retention_analysis": (
                    "Land the scene's emotional beat on a specific detail."
                ),
            },
        )

        result: list[dict] = []

        for index in range(
            max(
                0,
                int(count),
            )
        ):

            template = templates[index % len(templates)]

            result.append(
                {
                    "shot_id": (
                        f"{scene_id}"
                        f"_shot_fallback_{index + 1:03d}"
                    ),
                    "scene_id": scene_id,
                    "duration_seconds": 5.2,
                    # Deterministic fallback shots never invent or inherit scene-wide
                    # visibility. An explicit empty binding is an environment/detail shot;
                    # shot-specific Qwen character bindings are preserved on Qwen shots.
                    "characters": [],
                    "character_ids": [],
                    "action_character_ids": [],
                    "location": location,
                    "action": fallback_action,
                    "camera_shot": template[
                        "camera_shot"
                    ],
                    "camera_movement": template[
                        "camera_movement"
                    ],
                    "lens_and_depth_of_field": template[
                        "lens_and_depth_of_field"
                    ],
                    "composition_notes": template[
                        "composition_notes"
                    ],
                    "lighting": lighting,
                    "color_temperature": color_temperature,
                    "mood": mood,
                    "visual_prompt": fallback_visual_prompt,
                    "retention_analysis": template[
                        "retention_analysis"
                    ],
                    "detailed_description": fallback_visual_prompt,
                    "overall_soundscape": "",
                    "non_diegetic_music": "",
                    "negative_prompt": "",
                    "continuity_notes": self.ENVIRONMENT_ONLY_CONTINUITY,
                    "continuity_character_ids": [],
                    "continuity_environment_refs": ["environment"],
                    "speaking_characters": [],
                    "speech_text": "",
                }
            )

        return result

    def compile_shot(
        self,
        scene: dict,
        qwen_shot: dict,
        ordinal: int,
    ) -> dict:

        if not isinstance(
            scene,
            dict,
        ):

            raise TypeError(
                "scene must be a dictionary."
            )

        if not isinstance(
            qwen_shot,
            dict,
        ):

            raise TypeError(
                "qwen_shot must be a dictionary."
            )

        scene_id = self._string(
            scene.get(
                "scene_id"
            )
        )

        if not scene_id:

            raise ValueError(
                "Scene has no scene_id."
            )

        shot = deepcopy(
            qwen_shot
        )

        # This is the final compilation boundary.  In particular, shots supplied by
        # _fallback_shots_for_scene() do not pass through QwenDirector._sanitize_shots,
        # so normalize the vocabulary here as well.  Doing this before required-field
        # validation also gives legacy/cached inputs the same fail-closed behavior as
        # newly generated shots.
        shot["camera_shot"], _camera_shot_status = normalize_camera_shot(
            shot.get("camera_shot", "")
        )
        shot["camera_movement"], _camera_movement_status = normalize_camera_movement(
            shot.get("camera_movement", "")
        )

        self._validate_creative_fields(
            shot
        )

        if "character_ids" not in shot and "characters" not in shot:
            raise ValueError(
                "Cinematic shot must provide explicit Qwen-authored character_ids; scene-character inheritance is disabled."
            )
        if "character_ids" not in shot:
            raise ValueError(
                "Cinematic shot must declare character_ids explicitly (use [] for an empty shot binding)."
            )
        raw_character_ids = self._list(shot.get("character_ids", []))
        if raw_character_ids and self._character_names_by_id:
            unknown_ids = [cid for cid in raw_character_ids if cid not in self._character_names_by_id]
            if unknown_ids:
                raise ValueError(
                    "Cinematic shot contains unknown character_ids: " + ", ".join(unknown_ids)
                )
        # Scene-specific presence defense in depth: the compiler independently
        # rejects shot character_ids not present in Qwen's scene presence list.
        if "character_ids" not in scene:
            raise ValueError(
                "Cinematic scene must declare explicit Qwen-authored character_ids presence; scene-presence inheritance is disabled."
            )
        scene_character_ids = self._list(scene.get("character_ids", []))
        out_of_scene_ids = [cid for cid in raw_character_ids if cid not in set(scene_character_ids)]
        if out_of_scene_ids:
            raise ValueError(
                f"Cinematic shot character_ids {out_of_scene_ids!r} are absent from scene {scene_id} presence {scene_character_ids!r}."
            )
        # Explicit action-subject contract: Qwen declares which stable IDs are
        # visually depicted by the shot action/prompt. It must equal character_ids.
        if "action_character_ids" not in shot:
            if raw_character_ids:
                # Backward-compatible non-empty binding; live Qwen schema requires
                # action_character_ids explicitly and empty-binding shots must never
                # omit the explicit visual-subject contract.
                shot["action_character_ids"] = list(raw_character_ids)
            else:
                raise ValueError(
                    "Cinematic shot must declare action_character_ids explicitly; Python will not infer depicted characters from action text."
                )
        raw_action_character_ids = self._list(shot.get("action_character_ids", []))
        if raw_action_character_ids and self._character_names_by_id:
            unknown_action_ids = [cid for cid in raw_action_character_ids if cid not in self._character_names_by_id]
            if unknown_action_ids:
                raise ValueError(
                    "Cinematic shot contains unknown action_character_ids: " + ", ".join(unknown_action_ids)
                )
        if set(raw_action_character_ids) != set(raw_character_ids):
            raise ValueError(
                f"Cinematic shot action_character_ids {raw_action_character_ids!r} must equal character_ids "
                f"{raw_character_ids!r}; action and visible-subject bindings conflict."
            )
        shot_characters = self._list(shot.get("characters", []))
        if not shot_characters:
            shot_characters = [
                self._character_names_by_id[cid]
                for cid in raw_character_ids
                if cid in self._character_names_by_id
            ]
        elif not raw_character_ids:
            raise ValueError(
                "Cinematic shot lists characters without their Qwen-authored character_ids; Python will not infer IDs from names."
            )
        characters = self._canonical_characters(shot_characters)
        self._validate_characters(characters)
        compiled_character_ids: list[str] = []
        if raw_character_ids:
            compiled_name_keys = {EntityResolver.normalize(name) for name in characters}
            for cid in raw_character_ids:
                mapped_name = self._character_names_by_id.get(cid, "")
                if mapped_name and EntityResolver.normalize(mapped_name) not in compiled_name_keys:
                    raise ValueError(
                        f"Cinematic shot character_id {cid!r} does not match compiled characters {characters!r}."
                    )
                if cid not in compiled_character_ids:
                    compiled_character_ids.append(cid)
        shot_id = self._string(
            shot.get(
                "shot_id"
            )
        )

        if not shot_id:

            shot_id = (
                f"{scene_id}"
                f"_shot_{ordinal:03d}"
            )

        location = self._string(
            shot.get(
                "location"
            )
            or scene.get(
                "location"
            )
        )

        duration = self._float(
            shot.get(
                "duration_seconds"
            ),
            5.0,
        )

        compiled = {
            "shot_id":
                shot_id,

            "scene_id":
                scene_id,

            "order":
                ordinal,

            "duration_seconds":
                duration,

            "characters":
                characters,

            "character_ids":
                compiled_character_ids,

            "action_character_ids":
                list(raw_action_character_ids),

            "location":
                location,

            "action":
                self._string(
                    shot.get(
                        "action"
                    ),
                    self.ENVIRONMENT_ONLY_ACTION
                    if not raw_character_ids
                    else self._string(
                        scene.get(
                            "scene_objective"
                        )
                        or scene.get(
                            "description"
                        )
                    ),
                ),

            "camera_shot":
                self._string(
                    shot.get(
                        "camera_shot"
                    )
                ),

            "camera_movement":
                self._string(
                    shot.get(
                        "camera_movement"
                    )
                ),

            "lens_and_depth_of_field":
                self._string(
                    shot.get(
                        "lens_and_depth_of_field"
                    )
                ),

            "composition_notes":
                self._string(
                    shot.get(
                        "composition_notes"
                    )
                ),

            "lighting":
                self._string(
                    shot.get(
                        "lighting"
                    )
                    or scene.get(
                        "lighting"
                    )
                ),

            "color_temperature":
                self._string(
                    shot.get(
                        "color_temperature"
                    )
                    or scene.get(
                        "color_temperature"
                    )
                ),

            "mood":
                self._string(
                    shot.get(
                        "mood"
                    )
                    or scene.get(
                        "mood"
                    )
                ),

            "visual_prompt":
                self._string(
                    shot.get(
                        "visual_prompt"
                    ),
                    self.ENVIRONMENT_ONLY_PROMPT
                    if not raw_character_ids
                    else self._string(
                        scene.get(
                            "description"
                        )
                    ),
                ),

            "retention_analysis":
                self._string(
                    shot.get(
                        "retention_analysis"
                    ),
                    "Advance the scene while preserving "
                    "visual and narrative continuity.",
                ),

            "detailed_description":
                self._derive_detailed_description(
                    scene,
                    shot,
                ),

            "overall_soundscape":
                self._derive_soundscape(
                    scene,
                    shot,
                ),

            "non_diegetic_music":
                self._derive_music(
                    scene,
                    shot,
                ),

            "negative_prompt":
                self._derive_negative_prompt(
                    shot
                ),

            "continuity_notes":
                self._derive_continuity(
                    scene,
                    shot,
                ),
            "continuity_character_ids": (
                list(shot.get("continuity_character_ids") or [])  # type: ignore[arg-type]
                if isinstance(shot.get("continuity_character_ids"), list)
                else list(raw_character_ids or [])
            ),
            "continuity_environment_refs": (
                [str(v).strip() for v in (shot.get("continuity_environment_refs") or []) if str(v).strip()]
                if isinstance(shot.get("continuity_environment_refs"), list)
                else ([] if raw_character_ids else ["environment"])
            ),

            "speaking_characters":
                (
                    list(dict.fromkeys(
                        str(event.get("speaker", "") or "").strip()
                        for event in (shot.get("dialogue_events", []) or [])
                        if isinstance(event, dict) and str(event.get("speaker", "") or "").strip()
                    ))
                    if any(
                        isinstance(event, dict) and str(event.get("speaker", "") or "").strip()
                        for event in (shot.get("dialogue_events", []) or [])
                    )
                    else []
                    if not shot.get("speaking_characters")
                    else self._canonical_characters(
                        shot.get(
                            "speaking_characters",
                            [],
                        ),
                        characters,
                    )
                ),

            "speech_text":
                self._string(
                    shot.get(
                        "speech_text"
                    )
                ),

            "dialogue_events": deepcopy(
                shot.get("dialogue_events", []) or []
            ),
            "continuity_start_state": self._continuity_state(
                shot.get("continuity_start_state", shot.get("continuity_state_start")),
                "continuity_start_state",
            ),

            "continuity_end_state": self._continuity_state(
                shot.get("continuity_end_state", shot.get("continuity_state_end")),
                "continuity_end_state",
            ),
            "is_scene_boundary": bool(
                shot.get("is_scene_boundary", False)
            ),

            "character_spatial_bboxes": deepcopy(
                shot.get("character_spatial_bboxes", {}) or {}
            ),

            "character_spatial_regions": deepcopy(
                shot.get("character_spatial_regions", {}) or {}
            ),

            "character_spatial_bboxes_start": deepcopy(
                shot.get("character_spatial_bboxes_start", {}) or {}
            ),

            "character_spatial_bboxes_end": deepcopy(
                shot.get("character_spatial_bboxes_end", {}) or {}
            ),

            "character_spatial_regions_start": deepcopy(
                shot.get("character_spatial_regions_start", {}) or {}
            ),

            "character_spatial_regions_end": deepcopy(
                shot.get("character_spatial_regions_end", {}) or {}
            ),
        }

        return compiled

    def compile_scene(
        self,
        scene: dict,
        qwen_shots: list[dict],
    ) -> list[dict]:

        if not qwen_shots:

            raise ValueError(
                "Cannot compile a scene with no Qwen shots."
            )

        result: list[dict] = []

        for index, shot in enumerate(
            qwen_shots,
            start=1,
        ):

            result.append(
                self.compile_shot(
                    scene,
                    shot,
                    index,
                )
            )

        return result

    def compile_all(
        self,
        scenes: list[dict],
        qwen_shots: list[dict],
    ) -> list[dict]:

        if not isinstance(
            scenes,
            list,
        ):
            raise TypeError(
                "scenes must be a list."
            )

        if not isinstance(
            qwen_shots,
            list,
        ):
            raise TypeError(
                "qwen_shots must be a list."
            )

        grouped: dict[
            str,
            list[dict],
        ] = {}

        for shot in qwen_shots:

            if not isinstance(
                shot,
                dict,
            ):
                continue

            scene_id = self._string(
                shot.get(
                    "scene_id"
                )
            )

            if scene_id:

                grouped.setdefault(
                    scene_id,
                    [],
                ).append(
                    shot
                )

        compiled: list[dict] = []

        for scene in scenes:

            if not isinstance(
                scene,
                dict,
            ):
                continue

            scene_id = self._string(
                scene.get(
                    "scene_id"
                )
            )

            if not scene_id:
                continue

            shot_count = int(
                DIRECTOR_SHOTS_PER_SCENE
            )

            supplied_scene_shots = list(
                grouped.get(
                    scene_id,
                    [],
                )
            )
            if len(supplied_scene_shots) > shot_count:
                raise ValueError(
                    f"Scene {scene_id} supplied {len(supplied_scene_shots)} shots; expected exactly {shot_count}. "
                    "Excess shots must be rejected rather than silently truncated."
                )
            scene_shots = list(supplied_scene_shots)

            missing = (
                shot_count
                - len(scene_shots)
            )

            if missing > 0:
                raise ValueError(
                    f"CinematicCompiler received {len(scene_shots)} shot(s) for scene {scene_id}; expected exactly {shot_count}. "
                    "Incomplete creative shot plans must not be fabricated by the compiler; Qwen missing-shot recovery "
                    "or an explicitly degraded environment-only production fallback must supply every slot."
                )

            if len(scene_shots) < shot_count:

                raise RuntimeError(
                    "CinematicCompiler could not produce "
                    f"{shot_count} shots for scene {scene_id}."
                )

            compiled.extend(
                self.compile_scene(
                    scene,
                    scene_shots[:shot_count],
                )
            )

        if not compiled:

            raise RuntimeError(
                "CinematicCompiler produced no usable shots."
            )

        return compiled
