from __future__ import annotations

import re
import subprocess
from pathlib import Path


IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
}

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
}

AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".ogg",
    ".flac",
}

# Files uploaded in the storyboard UI live in data/production/<id>/user_refs.
USER_REFS_DIRNAME = "user_refs"
ALL_LOCATIONS = "*"
MAX_IMAGES_PER_CHARACTER = 3
VOICE_MAX_SECONDS = 10
# One of H3's nine picture slots stays free for the previous-shot frame.
_MAX_SHOT_PICTURES = 8


class ReferenceManager:

    MAX_IMAGES = 9
    MAX_VIDEOS = 3
    MAX_AUDIO = 3
    MAX_TOTAL_FILES = 12

    def __init__(
        self,
        project_root,
    ):
        self.project_root = Path(
            project_root
        )

        self.assets = (
            self.project_root
            / "assets"
        )

        self.characters_dir = (
            self.assets
            / "characters"
        )

        self.references_dir = (
            self.assets
            / "references"
        )

        self.audio_dir = (
            self.assets
            / "audio"
        )

        self.video_dir = (
            self.assets
            / "videos"
        )

        for directory in (
            self.characters_dir,
            self.references_dir,
            self.audio_dir,
            self.video_dir,
        ):
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

    @staticmethod
    def _key(
        value,
    ) -> str:
        return re.sub(
            r"[^a-z0-9]+",
            "_",
            str(value)
            .strip()
            .lower(),
        ).strip("_")

    @staticmethod
    def _files(
        directory,
        extensions,
    ):
        directory = Path(
            directory
        )

        if not directory.is_dir():
            return []

        return sorted(
            [
                path
                for path in directory.iterdir()
                if (
                    path.is_file()
                    and path.suffix.lower()
                    in extensions
                )
            ],
            key=lambda path:
                path.name.lower(),
        )

    def resolve_character(
        self,
        character_name,
    ):

        key = self._key(
            character_name
        )

        images = []
        videos = []
        audio = []

        root = (
            self.references_dir
            / key
        )

        images.extend(
            self._files(
                root / "images",
                IMAGE_EXTENSIONS,
            )
        )

        videos.extend(
            self._files(
                root / "videos",
                VIDEO_EXTENSIONS,
            )
        )

        audio.extend(
            self._files(
                root / "audio",
                AUDIO_EXTENSIONS,
            )
        )

        for path in self._files(
            self.characters_dir,
            IMAGE_EXTENSIONS,
        ):
            if (
                self._key(path.stem)
                == key
            ):
                if path not in images:
                    images.append(
                        path
                    )

        for path in self._files(
            self.references_dir,
            IMAGE_EXTENSIONS
            | VIDEO_EXTENSIONS,
        ):
            if (
                self._key(path.stem)
                != key
            ):
                continue

            if (
                path.suffix.lower()
                in IMAGE_EXTENSIONS
            ):
                if path not in images:
                    images.append(
                        path
                    )

            else:
                if path not in videos:
                    videos.append(
                        path
                    )

        for path in self._files(
            self.audio_dir,
            AUDIO_EXTENSIONS,
        ):
            if (
                self._key(path.stem)
                == key
            ):
                if path not in audio:
                    audio.append(
                        path
                    )

        for path in self._files(
            self.video_dir,
            VIDEO_EXTENSIONS,
        ):
            if (
                self._key(path.stem)
                == key
            ):
                if path not in videos:
                    videos.append(
                        path
                    )

        # Return every discovered reference. Limits are enforced by validate()
        # so excess media fails loudly instead of being silently truncated.
        return {
            "reference_paths": [
                str(path)
                for path in images
            ],
            "reference_video_paths": [
                str(path)
                for path in videos
            ],
            "reference_audio_paths": [
                str(path)
                for path in audio
            ],
        }

    def validate(
        self,
        characters,
        require_images: bool = False,
    ) -> bool:

        errors = []

        for character in characters:

            images = (
                character.normalized_reference_paths()
            )

            videos = (
                character.normalized_video_paths()
            )

            audio = (
                character.normalized_audio_paths()
            )

            if (
                require_images
                and not images
            ):
                errors.append(
                    f"{character.name}: "
                    "reference image required"
                )

            if len(images) > self.MAX_IMAGES:
                errors.append(
                    f"{character.name}: "
                    "too many images"
                )

            if len(videos) > self.MAX_VIDEOS:
                errors.append(
                    f"{character.name}: "
                    "too many videos"
                )

            if len(audio) > self.MAX_AUDIO:
                errors.append(
                    f"{character.name}: "
                    "too many audio files"
                )

            total = (
                len(images)
                + len(videos)
                + len(audio)
            )

            if total > self.MAX_TOTAL_FILES:
                errors.append(
                    f"{character.name}: "
                    f"{total} reference files; "
                    f"maximum is "
                    f"{self.MAX_TOTAL_FILES}"
                )

            for path in (
                images
                + videos
                + audio
            ):
                media_path = Path(path)
                if not media_path.is_file():
                    errors.append(
                        f"{character.name}: "
                        f"missing media {path}"
                    )
                elif media_path.stat().st_size <= 0:
                    errors.append(
                        f"{character.name}: "
                        f"empty media {path}"
                    )

        if errors:
            raise RuntimeError(
                "Reference validation failed:\n- "
                + "\n- ".join(errors)
            )

        return True


def location_key(value) -> str:
    return " ".join(str(value or "").casefold().split())


def is_user_reference(path) -> bool:
    return Path(str(path or "")).parent.name == USER_REFS_DIRNAME


def store_user_image(source, destination: Path) -> str:
    """Re-encode an uploaded picture as an upright RGB PNG of at most 2048 px."""
    from PIL import Image, ImageOps

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(source) as image:
            picture = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"{Path(source).name} is not a readable image.") from exc
    picture.thumbnail((2048, 2048))
    picture.save(destination, format="PNG")
    return str(destination)


def store_user_audio(source, destination: Path, max_seconds: int | None = None) -> str:
    """Decode an uploaded track to 48 kHz stereo WAV, optionally trimmed."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-vn"]
    if max_seconds:
        command += ["-t", str(max_seconds)]
    command += ["-ar", "48000", "-ac", "2", str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size <= 44:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"{Path(source).name} is not a readable audio file.")
    return str(destination)


def _character_media(character: dict, field: str, single: str) -> list[str]:
    values = character.get(field) or ([character[single]] if character.get(single) else [])
    return [str(value) for value in values]


def apply_user_references(plan: dict) -> dict:
    """Bind the plan's uploaded references to its characters and shots.

    Safe to call again after any change: earlier uploads are removed first.
    Anything not uploaded is left to the story, exactly as before.
    """
    spec = plan.get("user_references") or {}
    uploads = spec.get("characters") or {}
    locations = spec.get("locations") or {}
    characters = [c for c in plan.get("characters", []) or [] if isinstance(c, dict)]

    touched: dict[str, dict] = {}
    for character in characters:
        cid = str(character.get("character_id", ""))
        entry = uploads.get(cid) or {}
        new = {
            "reference_path": ("reference_paths", list(entry.get("images") or [])),
            "reference_audio_path": ("reference_audio_paths", [entry["voice"]] if entry.get("voice") else []),
        }
        changed = False
        for single, (field, added) in new.items():
            current = _character_media(character, field, single)
            if not added and not any(map(is_user_reference, current)):
                continue
            merged = added + [p for p in current if not is_user_reference(p)]
            character[field] = merged
            character[single] = merged[0] if merged else None
            changed = True
        if changed:
            touched[cid] = character
            # A voice sample alone must not switch off the generated face anchor.
            character["reference_mode"] = "provided" if any(
                character.get(key) for key in ("reference_paths", "reference_video_paths")
            ) else "story_generated"

    scene_locations = {
        str(scene.get("scene_id", "")): scene.get("location", "")
        for scene in plan.get("scenes", []) or [] if isinstance(scene, dict)
    }
    by_name = {str(c.get("name", "")).casefold(): str(c.get("character_id", "")) for c in characters}

    for shot in plan.get("shots", []) or []:
        roles = [dict(r) for r in shot.get("reference_roles", []) or [] if isinstance(r, dict)]
        images = [str(p) for p in shot.get("reference_images", []) or []]
        audio = [str(p) for p in shot.get("reference_audio_paths", []) or []]
        present = [str(cid) for cid in shot.get("character_ids", []) or []] or [
            by_name.get(str(name).casefold(), "") for name in shot.get("characters", []) or []
        ]
        place = str(shot.get("location") or scene_locations.get(str(shot.get("scene_id", "")), ""))
        background = locations.get(location_key(place)) or locations.get(ALL_LOCATIONS)
        visible = [touched[cid] for cid in present if cid in touched]
        had_upload = any(map(is_user_reference, images + audio))
        if not (visible or background or had_upload):
            continue

        role_by_path = {str(r.get("path", "")): r for r in roles}
        rebuilt_ids = {str(c.get("character_id", "")) for c in visible}
        kept = []
        for path in images:
            role = role_by_path.get(path, {"role": "visual_reference", "priority": 50})
            if is_user_reference(path):
                continue
            if role.get("role") == "character_identity" and str(role.get("character_id", "")) in rebuilt_ids:
                continue
            kept.append((path, role))

        identity = []
        for round_number in range(MAX_IMAGES_PER_CHARACTER):
            for character in visible:
                paths = _character_media(character, "reference_paths", "reference_path")
                if round_number >= len(paths):
                    continue
                path = paths[round_number]
                name = str(character.get("name", ""))
                cid = str(character.get("character_id", ""))
                role = {
                    "role": "character_identity", "character_name": name, "character_id": cid, "priority": 85,
                    "label": f"Canonical visual identity reference for {name}; use for face, hair, body structure and stable identity only.",
                }
                if is_user_reference(path):
                    keep_outfit = bool((uploads.get(cid) or {}).get("keep_outfit"))
                    clothing = (
                        "Keep the clothing shown in this picture instead of the written wardrobe."
                        if keep_outfit else
                        "Clothing follows this shot's written wardrobe, not the picture."
                    )
                    role["relationship"] = "fully_preserved" if keep_outfit else "partially_preserved"
                    role["label"] = (
                        f"Uploaded photo of {name}: keep exactly this face, facial structure, skin tone, hair and body build, "
                        "so the same person is recognisable. Only expression, pose, lighting and story effects such as "
                        f"injuries, dirt, sweat or ageing may change. {clothing}"
                    )
                identity.append((path, role))

        backdrop = []
        if background:
            backdrop.append((str(background["image"]), {
                "role": "location_environment", "priority": 70, "relationship": "partially_preserved",
                "label": (
                    f"Uploaded background for {place or 'this scene'}: keep this place, its layout, architecture and main objects. "
                    "Time of day, weather, lighting, camera angle and story damage follow this shot. "
                    "Do not copy any people from the picture."
                ),
            }))

        storyboard = [item for item in kept if item[1].get("role") == "storyboard"]
        others = [item for item in kept if item[1].get("role") != "storyboard"]
        front = identity + others
        room = _MAX_SHOT_PICTURES - len(storyboard) - len(backdrop)
        ordered = front[:room] + backdrop + storyboard
        shot["reference_images"] = [path for path, _ in ordered]
        shot["reference_roles"] = [{**role, "path": path} for path, role in ordered]
        shot["reference_bindings"] = [
            f"<Picture {index}> = {role.get('label') or role.get('role', 'visual reference')}"
            for index, (_, role) in enumerate(ordered, start=1)
        ]

        speakers = {
            str(event.get(key, "")).casefold()
            for event in shot.get("dialogue_events", []) or [] if isinstance(event, dict)
            for key in ("speaker_id", "speaker_name", "speaker")
        } - {""}
        audio = [p for p in audio if not is_user_reference(p)]
        owners = {
            name: [p for p in (paths if isinstance(paths, list) else [paths]) if p and not is_user_reference(p)]
            for name, paths in (shot.get("reference_audio_by_character") or {}).items()
        }
        for character in characters:
            cid = str(character.get("character_id", ""))
            voice = (uploads.get(cid) or {}).get("voice")
            name = str(character.get("name", ""))
            if not voice or not speakers & {cid.casefold(), name.casefold()}:
                continue
            audio.insert(0, voice)
            owners[name] = [voice, *owners.get(name, [])]
        shot["reference_audio_paths"] = audio[:ReferenceManager.MAX_AUDIO]
        shot["reference_audio_by_character"] = owners
    return plan
