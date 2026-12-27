from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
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
# A film is twelve scenes; each act is four of them and may carry its own track.
MUSIC_PARTS = {
    "all": "Whole film",
    "act1": "Act 1 (scenes 1-4)",
    "act2": "Act 2 (scenes 5-8)",
    "act3": "Act 3 (scenes 9-12)",
}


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


def music_tracks(plan: dict) -> dict[str, str]:
    music = (plan.get("user_references") or {}).get("music") or {}
    tracks = dict(music.get("tracks") or {})
    if music.get("path"):  # plans saved before per-act music
        tracks.setdefault("all", music["path"])
    return tracks


def music_for_shot(plan: dict, shot: dict) -> str:
    """The uploaded track that plays under this shot, or "" when H3 should compose."""
    tracks = music_tracks(plan)
    if not tracks:
        return ""
    wanted = str(shot.get("scene_id", ""))
    for position, scene in enumerate(plan.get("scenes", []) or [], start=1):
        if str(scene.get("scene_id", "")) == wanted:
            number = int(scene.get("scene_number") or position)
            act = f"act{min(3, max(1, (number - 1) // 4 + 1))}"
            return tracks.get(act) or tracks.get("all", "")
    return tracks.get("all", "")


def photo_warnings(path) -> list[str]:
    """Advice about a stored picture that is likely to give a weak likeness."""
    from PIL import Image, ImageFilter, ImageStat

    with Image.open(path) as image:
        width, height = image.size
        grey = image.convert("L")
    warnings = []
    if min(width, height) < 16:
        return [f"is far too small ({width}x{height})"]
    if min(width, height) < 512:
        warnings.append(f"is small ({width}x{height}); use at least 512 px on the short side")
    grey.thumbnail((512, 512))
    brightness = ImageStat.Stat(grey).mean[0]
    if brightness < 45:
        warnings.append("is very dark")
    elif brightness > 215:
        warnings.append("is very bright or washed out")
    edges = grey.filter(ImageFilter.Kernel((3, 3), (0, 1, 0, 1, -4, 1, 0, 1, 0), scale=1, offset=128))
    detail = ImageStat.Stat(edges.crop((2, 2, edges.width - 2, edges.height - 2))).stddev[0]
    if detail < 5.0:
        warnings.append("looks blurry or has very little detail")
    return warnings


def audio_warnings(path, *, voice: bool) -> list[str]:
    """Advice about a stored WAV (48 kHz stereo, 16 bit)."""
    seconds = max(0, Path(path).stat().st_size - 44) / (48000 * 2 * 2)
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, timeout=600,
    )
    peak = re.search(r"max_volume:\s*(-?[\d.]+) dB", result.stderr)
    warnings = []
    if peak and float(peak.group(1)) < -30.0:
        warnings.append("is almost silent")
    if voice and seconds < 3.0:
        warnings.append(f"is only {seconds:.1f}s long; 5 to 10 seconds of clear speech works better")
    elif not voice and seconds < 20.0:
        warnings.append(f"is only {seconds:.0f}s long, so it will repeat often")
    return warnings


# Uploads are remembered by name so a new storyboard of the same story gets them back.


def _library_root(project_root) -> Path:
    return Path(project_root) / "data" / "reference_library"


def load_library(project_root) -> dict:
    try:
        data = json.loads((_library_root(project_root) / "library.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _entry_files(entry: dict) -> list[str]:
    return [*(entry.get("images") or []), *(entry.get("tracks") or {}).values(),
            *[entry[key] for key in ("voice", "image", "path") if entry.get(key)]]


def _copy_entry(entry: dict, folder: Path) -> dict | None:
    """Copy an entry's files into folder and point the copy at them; None if any file is gone."""
    if not all(Path(path).is_file() for path in _entry_files(entry)):
        return None
    folder.mkdir(parents=True, exist_ok=True)

    def copied(path: str) -> str:
        target = folder / Path(path).name
        if Path(path).resolve() != target.resolve():
            shutil.copy2(path, target)
        return str(target)

    result = dict(entry)
    if entry.get("images"):
        result["images"] = [copied(path) for path in entry["images"]]
    if entry.get("tracks"):
        result["tracks"] = {part: copied(path) for part, path in entry["tracks"].items()}
    for key in ("voice", "image", "path"):
        if entry.get(key):
            result[key] = copied(entry[key])
    return result


def _write_library(project_root, library: dict) -> None:
    root = _library_root(project_root)
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / "library.json.tmp"
    temporary.write_text(json.dumps(library, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, root / "library.json")
    entries = [*(library.get("characters") or {}).values(), *(library.get("locations") or {}).values(),
               library.get("music") or {}]
    used = {Path(path).name for entry in entries for path in _entry_files(entry)}
    for path in (root / USER_REFS_DIRNAME).glob("*"):
        if path.name not in used:
            path.unlink(missing_ok=True)


def set_library_enabled(project_root, enabled: bool) -> None:
    library = load_library(project_root)
    library["enabled"] = bool(enabled)
    _write_library(project_root, library)


def remember_reference(project_root, plan: dict, kind: str, target: str = "") -> None:
    """Mirror one saved (or removed) upload into the library."""
    library = load_library(project_root)
    spec = plan.get("user_references") or {}
    folder = _library_root(project_root) / USER_REFS_DIRNAME
    if kind == "music":
        entry = spec.get("music")
        if entry:
            library["music"] = _copy_entry(entry, folder)
        else:
            library.pop("music", None)
    else:
        if kind == "character":
            entry = (spec.get("characters") or {}).get(target)
            name = next((str(c.get("name", "")) for c in plan.get("characters", []) or []
                         if str(c.get("character_id", "")) == target), "")
            section, key = "characters", location_key(name)
        else:
            entry = (spec.get("locations") or {}).get(target)
            section, key = "locations", target
        if not key:
            return
        entries = dict(library.get(section) or {})
        copy = _copy_entry(entry, folder) if entry else None
        if copy:
            entries[key] = copy
        else:
            entries.pop(key, None)
        library[section] = entries
    _write_library(project_root, library)


def reuse_references(project_root, plan: dict, folder: Path) -> list[str]:
    """Attach remembered uploads to a new storyboard; returns what was attached.

    Characters and places match by name. The whole-film background and the music
    carry over only when at least one character matched, i.e. the same story.
    """
    library = load_library(project_root)
    if not library.get("enabled", True):
        return []
    spec: dict = {"characters": {}, "locations": {}}
    attached: list[str] = []
    for character in plan.get("characters", []) or []:
        entry = (library.get("characters") or {}).get(location_key(character.get("name")))
        copy = _copy_entry(entry, folder) if entry else None
        if copy:
            spec["characters"][str(character.get("character_id", ""))] = copy
            attached.append(str(character.get("name", "")))
    same_story = bool(attached)
    places = {
        location_key(item.get("location"))
        for item in [*(plan.get("scenes", []) or []), *(plan.get("shots", []) or [])]
    } - {""}
    for key, entry in (library.get("locations") or {}).items():
        if not (key in places or (key == ALL_LOCATIONS and same_story)):
            continue
        copy = _copy_entry(entry, folder)
        if copy:
            spec["locations"][key] = copy
            attached.append("background for all locations" if key == ALL_LOCATIONS else f"background for {key}")
    if same_story and library.get("music"):
        copy = _copy_entry(library["music"], folder)
        if copy:
            spec["music"] = copy
            attached.append("music")
    if attached:
        plan["user_references"] = {key: value for key, value in spec.items() if value}
        apply_user_references(plan)
    return attached


def stamp_look(plan: dict) -> None:
    """Mark each shot with what was chosen for it, so a resumed render redoes only shots that changed."""
    style = " ".join(str(plan.get("visual_style", "") or "").split())
    scenes = {str(s.get("scene_id", "")): s for s in plan.get("scenes", []) or [] if isinstance(s, dict)}
    for shot in plan.get("shots", []) or []:
        roles = {str(r.get("path", "")): str(r.get("label", "")) for r in shot.get("reference_roles", []) or []}
        uploads = [
            [Path(path).name, roles.get(str(path), "")]
            for path in [*(shot.get("reference_images") or []), *(shot.get("reference_audio_paths") or [])]
            if is_user_reference(path)
        ]
        outfits = (scenes.get(str(shot.get("scene_id", ""))) or {}).get("wardrobe") or {}
        quality = "quality" if plan.get("profile") == "base" else ""
        if uploads or style or outfits or quality:
            material = json.dumps([uploads, style, outfits, quality], sort_keys=True, ensure_ascii=False)
            shot["look_signature"] = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
        else:
            shot.pop("look_signature", None)
