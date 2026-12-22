from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from schemas.character import Character
from planner.entity_resolver import EntityResolver


class ContinuityViolation(RuntimeError):
    def __init__(self, message: str, *, shot_id: str = "", previous_shot_id: str = "", details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.shot_id = shot_id
        self.previous_shot_id = previous_shot_id
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": str(self),
            "shot_id": self.shot_id,
            "previous_shot_id": self.previous_shot_id,
            "details": deepcopy(self.details),
        }


class ContinuityLedger:
    """Deterministic scene-aware continuity state machine.

    Same-scene shots inherit the previous end-state. A scene boundary flushes
    environment/lighting/props/spatial state and previous-frame relay; only
    canonical character identity survives the cut.
    """

    SPATIAL_KEYS = ("character_spatial_bboxes", "character_spatial_regions")

    @staticmethod
    def _ordered_shots(plan: dict) -> list[dict]:
        scene_order = {
            str(scene.get("scene_id", "")).strip(): index
            for index, scene in enumerate(plan.get("scenes", []) or [])
            if isinstance(scene, dict) and str(scene.get("scene_id", "")).strip()
        }
        return sorted(
            [shot for shot in (plan.get("shots", []) or []) if isinstance(shot, dict)],
            key=lambda shot: (
                scene_order.get(str(shot.get("scene_id", "")).strip(), 10**9),
                int(shot.get("order", 0)),
            ),
        )

    def __init__(self, project_root: Path, production_id: str | None = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.production_id = str(production_id or "").strip() or "default"
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in self.production_id)
        self.root = self.project_root / "data" / "production" / "continuity" / safe
        self.root.mkdir(parents=True, exist_ok=True)
        self.entries: list[dict[str, Any]] = []

    @staticmethod
    def _identity_fingerprints(characters: list[Character | dict]) -> dict[str, str]:
        result: dict[str, str] = {}
        for item in characters:
            if isinstance(item, Character):
                result[item.character_id] = item.identity_fingerprint
            else:
                cid = str(item.get("character_id", "")).strip()
                if cid:
                    result[cid] = Character(
                        character_id=cid,
                        name=str(item.get("name", cid)),
                        role=str(item.get("role", "story character")),
                        description=str(item.get("description", "")),
                        personality=str(item.get("personality", "")),
                        appearance=dict(item.get("appearance", {}) or {}),
                        clothing=dict(item.get("clothing", {}) or {}),
                        distinctive_features=list(item.get("distinctive_features", []) or []),
                        character_state=dict(item.get("character_state", {}) or {}),
                        continuity_rules=list(item.get("continuity_rules", []) or []),
                    ).identity_fingerprint
        return result

    @staticmethod
    def _state_for_shot(shot: dict, prefix: str) -> dict[str, Any]:
        explicit = shot.get(prefix)
        if isinstance(explicit, dict) and explicit:
            state = deepcopy(explicit)
        else:
            state = {
                "location": str(shot.get("location", "") or ""),
                "lighting": str(shot.get("lighting", "") or ""),
                "characters": list(shot.get("characters", []) or []),
                "character_ids": list(shot.get("character_ids", []) or []),
                "camera_side": str(shot.get("camera_side", "") or ""),
                "props": deepcopy(shot.get("props", []) or []),
                "state_description": str(
                    shot.get("continuity_start_state" if prefix.endswith("start_state") else "continuity_end_state", "") or ""
                ).strip(),
                "character_spatial_bboxes": deepcopy(shot.get("character_spatial_bboxes", {}) or {}),
                "character_spatial_regions": deepcopy(shot.get("character_spatial_regions", {}) or {}),
                "character_spatial_bboxes_start": deepcopy(shot.get("character_spatial_bboxes_start", {}) or {}),
                "character_spatial_bboxes_end": deepcopy(shot.get("character_spatial_bboxes_end", {}) or {}),
                "character_spatial_regions_start": deepcopy(shot.get("character_spatial_regions_start", {}) or {}),
                "character_spatial_regions_end": deepcopy(shot.get("character_spatial_regions_end", {}) or {}),
            }
        return state

    @staticmethod
    def _identity_map_for_shot(shot: dict, fingerprint_map: dict[str, str], name_to_id: dict[str, str]) -> dict[str, str]:
        result: dict[str, str] = {}
        for cid_value in shot.get("character_ids", []) or []:
            cid = str(cid_value).strip()
            if cid:
                result[cid] = fingerprint_map.get(cid, "")
        for name in shot.get("characters", []) or []:
            label = str(name).strip()
            cid = name_to_id.get(EntityResolver.normalize(label), "")
            if cid and cid in fingerprint_map:
                result[label] = fingerprint_map.get(cid, "")
        return result

    @staticmethod
    def _scene_boundary(shot: dict, previous: dict[str, Any] | None) -> bool:
        if previous is None:
            return True
        return bool(shot.get("is_scene_boundary", False))

    @classmethod
    def validate_proposed(cls, plan: dict) -> None:
        previous_by_scene: dict[str, dict[str, Any]] = {}
        previous_by_order: dict[str, dict[str, Any]] = {}
        for shot in cls._ordered_shots(plan):
            scene_id = str(shot.get("scene_id", "")).strip()
            previous = previous_by_scene.get(scene_id)
            if cls._scene_boundary(shot, previous):
                previous_by_scene[scene_id] = shot
                continue
            if not isinstance(shot.get("continuity_start_state") or {}, dict):
                raise ContinuityViolation(
                    f"{shot.get('shot_id', '')}: continuity_start_state must be a dictionary.",
                    shot_id=str(shot.get("shot_id", "")),
                    previous_shot_id=str(previous.get("shot_id", "") if previous else ""),
                    details={"field": "continuity_start_state"},
                )
            if not isinstance(previous.get("continuity_end_state") or {}, dict):
                raise ContinuityViolation(
                    f"{previous.get('shot_id', '')}: continuity_end_state must be a dictionary.",
                    shot_id=str(shot.get("shot_id", "")),
                    previous_shot_id=str(previous.get("shot_id", "")),
                    details={"field": "continuity_end_state"},
                )
            start = deepcopy(shot.get("continuity_start_state") or {})
            end = deepcopy(previous.get("continuity_end_state") or {})
            if start and end and start != end:
                raise ContinuityViolation(
                    f"Continuity mismatch: {previous.get('shot_id')} -> {shot.get('shot_id')}",
                    shot_id=str(shot.get("shot_id", "")),
                    previous_shot_id=str(previous.get("shot_id", "")),
                    details={"expected_start_state": end, "proposed_start_state": start},
                )
            previous_ids = previous.get("identity_fingerprints") or {}
            current_ids = shot.get("identity_fingerprints") or {}
            for character, fingerprint in previous_ids.items():
                if character in current_ids and fingerprint and current_ids.get(character) != fingerprint:
                    raise ContinuityViolation(
                        f"Identity fingerprint mismatch for {character}: {previous.get('shot_id')} -> {shot.get('shot_id')}",
                        shot_id=str(shot.get("shot_id", "")),
                        previous_shot_id=str(previous.get("shot_id", "")),
                        details={"character": character, "expected_fingerprint": fingerprint, "proposed_fingerprint": current_ids.get(character)},
                    )

            previous_boxes = previous.get("character_spatial_bboxes_end") or previous.get("character_spatial_bboxes") or {}
            current_start_boxes = shot.get("character_spatial_bboxes_start") or {}
            for name, previous_box in previous_boxes.items():
                if name in current_start_boxes and current_start_boxes[name] != previous_box:
                    raise ContinuityViolation(
                        f"Spatial continuity mismatch for {name}: {previous.get('shot_id')} -> {shot.get('shot_id')}",
                        shot_id=str(shot.get("shot_id", "")),
                        previous_shot_id=str(previous.get("shot_id", "")),
                        details={"character": name, "expected_start_bbox": previous_box, "proposed_start_bbox": current_start_boxes[name]},
                    )
            previous_by_scene[scene_id] = shot
            previous_by_order[str(shot.get("shot_id", ""))] = shot

    @classmethod
    def _scene_reset_state(cls, shot: dict, identity_fingerprints: dict[str, str]) -> dict[str, Any]:
        return {
            "scene_boundary_reset": True,
            "environment": {},
            "lighting": {},
            "props": [],
            "camera_side": "",
            "character_spatial_bboxes": {},
            "character_spatial_regions": {},
            "canonical_character_identity_fingerprints": identity_fingerprints,
        }

    def apply(self, plan: dict, characters: list[dict] | list[Character]) -> dict:
        fingerprint_map = self._identity_fingerprints(characters)
        name_to_id: dict[str, str] = {}
        for item in characters:
            if isinstance(item, Character):
                payload = item.to_dict()
            elif isinstance(item, dict):
                payload = item
            else:
                continue
            cid = str(payload.get("character_id", "") or payload.get("id", "")).strip()
            if not cid:
                continue
            for field in (
                payload.get("name", ""),
                cid,
                *(payload.get("aliases", []) or []),
                *(payload.get("semantic_aliases", []) or []),
                *(((payload.get("identity_profile") or {}).get("semantic_aliases") or [])),
            ):
                normalized = EntityResolver.normalize(field)
                if normalized:
                    name_to_id.setdefault(normalized, cid)

        self.validate_proposed(plan)
        previous_by_scene: dict[str, dict[str, Any] | None] = {}
        self.entries = []

        for shot in self._ordered_shots(plan):
            scene_id = str(shot.get("scene_id", "")).strip()
            previous = previous_by_scene.get(scene_id)
            is_boundary = self._scene_boundary(shot, previous)
            proposed_end = self._state_for_shot(shot, "continuity_end_state")
            if is_boundary:
                start = self._scene_reset_state(shot, self._identity_map_for_shot(shot, fingerprint_map, name_to_id))
                repaired = bool(shot.get("continuity_repair_applied", False))
                shot["is_scene_boundary"] = True
            else:
                start = deepcopy(previous.get("continuity_end_state") or {}) if previous else self._state_for_shot(shot, "continuity_start_state")
                repaired = bool(shot.get("continuity_repair_applied", False))
                shot["is_scene_boundary"] = False

            shot["continuity_start_state"] = start
            shot["continuity_end_state"] = proposed_end
            shot["continuity_repair_applied"] = repaired
            self.reconcile_observed_state(shot)
            proposed_end = self._state_for_shot(shot, "continuity_end_state")
            shot["continuity_end_state"] = proposed_end
            shot["identity_fingerprints"] = self._identity_map_for_shot(shot, fingerprint_map, name_to_id)

            if not is_boundary:
                previous_boxes = previous.get("character_spatial_bboxes_end") or previous.get("character_spatial_bboxes") or {}
                previous_regions = previous.get("character_spatial_regions_end") or previous.get("character_spatial_regions") or {}
                if previous_boxes:
                    shot["character_spatial_bboxes_start"] = deepcopy(previous_boxes)
                if previous_regions:
                    shot["character_spatial_regions_start"] = deepcopy(previous_regions)
            if shot.get("character_spatial_bboxes_end"):
                shot["character_spatial_bboxes"] = deepcopy(shot["character_spatial_bboxes_end"])
            if shot.get("character_spatial_regions_end"):
                shot["character_spatial_regions"] = deepcopy(shot["character_spatial_regions_end"])

            entry = {
                "scene_id": scene_id,
                "shot_id": str(shot.get("shot_id", "")),
                "order": int(shot.get("order", 0)),
                "is_scene_boundary": bool(shot["is_scene_boundary"]),
                "start_state": deepcopy(start),
                "end_state": deepcopy(proposed_end),
                "identity_fingerprints": deepcopy(shot["identity_fingerprints"]),
                "character_spatial_bboxes": deepcopy(shot.get("character_spatial_bboxes", {}) or {}),
                "character_spatial_regions": deepcopy(shot.get("character_spatial_regions", {}) or {}),
                "character_spatial_bboxes_start": deepcopy(shot.get("character_spatial_bboxes_start", {}) or {}),
                "character_spatial_bboxes_end": deepcopy(shot.get("character_spatial_bboxes_end", {}) or {}),
                "character_spatial_regions_start": deepcopy(shot.get("character_spatial_regions_start", {}) or {}),
                "character_spatial_regions_end": deepcopy(shot.get("character_spatial_regions_end", {}) or {}),
                "repair_applied": repaired,
                "observed_previous_shot_state": deepcopy(shot.get("observed_previous_shot_state", {}) or {}),
                "observed_visual_state": deepcopy(shot.get("observed_visual_state", {}) or {}),
            }
            self.entries.append(entry)
            previous_by_scene[scene_id] = shot

        path = self.root / "continuity_ledger.json"
        payload = json.dumps(
            {"production_id": self.production_id, "entries": self.entries},
            indent=2,
            ensure_ascii=False,
        ).encode("utf-8")
        # Durable production state must be written atomically (temp + fsync + replace).
        import os
        import tempfile
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            try:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
            except OSError:
                pass
        plan["continuity_ledger_path"] = str(path)
        return plan

    @staticmethod
    def reconcile_observed_state(shot: dict[str, Any]) -> bool:
        """Attach optional structured visual evidence to continuity state.

        Deterministic image statistics remain telemetry. Only an explicit
        structured ``vision_state`` may influence continuity, and it is stored
        under ``observed`` so planned state remains auditable.
        """
        feedback = shot.get("visual_feedback")
        if not isinstance(feedback, dict):
            return False
        vision_state = feedback.get("vision_state")
        if not isinstance(vision_state, dict) or not vision_state:
            return False
        end_state = shot.get("continuity_end_state")
        if not isinstance(end_state, dict):
            end_state = {}
        end_state = deepcopy(end_state)
        end_state["observed"] = deepcopy(vision_state)
        shot["continuity_end_state"] = end_state
        shot["observed_continuity_state"] = deepcopy(vision_state)
        shot["observed_state_authoritative"] = True
        return True

    def apply_field_level_fallback(self, plan: dict, characters: list[dict] | list[Character]) -> dict:
        """Repair only continuity-carrying fields after bounded continuity repair attempts."""
        shots = self._ordered_shots(plan)
        previous_by_scene: dict[str, dict[str, Any] | None] = {}
        for shot in shots:
            scene_id = str(shot.get("scene_id", "")).strip()
            previous = previous_by_scene.get(scene_id)
            if previous is not None and not bool(shot.get("is_scene_boundary", False)):
                shot["continuity_start_state"] = deepcopy(previous.get("continuity_end_state") or {})
                shot["character_spatial_bboxes_start"] = deepcopy(previous.get("character_spatial_bboxes_end") or previous.get("character_spatial_bboxes") or {})
                shot["character_spatial_regions_start"] = deepcopy(previous.get("character_spatial_regions_end") or previous.get("character_spatial_regions") or {})
                shot["continuity_repair_applied"] = True
            previous_by_scene[scene_id] = shot
        return self.apply(plan, characters)

    @staticmethod
    def validate(plan: dict) -> None:
        previous_by_scene: dict[str, dict[str, Any]] = {}
        for shot in ContinuityLedger._ordered_shots(plan):
            scene_id = str(shot.get("scene_id", "")).strip()
            previous = previous_by_scene.get(scene_id)
            if previous is not None and not bool(shot.get("is_scene_boundary", False)):
                if previous.get("continuity_end_state") != shot.get("continuity_start_state"):
                    raise RuntimeError(
                        f"Continuity mismatch: {previous.get('shot_id')} -> {shot.get('shot_id')}"
                    )
            previous_by_scene[scene_id] = shot
