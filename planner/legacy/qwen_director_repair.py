from __future__ import annotations

import copy
import json

from planner.config import (
    DIRECTOR_STORY_MAX_TOKENS,
    DIRECTOR_STORY_PLAN_MAX_TOKENS,
    DIRECTOR_STORY_PLAN_THINKING_BUDGET,
    DIRECTOR_STORY_SCENES,
    DIRECTOR_STORY_THINKING_TEMPERATURE,
    DIRECTOR_STORY_THINKING_TOP_P,
)
from planner.legacy.story_blueprint_schema import (
    APPEARANCE_CONTEXTS,
    CAST_EMBODIMENTS,
    FATE_STATUSES,
    entity_registry_schema,
    normalize_surface,
    source_fact_ledger_schema,
)


class QwenDirectorRepairMixin:
    """Bounded typed Architect patch application.

    Repair is one Qwen request over explicitly targeted scenes, fields, character IDs,
    state events and setup/payoff records. Findings are typed ``ContractFinding``
    objects; no finding text is parsed with regexes and no character is inferred from
    name fragments.
    """

    _PATCH_MAX_CALLS = 1
    _PATCH_MAX_TOUCHES = 1
    _PATCH_SCENE_FIELDS = (
        "purpose", "event", "exit_location", "on_screen_character_ids",
        "exit_present_ids", "next_cause",
    )
    _BOOKKEEPING_FINDING_CODES = frozenset({"next_cause", "setup_payoff_map", "cast_no_scenes"})

    # ------------------------------------------------------------------
    # Typed finding targeting
    # ------------------------------------------------------------------
    @staticmethod
    def _finding_code(finding) -> str:
        return str(getattr(finding, "code", "") or "")

    @staticmethod
    def _finding_scenes(finding, total: int) -> list[int]:
        found: list[int] = []
        for value in getattr(finding, "scenes", ()) or ():
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if 1 <= number <= total and number not in found:
                found.append(number)
        return found

    @staticmethod
    def _finding_characters(finding) -> set[str]:
        return {
            str(value).strip()
            for value in (getattr(finding, "characters", ()) or ())
            if str(value or "").strip()
        }

    @staticmethod
    def _finding_fields(finding) -> set[str]:
        return {
            str(value).strip()
            for value in (getattr(finding, "fields", ()) or ())
            if str(value or "").strip()
        }

    @staticmethod
    def _finding_event_ids(finding) -> list[str]:
        return [str(value).strip() for value in (getattr(finding, "event_ids", ()) or ()) if str(value or "").strip()]

    @staticmethod
    def _finding_pair_ids(finding) -> list[str]:
        return [str(value).strip() for value in (getattr(finding, "pair_ids", ()) or ()) if str(value or "").strip()]

    @staticmethod
    def _finding_entity_ids(finding) -> list[str]:
        return [str(value).strip() for value in (getattr(finding, "entity_ids", ()) or ()) if str(value or "").strip()]

    def _patch_affected_scenes(self, problems, data: dict) -> list[int]:
        total = int(DIRECTOR_STORY_SCENES)
        affected: set[int] = set()
        cast_by_id = {
            str(member.get("character_id", "") or "").strip(): member
            for member in (data.get("cast") or [])
            if isinstance(member, dict) and str(member.get("character_id", "") or "").strip()
        }
        for problem in problems:
            code = self._finding_code(problem)
            if code in {"state_event", "object_custody"}:
                # State-event findings are repaired through their stable event/entity
                # IDs; they do not require a scene-record rewrite. This avoids asking
                # Qwen for unrelated scene objects when only the event ledger is wrong.
                continue
            direct = self._finding_scenes(problem, total)
            # Fate findings with stable event IDs are repaired through the state-event
            # ledger and CAST records; they do not require rewriting a scene object.
            if code == "character_fate" and self._finding_event_ids(problem):
                # Stable event IDs route fate repair through the state-event/CAST
                # ledger; do not add the death scene to the scene-patch scope.
                continue
            affected.update(direct)
            if code in {"character_fate", "cast_presence", "appearance_context"}:
                for character_id in self._finding_characters(problem):
                    member = cast_by_id.get(str(character_id).strip())
                    if not member:
                        continue
                    death = member.get("death_scene")
                    if isinstance(death, int) and 1 <= death <= total:
                        affected.add(death)
                    # Only scenes explicitly named by Qwen's record are affected; do not
                    # expand to every scene a character appears in.
                    for value in member.get("on_screen_scenes") or []:
                        if direct and value in direct:
                            affected.add(int(value))
            elif code == "setup_payoff_map":
                for pair in data.get("setup_payoff_map") or []:
                    if not isinstance(pair, dict):
                        continue
                    try:
                        endpoints = {int(pair.get("plant_scene")), int(pair.get("payoff_scene"))}
                    except (TypeError, ValueError):
                        continue
                    if direct and endpoints & set(direct):
                        affected.update(n for n in endpoints if 1 <= n <= total)
        return sorted(n for n in affected if 1 <= n <= total)

    @staticmethod
    def _patch_affected_plot_fields(problems) -> list[str]:
        mapping = {
            "LOGLINE": "logline", "PROTAGONIST_GOAL": "protagonist_goal", "OPPOSITION": "opposition",
            "PRESSURE": "pressure", "STORY_ENGINE": "story_engine", "REVERSAL": "reversal",
            "CLIMAX_CHOICE": "climax_choice", "RESOLUTION": "resolution", "RELATIONSHIPS": "relationships",
            "NAMED_ENTITIES": "named_entities", "KEY_OBJECTS": "key_objects",
        }
        wanted: list[str] = []
        listed: set[str] = set()
        for problem in problems:
            if QwenDirectorRepairMixin._finding_code(problem) != "missing_plot_fields":
                continue
            listed.update(name.upper() for name in QwenDirectorRepairMixin._finding_fields(problem))
        for label, key in mapping.items():
            if label in listed and key not in wanted:
                wanted.append(key)
        return wanted

    @staticmethod
    def _scene_field_map(fields) -> set[str]:
        field_map = {
            "on_screen_present": "on_screen_character_ids",
            "exit_present": "exit_present_ids",
            "cause": "event",
        }
        allowed = {
            field_map.get(str(v).strip().lower(), str(v).strip().lower())
            for v in (fields or ())
            if str(v or "").strip()
        }
        return allowed

    @classmethod
    def _allowed_scene_fields(cls, problems, scene_number: int) -> set[str]:
        allowed: set[str] = set()
        any_direct = False
        for problem in problems:
            scenes = [int(v) for v in (getattr(problem, "scenes", ()) or ())]
            if scene_number not in scenes:
                continue
            any_direct = True
            # Explicit field permissions are mandatory. No code-wide defaults.
            allowed.update(cls._scene_field_map(getattr(problem, "fields", ()) or ()))
        if not any_direct:
            return set()
        return {name for name in allowed if name in {
            "purpose", "event", "exit_location", "on_screen_character_ids",
            "exit_present_ids", "next_cause",
        }}

    @classmethod
    def _allowed_scene_array_characters(cls, problems, scene_number: int, field_name: str) -> set[str]:
        allowed: set[str] = set()
        for problem in problems:
            scenes = [int(v) for v in (getattr(problem, "scenes", ()) or ())]
            if scene_number not in scenes:
                continue
            if field_name not in cls._scene_field_map(getattr(problem, "fields", ()) or ()):
                continue
            allowed.update(
                str(value).strip()
                for value in (getattr(problem, "characters", ()) or ())
                if str(value or "").strip()
            )
        return allowed

    @staticmethod
    def _patch_response_format(
        scene_numbers: list[int],
        plot_fields: list[str] | None = None,
        *,
        include_setup_payoff_map: bool = False,
        include_character_state: bool = False,
        include_entity_registry: bool = False,
        entity_registry_count: int = 1,
        extra_scenes: int = 0,
        target_pair_ids: list[str] | None = None,
        target_state_event_ids: list[str] | None = None,
        target_entity_ids: list[str] | None = None,
        new_entity_ids: list[str] | None = None,
        include_source_fact_ledger: bool = False,
        cast_link_character_ids: list[str] | None = None,
        allowed_character_ids: list[str] | None = None,
        allowed_actor_ids: list[str] | None = None,
        allowed_entity_ids: list[str] | None = None,
    ) -> dict:
        text = {"type": "string", "minLength": 1}
        ids = {"type": "array", "items": text}
        allowed_character_ids = sorted({str(v).strip() for v in (allowed_character_ids or []) if str(v).strip()})
        allowed_actor_ids = sorted({str(v).strip() for v in (allowed_actor_ids or []) if str(v).strip()})
        allowed_entity_ids = sorted({str(v).strip() for v in (allowed_entity_ids or []) if str(v).strip()})
        character_ids_schema = (
            {"type": "array", "items": {"type": "string", "enum": allowed_character_ids}}
            if allowed_character_ids else ids
        )
        scene_numbers = [int(v) for v in (scene_numbers or []) if int(v) > 0]
        scene_properties = {
            "scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
            "purpose": text,
            "event": text,
            "exit_location": text,
            "on_screen_character_ids": character_ids_schema,
            "exit_present_ids": character_ids_schema,
            "next_cause": text,
        }
        scene_required = [
            "scene", "purpose", "event", "exit_location", "on_screen_character_ids",
            "exit_present_ids", "next_cause",
        ]
        if scene_numbers:
            allowed_numbers = list(range(1, int(DIRECTOR_STORY_SCENES) + 1)) if extra_scenes else list(scene_numbers)
            scene_properties["scene"] = {"type": "integer", "enum": allowed_numbers}
        scene = {
            "type": "object", "properties": scene_properties, "required": scene_required,
            "additionalProperties": False,
        }
        properties = {
            "scenes": {
                "type": "array",
                "minItems": len(scene_numbers),
                "maxItems": min(int(DIRECTOR_STORY_SCENES), len(scene_numbers) + max(0, int(extra_scenes))),
                "items": scene,
            },
        }
        required = ["scenes"]
        selected_plot_fields = list(plot_fields or [])
        if selected_plot_fields:
            properties["plot_fields"] = {
                "type": "object",
                "properties": {key: text for key in selected_plot_fields},
                "required": selected_plot_fields,
                "additionalProperties": False,
            }
            required.append("plot_fields")
        if include_setup_payoff_map:
            pair = {
                "type": "object",
                "properties": {
                    "pair_id": text,
                    "plant_scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "plant": text,
                    "payoff_scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "payoff": text,
                },
                "required": ["pair_id", "plant_scene", "plant", "payoff_scene", "payoff"],
                "additionalProperties": False,
            }
            if target_pair_ids:
                pair["properties"]["pair_id"]["enum"] = sorted(set(target_pair_ids))
            properties["setup_payoff_map"] = {"type": "array", "minItems": 1, "items": pair}
            required.append("setup_payoff_map")
        if include_character_state:
            appearance_item = {
                "type": "object",
                "properties": {
                    "scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "context": {"type": "string", "enum": sorted(APPEARANCE_CONTEXTS)},
                },
                "required": ["scene", "context"],
                "additionalProperties": False,
            }
            cast_character_id = {"type": "string", "minLength": 1}
            if allowed_character_ids:
                cast_character_id = {"type": "string", "enum": allowed_character_ids}
            cast_item = {
                "type": "object",
                "properties": {
                    "character_id": cast_character_id,
                    "name": text,
                    "kind": text,
                    "embodiment": {"type": "string", "enum": sorted(CAST_EMBODIMENTS)},
                    "role": text,
                    "wants": text,
                    "pressure": text,
                    "voice": text,
                    "aliases": ids,
                    "fate_status": {"type": "string", "enum": sorted(FATE_STATUSES)},
                    "death_scene": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                            {"type": "null"},
                        ]
                    },
                    "on_screen_scenes": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    },
                    "appearances": {"type": "array", "items": appearance_item},
                },
                "required": [
                    "character_id", "name", "kind", "embodiment", "role", "wants", "pressure",
                    "voice", "aliases", "fate_status", "death_scene", "on_screen_scenes", "appearances",
                ],
                "additionalProperties": False,
            }
            entity_id_schema = {"type": "string", "minLength": 1}
            if allowed_entity_ids:
                entity_id_schema = {"type": "string", "enum": allowed_entity_ids}
            actor_id_schema = {"type": "string"}
            if allowed_actor_ids:
                actor_id_schema = {"type": "string", "enum": sorted(set(allowed_actor_ids) | {""})}
            state_event_item = {
                "type": "object",
                "properties": {
                    "state_event_id": text,
                    "scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "kind": text,
                    "entity": text,
                    "entity_id": entity_id_schema,
                    "actor": {"type": "string"},
                    "actor_id": actor_id_schema,
                    "from_state": {"type": "string"},
                    "to_state": text,
                    "cause": text,
                    "declared_kind": {"type": "string"},
                    "scene_event_id": {"type": "string"},
                },
                "required": [
                    "state_event_id", "scene", "kind", "entity", "entity_id", "actor", "actor_id",
                    "from_state", "to_state", "cause",
                ],
                "additionalProperties": False,
            }
            if target_state_event_ids:
                state_event_item["properties"]["state_event_id"]["enum"] = sorted(set(target_state_event_ids))
            properties["cast"] = {"type": "array", "items": cast_item}
            properties["state_events"] = {"type": "array", "items": state_event_item}
            required.extend(["cast", "state_events"])
        if include_entity_registry:
            registry_item = entity_registry_schema(int(DIRECTOR_STORY_SCENES))["items"]
            target_ids = sorted(set(target_entity_ids or []))
            new_ids = sorted(set(new_entity_ids or []))
            link_ids = sorted({str(v).strip() for v in (cast_link_character_ids or []) if str(v).strip()})
            all_ids = sorted(set(target_ids) | set(new_ids))
            count = max(1, int(entity_registry_count))
            if link_ids:
                # Typed CAST-to-entity link repair: Qwen chooses an existing registry
                # record or authors one new complete record for each targeted CAST ID.
                registry_item["properties"]["character_id"] = {"type": "string", "enum": link_ids}
                properties["entity_registry"] = {
                    "type": "array",
                    "minItems": len(link_ids),
                    "maxItems": len(link_ids),
                    "items": registry_item,
                }
                required.append("entity_registry")
            elif all_ids:
                registry_item["properties"]["entity_id"]["enum"] = all_ids
            if link_ids:
                pass
            elif new_ids:
                # Existing targets stay required; new Qwen-authored records may be
                # returned for the explicitly listed missing entity IDs.
                properties["entity_registry"] = {
                    "type": "array",
                    "minItems": len(target_ids),
                    "maxItems": len(target_ids) + len(new_ids),
                    "items": registry_item,
                }
            else:
                properties["entity_registry"] = {
                    "type": "array", "minItems": count, "maxItems": count, "items": registry_item,
                }
            if not link_ids:
                required.append("entity_registry")
        if include_source_fact_ledger:
            properties["source_fact_ledger"] = source_fact_ledger_schema()
            required.append("source_fact_ledger")
        schema = {
            "type": "object", "properties": properties, "required": required,
            "additionalProperties": False,
        }
        return {"type": "json_schema", "json_schema": {"name": "story_scene_patch", "strict": True, "schema": schema}}

    @staticmethod
    def _lifecycle_map_needs_patch(data: dict, problems) -> bool:
        return any(str(getattr(item, "code", "") or "") == "setup_payoff_map" for item in (problems or []))

    def _patch_batches(self, problems, data: dict) -> list[tuple[list[int], bool]]:
        total = int(DIRECTOR_STORY_SCENES)
        map_needed = self._lifecycle_map_needs_patch(data, problems)
        scenes = self._patch_affected_scenes(problems, data)
        if scenes or map_needed:
            return [(scenes, map_needed)]
        return []

    def _is_structural_finding(self, finding) -> bool:
        if hasattr(finding, "hard"):
            code = str(getattr(finding, "code", "") or "")
            if code in self._BOOKKEEPING_FINDING_CODES:
                return False
            return bool(getattr(finding, "hard"))
        return True

    def _only_bookkeeping_left(self) -> bool:
        errors = list(getattr(self, "_last_story_quality_errors", None) or [])
        return bool(errors) and not any(self._is_structural_finding(e) for e in errors)

    def _accept_bookkeeping_remainder(self, blueprint) -> bool:
        if not blueprint or not self._only_bookkeeping_left():
            return False
        remaining = [str(e) for e in self._last_story_quality_errors]
        print(
            f"[QWEN] story_architecture needs_review unresolved_findings={len(remaining)} "
            "(non-structural bookkeeping finding recorded; no extra model request)",
            flush=True,
        )
        self._last_story_contract_warnings = list(getattr(self, "_last_story_contract_warnings", None) or []) + remaining
        self._architect_needs_review = list(dict.fromkeys([*getattr(self, "_architect_needs_review", []), *remaining]))
        self._last_story_quality_errors = []
        return True

    # ------------------------------------------------------------------
    # Bounded patch application
    # ------------------------------------------------------------------
    def _patch_scenes_once(
        self,
        mode: str,
        user_input: str,
        data: dict,
        problems,
        *,
        source_character_names: list[str] | None = None,
        scope: list[int] | None = None,
        validate: bool = True,
    ):
        total = int(DIRECTOR_STORY_SCENES)
        working = copy.deepcopy(data)
        problem_list = list(problems or [])
        # Stable IDs are Qwen-authored contract fields. Python never invents fallback IDs here:
        # an unidentifiable record is not targetable and remains fail-closed/preserved verbatim.
        affected = sorted({int(v) for v in (scope if scope is not None else self._patch_affected_scenes(problem_list, working)) if int(v) > 0})
        plot_fields = self._patch_affected_plot_fields(problem_list)
        map_needed = self._lifecycle_map_needs_patch(working, problem_list)
        codes = {self._finding_code(item) for item in problem_list}
        include_cast = bool(codes & {
            "cast_identity", "cast_duplicate", "cast_presence", "character_fate",
            "appearance_context", "cast_no_scenes", "cast_line",
        }) or any(
            self._finding_characters(item) for item in problem_list
            if self._finding_code(item) != "entity_registry"
        )
        target_characters = sorted({value for item in problem_list for value in self._finding_characters(item)})
        # Field-level CAST scope: only typed findings may change only their named fields.
        allowed_cast_fields: dict[str, set[str]] = {}
        for finding in problem_list:
            code = self._finding_code(finding)
            fields = {name.lower() for name in self._finding_fields(finding)}
            field_map = {
                "death_scene": "death_scene", "fate_status": "fate_status",
                "on_screen_scenes": "on_screen_scenes", "on_screen_present": "on_screen_scenes",
                "appearances": "appearances", "aliases": "aliases", "name": "name",
                "embodiment": "embodiment",
            }
            mapped = {field_map.get(name, name) for name in fields if field_map.get(name, name) in {
                "name", "aliases", "fate_status", "death_scene", "on_screen_scenes", "appearances",
            }}
            # Explicit field permissions are mandatory. Unknown or fieldless findings
            # authorize NO mutable CAST fields.
            for identity in self._finding_characters(finding):
                allowed_cast_fields.setdefault(identity, set()).update(mapped)
        for identity in target_characters:
            allowed_cast_fields.setdefault(identity, set())

        old_events = [event for event in (working.get("state_events") or []) if isinstance(event, dict)]
        event_by_id = {
            str(event.get("state_event_id", "") or "").strip(): event
            for event in old_events if str(event.get("state_event_id", "") or "").strip()
        }
        target_event_ids: list[str] = []
        allowed_event_fields: dict[str, set[str]] = {}
        mutable_event_fields = {
            "scene", "kind", "entity", "entity_id", "actor", "actor_id",
            "from_state", "to_state", "cause", "scene_event_id",
        }
        for finding in problem_list:
            explicit_event_fields = {
                str(name).strip().lower()
                for name in self._finding_fields(finding)
                if str(name or "").strip()
            } & mutable_event_fields
            for event_id in self._finding_event_ids(finding):
                if event_id in event_by_id and event_id not in target_event_ids:
                    target_event_ids.append(event_id)
                if event_id in event_by_id:
                    allowed_event_fields.setdefault(event_id, set()).update(explicit_event_fields)
        # Fail-closed: only explicit stable event IDs from typed findings authorize state-event
        # edits. Never infer event targets from scene proximity or name/alias matches.
        include_events = bool(target_event_ids)

        old_pairs = [pair for pair in (working.get("setup_payoff_map") or []) if isinstance(pair, dict)]
        pair_by_id = {
            str(pair.get("pair_id", "") or "").strip(): pair
            for pair in old_pairs if str(pair.get("pair_id", "") or "").strip()
        }
        target_pair_ids: list[str] = []
        for finding in problem_list:
            for pair_id in self._finding_pair_ids(finding):
                if pair_id in pair_by_id and pair_id not in target_pair_ids:
                    target_pair_ids.append(pair_id)
        # Only stable pair_id targets authorize setup/payoff edits; never infer from endpoints.
        map_needed = bool(target_pair_ids)

        old_registry = [item for item in (working.get("entity_registry") or []) if isinstance(item, dict)]
        registry_by_id = {
            str(item.get("entity_id", "") or "").strip(): item
            for item in old_registry if str(item.get("entity_id", "") or "").strip()
        }
        target_entity_ids: list[str] = []
        new_entity_ids: list[str] = []
        allowed_entity_fields: dict[str, set[str]] = {}
        known_cast_ids = {
            str(member.get("character_id", "") or "").strip()
            for member in (working.get("cast") or [])
            if isinstance(member, dict) and str(member.get("character_id", "") or "").strip()
        }
        cast_link_character_ids = sorted({
            str(character_id).strip()
            for finding in problem_list
            if self._finding_code(finding) == "entity_registry"
            and any(str(name).strip().lower() == "character_id" for name in self._finding_fields(finding))
            and not self._finding_entity_ids(finding)
            for character_id in self._finding_characters(finding)
            if str(character_id).strip() in known_cast_ids
        })
        if cast_link_character_ids:
            for entity_id in registry_by_id:
                allowed_entity_fields.setdefault(entity_id, set()).add("character_id")
        entity_field_map = {
            "description": "description", "semantic_type": "semantic_type",
            "character_id": "character_id",
            "entity_class": "entity_class", "embodiment": "embodiment",
            "classification_status": "classification_status", "evidence": "evidence",
            "canonical_name": "canonical_name", "aliases": "aliases",
        }
        for finding in problem_list:
            code = self._finding_code(finding)
            explicit_fields = {
                entity_field_map.get(str(name).strip().lower(), str(name).strip().lower())
                for name in self._finding_fields(finding)
                if str(name or "").strip()
            } & set(entity_field_map.values())
            # Entity repair is field-scoped strictly by the finding's explicit fields.
            # No code-wide defaults and no whole-record replacement are allowed.
            explicit_fields = explicit_fields or set()
            for entity_id in self._finding_entity_ids(finding):
                if entity_id in registry_by_id:
                    if entity_id not in target_entity_ids:
                        target_entity_ids.append(entity_id)
                    allowed_entity_fields.setdefault(entity_id, set()).update(explicit_fields)
                elif code in {"state_event", "character_fate", "entity_registry", "entity_state"}:
                    if entity_id not in known_cast_ids and entity_id not in new_entity_ids:
                        new_entity_ids.append(entity_id)
        include_registry = bool(target_entity_ids or new_entity_ids or cast_link_character_ids)
        include_source_fact_ledger = "source_fact_ledger" in codes
        registry_count = max(
            len(target_entity_ids) + len(new_entity_ids),
            len(cast_link_character_ids),
        ) if include_registry else 1

        known_character_ids = [
            str(member.get("character_id", "") or "").strip()
            for member in (working.get("cast") or [])
            if isinstance(member, dict) and str(member.get("character_id", "") or "").strip()
        ]
        known_entity_ids = [
            str(item.get("entity_id", "") or "").strip()
            for item in (working.get("entity_registry") or [])
            if isinstance(item, dict) and str(item.get("entity_id", "") or "").strip()
        ]
        response_format = self._patch_response_format(
            affected,
            plot_fields,
            include_setup_payoff_map=map_needed,
            include_character_state=include_cast or include_events,
            include_entity_registry=include_registry,
            entity_registry_count=registry_count,
            target_pair_ids=target_pair_ids,
            target_state_event_ids=target_event_ids,
            target_entity_ids=target_entity_ids,
            new_entity_ids=new_entity_ids,
            include_source_fact_ledger=include_source_fact_ledger,
            cast_link_character_ids=cast_link_character_ids,
            allowed_character_ids=known_character_ids,
            allowed_actor_ids=known_character_ids + known_entity_ids,
            allowed_entity_ids=known_entity_ids + list(new_entity_ids),
        )
        typed_request = {
            "issues": [str(item) for item in problem_list],
            "affected_scene_numbers": affected,
            "affected_plot_fields": plot_fields,
            "affected_character_ids": target_characters,
            "repair_setup_payoff_map": map_needed,
            "repair_cast_and_state_events": include_cast or include_events,
            "repair_source_fact_ledger": include_source_fact_ledger,
            "repair_cast_entity_links": bool(cast_link_character_ids),
            "cast_entity_link_character_ids": cast_link_character_ids,
            "affected_state_event_ids": target_event_ids,
            "affected_setup_payoff_ids": target_pair_ids,
            "affected_entity_ids": target_entity_ids,
            "new_entity_ids": new_entity_ids,
            "allowed_cast_fields": {key: sorted(value) for key, value in sorted(allowed_cast_fields.items()) if value},
            "allowed_state_event_fields": {key: sorted(value) for key, value in sorted(allowed_event_fields.items()) if value},
            "allowed_entity_fields": {key: sorted(value) for key, value in sorted(allowed_entity_fields.items())},
            "rules": [
                "Change only the listed stable IDs and their allowed fields; preserve every unrelated record verbatim.",
                "Change only the listed scenes, plot fields, character IDs, state events and setup/payoff records.",
                "Never add, remove or replace a character_id; a canonical name change must keep the same character_id and retain the previous name in aliases.",
                "All scene presence fields contain only Qwen-authored character_id values.",
                "Return exactly one scene object for every value in affected_scene_numbers; never omit or duplicate one, even when a field would remain unchanged.",
                "All on_screen_scenes must exactly match scenes whose appearances include a physical context and whose on_screen_character_ids include the character_id.",
                "For repair_cast_entity_links, return one complete entity_registry record per cast_entity_link_character_ids value, linked by character_id; choose an existing entity_id or author a new complete record without duplicating an existing entity_id.",
                "death_scene must be null unless fate_status is dead/terminated/destroyed.",
                "For each listed new_entity_ids entry absent from entity_registry, return a complete Qwen-authored entity_registry record with that exact entity_id, canonical_name/aliases matching the display entity/actor used by its state events, grounded classification and evidence unless the state event is corrected to a valid existing registry reference.",
                "When repair_source_fact_ledger is true, return the complete corrected source_fact_ledger array preserving fixed/optional/ambiguous certainty and exact source evidence_quote; never invent source facts or certainty.",
                "Return the complete changed records required by the supplied JSON schema."
            ],
        }
        payload = {
            "current_story_plan": working,
            "repair_request": typed_request,
        }
        system_prompt = (
            "You are the bounded story-plan repair editor for MiniMax H3. Return JSON only, matching the "
            "supplied schema. Repair only the explicitly listed records and fields. Do not rewrite unrelated "
            "scenes, characters, plot fields or events. Preserve every character_id; never infer identity or "
            "presence from names or name parts. All scene presence fields are character_id lists. Keep typed "
            "fate/status/appearance consistency. Return ONE minified single-line JSON object with no "
            "indentation, newlines or whitespace outside string values; do not include prose outside JSON."
        )
        user_prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        max_completion = min(
            int(DIRECTOR_STORY_PLAN_MAX_TOKENS),
            int(DIRECTOR_STORY_MAX_TOKENS),
        )
        patch = self._chat_json(
            system_prompt,
            user_prompt,
            minimum_completion=320,
            temperature=float(DIRECTOR_STORY_THINKING_TEMPERATURE),
            top_p=float(DIRECTOR_STORY_THINKING_TOP_P),
            call_name="ai_story_architecture_patch",
            max_completion=max_completion,
            json_mode=True,
            disable_thinking=False,
            response_schema=response_format,
            seed=self._stage_seed(mode, "architect_patch_scene"),
            thinking_token_budget=DIRECTOR_STORY_PLAN_THINKING_BUDGET,
        )
        if not isinstance(patch, dict):
            from planner.qwen_director_runtime import OutputSchemaInvalidError
            raise OutputSchemaInvalidError("Story Architect repair did not return a JSON object.")
        try:
            from planner.legacy.story_models import RepairPatchModel
            from pydantic import ValidationError
            RepairPatchModel.model_validate(patch)
        except ValidationError as exc:
            from planner.qwen_director_runtime import OutputSchemaInvalidError
            raise OutputSchemaInvalidError(
                "Story Architect repair response did not match PatchModel schema: "
                + "; ".join(str(error.get("msg", "invalid")) for error in exc.errors()[:6])
            ) from exc

        # --- Apply bounded scene fields -------------------------------------------------
        returned_scenes = patch.get("scenes") or []
        scene_by_number = {}
        for item in returned_scenes:
            if not isinstance(item, dict):
                continue
            try:
                number = int(item.get("scene"))
            except (TypeError, ValueError):
                continue
            if number not in affected:
                raise RuntimeError(f"Repair returned unrequested scene {number}; only {affected} may change.")
            if number in scene_by_number:
                raise RuntimeError(f"Repair returned duplicate scene number {number}; exactly one object per requested scene is required.")
            scene_by_number[number] = item
        missing = [n for n in affected if n not in scene_by_number]
        if missing:
            raise RuntimeError(f"Repair omitted requested scene(s) {missing}; the single repair must cover every affected scene.")
        for number in affected:
            returned = scene_by_number[number]
            original = working["scenes"][number - 1]
            allowed_fields = self._allowed_scene_fields(problem_list, number)
            for field_name in self._PATCH_SCENE_FIELDS:
                if field_name not in returned:
                    continue
                new_value = returned.get(field_name)
                if field_name in {"on_screen_character_ids", "exit_present_ids"}:
                    new_norm = [str(v).strip() for v in (new_value or []) if str(v).strip()]
                    old_norm = [str(v).strip() for v in (original.get(field_name) or []) if str(v).strip()]
                else:
                    new_norm = str(new_value or "").strip()
                    old_norm = str(original.get(field_name) or "").strip()
                if new_norm == old_norm:
                    continue
                if field_name not in allowed_fields:
                    raise RuntimeError(
                        f"Repair changed scene {number:02d} field {field_name!r}, which is outside the typed finding scope."
                    )
                if field_name in {"on_screen_character_ids", "exit_present_ids"}:
                    allowed_characters = self._allowed_scene_array_characters(problem_list, number, field_name)
                    old_set = set(old_norm)
                    new_set = set(new_norm)
                    changed_ids = old_set ^ new_set
                    if not allowed_characters or not changed_ids.issubset(allowed_characters):
                        raise RuntimeError(
                            f"Repair changed scene {number:02d} {field_name!r} membership for "
                            f"{sorted(changed_ids - allowed_characters)} outside the targeted character IDs."
                        )
                original[field_name] = new_norm

        # --- Plot fields ---------------------------------------------------------------
        returned_plot = patch.get("plot_fields") or {}
        if returned_plot:
            if set(returned_plot) != set(plot_fields):
                raise RuntimeError(
                    f"Repair plot_fields covered {sorted(returned_plot)}; expected {sorted(plot_fields)}."
                )
            for key, value in returned_plot.items():
                working[key] = str(value or "").strip()

        # --- Setup/payoff map by stable pair_id -----------------------------------------
        if "setup_payoff_map" in patch and not map_needed:
            raise RuntimeError("Repair returned setup_payoff_map without any targeted stable pair_id.")
        if map_needed:
            new_map = patch.get("setup_payoff_map")
            if not isinstance(new_map, list) or not new_map:
                raise RuntimeError("Setup/payoff repair was requested, but no replacement map was returned.")
            returned_by_pair = {}
            for item in new_map:
                if not isinstance(item, dict):
                    raise RuntimeError("Setup/payoff repair entry is not an object.")
                pair_id = str(item.get("pair_id", "") or "").strip()
                if not pair_id or pair_id not in pair_by_id:
                    raise RuntimeError(f"Repair returned unknown or added pair_id {pair_id!r}; setup/payoff identity changes are forbidden.")
                if pair_id in returned_by_pair:
                    raise RuntimeError(f"Repair returned duplicate pair_id {pair_id!r}.")
                returned_by_pair[pair_id] = item
            if set(returned_by_pair) != set(target_pair_ids):
                raise RuntimeError(
                    f"Repair setup_payoff_map covered {sorted(returned_by_pair)}; expected exactly {sorted(target_pair_ids)}."
                )
            current_pairs = list(working.get("setup_payoff_map") or [])
            for index, old_pair in enumerate(current_pairs):
                if not isinstance(old_pair, dict):
                    continue
                pair_id = str(old_pair.get("pair_id", "") or "").strip()
                if pair_id not in returned_by_pair:
                    continue
                revised = dict(old_pair)
                revised.update(copy.deepcopy(returned_by_pair[pair_id]))
                revised["pair_id"] = pair_id
                current_pairs[index] = revised
            working["setup_payoff_map"] = current_pairs

        # --- CAST by stable character_id ------------------------------------------------
        if include_cast or "cast" in patch:
            returned_cast = patch.get("cast")
            if not isinstance(returned_cast, list):
                raise RuntimeError("Repair omitted the required cast array.")
            old_cast = {
                str(item.get("character_id", "") or "").strip(): item
                for item in (working.get("cast") or [])
                if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
            }
            returned_by_id = {}
            for item in returned_cast:
                if not isinstance(item, dict):
                    raise RuntimeError("Repair cast entry is not an object.")
                cid = str(item.get("character_id", "") or "").strip()
                if not cid or cid not in old_cast:
                    raise RuntimeError(f"Repair returned unknown or added character_id {cid!r}; CAST identity changes are forbidden.")
                if cid in returned_by_id:
                    raise RuntimeError(f"Repair returned duplicate character_id {cid!r}.")
                returned_by_id[cid] = item
            if set(returned_by_id) != set(old_cast):
                raise RuntimeError("Repair changed the CAST identity set; every existing character_id must be preserved.")
            for cid, original in old_cast.items():
                revised = dict(original)
                returned = returned_by_id[cid]
                for locked in ("kind", "embodiment", "role", "wants", "pressure", "voice"):
                    if str(revised.get(locked, "") or "").strip() != str(returned.get(locked, "") or "").strip():
                        raise RuntimeError(f"Repair changed locked CAST field {locked!r} for character_id {cid!r}.")
                allowed_fields = set()
                for identity in (cid, str(original.get("name", "") or "").strip(), str(original.get("character_id", "") or "").strip()):
                    allowed_fields |= allowed_cast_fields.get(identity, set())
                for candidate_key in ("name", "aliases", "fate_status", "death_scene", "on_screen_scenes", "appearances"):
                    if candidate_key not in returned:
                        continue
                    normalized_new = returned.get(candidate_key)
                    normalized_old = original.get(candidate_key)
                    if candidate_key in {"aliases", "on_screen_scenes", "appearances"}:
                        same = normalized_new == normalized_old
                    else:
                        same = str(normalized_new or "").strip() == str(normalized_old or "").strip()
                    if not same and candidate_key not in allowed_fields:
                        raise RuntimeError(
                            f"Repair changed CAST field {candidate_key!r} for character_id {cid!r}, outside the typed field scope."
                        )
                new_name = str(returned.get("name", original.get("name", "")) or "").strip()
                new_aliases = [str(v).strip() for v in (returned.get("aliases", original.get("aliases", [])) or []) if str(v).strip()]
                old_name = str(original.get("name", "") or "").strip()
                if new_name != old_name and old_name and old_name not in new_aliases:
                    raise RuntimeError(
                        f"Canonical name change for character_id {cid!r} must retain the previous name {old_name!r} as an explicit alias."
                    )
                for key in allowed_fields & {"name", "aliases", "fate_status", "death_scene", "on_screen_scenes", "appearances"}:
                    if key in returned:
                        revised[key] = returned[key]
                # normalize common optional list fields from the schema
                revised["name"] = new_name
                revised["aliases"] = new_aliases
                revised["on_screen_scenes"] = sorted({
                    int(v) for v in (revised.get("on_screen_scenes") or [])
                    if not isinstance(v, bool) and str(v).isdigit() and 1 <= int(v) <= total
                })
                revised["appearances"] = [
                    {"scene": int(entry.get("scene")), "context": str(entry.get("context", "")).strip().lower()}
                    for entry in (revised.get("appearances") or [])
                    if isinstance(entry, dict) and str(entry.get("scene", "")).isdigit()
                ]
                death = revised.get("death_scene")
                revised["death_scene"] = int(death) if isinstance(death, int) and not isinstance(death, bool) and 1 <= death <= total else None
                working["cast"][list(old_cast).index(cid)] = revised

        # --- State events by stable state_event_id -------------------------------------
        if include_events or "state_events" in patch:
            returned_events = patch.get("state_events")
            if not isinstance(returned_events, list):
                raise RuntimeError("Repair omitted the required state_events array.")
            def _event_core(event):
                return {
                    "scene": int(event.get("scene", 0) or 0),
                    "kind": str(event.get("kind", "") or "").strip().casefold(),
                    "entity": str(event.get("entity", "") or "").strip(),
                    "entity_id": str(event.get("entity_id", "") or "").strip(),
                    "actor": str(event.get("actor", "") or "").strip(),
                    "actor_id": str(event.get("actor_id", "") or "").strip(),
                    "from_state": str(event.get("from_state", "") or "").strip(),
                    "to_state": str(event.get("to_state", "") or "").strip(),
                    "cause": str(event.get("cause", "") or "").strip(),
                    "scene_event_id": str(event.get("scene_event_id", "") or "").strip(),
                }
            returned_by_id = {}
            for event in returned_events:
                if not isinstance(event, dict):
                    raise RuntimeError("Repair state_events entry is not an object.")
                event_id = str(event.get("state_event_id", "") or "").strip()
                if not event_id or event_id not in event_by_id:
                    raise RuntimeError(f"Repair returned unknown or added state_event_id {event_id!r}; state-event identity changes are forbidden.")
                if event_id in returned_by_id:
                    raise RuntimeError(f"Repair returned duplicate state_event_id {event_id!r}.")
                returned_by_id[event_id] = copy.deepcopy(event)
            missing_event_ids = [event_id for event_id in target_event_ids if event_id not in returned_by_id]
            if missing_event_ids:
                raise RuntimeError(f"Repair omitted targeted state_event_id(s) {missing_event_ids}.")
            # Targeted-event response contract: only requested stable event IDs are
            # merged. A full-ledger-compatible response may include identical
            # unrelated events, but no absent event may be indexed (KeyError).
            for event_id, returned_event in returned_by_id.items():
                old_event = event_by_id[event_id]
                if event_id not in target_event_ids:
                    if _event_core(old_event) != _event_core(returned_event):
                        raise RuntimeError(
                            f"Repair modified an unrelated state_events entry outside the typed repair scope: {event_id!r}."
                        )
                    continue
                revised = copy.deepcopy(returned_event)
                revised["state_event_id"] = event_id
                allowed_fields = allowed_event_fields.get(event_id, set())
                for field_name in mutable_event_fields:
                    old_value = old_event.get(field_name)
                    new_value = revised.get(field_name)
                    if field_name == "scene":
                        try:
                            same = int(old_value or 0) == int(new_value or 0)
                        except (TypeError, ValueError):
                            same = old_value == new_value
                    else:
                        same = str(old_value or "").strip() == str(new_value or "").strip()
                    if not same and field_name not in allowed_fields:
                        raise RuntimeError(
                            f"Repair changed state-event field {field_name!r} for state_event_id {event_id!r}, "
                            "outside the typed field scope; stable reference IDs require explicit authorization."
                        )
                old_event.clear()
                old_event.update(revised)
            working["state_events"] = old_events

        # --- Entity registry merge by stable entity_id ---------------------------------
        if "entity_registry" in patch and not include_registry:
            raise RuntimeError("Repair returned entity_registry without any targeted stable entity_id.")
        if include_registry:
            returned_registry = patch.get("entity_registry")
            if not isinstance(returned_registry, list):
                raise RuntimeError("Repair omitted the required entity_registry array.")
            old_registry = [item for item in (working.get("entity_registry") or []) if isinstance(item, dict)]
            by_id = {
                str(item.get("entity_id", "") or "").strip(): item
                for item in old_registry if str(item.get("entity_id", "") or "").strip()
            }
            allowed_new_ids = set(new_entity_ids)
            seen_returned: set[str] = set()
            for item in returned_registry:
                if not isinstance(item, dict):
                    raise RuntimeError("Repair entity_registry entry is not an object.")
                entity_id = str(item.get("entity_id", "") or "").strip()
                if not entity_id:
                    raise RuntimeError("Repair returned entity_registry entry without an entity_id.")
                if entity_id in seen_returned:
                    raise RuntimeError(f"Repair returned duplicate entity_id {entity_id!r}.")
                if entity_id in by_id:
                    if target_entity_ids and entity_id not in target_entity_ids:
                        raise RuntimeError(f"Repair modified entity_id {entity_id!r} outside the typed repair scope.")
                    if cast_link_character_ids:
                        linked = str(item.get("character_id", "") or "").strip()
                        if linked not in cast_link_character_ids:
                            raise RuntimeError(f"Repair cast-link record {entity_id!r} has invalid character_id {linked!r}.")
                    seen_returned.add(entity_id)
                    for index, old_item in enumerate(old_registry):
                        if str(old_item.get("entity_id", "") or "").strip() == entity_id:
                            allowed = allowed_entity_fields.get(entity_id, set())
                            revised = dict(old_item)
                            for field_name in (
                                "character_id", "canonical_name", "semantic_type", "aliases",
                                "entity_class", "embodiment", "classification_status", "description", "evidence",
                            ):
                                if field_name not in item:
                                    continue
                                new_value = copy.deepcopy(item.get(field_name))
                                old_value = copy.deepcopy(old_item.get(field_name))
                                if new_value == old_value:
                                    continue
                                if field_name not in allowed:
                                    raise RuntimeError(
                                        f"Repair changed entity field {field_name!r} for entity_id {entity_id!r}, "
                                        "outside the typed field scope."
                                    )
                                revised[field_name] = new_value
                            revised["entity_id"] = entity_id
                            old_registry[index] = revised
                            break
                elif entity_id in allowed_new_ids:
                    # New Qwen-authored registry record for an explicitly named missing ID.
                    canonical_name = str(item.get("canonical_name", "") or "").strip()
                    if not canonical_name:
                        raise RuntimeError(f"Repair new entity record {entity_id!r} is missing canonical_name.")
                    seen_returned.add(entity_id)
                    old_registry.append(copy.deepcopy(item))
                elif cast_link_character_ids and str(item.get("character_id", "") or "").strip() in cast_link_character_ids:
                    canonical_name = str(item.get("canonical_name", "") or "").strip()
                    if not canonical_name:
                        raise RuntimeError(f"Repair cast-link entity record {entity_id!r} is missing canonical_name.")
                    seen_returned.add(entity_id)
                    old_registry.append(copy.deepcopy(item))
                else:
                    raise RuntimeError(f"Repair returned unknown or added entity_id {entity_id!r}; registry identity changes are forbidden.")
            if target_entity_ids:
                missing_entities = [entity_id for entity_id in target_entity_ids if entity_id not in seen_returned]
                if missing_entities:
                    raise RuntimeError(f"Repair omitted targeted entity_id(s) {missing_entities}.")
            working["entity_registry"] = old_registry

        # --- Source fact ledger merge (Expand mode only) --------------------------------
        if include_source_fact_ledger:
            returned_ledger = patch.get("source_fact_ledger")
            if not isinstance(returned_ledger, list):
                raise RuntimeError("Repair omitted the required source_fact_ledger array.")
            working["source_fact_ledger"] = copy.deepcopy(returned_ledger)
        elif "source_fact_ledger" in patch:
            raise RuntimeError("Repair returned source_fact_ledger without a source_fact_ledger finding.")

        self._last_patch_result = {
            "requested_scenes": affected,
            "returned_scenes": sorted(scene_by_number),
            "missing_scenes": [],
            "plot_fields": plot_fields,
            "map_requested": bool(map_needed),
            "cast_ids": target_characters,
            "pair_ids": target_pair_ids,
            "state_event_ids": target_event_ids,
            "entity_ids": target_entity_ids,
            "new_entity_ids": new_entity_ids,
            "source_fact_ledger_repaired": include_source_fact_ledger,
        }
        if not validate:
            return working
        blueprint = None
        try:
            self._last_blueprint_data = working
            blueprint = self._build_plan_for_run(working, total, stage="architect_patch_candidate")
            self._validate_story_blueprint_contract(
                mode, blueprint, user_input, source_character_names=source_character_names,
            )
        except RuntimeError as rejection:
            from planner.qwen_director_runtime import (
                InvalidModelJsonError, OutputSchemaInvalidError, OutputTruncatedError,
                QwenJsonTruncated, RequestSchemaInvalidError, RequestTimeoutError,
                StoryTruncated, TransportError,
            )
            if isinstance(rejection, (
                InvalidModelJsonError, OutputSchemaInvalidError, OutputTruncatedError,
                QwenJsonTruncated, StoryTruncated, RequestSchemaInvalidError,
                TransportError, RequestTimeoutError,
            )):
                raise
            if self._accept_bookkeeping_remainder(blueprint):
                return blueprint
            if not getattr(self, "_last_story_quality_errors", None) or blueprint is None:
                self._last_story_quality_errors = [str(rejection)]
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_validation", reason=str(rejection))
            raise self._BlueprintRejected(str(rejection), blueprint=blueprint) from rejection
        return blueprint

    def _patch_story_blueprint(
        self,
        mode: str,
        user_input: str,
        base_data: dict,
        problems,
        *,
        source_character_names: list[str] | None = None,
    ):
        """Use exactly one bounded typed Architect repair request."""
        data = copy.deepcopy(base_data)
        current = list(problems or [])
        self._last_patch_preflight_blocked = False
        if not current:
            return self._build_plan_for_run(data, int(DIRECTOR_STORY_SCENES), stage="architect_patch_noop")
        affected = self._patch_affected_scenes(current, data)
        plot_fields = self._patch_affected_plot_fields(current)
        map_needed = self._lifecycle_map_needs_patch(data, current)
        optional = any(
            self._finding_code(item) in {
                "cast_identity", "cast_duplicate", "cast_presence", "character_fate",
                "appearance_context", "cast_no_scenes", "cast_line", "state_event",
                "object_custody", "missing_plot_fields", "setup_payoff_map",
                "source_fact_ledger",
            }
            for item in current
        )
        if not affected and not plot_fields and not map_needed and not optional:
            raise RuntimeError("No typed repair target was found for the Architect findings: " + "; ".join(str(x) for x in current[:6]))
        self._architect_patch_calls = int(getattr(self, "_architect_patch_calls", 0) or 0) + 1
        print(
            f"[QWEN] story_architecture patch {self._architect_patch_calls}/{self._PATCH_MAX_CALLS} "
            f"scenes={affected} fields={plot_fields} map={bool(map_needed)} findings={len(current)}",
            flush=True,
        )
        try:
            return self._patch_scenes_once(
                mode, user_input, data, current,
                source_character_names=source_character_names,
                scope=affected,
                validate=True,
            )
        except RuntimeError as exc:
            message = str(exc).casefold()
            if "preflight failed" in message or "leaves only" in message or "no completion budget" in message:
                self._architect_patch_calls = 0
                self._last_patch_preflight_blocked = True
                self._last_patch_result = {
                    "requested_scenes": affected,
                    "requested": bool(affected or plot_fields or map_needed),
                    "request_attempts": 0,
                    "preflight_blocked": True,
                    "error": str(exc),
                }
            raise
