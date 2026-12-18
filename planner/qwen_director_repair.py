from __future__ import annotations

import json
import re

from planner.config import AI_STORY_MODE, DIRECTOR_N_CTX, DIRECTOR_STORY_MAX_TOKENS, DIRECTOR_STORY_PLAN_MAX_TOKENS, DIRECTOR_STORY_PLAN_THINKING_BUDGET, DIRECTOR_STORY_SCENES, DIRECTOR_STORY_THINKING_TEMPERATURE, DIRECTOR_STORY_THINKING_TOP_P
from planner.entity_resolver import EntityResolver
from planner.story_blueprint_schema import effective_entity_class, entity_registry_schema, normalize_entity_registry, normalize_surface, verify_entity_evidence
from planner.story_contracts import StoryPlan


class QwenDirectorRepairMixin:
    @staticmethod
    def _patch_problem_scenes(problem: str) -> set[int]:
        text = str(problem or "")
        values = {int(value) for value in re.findall(r"\bscenes?\s+0*(\d+)", text, re.I)}
        values.update(int(value) for value in re.findall(r"\bS0*(\d+)\b", text))
        for group in re.findall(r"\bscene\s*\(?s\)?\s*\[([0-9,\s]+)\]", text, re.I):
            values.update(int(value) for value in re.findall(r"\d+", group))
        return values

    @staticmethod
    def _cast_surfaces_for_finding(text: str, data: dict) -> set[str]:
        """Return canonical cast surfaces whose identity is named by a finding."""
        lowered = str(text or "").casefold()
        surfaces: set[str] = set()
        for member in data.get("cast") or []:
            if not isinstance(member, dict):
                continue
            name = str(member.get("name", "") or "").strip()
            aliases = [str(value).strip() for value in (member.get("aliases") or []) if str(value).strip()]
            if any(value and value.casefold() in lowered for value in [name, *aliases]):
                for value in [name, *aliases]:
                    if value:
                        surfaces.add(EntityResolver.normalize(value))
        return surfaces

    @staticmethod
    def _dependency_scenes_for_finding(finding, data: dict, total: int) -> set[int]:
        """Typed dependency-closure scenes for one contract finding.

        Direct scenes come from the finding's typed ``scenes`` attribute (falling back
        to explicit scene numbers for legacy string findings). Dependency closure then
        expands only along declared structural links: cast presence/fate <-> scene
        snapshots/state events, setup/payoff endpoints, custody chains, and causal
        next-scene handoffs. Unrelated scenes are never pulled in.
        """
        text = str(finding or "")
        code = str(getattr(finding, "code", "") or "")
        typed_scenes = [int(v) for v in (getattr(finding, "scenes", ()) or ()) if int(v) > 0]
        direct = set(typed_scenes) or QwenDirectorRepairMixin._patch_problem_scenes(text)
        closure = set(direct)
        scenes = [scene for scene in (data.get("scenes") or []) if isinstance(scene, dict)]

        if code == "next_cause":
            for number in list(direct):
                if number < total:
                    closure.add(number + 1)
                if number > 1:
                    closure.add(number - 1)

        if code in {"cast_presence", "character_fate", "object_custody", "state_event"}:
            cast_surfaces = QwenDirectorRepairMixin._cast_surfaces_for_finding(text, data)
            if code in {"cast_presence", "character_fate"} and cast_surfaces:
                for member in data.get("cast") or []:
                    if not isinstance(member, dict):
                        continue
                    surfaces = {
                        EntityResolver.normalize(value)
                        for value in [member.get("name"), *(member.get("aliases") or [])]
                        if str(value or "").strip()
                    }
                    if surfaces & cast_surfaces:
                        try:
                            death = int(member.get("death_scene") or 0)
                        except (TypeError, ValueError):
                            death = 0
                        if 1 <= death <= total:
                            closure.add(death)
                for event in data.get("state_events") or []:
                    if not isinstance(event, dict):
                        continue
                    event_surfaces = {
                        EntityResolver.normalize(event.get("entity")),
                        EntityResolver.normalize(event.get("actor")),
                    }
                    if event_surfaces & cast_surfaces:
                        try:
                            closure.add(int(event.get("scene") or 0))
                        except (TypeError, ValueError):
                            pass
            if code in {"object_custody", "state_event"}:
                lowered = text.casefold()
                entity_keys = set()
                for event in data.get("state_events") or []:
                    if not isinstance(event, dict):
                        continue
                    entity = str(event.get("entity", "") or "").strip()
                    if entity and entity.casefold() in lowered:
                        entity_keys.add(EntityResolver.normalize(entity))
                for event in data.get("state_events") or []:
                    if not isinstance(event, dict):
                        continue
                    if EntityResolver.normalize(event.get("entity")) in entity_keys:
                        try:
                            closure.add(int(event.get("scene") or 0))
                        except (TypeError, ValueError):
                            pass

        if code == "setup_payoff_map" or "SETUP_PAYOFF_MAP" in text:
            for pair in data.get("setup_payoff_map") or []:
                if not isinstance(pair, dict):
                    continue
                named = not direct and not str(getattr(finding, "scenes", "") or "")
                if named:
                    pair_text = (str(pair.get("plant", "")) + " " + str(pair.get("payoff", ""))).casefold()
                    words = [w for w in re.findall(r"[a-z]{5,}", text.casefold())]
                    if not any(w in pair_text for w in words):
                        continue
                for key in ("plant_scene", "payoff_scene"):
                    try:
                        closure.add(int(pair.get(key)))
                    except (TypeError, ValueError):
                        pass

        if code == "state_event":
            for match in re.finditer(r"state_events\[(\d+)\]", text):
                index = int(match.group(1))
                events = data.get("state_events") or []
                if 0 <= index < len(events) and isinstance(events[index], dict):
                    try:
                        closure.add(int(events[index].get("scene") or 0))
                    except (TypeError, ValueError):
                        pass

        return {int(n) for n in closure if 1 <= int(n) <= total}

    @staticmethod
    def _patch_affected_scenes(problems: list[str], data: dict) -> list[int]:
        total = int(DIRECTOR_STORY_SCENES)
        affected: set[int] = set()
        for problem in problems:
            affected.update(QwenDirectorRepairMixin._dependency_scenes_for_finding(problem, data, total))
            if re.search(
                r"event is not anchored to the previous scene(?:'s|s)? NEXT_CAUSE|"
                r"anchored to the previous scene(?:'s|s)? NEXT_CAUSE",
                str(problem), re.I,
            ):
                for value in QwenDirectorRepairMixin._patch_problem_scenes(str(problem)):
                    affected.add(max(1, value - 1))
        return sorted(n for n in affected if 1 <= n <= total)

    @staticmethod
    def _patch_affected_plot_fields(problems: list[str]) -> list[str]:
        """Select only global fields explicitly reported as missing or underdeveloped."""
        mapping = (
            ("LOGLINE", "logline"), ("PROTAGONIST_GOAL", "protagonist_goal"),
            ("OPPOSITION", "opposition"), ("PRESSURE", "pressure"),
            ("STORY_ENGINE", "story_engine"), ("REVERSAL", "reversal"),
            ("CLIMAX_CHOICE", "climax_choice"), ("RESOLUTION", "resolution"),
            ("RELATIONSHIPS", "relationships"), ("NAMED_ENTITIES", "named_entities"),
            ("KEY_OBJECTS", "key_objects"),
        )
        requested: set[str] = set()
        for original in problems:
            typed_fields = getattr(original, "fields", ()) or ()
            for value in typed_fields:
                upper_field = str(value).strip().upper()
                for label, key in mapping:
                    if upper_field == label:
                        requested.add(key)
            problem = str(original or "")
            upper = problem.upper()
            match = re.search(
                r"\bSTORY ARCHITECT FIELD\s+(LOGLINE|PROTAGONIST_GOAL|OPPOSITION|PRESSURE|"
                r"STORY_ENGINE|REVERSAL|CLIMAX_CHOICE|RESOLUTION|RELATIONSHIPS|NAMED_ENTITIES|KEY_OBJECTS)\b"
                r".{0,100}\b(?:UNDERDEVELOPED|MISSING|INVALID|TOO SHORT)\b",
                upper,
            )
            if match:
                requested.add(match.group(1))
            for prefix in ("MISSING PLOT ARCHITECTURE FIELDS:", "MISSING STRUCTURED PLOT/CONTINUITY FIELDS:"):
                position = upper.find(prefix)
                if position >= 0:
                    tail = upper[position + len(prefix):].split(".", 1)[0]
                    for label, _key in mapping:
                        if re.search(rf"\b{re.escape(label)}\b", tail):
                            requested.add(label)
            for label, _key in mapping:
                if re.search(rf"\b{re.escape(label)}\s+IS\s+(?:UNDERDEVELOPED|MISSING|INVALID|TOO SHORT)\b", upper):
                    requested.add(label)
            if "SURVIVOR FATE IS UNRESOLVED" in upper:
                requested.update({"CLIMAX_CHOICE", "RESOLUTION"})
        return [key for label, key in mapping if label in requested]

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
    ) -> dict:
        """Build a strict schema for scene-only, field-only, or combined bounded repairs.

        ``extra_scenes`` lets a setup/payoff map repair also return up to that many scenes beyond the failing ones
        (a payoff that actually happens elsewhere). The application accepts an extra scene only when the returned
        map names it, and then only its EVENT.
        """
        text = {"type": "string", "minLength": 1}
        names = {"type": "array", "items": text}
        scene_properties = {
            "scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
            "purpose": text, "event": text, "exit_location": text,
            "on_screen_present": names, "exit_present": names,
            # Only the final scene may say "none"; every earlier scene needs a real handoff sentence.
            "next_cause": text,
        }
        scene_required = [
            "scene", "purpose", "event", "exit_location", "on_screen_present",
            "exit_present", "next_cause",
        ]
        extra_scenes = max(0, int(extra_scenes)) if scene_numbers else 0
        if scene_numbers:
            allowed_numbers = (
                list(range(1, int(DIRECTOR_STORY_SCENES) + 1)) if extra_scenes else list(scene_numbers)
            )
            scene_properties["scene"] = {"type": "integer", "enum": allowed_numbers}
        scene = {
            "type": "object", "properties": scene_properties, "required": scene_required,
            "additionalProperties": False,
        }
        properties = {
            # With no scene failures this must be exactly [], and its item schema remains valid JSON Schema
            # (never emit an invalid enum: []).
            "scenes": {
                "type": "array", "minItems": len(scene_numbers),
                "maxItems": min(int(DIRECTOR_STORY_SCENES), len(scene_numbers) + extra_scenes), "items": scene,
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
                    "plant_scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "plant": text,
                    "payoff_scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "payoff": text,
                },
                "required": ["plant_scene", "plant", "payoff_scene", "payoff"],
                "additionalProperties": False,
            }
            properties["setup_payoff_map"] = {"type": "array", "minItems": 1, "items": pair}
            required.append("setup_payoff_map")
        if include_character_state:
            cast_item = {
                "type": "object",
                "properties": {
                    "name": text,
                    "kind": text,
                    "role": text,
                    "wants": text,
                    "pressure": text,
                    "voice": text,
                    "aliases": names,
                    "fate": text,
                    "death_scene": {"type": "integer", "minimum": 0, "maximum": int(DIRECTOR_STORY_SCENES)},
                },
                "required": ["name", "kind", "role", "wants", "pressure", "voice", "aliases", "fate", "death_scene"],
                "additionalProperties": False,
            }
            state_event_item = {
                "type": "object",
                "properties": {
                    "scene": {"type": "integer", "minimum": 1, "maximum": int(DIRECTOR_STORY_SCENES)},
                    "kind": text,
                    "entity": text,
                    "actor": {"type": "string"},
                    "from_state": {"type": "string"},
                    "to_state": text,
                    "cause": text,
                    "declared_kind": {"type": "string"},
                },
                "required": ["scene", "kind", "entity", "actor", "from_state", "to_state", "cause"],
                "additionalProperties": False,
            }
            properties["cast"] = {"type": "array", "items": cast_item}
            properties["state_events"] = {"type": "array", "items": state_event_item}
            required.extend(["cast", "state_events"])
        if include_entity_registry:
            # Return only the explicitly targeted registry records. The application merges
            # these by canonical identity into the immutable original registry. Asking a
            # 14B model to reproduce unrelated locations/objects created avoidable omissions.
            registry_item = entity_registry_schema(int(DIRECTOR_STORY_SCENES))["items"]
            target_count = max(1, int(entity_registry_count))
            properties["entity_registry"] = {
                "type": "array", "minItems": target_count, "maxItems": target_count,
                "items": registry_item,
            }
            required.append("entity_registry")
        schema = {
            "type": "object", "properties": properties, "required": required,
            "additionalProperties": False,
        }
        return {"type": "json_schema", "json_schema": {"name": "story_scene_patch", "strict": True, "schema": schema}}

    @staticmethod
    def _lifecycle_map_needs_patch(data: dict, problems: list[str]) -> bool:
        if any("SETUP_PAYOFF_MAP" in str(item) for item in (problems or [])):
            return True
        problem_text = " ".join(map(str, problems or [])).casefold()
        registry, _ = normalize_entity_registry(data, int(DIRECTOR_STORY_SCENES))
        registry_by_surface = {}
        for record in registry:
            for surface in [record.get("canonical_name"), *(record.get("aliases") or [])]:
                key = normalize_surface(surface)
                if key:
                    registry_by_surface[key] = record
        terminal_states = {"dead", "deceased", "killed", "dies"}
        for member in data.get("cast") or []:
            if not isinstance(member, dict) or str(member.get("fate", "")).casefold() != "dies":
                continue
            surfaces = [str(x).strip() for x in [member.get("name"), *(member.get("aliases") or [])] if str(x or "").strip()]
            surfaces = [surface for surface in surfaces if surface]
            surface_keys = {normalize_surface(surface) for surface in surfaces}
            matched_records = [registry_by_surface.get(key) for key in surface_keys]
            if any(
                record and effective_entity_class(record) == "non_embodied_system"
                and str(record.get("embodiment", "")).casefold() == "non_embodied"
                and str(record.get("classification_status", "")).casefold() == "confirmed"
                for record in matched_records
            ):
                # A system's terminal system_status is not a character-death payoff.
                continue
            if not any(surface.casefold() in problem_text for surface in surfaces):
                continue
            try:
                death_scene = int(member.get("death_scene", 0) or 0)
            except (TypeError, ValueError):
                continue
            terminal_scenes = sorted({
                int(event.get("scene", 0) or 0)
                for event in (data.get("state_events") or [])
                if isinstance(event, dict)
                and str(event.get("kind", "")).casefold() == "character_fate"
                and normalize_surface(event.get("entity")) in surface_keys
                and re.sub(r"[^a-z]+", " ", str(event.get("to_state", "")).casefold()).strip() in terminal_states
            })
            # A cause-quote mismatch alone does not mean the map endpoint moved. A conflicting
            # candidate is accepted only when the scene EVENT itself explicitly names this
            # character (or alias) and depicts a terminal death action/state.
            explicit_terminal_scenes = []
            death_word = re.compile(r"\b(?:dies|died|dead|killed|kills|kill|perishes|perished)\b", re.I)
            for scene_number, scene in enumerate(data.get("scenes") or [], 1):
                event_text = str(scene.get("event", "") or "") if isinstance(scene, dict) else ""
                names_entity = any(
                    re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", event_text, re.I)
                    for surface in surfaces
                )
                if names_entity and death_word.search(event_text):
                    explicit_terminal_scenes.append(scene_number)
            candidate_scenes = sorted(set(explicit_terminal_scenes)) if explicit_terminal_scenes else terminal_scenes
            if len(candidate_scenes) != 1 or candidate_scenes[0] == death_scene:
                continue
            if any(
                int(pair.get("payoff_scene", 0) or 0) == death_scene
                and any(surface.casefold() in (str(pair.get("plant", "")) + " " + str(pair.get("payoff", ""))).casefold()
                        for surface in surfaces)
                for pair in (data.get("setup_payoff_map") or []) if isinstance(pair, dict)
            ):
                return True
        return False

    def _patch_scenes_once(
        self,
        mode: str,
        user_input: str,
        base_data: dict,
        problems: list[str],
        *,
        source_character_names: list[str] | None = None,
        scope: list[int] | None = None,
        validate: bool = True,
    ):
        """One small Architect call: rewrite only the scenes in ``scope`` (or every failing scene), then splice them in.

        With ``validate=False`` the spliced plan data is returned and the caller validates once at the end.

        Asking the model to re-emit the whole 12-scene plan made it return an identical copy (the findings were
        ignored), so nothing was ever repaired. Here it receives only the failing scenes, must return new text for
        exactly those scenes, and the application splices them in. Cast, plot fields and untouched scenes are
        never re-emitted, so they cannot drift, and entry state is re-derived from each previous exit.
        """
        import copy
        from planner.story_blueprint_schema import resolve_scenes

        call_name = "ai_story_architecture_patch" if mode == AI_STORY_MODE else "expand_story_architecture_patch"
        total = int(DIRECTOR_STORY_SCENES)
        data = copy.deepcopy(base_data)
        scenes = resolve_scenes(data)
        if len(scenes) != total:
            raise RuntimeError("Cannot patch Architect plan: it does not contain every scene.")
        affected = set(scope) if scope else set(self._patch_affected_scenes(problems, data))
        plot_fields = self._patch_affected_plot_fields(problems)
        # Qwen's confirmed entity registry is the semantic authority. Detect lifecycle conflicts
        # from the registry itself, not only from validator wording: a missing/renamed finding
        # string must never downgrade a system-vs-CAST conflict into a scene-only patch.
        normalized_registry, _ = normalize_entity_registry(data, total)
        raw_cast = [item for item in (data.get("cast") or []) if isinstance(item, dict)]
        raw_events = [item for item in (data.get("state_events") or []) if isinstance(item, dict)]
        non_embodied_targets: list[dict[str, object]] = []
        classification_conflict_targets: list[dict[str, object]] = []
        for registry_record in normalized_registry:
            surfaces = list(dict.fromkeys([
                str(registry_record.get("canonical_name", "") or "").strip(),
                *(str(value).strip() for value in (registry_record.get("aliases") or [])),
            ]))
            surface_keys = {normalize_surface(value) for value in surfaces if value}
            matching_cast = [
                member for member in raw_cast
                if normalize_surface(member.get("name")) in surface_keys
                or any(normalize_surface(alias) in surface_keys for alias in (member.get("aliases") or []))
            ]
            for member in matching_cast:
                for value in [member.get("name"), *(member.get("aliases") or [])]:
                    value = str(value or "").strip()
                    if value and normalize_surface(value) not in surface_keys:
                        surfaces.append(value)
                        surface_keys.add(normalize_surface(value))

            presence_scenes = [
                scene_number for scene_number, scene in enumerate(scenes, 1)
                if any(normalize_surface(value) in surface_keys
                       for value in [*(scene.get("on_screen_present") or []), *(scene.get("exit_present") or [])])
            ]
            lifecycle_event_scenes = sorted({
                int(event.get("scene", 0) or 0)
                for event in raw_events
                if str(event.get("kind", "")).casefold() in {
                    "character_fate", "character_location", "entity_state", "system_status",
                }
                and (normalize_surface(event.get("entity")) in surface_keys
                     or normalize_surface(event.get("actor")) in surface_keys)
                and str(event.get("scene", "")).strip().isdigit()
            })
            declared_death_scenes = sorted({
                int(member.get("death_scene") or 0) for member in matching_cast
                if str(member.get("death_scene", "0")).strip().isdigit() and int(member.get("death_scene") or 0) > 0
            })
            cast_keys = [normalize_surface(member.get("name")) for member in matching_cast]
            is_class_conflict = (
                str(registry_record.get("consistency_status", "")).casefold() == "needs_review"
                and bool(matching_cast or presence_scenes)
                and (
                    effective_entity_class(registry_record) == "non_embodied_system"
                )
            )
            is_confirmed_system = (
                effective_entity_class(registry_record) == "non_embodied_system"
                and str(registry_record.get("embodiment", "")).casefold() == "non_embodied"
                and str(registry_record.get("classification_status", "")).casefold() == "confirmed"
            )
            if not is_class_conflict and (not is_confirmed_system or not (matching_cast or presence_scenes or lifecycle_event_scenes)):
                continue

            target = {
                "canonical_name": str(registry_record.get("canonical_name", "")),
                "surfaces": [value for value in surfaces if value],
                "surface_keys": surface_keys,
                "presence_scenes": presence_scenes,
                "lifecycle_event_scenes": lifecycle_event_scenes,
                "cast_keys": cast_keys,
                "cast_kind": str(matching_cast[0].get("kind", "") or "") if matching_cast else "",
                "cast_fate": str(matching_cast[0].get("fate", "") or "") if matching_cast else "",
                "entity_class": str(registry_record.get("entity_class", "") or ""),
                "embodiment": str(registry_record.get("embodiment", "") or ""),
                "classification_status": str(registry_record.get("classification_status", "") or ""),
                "description": str(registry_record.get("description", "") or ""),
                "evidence": list(registry_record.get("evidence") or []),
                "old_scene": declared_death_scenes[0] if declared_death_scenes else 0,
            }
            if is_class_conflict:
                classification_conflict_targets.append(target)
            else:
                non_embodied_targets.append(target)
            affected.update(presence_scenes)
            affected.update(lifecycle_event_scenes)
            affected.update(declared_death_scenes)

        cleaned = []
        for item in problems:
            for part in re.split(r"\s+\|\s+", re.sub(r"\s+", " ", str(item or "")).strip()):
                if part and part not in cleaned:
                    cleaned.append(part[:260])

        # Exact duplicate EVENTs in scenes tied to a conflicted entity are safe to flag;
        # fuzzy similarity and inferred role/description vocabularies are deliberately avoided.
        duplicate_event_pairs: set[tuple[int, int]] = set()
        for target in classification_conflict_targets:
            related_scenes = sorted(set(target["presence_scenes"]) | set(target["lifecycle_event_scenes"]))
            for index, first_scene in enumerate(related_scenes):
                first_event = re.sub(r"\s+", " ", str(scenes[first_scene - 1].get("event", "") or "").strip().casefold())
                if len(first_event) < 40:
                    continue
                for second_scene in related_scenes[index + 1:]:
                    second_event = re.sub(r"\s+", " ", str(scenes[second_scene - 1].get("event", "") or "").strip().casefold())
                    if first_event == second_event:
                        pair = (first_scene, second_scene)
                        if pair not in duplicate_event_pairs:
                            duplicate_event_pairs.add(pair)
                            affected.update(pair)
                            finding = (
                                f"DUPLICATE_SCENE_EVENT: Scene {second_scene:02d} repeats the same event as Scene {first_scene:02d}; "
                                "keep the actual lifecycle transition once and make the other scene a distinct causal beat."
                            )
                            if finding not in cleaned:
                                cleaned.append(finding)

        lifecycle_targets = non_embodied_targets + classification_conflict_targets
        fate_markers = (
            "CAST appearance for", "CAST fate says", "ON_SCREEN_PRESENT includes",
            "physical appearances after their planned death",
            "death scene must be included", "CHARACTER_FATE_ALIGNMENT", "character_fate",
            "ENTITY_CLASS_CAST_CONFLICT", "ENTITY_CLASS_PRESENCE_CONFLICT",
            "ENTITY_CLASS_EMBODIMENT_CONFLICT", "non_embodied_system", "STATE_EVENT_CAUSE_ALIGNMENT",
        )
        # A registry-confirmed non-embodied system represented in CAST/presence is
        # intrinsically a cross-record lifecycle repair, even if the validator wording varies.
        include_character_state = bool(non_embodied_targets or classification_conflict_targets) or any(
            marker.casefold() in str(problem).casefold()
            for problem in problems for marker in fate_markers
        )
        include_entity_registry = bool(non_embodied_targets or classification_conflict_targets)
        # Only give full death-reconciliation instructions to characters named by an actual
        # death-alignment finding. A cause-quote-only finding needs the generic exact-quote
        # rule below, not a fresh rewrite of an already-correct death.
        death_alignment_markers = (
            "character_fate_alignment", "cast fate says", "death scene must be included",
            "physical appearances after their planned death", "dies here",
        )
        death_repair_surface_keys = {
            normalize_surface(member.get("name")) for member in raw_cast
            if str(member.get("fate", "")).casefold() == "dies"
            and any(
                any(marker in finding.casefold() for marker in death_alignment_markers)
                and normalize_surface(member.get("name")) in normalize_surface(finding)
                for finding in cleaned
            )
        }
        map_needs_patch = self._lifecycle_map_needs_patch(data, problems)
        if not affected and not plot_fields and not map_needs_patch:
            raise RuntimeError(
                "Cannot patch Architect plan: findings identify neither a scene nor a supported global field: "
                + "; ".join(str(problem) for problem in problems[:4])
            )

        affected = sorted(affected)
        dying: dict[int, list[str]] = {}
        confirmed_non_embodied_surface_keys = {
            key
            for target in lifecycle_targets
            if target["entity_class"] == "non_embodied_system"
            and target["embodiment"] == "non_embodied"
            and target["classification_status"] == "confirmed"
            for key in target["surface_keys"]
        }
        for member in raw_cast:
            name_key = normalize_surface(member.get("name"))
            if str(member.get("fate", "")).casefold() != "dies":
                continue
            if name_key in confirmed_non_embodied_surface_keys or (include_character_state and name_key not in death_repair_surface_keys):
                continue
            try:
                dying.setdefault(int(member.get("death_scene") or 0), []).append(str(member.get("name", "")))
            except (TypeError, ValueError):
                pass
        cast_names = ", ".join(str(m.get("name", "")) for m in (data.get("cast") or []) if isinstance(m, dict))

        def as_text(value: object) -> str:
            if isinstance(value, (list, tuple)):
                return ", ".join(str(v) for v in value)
            return str(value or "")

        def scene_notes(number: int) -> list[str]:
            notes = [
                f"  FIX: {item}" for item in cleaned
                if number in self._patch_problem_scenes(item) and "SETUP_PAYOFF_MAP" not in item
            ]
            if any("has no NEXT_CAUSE handoff" in item for item in notes):
                try:
                    nxt = (data.get("scenes") or [])[number]
                    following = as_text(nxt.get("purpose")) or as_text(nxt.get("event"))
                except (IndexError, TypeError, AttributeError):
                    following = ""
                notes.append(
                    "  FIX HOW: next_cause must be a full sentence (never 'none', 'resolved' or 'n/a' for this scene) stating "
                    "the concrete result of this scene that the next scene starts from"
                    + (f"; the next scene is about: {following}" if following else "") + "."
                )
            return notes

        allowed_by_scene: dict[int, set[str]] = {}
        for item in cleaned:
            low = item.casefold()
            for number in sorted(self._patch_problem_scenes(item)):
                bucket = allowed_by_scene.setdefault(number, set())
                if "repeats the preceding" in low:
                    bucket |= {"purpose", "event"}
                if re.search(r"next_cause|handoff", low):
                    bucket |= {"event", "next_cause"}
                if re.search(r"cast fate|dies here|presence|exit_present|on_screen_present|physical appearances|character_fate_alignment", low):
                    bucket |= {"purpose", "event", "exit_present", "on_screen_present"}
                if "state_event_cause_alignment" in low:
                    bucket.add("event")
                if "setup_payoff_map" in low:
                    bucket.add("event")
                if "duplicate_scene_event" in low:
                    bucket |= {"purpose", "event", "next_cause"}
        for pair in data.get("setup_payoff_map") or []:
            if map_needs_patch and isinstance(pair, dict):
                for key in ("plant_scene", "payoff_scene"):
                    try:
                        allowed_by_scene.setdefault(int(pair.get(key)), set()).add("event")
                    except (TypeError, ValueError):
                        pass
        for number in affected:
            if not allowed_by_scene.get(number):
                allowed_by_scene[number] = {"event", "next_cause"}
        for target in lifecycle_targets:
            for number in target["presence_scenes"]:
                allowed_by_scene.setdefault(int(number), set()).update({"on_screen_present", "exit_present"})

        blocks = []
        for number in affected:
            scene = scenes[number - 1]
            entry_present = list(scene.get("entry_present") or [])
            lines = [
                f"SCENE {number:02d} (currently starts in: {as_text(scene.get('entry_location'))}; "
                f"present at start: {as_text(entry_present)})",
                f"  purpose: {as_text(scene.get('purpose'))}",
                f"  event: {as_text(scene.get('event'))}",
                f"  exit_location: {as_text(scene.get('exit_location'))}",
                f"  on_screen_present: {as_text(scene.get('on_screen_present'))}",
                f"  exit_present: {as_text(scene.get('exit_present'))}",
                f"  next_cause: {as_text(scene.get('next_cause'))}",
            ]
            if dying.get(number):
                if include_character_state:
                    lines.append(
                        f"  CURRENT CAST DECLARATION (may be wrong): {', '.join(dying[number])} are declared dead here. "
                        "Reconcile this against the full scene timeline, CAST and character_fate ledger."
                    )
                else:
                    lines.append(
                        f"  DEATH SCENE: {', '.join(dying[number])} die(s) here. The event must show the death and "
                        "exit_present must NOT list them."
                    )
            lines.extend(scene_notes(number))
            lines.append(
                "  ALLOWED TO CHANGE: " + ", ".join(sorted(allowed_by_scene.get(number, {"event"})))
                + " (copy every other field exactly; unlisted fields are ignored)"
            )
            blocks.append("\n".join(lines))
        map_text = " | ".join(
            f"PLANT S{int(x.get('plant_scene', 0)):02d}: {x.get('plant')}; PAYOFF S{int(x.get('payoff_scene', 0)):02d}: {x.get('payoff')}"
            for x in (data.get("setup_payoff_map") or []) if isinstance(x, dict)
        )
        state_events_text = "\n".join(
            f"  S{int(event.get('scene', 0)):02d} {event.get('kind')}: entity={event.get('entity')}; "
            f"actor={event.get('actor')}; from={event.get('from_state')}; to={event.get('to_state')}; cause={event.get('cause')}"
            for event in (data.get("state_events") or []) if isinstance(event, dict)
        ) or "  none"
        lifecycle_registry_keys = {normalize_surface(target["canonical_name"]) for target in lifecycle_targets}
        entity_registry_text = "\n".join(
            f"  {item.get('canonical_name')}: class={item.get('entity_class')}; embodiment={item.get('embodiment')}; "
            f"status={item.get('classification_status')}; aliases={', '.join(item.get('aliases') or [])}; "
            f"description={item.get('description')}; evidence={item.get('evidence') or []}"
            for item in (data.get("entity_registry") or [])
            if isinstance(item, dict) and normalize_surface(item.get("canonical_name")) in lifecycle_registry_keys
        ) or "  none"
        untouched_registry_names = [
            str(item.get("canonical_name", "")) for item in (data.get("entity_registry") or [])
            if isinstance(item, dict) and normalize_surface(item.get("canonical_name")) not in lifecycle_registry_keys
        ]
        timeline_text = "\n".join(
            f"  S{number:02d}: EVENT={as_text(scene.get('event'))}; "
            f"ON_SCREEN={as_text(scene.get('on_screen_present'))}; EXIT={as_text(scene.get('exit_present'))}"
            for number, scene in enumerate(scenes, 1)
        )
        system_targets = [
            target for target in lifecycle_targets
            if target["entity_class"] == "non_embodied_system" and target["embodiment"] == "non_embodied"
        ]
        system_entity_rules = ""
        if system_targets:
            target_lines = [
                f"- {target['canonical_name']} | registry={target['entity_class']}/{target['embodiment']}/{target['classification_status']} | "
                f"CAST kind={target['cast_kind'] or 'none'} fate={target['cast_fate'] or 'none'} | "
                f"presence scenes={target['presence_scenes']} | ledger scenes={target['lifecycle_event_scenes']} | "
                f"description={target['description']} | evidence={target['evidence']}"
                for target in system_targets
            ]
            system_entity_rules = (
                "ENTITY CLASS/LIFECYCLE RECONCILIATION (resolve each from the full story evidence):\n"
                + "\n".join(target_lines) + "\n"
                "`consistency_status=needs_review` means registry/CAST/presence disagree; it does not itself invalidate a confirmed class. "
                "Do not infer a physical body from a CAST kind label. If a target is only a remote voice, warning, alarm, screen or "
                "automated system with no physical body/avatar in the scenes, classify it as non_embodied_system: remove its CAST and "
                "physical-presence entries, preserve its speech/actions in EVENT, and use system_status rather than character_fate. "
                "If an explicit physical body/avatar acts on screen, classify it physical_character/embodied and align registry, CAST, "
                "presence and fate. Do not invent a body or new event. For a terminal system failure, add exactly one system_status "
                "event at the actual failure scene; each cause is an exact contiguous quote from that scene EVENT. If CAST/presence "
                "is removed, refresh target evidence only with exact quotes from source fields that remain. Keep unrelated records/events. "
                "Change setup_payoff_map only when it is explicitly included in the requested response; otherwise preserve it.\n"
            )
        duplicate_event_rules = ""
        if duplicate_event_pairs:
            duplicate_event_rules = (
                "DUPLICATE EVENTS: " + "; ".join(f"Scenes {a:02d}/{b:02d}" for a, b in sorted(duplicate_event_pairs))
                + ". Keep the actual lifecycle transition in one scene, rewrite the other as a distinct causal beat, and place its ledger event and map payoff at the actual transition.\n"
            )
        physical_death_targets = []
        for member in (data.get("cast") or []):
            if not isinstance(member, dict) or str(member.get("fate", "")).casefold() != "dies":
                continue
            name = str(member.get("name", "") or "").strip()
            name_key = normalize_surface(name)
            # Remote systems are handled by system_entity_rules. Characters without a
            # death-alignment finding need only the general lifecycle-cause rule.
            if name_key in confirmed_non_embodied_surface_keys or name_key not in death_repair_surface_keys:
                continue
            surfaces = {normalize_surface(value) for value in [name, *(member.get("aliases") or [])] if normalize_surface(value)}
            related = [
                event for event in raw_events
                if str(event.get("kind", "")).casefold() == "character_fate"
                and normalize_surface(event.get("entity")) in surfaces
            ]
            try:
                death_scene = int(member.get("death_scene", 0) or 0)
            except (TypeError, ValueError):
                death_scene = 0
            target_scene = scenes[death_scene - 1] if 1 <= death_scene <= total else {}
            related_text = "; ".join(
                f"S{int(event.get('scene', 0) or 0):02d} {event.get('from_state')}->{event.get('to_state')} cause={event.get('cause')}"
                for event in related
            ) or "no character_fate record"
            physical_death_targets.append(
                f"- {name}: CAST currently declares death in S{death_scene:02d}; existing character_fate={related_text}; "
                f"S{death_scene:02d} EVENT={as_text(target_scene.get('event'))}. "
                "Treat the CAST death scene as the intended terminal scene unless the actual EVENT sequence clearly proves otherwise. "
                "A non-terminal 'dying' state in an earlier scene is not the death. Put exactly one terminal dead/deceased/killed character_fate event "
                "in the actual death scene, make that scene EVENT explicitly establish the death, quote its exact contiguous wording in cause, "
                "include the character in ON_SCREEN_PRESENT during the death scene, and remove them from EXIT_PRESENT and all later physical presence."
            )
        physical_death_context = (
            "PHYSICAL CHARACTER DEATH RECONCILIATION (do not shift death to match a stale ledger index):\n"
            + "\n".join(physical_death_targets) + "\n"
            if physical_death_targets else ""
        )
        fate_repair_rules = (
            "(4) This is a cross-record lifecycle repair. Reconcile the full scene timeline, ENTITY_REGISTRY, CAST, "
            "character_fate/system_status/entity_state events and on_screen_present/exit_present. Every character_fate/system_status "
            "state_events.cause must be an exact contiguous substring of the EVENT for that same scene and explicitly express the "
            "from_state-to_state change; never cite another scene, use a generic mention or paraphrase the cause. If a lifecycle event "
            "has no supporting EVENT in its assigned scene, relocate it only when another affected scene explicitly realizes that same "
            "transition; otherwise remove the unsupported stale ledger item rather than inventing a scene beat. "
            "For a confirmed physical_character with embodiment=embodied, determine the actual death scene from the scene EVENT sequence, "
            "set CAST.death_scene and exactly one terminal character_fate event to that same scene, show the character in "
            "on_screen_present for that scene and remove them from exit_present and all later physical-presence snapshots. "
            "For a confirmed non_embodied_system with embodiment=non_embodied, apply the ENTITY CLASS/LIFECYCLE RECONCILIATION rules "
            "instead; its terminal transition is system_status, never character_fate. Do not change setup_payoff_map unless a separate "
            "SETUP_PAYOFF_MAP finding exists or an existing character-death payoff names this target and points at its current "
            "declared CAST death scene; in that case move only that payoff_scene to the corrected death scene. Keep unrelated map pairs unchanged. "
            "Keep all unrelated registry records, cast members, map plants and state events unchanged. The returned cast and state_events "
            "are complete replacement arrays; setup_payoff_map is returned only when explicitly requested. "
            + ("The returned entity_registry contains ONLY the targeted records listed in the prompt; the application merges them into the original registry and preserves every unlisted record byte-for-byte. "
               if include_entity_registry else "Keep entity_registry locked and unchanged. ")
            + duplicate_event_rules
            if include_character_state else ""
        )
        system_prompt = (
            f"You are the Story Architect repairing a rejected {total}-scene short-film plan. Return only the requested "
            "scene patches and/or global plot-field patches. "
            + (("CAST, state_events and entity_registry are included for this cross-record entity/lifecycle repair; setup_payoff_map is included only when a map finding exists. All unrelated records must remain unchanged.\n") if include_entity_registry else
               ("CAST and state_events are included for this cross-record character-fate repair; setup_payoff_map is included only when a map finding exists. All unrelated records must remain unchanged.\n") if include_character_state else
               "The application preserves the original CAST and every unrequested scene/field unchanged.\n")
            + "For each requested scene, correct every named finding, changing only the fields listed under ALLOWED TO CHANGE. "
            "Returning a failing field unchanged is a failure. "
            + ("CAST fate may change only to agree with the actual scene EVENT and terminal fate ledger. " if include_character_state else
               "CAST fate is authoritative and immutable. ")
            + "Keep the same characters, premise and story direction; keep each event 25-45 words.\n"
            + "RULES: (1) a classification conflict must be resolved consistently from the supplied registry evidence and full scene timeline; do not infer a physical body from a CAST kind label or a voice-only mention. "
            "(2) next_cause is a concrete result "
            "that forces the next scene (only scene 12 may be 'none'). (3) When a map correction is requested, return the "
            "complete corrected non-empty `setup_payoff_map` (plant scene before payoff scene, plain wording, no scene references "
            "such as (S03) inside the text); otherwise omit that key entirely. " + system_entity_rules + fate_repair_rules + "\n"
            + "If no scenes are requested, return scenes as []. Do not use semicolons or pipe characters inside values. JSON only."
        )
        field_lines = [f"{key}: {as_text(data.get(key))}" for key in plot_fields]
        user_prompt = (
            "PREMISE: " + self._compact_story_context(user_input, 600) + "\n"
            + (f"CAST (canonical names only): {cast_names}\n" if not include_character_state else "")
            + ("CAST RECORDS (full current records; reconcile only the affected identity/classification/fate fields):\n"
               + json.dumps(data.get("cast") or [], ensure_ascii=False) + "\n" if include_character_state else "")
            + f"STORY ENGINE: {as_text(data.get('story_engine'))}\n"
            + f"CLIMAX CHOICE: {as_text(data.get('climax_choice'))}\n"
            + f"SETUP_PAYOFF_MAP: {map_text}\n\n"
            + ("ENTITY_REGISTRY TARGET RECORDS ONLY (return exactly these records, no others; do not infer from names):\n" + entity_registry_text + "\n"
               + "UNTOUCHED ENTITY REGISTRY CANONICAL NAMES (do NOT return or rewrite): " + ", ".join(untouched_registry_names) + "\n\n"
               if include_entity_registry else ("ENTITY_REGISTRY (Qwen-authored classifications; do not infer from names):\n" + entity_registry_text + "\n\n" if include_character_state else ""))
            + physical_death_context
            + ("STATE_EVENTS (full current ledger):\n" + state_events_text
               + "\n\nFULL SCENE TIMELINE (context for deciding actual fate scene):\n"
               + timeline_text + "\n\n" if include_character_state else "")
            + "VALIDATION FINDINGS TO FIX:\n- " + "\n- ".join(cleaned) + "\n\n"
            + "GLOBAL PLOT FIELDS TO REWRITE (return only these exact keys):\n"
            + ("\n".join(field_lines) if field_lines else "none") + "\n\n"
            + "SCENES TO REWRITE (return exactly these scene numbers, in order: "
            + (", ".join(str(n) for n in affected) if affected else "none") + "): \n\n"
            + "\n\n".join(blocks)
        )
        try:
            prompt_tokens, _ = self._available_output_tokens(
                system_prompt,
                user_prompt,
                minimum_completion=400,
                enable_thinking=True,
            )
            room = int(DIRECTOR_N_CTX) - prompt_tokens - 128
        except RuntimeError as exc:
            reason = f"{call_name} scene-patch exact token preflight failed: {exc}"
            self._last_story_quality_errors = [reason]
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_budget", reason=reason)
            raise RuntimeError(reason) from exc
        # Each patched scene returns event + location/presence snapshots + handoff.
        # Reserve proportionally so a 10-12-scene repair is not sent with a 1,200-token reply budget.
        # This completion budget includes reasoning tokens. Reserve the configured bounded
        # patch thinking allowance first, then enough visible JSON for each requested scene,
        # selected global field, and optional replacement map.
        patch_thinking_reserve = int(DIRECTOR_STORY_PLAN_THINKING_BUDGET)
        required_completion = min(
            int(DIRECTOR_STORY_PLAN_MAX_TOKENS),
            max(
                1200,
                patch_thinking_reserve
                + 250 * len(affected)
                + 250 * len(plot_fields)
                + (450 if map_needs_patch else 0)
                + (850 if include_character_state else 0),
            ),
        )
        print(
            f"[QWEN] story_architecture scene_patch scenes={affected} context={int(DIRECTOR_N_CTX)} "
            f"prompt_tokens={prompt_tokens} completion_room={room} required_completion={required_completion} "
            f"thinking_reserve={patch_thinking_reserve}",
            flush=True,
        )
        patch_thinking = True
        if room < required_completion:
            # The single repair must still go out: drop the reasoning reserve and answer directly.
            required_direct = min(int(DIRECTOR_STORY_PLAN_MAX_TOKENS), max(900, required_completion - patch_thinking_reserve))
            if room >= required_direct:
                patch_thinking = False
                print(
                    f"[QWEN] story_architecture scene_patch thinking=off (room {room} < {required_completion}); "
                    f"direct JSON needs about {required_direct}",
                    flush=True,
                )
        if patch_thinking and room < required_completion:
            reason = (
                f"{call_name} scene-patch prompt is {prompt_tokens} exact chat-template tokens and leaves only "
                f"{room} completion tokens; {len(affected)} affected scenes require a conservative "
                f"{required_completion}-token patch budget. Refusing a predictably truncated repair."
            )
            self._last_story_quality_errors = [reason]
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_budget", reason=reason)
            raise RuntimeError(reason)

        self._architect_patch_calls = int(getattr(self, "_architect_patch_calls", 0) or 0) + 1
        self._emit_progress(
            "Architect",
            f"patch {self._architect_patch_calls}/{self._PATCH_MAX_CALLS} · scenes {','.join(f'{n:02d}' for n in affected) or 'map'}",
        )
        raw = self._chat_text(
            system_prompt,
            user_prompt,
            minimum_completion=400,
            temperature=float(DIRECTOR_STORY_THINKING_TEMPERATURE),
            top_p=float(DIRECTOR_STORY_THINKING_TOP_P),
            call_name=call_name,
            max_completion=min(int(DIRECTOR_STORY_PLAN_MAX_TOKENS), int(DIRECTOR_STORY_MAX_TOKENS)),
            disable_thinking=not patch_thinking,
            seed=self._stage_seed(mode, "architect_patch_scene"),
            creative=False,
            thinking_token_budget=int(DIRECTOR_STORY_PLAN_THINKING_BUDGET),
            response_format=self._patch_response_format(
                affected, plot_fields, include_setup_payoff_map=map_needs_patch,
                include_character_state=include_character_state,
                include_entity_registry=include_entity_registry,
                entity_registry_count=len(lifecycle_targets),
                extra_scenes=2 if map_needs_patch else 0,
            ),
        )
        try:
            patch = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError as exc:
            raise RuntimeError(f"Scene patch returned malformed JSON ({exc}).") from exc
        changed_systems: list[dict[str, object]] = []
        changed_deaths: list[dict[str, object]] = []
        target_surface_keys = {
            key for target in lifecycle_targets
            for key in target["surface_keys"]
        }
        cause_alignment_scenes = {
            number for problem in problems
            if "STATE_EVENT_CAUSE_ALIGNMENT" in str(problem)
            for number in self._patch_problem_scenes(str(problem))
        }
        target_surface_keys.update(
            normalize_surface(event.get("entity"))
            for event in raw_events
            if int(event.get("scene", 0) or 0) in cause_alignment_scenes
            and str(event.get("kind", "")).casefold() in {"character_fate", "system_status"}
            and normalize_surface(event.get("entity"))
        )
        if include_character_state:
            new_cast = (patch or {}).get("cast")
            new_state_events = (patch or {}).get("state_events")
            entity_registry_patch = (patch or {}).get("entity_registry") if include_entity_registry else None
            if not isinstance(new_cast, list) or not isinstance(new_state_events, list):
                raise RuntimeError("Lifecycle repair must return complete cast and state_events arrays.")
            if include_entity_registry and not isinstance(entity_registry_patch, list):
                raise RuntimeError("System lifecycle repair must return the targeted entity_registry patch array.")
            old_registry_raw = [item for item in (data.get("entity_registry") or []) if isinstance(item, dict)]
            old_registry_by_name = {normalize_surface(item.get("canonical_name")): item for item in old_registry_raw}
            if len(old_registry_by_name) != len(old_registry_raw):
                raise RuntimeError("Original entity_registry contains duplicate canonical identities; refusing lifecycle patch.")
            target_registry_keys = {normalize_surface(target["canonical_name"]) for target in lifecycle_targets}
            if include_entity_registry:
                patch_records = [item for item in entity_registry_patch if isinstance(item, dict)]
                patch_by_name = {normalize_surface(item.get("canonical_name")): item for item in patch_records}
                if len(patch_by_name) != len(patch_records) or set(patch_by_name) != target_registry_keys:
                    raise RuntimeError(
                        "Lifecycle repair entity_registry patch must contain each targeted canonical record exactly once; "
                        f"expected={sorted(target_registry_keys)}, returned={sorted(patch_by_name)}."
                    )
                # Merge only targeted records. Every unrelated location/object/person record is
                # preserved from the original input without asking Qwen to reproduce it.
                new_entity_registry = [
                    copy.deepcopy(patch_by_name[key]) if key in target_registry_keys else copy.deepcopy(item)
                    for item in old_registry_raw
                    for key in [normalize_surface(item.get("canonical_name"))]
                ]
            else:
                new_entity_registry = copy.deepcopy(data.get("entity_registry") or [])
            new_registry_raw = [item for item in new_entity_registry if isinstance(item, dict)]
            new_registry_by_name = {normalize_surface(item.get("canonical_name")): item for item in new_registry_raw}
            conflict_registry_keys = {
                normalize_surface(target["canonical_name"]) for target in classification_conflict_targets
            }
            for key, old_record in old_registry_by_name.items():
                new_record = new_registry_by_name[key]
                if old_record.get("canonical_name") != new_record.get("canonical_name"):
                    raise RuntimeError("Lifecycle repair changed a canonical entity name; identity renaming is not allowed in this repair.")
                if key not in target_registry_keys:
                    # Untargeted records were merged directly from the original; they are immutable.
                    if new_record != old_record:
                        raise RuntimeError("Lifecycle repair unexpectedly modified an untouched entity_registry record.")
                    continue
                if old_record.get("aliases", []) != new_record.get("aliases", []):
                    raise RuntimeError(
                        f"Lifecycle repair changed aliases for {old_record.get('canonical_name')!r}; identity edits are outside this repair."
                    )
                allowed_registry_fields = {
                    "canonical_name", "aliases", "entity_class", "semantic_type", "embodiment",
                    "classification_status", "description", "evidence",
                }
                if set(new_record) - allowed_registry_fields:
                    raise RuntimeError("Lifecycle repair added unsupported entity_registry fields.")
                if key in conflict_registry_keys:
                    # Aliases/description carry identity and remain locked. semantic_type is
                    # classification metadata and may be corrected when it contradicts the
                    # Qwen-confirmed entity_class/embodiment pair (as in "embodied agent" vs
                    # non_embodied_system).
                    for locked_field in ("aliases", "description"):
                        if old_record.get(locked_field, []) != new_record.get(locked_field, []):
                            raise RuntimeError(
                                f"Lifecycle repair changed locked entity_registry field {locked_field!r} for {old_record.get('canonical_name')!r}."
                            )
                    entity_class = str(new_record.get("entity_class", "unresolved") or "unresolved").casefold()
                    embodiment = str(new_record.get("embodiment", "uncertain") or "uncertain").casefold()
                    status = str(new_record.get("classification_status", "uncertain") or "uncertain").casefold()
                    valid = (
                        (entity_class, embodiment, status) in {
                            ("physical_character", "embodied", "confirmed"),
                            ("non_embodied_system", "non_embodied", "confirmed"),
                        }
                    )
                    if not valid:
                        raise RuntimeError(
                            f"Classification conflict for {old_record.get('canonical_name')!r} was not resolved to a consistent class/embodiment/status."
                        )
                else:
                    for semantic_key in ("entity_class", "semantic_type", "embodiment", "classification_status"):
                        if old_record.get(semantic_key) != new_record.get(semantic_key):
                            raise RuntimeError(
                                f"Lifecycle repair changed Qwen-confirmed {semantic_key} for {old_record.get('canonical_name')!r}."
                            )

            registry_candidate = dict(data)
            registry_candidate["entity_registry"] = new_entity_registry
            normalized_new_registry, _ = normalize_entity_registry(registry_candidate, total)
            new_registry_by_name = {
                normalize_surface(item.get("canonical_name")): item for item in normalized_new_registry
            }

            old_cast = [item for item in (data.get("cast") or []) if isinstance(item, dict)]
            new_cast = [item for item in new_cast if isinstance(item, dict)]
            old_cast_by_name = {normalize_surface(item.get("name")): item for item in old_cast}
            new_cast_by_name = {normalize_surface(item.get("name")): item for item in new_cast}
            if len(new_cast_by_name) != len(new_cast):
                raise RuntimeError("Lifecycle repair returned duplicate canonical CAST identities.")
            if set(new_cast_by_name) - set(old_cast_by_name):
                raise RuntimeError("Lifecycle repair added a new CAST identity; additions are not allowed in a fate repair.")

            removable_system_cast: set[str] = set()
            for target in lifecycle_targets:
                key = normalize_surface(target["canonical_name"])
                record = new_registry_by_name.get(key)
                if not record:
                    raise RuntimeError(f"Lifecycle repair omitted targeted entity_registry record {target['canonical_name']!r}.")
                cls = effective_entity_class(record)
                embodiment = str(record.get("embodiment", "")).casefold()
                status = str(record.get("classification_status", "")).casefold()
                if cls == "non_embodied_system" and embodiment == "non_embodied" and status == "confirmed":
                    # Remove only existing CAST records that resolve through this entity's
                    # canonical name or aliases; CAST may legitimately use an alias.
                    removable_system_cast.update(target.get("cast_keys", []))
            expected_cast_names = set(old_cast_by_name) - removable_system_cast
            returned_non_system_cast = set(new_cast_by_name) - removable_system_cast
            if returned_non_system_cast != expected_cast_names:
                missing = sorted(expected_cast_names - returned_non_system_cast)
                extra = sorted(returned_non_system_cast - expected_cast_names)
                raise RuntimeError(
                    f"Lifecycle repair CAST membership disagrees with Qwen's confirmed entity classes; "
                    f"missing={missing}, unexpected={extra}. Only confirmed non-embodied systems may leave physical CAST."
                )
            # The model may echo a confirmed remote system in CAST despite explicit instructions.
            # Its class is already Qwen-confirmed in the source registry, so omit it deterministically.
            new_cast = [item for item in new_cast if normalize_surface(item.get("name")) not in removable_system_cast]
            new_cast_by_name = {normalize_surface(item.get("name")): item for item in new_cast}

            for canonical_key, revised in new_cast_by_name.items():
                original = old_cast_by_name[canonical_key]
                target_match = canonical_key in target_registry_keys
                locked_keys = ("role", "wants", "pressure", "voice", "aliases")
                for locked_key in locked_keys:
                    if revised.get(locked_key) != original.get(locked_key):
                        raise RuntimeError(
                            f"Fate repair changed locked CAST field {locked_key!r} for {original.get('name')!r}."
                        )
                if not target_match and revised.get("kind") != original.get("kind"):
                    raise RuntimeError(f"Lifecycle repair changed CAST kind for unrelated character {original.get('name')!r}.")
                old_dies = str(original.get("fate", "")).casefold() == "dies"
                new_dies = str(revised.get("fate", "")).casefold() == "dies"
                try:
                    old_death_scene = int(original.get("death_scene") or 0)
                    new_death_scene = int(revised.get("death_scene") or 0)
                except (TypeError, ValueError):
                    old_death_scene = new_death_scene = 0
                if old_dies and new_dies and old_death_scene != new_death_scene:
                    changed_deaths.append({
                        "surfaces": [
                            str(value).strip()
                            for value in (original.get("name"), *(original.get("aliases") or []))
                            if str(value or "").strip()
                        ],
                        "new_scene": new_death_scene,
                    })

            old_events = [item for item in (data.get("state_events") or []) if isinstance(item, dict)]
            new_events = [item for item in new_state_events if isinstance(item, dict)]
            if len(new_events) != len(new_state_events):
                raise RuntimeError("Lifecycle repair returned a malformed state_events record.")

            mutable_surfaces = set(target_surface_keys)
            for change in changed_deaths:
                mutable_surfaces.update(normalize_surface(value) for value in change["surfaces"] if normalize_surface(value))
            def is_mutable_entity_event(event: dict) -> bool:
                return normalize_surface(event.get("entity")) in mutable_surfaces
            def event_fingerprint(event: dict) -> str:
                return json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            old_unrelated_events = sorted(event_fingerprint(item) for item in old_events if not is_mutable_entity_event(item))
            new_unrelated_events = sorted(event_fingerprint(item) for item in new_events if not is_mutable_entity_event(item))
            if old_unrelated_events != new_unrelated_events:
                raise RuntimeError("Fate repair modified unrelated state_events item(s); unrelated ledger entries must remain exact.")

            shutdown_states = {"offline", "inactive", "disabled", "deactivated", "shutdown", "shut down"}
            terminal_states = shutdown_states | {
                "destroyed", "terminated", "non functional", "nonfunctional", "failed",
                "failed permanently", "non operational", "nonoperational", "unresponsive", "collapsed",
            }
            for target in lifecycle_targets:
                key = normalize_surface(target["canonical_name"])
                record = new_registry_by_name[key]
                cls = effective_entity_class(record)
                embodiment = str(record.get("embodiment", "")).casefold()
                status = str(record.get("classification_status", "")).casefold()
                target_events = [item for item in new_events if normalize_surface(item.get("entity")) in target["surface_keys"]]
                if cls == "non_embodied_system" and embodiment == "non_embodied" and status == "confirmed":
                    wrong_kinds = [item for item in target_events if str(item.get("kind", "")).casefold() in {"character_fate", "character_location"}]
                    if wrong_kinds:
                        raise RuntimeError(
                            f"Confirmed non-embodied system {target['canonical_name']!r} must use system_status, not character_fate/character_location."
                        )
                    system_events = [item for item in target_events if str(item.get("kind", "")).casefold() == "system_status"]
                    terminal_events = [
                        item for item in system_events
                        if re.sub(r"[\W_]+", " ", str(item.get("to_state", "")).casefold()).strip() in terminal_states
                    ]
                    originally_declared_dead = any(
                        str(old_cast_by_name[cast_key].get("fate", "")).casefold() == "dies"
                        for cast_key in target.get("cast_keys", []) if cast_key in old_cast_by_name
                    )
                    if originally_declared_dead and len(terminal_events) != 1:
                        raise RuntimeError(
                            f"Non-embodied system {target['canonical_name']!r} must have exactly one terminal system_status event; "
                            f"found {len(terminal_events)}."
                        )
                    if terminal_events:
                        event_scene = int(terminal_events[0].get("scene", 0) or 0)
                        if not (1 <= event_scene <= total):
                            raise RuntimeError(f"Terminal system_status scene is invalid for {target['canonical_name']!r}.")
                        changed_systems.append({
                            "surfaces": list(target["surfaces"]),
                            "new_scene": event_scene,
                        })
                elif cls == "physical_character" and embodiment == "embodied" and status == "confirmed":
                    # Keep an embodied agent in CAST; the normal character-fate contract checks
                    # its final fate. A system_status may still describe a non-fatal shutdown.
                    if target in classification_conflict_targets:
                        terminal_system_events = [
                            item for item in target_events
                            if str(item.get("kind", "")).casefold() == "system_status"
                            and re.sub(r"[\W_]+", " ", str(item.get("to_state", "")).casefold()).strip()
                                in shutdown_states
                        ]
                        if target.get("canonical_name") and any(
                            normalize_surface(event.get("entity")) in target["surface_keys"]
                            and str(event.get("kind", "")).casefold() == "system_status"
                            for event in old_events
                        ) and len(terminal_system_events) != 1:
                            raise RuntimeError(
                                f"Embodied entity {target['canonical_name']!r} must retain exactly one terminal system_status event."
                            )
                        if len(terminal_system_events) > 1:
                            raise RuntimeError(
                                f"Embodied entity {target['canonical_name']!r} has multiple terminal system_status events."
                            )
                        if terminal_system_events:
                            event_scene = int(terminal_system_events[0].get("scene", 0) or 0)
                            if not (1 <= event_scene <= total):
                                raise RuntimeError(f"Terminal system_status scene is invalid for {target['canonical_name']!r}.")
                            changed_systems.append({
                                "surfaces": list(target["surfaces"]),
                                "new_scene": event_scene,
                            })
                else:
                    # An ambiguous classification is never resolved by Python. Keep the record and
                    # the original state attribution; semantic review can adjudicate it later.
                    if key in old_cast_by_name and key not in new_cast_by_name:
                        raise RuntimeError(
                            f"Uncertain entity {target['canonical_name']!r} cannot be removed from CAST without a confirmed Qwen non-physical classification."
                        )

            data["cast"] = new_cast
            data["state_events"] = new_events
            data["entity_registry"] = new_entity_registry
        patched = {int(item.get("scene", 0)): item for item in (patch or {}).get("scenes", []) if isinstance(item, dict)}
        new_map = [x for x in (patch or {}).get("setup_payoff_map", []) if isinstance(x, dict)]
        missing_scenes = sorted(set(affected) - set(patched))
        extra_returned = sorted(set(patched) - set(affected))
        if missing_scenes and not (set(affected) & set(patched)):
            raise RuntimeError(f"Scene patch covered scenes {sorted(patched)}; expected {affected}.")
        if missing_scenes:
            # The model skipped some requested scenes. They stay exactly as planned and the single final validation
            # judges the plan; a partial repair is not thrown away.
            print(f"[QWEN] story_architecture scene_patch warning=scenes_not_returned scenes={missing_scenes}", flush=True)
        map_scene_numbers: set[int] = set()
        for item in new_map:
            for key in ("plant_scene", "payoff_scene"):
                try:
                    map_scene_numbers.add(int(item.get(key)))
                except (TypeError, ValueError):
                    pass
        # An extra scene is legitimate only when the corrected map now names it (a relocated plant/payoff).
        if extra_returned and not (map_needs_patch and set(extra_returned) <= map_scene_numbers):
            dropped = [n for n in extra_returned if not (map_needs_patch and n in map_scene_numbers)]
            print(f"[QWEN] story_architecture scene_patch warning=unrequested_scenes_ignored scenes={dropped}", flush=True)
            for n in dropped:
                patched.pop(n, None)
            extra_returned = [n for n in extra_returned if n not in dropped]
        returned_fields = (patch or {}).get("plot_fields") or {}
        if set(returned_fields) != set(plot_fields):
            raise RuntimeError(f"Global field patch covered {sorted(returned_fields)}; expected {sorted(plot_fields)}.")
        unchanged = []
        changed_fields_by_scene = {}
        for n in affected:
            if n not in patched:
                continue
            allowed = allowed_by_scene.get(n) or {"event"}
            changed_fields = [
                key for key in allowed
                if str(patched[n].get(key, "") or "").strip() != str(scenes[n - 1].get(key, "") or "").strip()
            ]
            changed_fields_by_scene[str(n)] = changed_fields
            if not changed_fields:
                unchanged.append(n)
        for first_scene, second_scene in sorted(duplicate_event_pairs):
            first_event = re.sub(r"\s+", " ", str((patched.get(first_scene) or scenes[first_scene - 1]).get("event", "") or "").strip().casefold())
            second_event = re.sub(r"\s+", " ", str((patched.get(second_scene) or scenes[second_scene - 1]).get("event", "") or "").strip().casefold())
            if first_event == second_event:
                raise RuntimeError(
                    f"Architect patch left duplicate scene events in Scenes {first_scene:02d}/{second_scene:02d}; the lifecycle transition must occur once."
                )
        self._last_patch_result = {
            "requested_scenes": list(affected),
            "returned_scenes": sorted(patched),
            "missing_scenes": missing_scenes,
            "unchanged_scenes": unchanged,
            "changed_fields_by_scene": changed_fields_by_scene,
            "map_requested": bool(map_needs_patch),
            "map_returned": bool(new_map),
        }
        if unchanged:
            print(f"[QWEN] story_architecture scene_patch warning=unchanged_scenes scenes={unchanged}", flush=True)
        if extra_returned:
            print(f"[QWEN] story_architecture scene_patch relocated_map_scenes={extra_returned}", flush=True)
        for number in sorted(patched):
            target = data["scenes"][number - 1]
            allowed_fields = allowed_by_scene.get(number) or ({"event"} if number in extra_returned else set())
            for key in self._PATCH_SCENE_FIELDS:
                if key not in allowed_fields:
                    continue          # only fields the findings name may change; the rest stay as planned
                value = patched[number].get(key)
                if key in {"exit_present", "on_screen_present"}:
                    target[key] = [str(v).strip() for v in (value or []) if str(v).strip()]
                elif str(value or "").strip():
                    target[key] = str(value).strip()
        for key, value in ((patch or {}).get("plot_fields") or {}).items():
            if key in plot_fields and str(value or "").strip():
                data[key] = str(value).strip()
        if map_needs_patch:
            if not new_map:
                raise RuntimeError("Setup/payoff repair was requested, but the Architect returned no replacement map.")
            if include_character_state:
                old_map = [item for item in (data.get("setup_payoff_map") or []) if isinstance(item, dict)]
                if len(new_map) != len(old_map):
                    raise RuntimeError("Fate repair changed the number of setup/payoff pairs; unrelated pairs must be preserved.")
                for index, (old_pair, new_pair) in enumerate(zip(old_map, new_map), 1):
                    old_plant = str(old_pair.get("plant", "")).strip()
                    old_payoff = str(old_pair.get("payoff", "")).strip()
                    new_plant = str(new_pair.get("plant", "")).strip()
                    new_payoff = str(new_pair.get("payoff", "")).strip()
                    old_plant_scene = int(old_pair.get("plant_scene", 0) or 0)
                    new_plant_scene = int(new_pair.get("plant_scene", 0) or 0)
                    plant_changed = old_plant_scene != new_plant_scene or old_plant != new_plant
                    linked_conflict_plant = False
                    if plant_changed:
                        for target in classification_conflict_targets:
                            surfaces = target["surfaces"]
                            old_linked = any(surface.casefold() in (old_plant + " " + old_payoff).casefold() for surface in surfaces)
                            new_linked = any(surface.casefold() in (new_plant + " " + new_payoff).casefold() for surface in surfaces)
                            if not (old_linked and new_linked and 1 <= new_plant_scene <= total and new_plant_scene < int(new_pair.get("payoff_scene", 0) or 0)):
                                continue
                            plant_scene = scenes[new_plant_scene - 1]
                            plant_text = " ".join(str(plant_scene.get(field, "") or "") for field in ("purpose", "event"))
                            if any(surface.casefold() in plant_text.casefold() for surface in surfaces):
                                linked_conflict_plant = True
                                break
                    if plant_changed and not linked_conflict_plant:
                        raise RuntimeError(
                            f"Fate repair modified unrelated plant side of setup_payoff_map item {index}."
                        )
                    new_payoff_scene = int(new_pair.get("payoff_scene", 0) or 0)
                    pair_text = f"{old_plant} {old_payoff} {new_plant} {new_payoff}".casefold()
                    payoff_text = f"{new_payoff}".casefold()
                    describes_death = bool(re.search(
                        r"\b(?:die|dies|died|death|dead|decease[ds]?|kill|kills|killed|killing|perish(?:es|ed)?)\b",
                        payoff_text,
                    ))
                    linked_to_changed_death = any(
                        new_payoff_scene == int(change["new_scene"])
                        and any(
                            re.search(r"(?<!\w)" + re.escape(surface.casefold()) + r"(?!\w)", pair_text)
                            for surface in change["surfaces"]
                        )
                        and describes_death
                        for change in changed_deaths
                    )
                    # A non-embodied system has a terminal system_status, not a character
                    # death. Permit the payoff endpoint to move only when the new pair names
                    # that same Qwen-confirmed system and lands on its terminal status scene.
                    linked_to_changed_system = any(
                        new_payoff_scene == int(change["new_scene"])
                        # Link the move through the original plant, not merely an incidental
                        # mention in an unrelated payoff (e.g. a vault-door setup that happens
                        # to mention the AI being overridden). The new endpoint is then anchored
                        # to the verified terminal system_status scene.
                        and any(
                            re.search(r"(?<!\w)" + re.escape(surface.casefold()) + r"(?!\w)", old_plant.casefold())
                            for surface in change["surfaces"]
                        )
                        for change in changed_systems
                    )
                    if not (linked_to_changed_death or linked_to_changed_system) and old_pair != new_pair:
                        raise RuntimeError(
                            f"Fate repair modified unrelated setup_payoff_map item {index}; only a payoff linked to the "
                            "same character_fate or system_status transition and its terminal scene may change."
                        )
            for item in new_map:
                for key in ("plant", "payoff"):
                    item[key] = re.sub(r"\s*\(\s*S\d{1,2}\s*\)", "", str(item.get(key, ""))).strip()
            data["setup_payoff_map"] = new_map
        # A Qwen-confirmed non-embodied system cannot occupy physical-presence snapshots.
        # This is a deterministic application of the source registry classification, not a
        # guess based on names or scene wording. Speech/actions remain in EVENT and system_status.
        post_registry, _ = normalize_entity_registry(data, total)
        post_registry_by_name = {normalize_surface(item.get("canonical_name")): item for item in post_registry}
        for target in lifecycle_targets:
            post_record = post_registry_by_name.get(normalize_surface(target["canonical_name"]))
            if not (
                post_record
                and effective_entity_class(post_record) == "non_embodied_system"
                and str(post_record.get("embodiment", "")).casefold() == "non_embodied"
                and str(post_record.get("classification_status", "")).casefold() == "confirmed"
            ):
                continue
            system_surfaces = set(target["surface_keys"])
            for scene in data.get("scenes") or []:
                if not isinstance(scene, dict):
                    continue
                for field in ("entry_present", "on_screen_present", "exit_present"):
                    values = scene.get(field)
                    if isinstance(values, list):
                        scene[field] = [
                            value for value in values
                            if normalize_surface(value) not in system_surfaces
                        ]
        # Entry state is derived from the previous scene's exit; discard stale cached copies
        # before checking whether a classification conflict has actually been resolved.
        for scene in data["scenes"]:
            for key in ("entry_location", "entry_present"):
                scene.pop(key, None)
        if classification_conflict_targets:
            # Entity classification and its evidence remain Qwen-authored semantic data.
            # Validate the returned anchors; never manufacture or rewrite them in Python.
            normalized_candidate, _ = normalize_entity_registry(data, total)
            candidate_by_name = {
                normalize_surface(item.get("canonical_name")): item for item in normalized_candidate
            }
            for target in classification_conflict_targets:
                record = candidate_by_name.get(normalize_surface(target["canonical_name"]))
                if not record or record.get("consistency_status") == "needs_review":
                    raise RuntimeError(
                        f"Classification conflict for {target['canonical_name']!r} remains after the Architect patch."
                    )
                evidence = record.get("evidence") or []
                if not evidence or any(not verify_entity_evidence(data, [anchor], total)[0] for anchor in evidence):
                    raise RuntimeError(
                        f"Classification repair for {target['canonical_name']!r} must retain at least one valid exact evidence anchor, "
                        "and every returned anchor must resolve in the repaired blueprint."
                    )
        if not validate:
            self._last_patch_result["applied_scenes"] = sorted(patched)
            return data
        blueprint: StoryPlan | None = None
        try:
            self._last_blueprint_data = data
            blueprint = self._build_plan_for_run(data, total, stage="architect_patch_candidate")
            self._validate_story_blueprint_contract(
                mode, blueprint, user_input, source_character_names=source_character_names,
            )
        except RuntimeError as rejection:
            if self._accept_bookkeeping_remainder(blueprint):
                return blueprint
            # Nothing is invented or silently adjusted to satisfy a validator: a plan that still fails is rejected.
            if not getattr(self, "_last_story_quality_errors", None) or blueprint is None:
                self._last_story_quality_errors = [str(rejection)]
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_validation", reason=str(rejection))
            raise self._BlueprintRejected(str(rejection), blueprint=blueprint) from rejection
        return blueprint

    _PATCH_BATCH_SCENES = 12  # the single repair request carries every affected scene

    def _patch_batches(self, problems: list[str], data: dict) -> list[tuple[list[int], bool]]:
        """Return ONE repair batch containing only scenes with a diagnosed defect."""
        total = int(DIRECTOR_STORY_SCENES)
        fate_codes = {"cast_presence", "character_fate", "state_event", "object_custody"}
        fate_markers = (
            "CAST appearance for", "CAST fate says", "ON_SCREEN_PRESENT includes",
            "physical appearances after their planned death",
            "death scene must be included", "CHARACTER_FATE_ALIGNMENT", "character_fate",
            "ENTITY_CLASS_CAST_CONFLICT", "ENTITY_CLASS_PRESENCE_CONFLICT",
            "ENTITY_CLASS_EMBODIMENT_CONFLICT", "non_embodied_system", "STATE_EVENT_CAUSE_ALIGNMENT",
        )

        def is_map_finding(item) -> bool:
            code = str(getattr(item, "code", "") or "")
            return code == "setup_payoff_map" or "SETUP_PAYOFF_MAP" in str(item)

        def is_fate_finding(item) -> bool:
            code = str(getattr(item, "code", "") or "")
            if code in fate_codes:
                return True
            return any(marker.casefold() in str(item).casefold() for marker in fate_markers)

        fate_problems = [item for item in problems if is_fate_finding(item)]
        map_problems = [item for item in problems if is_map_finding(item)]
        other_problems = [item for item in problems if not is_map_finding(item)]
        map_scenes: set[int] = set()
        for original in map_problems:
            problem = str(original)
            typed_scenes = [int(v) for v in (getattr(original, "scenes", ()) or ()) if int(v) > 0]
            if typed_scenes:
                map_scenes.update(n for n in typed_scenes if 1 <= n <= total)
            plant = re.search(r"SETUP_PAYOFF_MAP plant in scene\s+0*(\d+)", problem, re.I)
            if plant:
                number = int(plant.group(1))
                if 1 <= number <= total:
                    map_scenes.add(number)
            payoff = re.search(r"SETUP_PAYOFF_MAP payoff in scene\s+0*(\d+)", problem, re.I)
            if payoff:
                number = int(payoff.group(1))
                if 1 <= number <= total:
                    map_scenes.add(number)
            linked = re.search(
                r"payoff scene\s+0*(\d+)\s+does not (?:explicitly refer back to the planted evidence from scene|show a named character acting on the distinctive planted evidence from scene)\s+0*(\d+)",
                problem,
                re.I,
            )
            if linked:
                number = int(linked.group(1))
                if 1 <= number <= total:
                    map_scenes.add(number)
            if not any((typed_scenes, plant, payoff, linked)):
                named = {int(v) for v in re.findall(r"\bscenes?\s+0*(\d+)", problem, re.I)}
                for pair in (data.get("setup_payoff_map") or []):
                    try:
                        endpoints = {int(pair.get("plant_scene")), int(pair.get("payoff_scene"))}
                    except (TypeError, ValueError):
                        continue
                    map_scenes.update(n for n in endpoints & named if 1 <= n <= total)
        scene_scenes = set(self._patch_affected_scenes(other_problems, data))
        combined = sorted(map_scenes | scene_scenes)
        if combined:
            return [(combined, bool(map_problems or self._lifecycle_map_needs_patch(data, fate_problems)))]
        if map_problems:
            return [(sorted(map_scenes), True)]
        return []

    _BOOKKEEPING_FINDING_CODES = frozenset({
        "next_cause", "setup_payoff_map", "cast_no_scenes",
    })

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

    def _accept_bookkeeping_remainder(self, blueprint: StoryPlan | None) -> bool:
        if blueprint is None or not self._only_bookkeeping_left():
            return False
        remaining = [str(e) for e in self._last_story_quality_errors]
        print(
            f"[QWEN] story_architecture needs_review unresolved_findings={len(remaining)} "
            "(non-structural; the single repair is spent, production continues and the findings are recorded)",
            flush=True,
        )
        for item in remaining:
            print(f"[QWEN]   unresolved: {item[:220]}", flush=True)
        self._last_story_contract_warnings = list(getattr(self, "_last_story_contract_warnings", None) or []) + remaining
        self._architect_needs_review = list(dict.fromkeys([*getattr(self, "_architect_needs_review", []), *remaining]))
        self._last_story_quality_errors = []
        return True

    _PATCH_MAX_CALLS = 1     # ONE Architect repair request, carrying every repairable finding
    _PATCH_MAX_TOUCHES = _PATCH_MAX_CALLS

    def _reconcile_fates_and_map(self, mode: str, user_input: str, data: dict, findings: list[str], source_character_names):
        """Preserve authored fate/presence conflicts for the bounded Architect repair.

        Removing a character from EXIT_PRESENT or later scene snapshots based only on
        the current CAST death_scene can conceal a wrong death scene. CAST, scene
        presence, terminal state events and death-related payoff placement must be
        reconciled together from the actual event sequence by the existing one-call
        Architect patch. This method therefore performs no silent mutation.
        """
        return data, list(findings or [])

    def _blueprint_findings(self, mode: str, user_input: str, data: dict, source_character_names) -> list[str]:
        """Deterministic validation of the current plan (no model call). Empty when the plan passes."""
        total = int(DIRECTOR_STORY_SCENES)
        try:
            self._last_blueprint_data = data
            blueprint = self._build_plan_for_run(data, total, stage="architect_pre_patch_validation")
            self._validate_story_blueprint_contract(mode, blueprint, user_input, source_character_names=source_character_names)
        except RuntimeError as problem:
            return list(getattr(self, "_last_story_quality_errors", None) or [str(problem)])
        return []

    def _patch_story_blueprint(
        self,
        mode: str,
        user_input: str,
        base_data: dict,
        problems: list[str],
        *,
        source_character_names: list[str] | None = None,
    ) -> str:
        """Use one logical Architect revision and one bounded scene-patch request.

        Every patch is followed by deterministic re-validation. Omitted or unchanged requested
        scenes remain unresolved and are naturally requeued from the validator's current findings;
        a response is never treated as complete merely because it contained valid JSON.
        """
        import copy

        total = int(DIRECTOR_STORY_SCENES)
        data = copy.deepcopy(base_data)
        current = list(problems or [])
        data, current = self._reconcile_fates_and_map(mode, user_input, data, current, source_character_names)
        request_attempts = 0
        self._last_patch_preflight_blocked = False
        touches: dict[int, int] = {}
        last_signature = None

        while current and request_attempts < int(self._PATCH_MAX_CALLS):
            repair_queue = list(current)
            batches = self._patch_batches(repair_queue, data)
            if not batches and (
                self._patch_affected_plot_fields(current)
                or any(marker.casefold() in str(item).casefold() for item in current for marker in (
                    "ENTITY_CLASS_CAST_CONFLICT", "ENTITY_CLASS_PRESENCE_CONFLICT",
                    "ENTITY_CLASS_EMBODIMENT_CONFLICT", "non_embodied_system",
                ))
            ):
                batches = [([], False)]  # a global/entity-only correction is a valid bounded patch request
            if not batches:
                break
            scope, is_map = batches[0]
            eligible_scope = [
                number for number in sorted(set(scope))
                if touches.get(number, 0) < int(self._PATCH_MAX_TOUCHES)
            ]
            if scope and not eligible_scope:
                print(
                    "[QWEN] story_architecture patch_queue exhausted_per_scene_touch_limit="
                    + str(sorted(set(scope))), flush=True,
                )
                break
            scope_set = set(eligible_scope)
            relevant = []
            requested_plot_fields = set(self._patch_affected_plot_fields(repair_queue))
            for finding in repair_queue:
                text = str(finding)
                numbers = {int(v) for v in re.findall(r"\bscenes?\s+0*(\d+)", text, re.I)}
                is_fate_finding = any(marker.casefold() in text.casefold() for marker in (
                    "CAST appearance for", "CAST fate says", "ON_SCREEN_PRESENT includes",
                    "physical appearances after their planned death", "death scene must be included",
                    "CHARACTER_FATE_ALIGNMENT", "character_fate", "ENTITY_CLASS_CAST_CONFLICT",
                    "ENTITY_CLASS_PRESENCE_CONFLICT", "ENTITY_CLASS_EMBODIMENT_CONFLICT", "non_embodied_system",
                    "STATE_EVENT_CAUSE_ALIGNMENT",
                ))
                if "SETUP_PAYOFF_MAP" in text:
                    if is_map and (not numbers or numbers & scope_set):
                        relevant.append(text)
                elif is_fate_finding:
                    if not scope_set or not numbers or numbers & scope_set:
                        relevant.append(text)
                elif scope_set and (numbers & scope_set):
                    relevant.append(text)
                elif not scope_set and requested_plot_fields:
                    if any(re.search(rf"\b{re.escape(key.upper())}\b", text, re.I) for key in requested_plot_fields):
                        relevant.append(text)
            if not relevant:
                # The first batch may have become obsolete after an earlier patch. Ask the
                # validator for a fresh queue; if it is identical, stop rather than spin.
                signature = (tuple(current), tuple(scope), bool(is_map))
                if signature == last_signature:
                    break
                last_signature = signature
                batches = self._patch_batches(current, data)
                if len(batches) <= 1:
                    break
                continue

            request_attempts += 1
            print(
                f"[QWEN] story_architecture patch_request={request_attempts}/{self._PATCH_MAX_CALLS} "
                f"scenes={eligible_scope} map={bool(is_map)} findings={len(relevant)}",
                flush=True,
            )
            try:
                data = self._patch_scenes_once(
                    mode, user_input, data, relevant,
                    source_character_names=source_character_names,
                    scope=eligible_scope,
                    validate=False,
                )
            except RuntimeError as unusable:
                message = str(unusable)
                # Exact-context preflight failures are deterministic for an unchanged prompt. Do not
                # spend the remaining five slots retrying the same oversized request without a model call.
                if "scene-patch prompt is" in message and "completion tokens" in message:
                    request_attempts -= 1  # no Qwen request was sent; _architect_patch_calls is unchanged
                    print(
                        f"[QWEN] story_architecture patch_preflight=blocked; no model request sent; "
                        f"not retrying identical oversized batch: {message[:220]}",
                        flush=True,
                    )
                    self._last_patch_preflight_blocked = True
                    break
                # Malformed/model-returned patches consume one bounded repair slot; unresolved
                # findings are revalidated and requeued only if the next batch is different.
                print(
                    f"[QWEN] story_architecture patch_request={request_attempts} incomplete: {message[:200]}",
                    flush=True,
                )
            for number in eligible_scope:
                touches[number] = touches.get(number, 0) + 1
            current = self._blueprint_findings(mode, user_input, data, source_character_names)
            data, current = self._reconcile_fates_and_map(mode, user_input, data, current, source_character_names)
            patch_result = dict(getattr(self, "_last_patch_result", {}) or {})
            patch_result["request_attempt"] = request_attempts
            patch_result["actual_model_patch_calls"] = int(getattr(self, "_architect_patch_calls", 0) or 0)
            patch_result["remaining_findings"] = list(current)
            patch_result["scene_touch_counts"] = {str(k): v for k, v in touches.items()}
            self._last_patch_result = patch_result
            if not current:
                print(
                    f"[QWEN] story_architecture patch_repair=complete requests={request_attempts} "
                    f"model_patch_calls={int(getattr(self, '_architect_patch_calls', 0) or 0)}",
                    flush=True,
                )
                break
            missing = patch_result.get("missing_scenes", []) or []
            unchanged = patch_result.get("unchanged_scenes", []) or []
            if missing or unchanged:
                print(
                    f"[QWEN] story_architecture patch_requeue missing={missing} unchanged={unchanged} "
                    f"remaining_budget={self._PATCH_MAX_CALLS - request_attempts}",
                    flush=True,
                )

        blueprint: StoryPlan | None = None
        try:
            self._last_blueprint_data = data
            blueprint = self._build_plan_for_run(data, total, stage="architect_post_patch_validation")
            self._validate_story_blueprint_contract(
                mode, blueprint, user_input, source_character_names=source_character_names,
            )
        except RuntimeError as rejection:
            if self._accept_bookkeeping_remainder(blueprint):
                return blueprint
            if not getattr(self, "_last_story_quality_errors", None) or blueprint is None:
                self._last_story_quality_errors = list(current or [str(rejection)])
            self._last_patch_result = {
                **dict(getattr(self, "_last_patch_result", {}) or {}),
                "request_attempts": request_attempts,
                "request_budget": int(self._PATCH_MAX_CALLS),
                "preflight_blocked": bool(getattr(self, "_last_patch_preflight_blocked", False)),
                "remaining_findings": list(getattr(self, "_last_story_quality_errors", []) or []),
                "completed": False,
            }
            reason = (
                f"Architect repair remained incomplete after {request_attempts}/{self._PATCH_MAX_CALLS} "
                f"patch request attempts: {rejection}"
            )
            self._save_story_run_diagnostics(status="failed", stage="ai_story_architect_validation", reason=reason)
            raise self._BlueprintRejected(reason, blueprint=blueprint) from rejection
        self._last_patch_result = {
            **dict(getattr(self, "_last_patch_result", {}) or {}),
            "request_attempts": request_attempts,
            "request_budget": int(self._PATCH_MAX_CALLS),
            "remaining_findings": [],
            "hard_contracts_passed": True,
            "completed": True,
        }
        return blueprint
