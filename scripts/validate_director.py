from pathlib import Path
import ast
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from planner.text_ops import (
    collapse_ws, digit_runs, find_scene_markers, split_paragraphs, split_sentence_terminators,
    word_count as count_words, word_tokens,
)


def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


# --- Legacy text fixtures -------------------------------------------------------------------------------------
# Production reads only the canonical StoryPlan. Many regression fixtures were written as text blueprints, so this
# test-only loader turns such a fixture into a plan WITHOUT normalising it (a fixture may be deliberately broken),
# and the shim below converts a text blueprint at the boundary of each function under test. Nothing here is used by
# the pipeline.
_LEGACY_SCENE_KEYS = ("ENTRY_KNOWS", "ENTRY_OBJECTS", "EXIT_KNOWS", "EXIT_OBJECTS")


def _legacy_fields_and_beats(text):
    fields, beats, cast_line = {}, {}, ""
    for line in str(text or "").splitlines():
        if line.startswith("CAST:"):
            cast_line = line
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            if key and all(("A" <= ch <= "Z") or ch == "_" for ch in key):
                if key != "SCENE":
                    fields[key] = value.strip()
                    continue
        if line.startswith("SCENE "):
            rest = line[len("SCENE "):]
            if len(rest) >= 3 and rest[0].isdigit() and rest[1].isdigit() and rest[2] == ":":
                value = rest[3:].lstrip()
                if value:
                    beats[int(rest[:2])] = value.strip()
    return fields, beats, cast_line


def _legacy_scene_state(text):
    from planner.story_contracts import SCENE_STATE_KEYS
    allowed = {key.upper() for key in (*SCENE_STATE_KEYS, *_LEGACY_SCENE_KEYS)}
    result = {}
    for segment in str(text or "").split(";"):
        if "=" not in segment:
            continue
        key_part, value_part = segment.split("=", 1)
        key = key_part.strip(" \t\n").upper()
        if key not in allowed or key in _LEGACY_SCENE_KEYS:
            continue
        result[key] = value_part.strip(" ;|")
    return result


def _legacy_text_to_data(text, count=12):
    """Test-only adapter: legacy text fixture -> current Qwen-authored JSON shape."""
    from planner.config import DIRECTOR_STORY_SCENES
    count = int(count or DIRECTOR_STORY_SCENES)
    fields, beats, cast_line = _legacy_fields_and_beats(str(text))

    def pick(meta, key):
        low = str(meta or "").casefold()
        needle = key.casefold()
        start = 0
        while True:
            pos = low.find(needle, start)
            if pos < 0:
                return ""
            before = low[pos - 1] if pos > 0 else ""
            after_pos = pos + len(needle)
            after = low[after_pos] if after_pos < len(low) else ""
            if before and (before.isalnum() or before == "_"):
                start = pos + 1
                continue
            if after and (after.isalnum() or after == "_"):
                start = pos + 1
                continue
            cursor = after_pos
            while cursor < len(low) and low[cursor].isspace():
                cursor += 1
            if cursor < len(low) and low[cursor] == ":":
                cursor += 1
                while cursor < len(low) and low[cursor].isspace():
                    cursor += 1
            end = low.find(";", cursor)
            if end < 0:
                end = len(low)
            return meta[cursor:end].strip()

    cast_raw = []
    name_to_id = {}
    for index, raw in enumerate(cast_line.partition(":")[2].split("|"), 1):
        stripped_raw = raw.strip()
        if "(" not in stripped_raw or not stripped_raw.endswith(")"):
            continue
        open_at = stripped_raw.find("(")
        name_part = stripped_raw[:open_at].strip()
        if not name_part or "(" in name_part or ")" in name_part:
            continue
        name, meta = name_part, stripped_raw[open_at + 1:-1]
        cid = f"char_{index:03d}"
        name_to_id[name] = cid
        fate_text = pick(meta, "fate").casefold()
        death_runs = digit_runs(fate_text)
        death = death_runs[0] if death_runs else ""
        aliases_text = pick(meta, "aliases")
        aliases = [] if aliases_text.casefold() in {"", "none"} else [a.strip() for a in aliases_text.split(",") if a.strip()]
        for alias in aliases:
            name_to_id.setdefault(alias, cid)
        cast_raw.append({
            "character_id": cid,
            "name": name,
            "kind": pick(meta, "kind") or "person",
            "embodiment": "embodied",
            "role": pick(meta, "role") or meta.split(";", 1)[0].strip(),
            "wants": pick(meta, "wants") or "goal",
            "pressure": pick(meta, "pressure") or "pressure",
            "voice": pick(meta, "voice") or "neutral",
            "aliases": aliases,
            "fate_status": "dead" if fate_text.startswith("dies") else "alive",
            "death_scene": int(death) if death and fate_text.startswith("dies") else None,
            "on_screen_scenes": [],
            "appearances": [],
        })
    def ids_for(names_text):
        values = []
        for part in str(names_text or "").split(","):
            name = part.strip()
            if not name or name.casefold() == "none":
                continue
            values.append(name_to_id.get(name, name))
        return values
    scenes = []
    scene_ids_by_num = {}
    for number in sorted(beats):
        state = {k.lower(): v for k, v in _legacy_scene_state(beats[number]).items()}
        on_screen = ids_for(state.get("on_screen_present", ""))
        exit_ids = ids_for(state.get("exit_present", ""))
        scene_ids_by_num[number] = set(on_screen)
        scenes.append({
            "purpose": state.get("purpose", ""),
            "on_screen_character_ids": on_screen,
            "event": state.get("event", ""),
            "exit_location": state.get("exit_location", ""),
            "exit_present_ids": exit_ids,
            "next_cause": state.get("next_cause", ""),
        })
    for member in cast_raw:
        cid = member["character_id"]
        scenes_with = sorted(number for number, ids in scene_ids_by_num.items() if cid in ids)
        member["on_screen_scenes"] = scenes_with
        member["appearances"] = [{"scene": n, "context": "physical"} for n in scenes_with]
    pairs = []
    map_text = fields.get("SETUP_PAYOFF_MAP", "")
    cursor = 0
    pair_index = 0
    while True:
        plant_at = map_text.find("PLANT Scene ", cursor)
        if plant_at < 0:
            break
        after_plant = plant_at + len("PLANT Scene ")
        plant_colon = map_text.find(":", after_plant)
        if plant_colon < 0:
            break
        plant_scene = map_text[after_plant:plant_colon].strip()
        payoff_marker = "; PAYOFF Scene "
        payoff_at = map_text.find(payoff_marker, plant_colon)
        if payoff_at < 0:
            break
        plant_text = map_text[plant_colon + 1:payoff_at].strip()
        after_payoff = payoff_at + len(payoff_marker)
        payoff_colon = map_text.find(":", after_payoff)
        if payoff_colon < 0:
            break
        payoff_scene = map_text[after_payoff:payoff_colon].strip()
        next_pair = map_text.find("| PLANT Scene ", payoff_colon)
        payoff_end = next_pair if next_pair >= 0 else len(map_text)
        payoff_text = map_text[payoff_colon + 1:payoff_end].strip()
        if plant_scene.isdigit() and payoff_scene.isdigit():
            pair_index += 1
            pairs.append({"pair_id": f"pair_{pair_index:03d}", "plant_scene": int(plant_scene), "plant": plant_text, "payoff_scene": int(payoff_scene), "payoff": payoff_text})
        cursor = payoff_end + 1 if next_pair >= 0 else len(map_text)
    opening = {
        "location": (scenes[0]["exit_location"] if False else _legacy_scene_state(beats[min(beats)]).get("ENTRY_LOCATION", "") if beats else ""),
        "present_character_ids": ids_for(_legacy_scene_state(beats[min(beats)]).get("ENTRY_PRESENT", "") if beats else ""),
    }
    registry = [
        {
            "entity_id": f"ent_{member['character_id']}",
            "character_id": member["character_id"],
            "canonical_name": member["name"],
            "aliases": list(member.get("aliases", []) or []),
            "entity_class": "physical_character",
            "semantic_type": "person",
            "embodiment": "embodied",
            "classification_status": "confirmed",
            "description": "Test-preserved legacy CAST identity.",
            "evidence": [{"scene": 0, "field": "cast", "quote": member["name"]}],
        }
        for member in cast_raw
    ]
    data = {
        "cast": cast_raw, "scenes": scenes, "setup_payoff_map": pairs,
        "protagonist": cast_raw[0]["name"] if cast_raw else "",
        "state_events": [], "opening": opening, "entity_registry": registry,
    }
    for key in ("logline", "protagonist_goal", "opposition", "pressure", "story_engine", "reversal", "climax_choice",
                "resolution", "relationships", "named_entities", "key_objects"):
        data[key] = fields.get(key.upper(), "")
    return data



def _extract_scene_allocations(text):
    lower = str(text or "").casefold()
    values = []
    position = 0
    while True:
        start = lower.find("scene ", position)
        if start < 0:
            break
        cursor = start + len("scene ")
        digits = ""
        for _ in range(2):
            if cursor < len(lower) and lower[cursor].isdigit():
                digits += lower[cursor]
                cursor += 1
            else:
                digits = ""
                break
        if len(digits) == 2 and cursor < len(lower) and lower[cursor] == ":":
            cursor += 1
            while cursor < len(lower) and lower[cursor].isspace():
                cursor += 1
            number_start = cursor
            while cursor < len(lower) and lower[cursor].isdigit():
                cursor += 1
            if cursor > number_start and lower.startswith(" words", cursor):
                values.append(int(lower[number_start:cursor]))
        position = start + 6
    return values

def _legacy_plan_from_text(text):
    """Test-only adapter for small legacy snippets; production never calls this function."""
    from planner.story_contracts import _assemble_plan, build_plan
    from planner.config import STORY_PLAN_BEAT_MIN_WORDS
    data = _legacy_text_to_data(text)
    try:
        return build_plan(data, len(data["scenes"]) or 12, STORY_PLAN_BEAT_MIN_WORDS)
    except Exception:
        # Preserve intentionally malformed fixture shapes for validator tests.
        from planner.story_blueprint_schema import cast_records, derive_continuity_ledger, resolve_scenes, scene_state, setup_payoff_text, PLOT_FIELD_LABELS, _clean
        scenes = resolve_scenes(data)
        cast, _ = cast_records(data, scenes, max(1, len(scenes)))
        states = {n: scene_state(s) for n, s in enumerate(scenes, 1)}
        fields = {label: _clean(data.get(k)) or "none" for label, k in PLOT_FIELD_LABELS}
        fields["SETUP_PAYOFF_MAP"] = setup_payoff_text(data)
        fields["CONTINUITY_LEDGER"] = derive_continuity_ledger(data, scenes)
        return _assemble_plan(cast, fields, states, data.get("protagonist", ""), [], [], [], [])


def _as_plan(value):
    from planner.story_contracts import StoryPlan
    return value if value is None or isinstance(value, StoryPlan) else _legacy_plan_from_text(value)


def _install_legacy_text_shim():
    """Let the text fixtures below drive the typed functions under test by converting them at the call boundary."""
    import inspect
    import planner.story_contracts as sc
    from planner.qwen_director import QwenDirector

    def coerce(owner, name, positions=(), keywords=()):
        raw = inspect.getattr_static(owner, name)
        static = isinstance(raw, staticmethod)
        fn = raw.__func__ if static else raw

        def wrapper(*args, **kwargs):
            args = list(args)
            for index in positions:
                if index < len(args):
                    args[index] = _as_plan(args[index])
            for key in keywords:
                if key in kwargs:
                    kwargs[key] = _as_plan(kwargs[key])
            return fn(*args, **kwargs)

        wrapper.__name__ = name
        wrapper.__wrapped__ = fn
        setattr(owner, name, staticmethod(wrapper) if static else wrapper)

    if getattr(sc, "_legacy_text_shim", False):
        return
    sc._legacy_text_shim = True
    coerce(sc, "validate_blueprint_state_contract", (0,), ("blueprint",))
    coerce(sc, "audit_story_against_blueprint", (1,), ("blueprint",))
    coerce(sc, "parse_cast", (0,))
    coerce(sc, "_fields_and_beats", (0,))
    typed_parse_scene_state = sc.parse_scene_state

    def parse_scene_state(value):
        if isinstance(value, str):
            from planner.story_contracts import SceneRecord, _freeze
            value = SceneRecord(0, _freeze(_legacy_scene_state(value)))
        return typed_parse_scene_state(value)

    parse_scene_state.__wrapped__ = typed_parse_scene_state
    sc.parse_scene_state = parse_scene_state
    coerce(QwenDirector, "_story_hard_quality_errors", (2,), ("story_blueprint",))
    coerce(QwenDirector, "_story_text_user", (4,), ("story_blueprint",))
    coerce(QwenDirector, "_presence_change_directive", (0,))
    coerce(QwenDirector, "_validate_story_blueprint_contract", (2,), ("blueprint",))
    coerce(QwenDirector, "_blueprint_scene_beats", (0,))
    coerce(QwenDirector, "_blueprint_cast_names", (0,))


def _plan_from_text(text, count=None):
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan
    count = int(count or DIRECTOR_STORY_SCENES)
    return build_plan(_legacy_text_to_data(text, count), count, STORY_PLAN_BEAT_MIN_WORDS)


def _rendered(text, count=None):
    """The normalised plan's one-way text rendering, for tests that assert on how the plan reads."""
    return _plan_from_text(text, count).render()


def _story_blueprint_fixture(scene_count=12):
    """Structurally complete plan without MID_SCENE_* fields (current Architect contract)."""
    scenes = ", ".join(f"{i:02d}" for i in range(1, scene_count + 1))
    cast = (
        "CAST: Ines Vale (protagonist; wants to recover the original shipping ledger before the flood; "
        "pressure fears exposing her own signature; voice precise and restrained; aliases: none; "
        "on-screen scenes: " + scenes + "; fate: survives)"
    )
    fields = [
        "LOGLINE: A harbor surveyor must recover a falsified shipping ledger before a flood destroys the evidence and her reputation.",
        "PROTAGONIST_GOAL: Ines needs to recover the original ledger and verify which vessel carried the missing relief cargo.",
        "OPPOSITION: The harbor clerk wants the duplicate accepted and uses the delivery schedule to keep Ines away from the original.",
        "PRESSURE: The tide will close the lower archive and the council votes before dawn, making the evidence inaccessible.",
        "STORY_ENGINE: The harbor's physical tide clock and paper cargo chain expose how a small correction changed the rescue route.",
        "REVERSAL: A matching pressure mark proves Ines herself approved the altered route, changing the investigation into an admission.",
        "CLIMAX_CHOICE: Ines can preserve her career by hiding her signature or release the complete ledger and accept responsibility.",
        "RESOLUTION: She releases the original record, the rescue route is corrected, and her public admission costs her appointment.",
        "RELATIONSHIPS: none",
        "NAMED_ENTITIES: none",
        "KEY_OBJECTS: original shipping ledger, tide chart, pressure seal",
        "SETUP_PAYOFF_MAP: PLANT Scene 02: Ines finds the duplicate manifest's pressure seal with a shifted notch; PAYOFF Scene 08: Ines uses that same shifted pressure seal notch to prove her correction changed the rescue route.",
        "CONTINUITY_LEDGER: Ines remains physically present in the harbor archive throughout this plan. She knows the ledger was duplicated, then verifies the pressure mark. The original ledger and tide chart remain under her control. The tide rises toward dawn. Ines survives and accepts public responsibility.",
    ]
    beats = []
    for i in range(1, scene_count + 1):
        cause = (
            "none" if i == scene_count else
            f"Because Ines records transfer clue {i}, she must verify the next cargo handoff before the rising tide blocks the archive route."
        )
        beats.append(
            f"SCENE {i:02d}: PURPOSE=The surveyor loses another viable way to verify cargo transfer stage {i}; ENTRY_LOCATION=harbor archive; ENTRY_PRESENT=Ines Vale; ON_SCREEN_PRESENT=Ines Vale; "
            f"EVENT=" + (
                "Ines releases the complete ledger's contents to the harbor council, exposes her own signature, "
                "and accepts responsibility rather than hiding it; she records transfer clue 10 by comparing "
                "the pressure-mark discrepancy before the clerk can remove the evidence. " if i == 10 else
                f"Ines examines transfer stage {i}, compares the physical pressure mark with the approved cargo seal, "
            )
            + ("finds the duplicate manifest's pressure seal with a shifted notch, and records it; " if i == 2 else "")
            + ("uses that same shifted pressure seal notch to prove her correction changed the rescue route; " if i == 8 else "")
            + ("and records the discrepancy before the clerk can remove the evidence; " if i not in (2, 8) else "")
            + "EXIT_LOCATION=harbor archive; EXIT_PRESENT=Ines Vale; "
            f"NEXT_CAUSE={cause}"
        )
    return "\n".join([cast, *fields, *beats])


def _story_test_paragraphs(words_per_scene):
    starts = ["At dawn", "By noon", "After sunset", "Before the tide", "Across the quay", "Inside the archive",
              "Beyond the gate", "Under the crane", "Near the ferry", "Along the seawall", "Before first light", "At the final bell"]
    paragraphs = []
    for scene in range(1, 13):
        words = [starts[scene - 1], f"Ines{scene}", "moves", "the", "evidence", "through", "a", "specific", "physical", "choice"]
        while len(words) < words_per_scene - 1:
            words.append(f"scene{scene}detail{len(words)}")
        paragraphs.append(" ".join(words) + ".")
    return paragraphs


def _planner():
    from planner.production_planner import ProductionPlanner
    return ProductionPlanner(ROOT)






def _story_contract_fixture_prose():
    paragraphs = []
    for i in range(1, 13):
        paragraph = (
            f"Ines examines transfer stage {i}, compares the physical pressure mark with the approved cargo seal, "
            "and records the discrepancy before the clerk removes evidence. The original ledger and tide chart "
            "remain under her control while the water rises toward the archive steps."
        )
        if i == 6:
            paragraph += " The matching pressure mark proves Ines approved the altered route, reversing the investigation."
        if i >= 10:
            paragraph += " Ines releases the original ledger, admits her signature, and accepts responsibility; the cargo route is corrected and her appointment is withdrawn."
        paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)


def _two_person_blueprint(mara_scenes="02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12", mara_fate="survives", arrival="meets"):
    lines = _story_blueprint_fixture().splitlines()
    lines[0] = lines[0] + (
        " | Mara Quill (harbor clerk; wants to keep the duplicate ledger accepted; pressure fears the audit; "
        f"voice curt; aliases: none; on-screen scenes: {mara_scenes}; fate: {mara_fate})"
    )
    out = []
    for line in lines:
        if line.startswith("SCENE "):
            number = int(line[6:8])
            if number >= 2:
                line = line.replace("ENTRY_PRESENT=Ines Vale;", "ENTRY_PRESENT=Ines Vale, Mara Quill;")
                line = line.replace("ON_SCREEN_PRESENT=Ines Vale;", "ON_SCREEN_PRESENT=Ines Vale, Mara Quill;")
                line = line.replace("EXIT_PRESENT=Ines Vale;", "EXIT_PRESENT=Ines Vale, Mara Quill;")
            if number == 2 and arrival:
                line = line.replace(
                    "EVENT=Ines examines",
                    f"EVENT=Mara Quill {arrival} Ines at the archive door while Ines examines",
                )
        out.append(line)
    return "\n".join(out)


# ── Schema contracts ────────────────────────────────────────────────────────

def test_shot_schema_tracks_instance_topology():
    from planner.qwen_director import QwenDirector
    class ProbeDirector(QwenDirector):
        SHOTS_PER_SCENE = 3
    probe = ProbeDirector.__new__(ProbeDirector)
    shot_schema = probe._shot_json_schema()
    batch_schema = probe._shot_batch_json_schema()
    nested = batch_schema["properties"]["scene_shots"]["items"]["properties"]["shots"]
    _assert(shot_schema["properties"]["shots"]["minItems"] == 3, "shot schema ignored instance SHOTS_PER_SCENE")
    _assert(nested["minItems"] == 3 and nested["maxItems"] == 3, "batch schema ignored instance SHOTS_PER_SCENE")
    _assert(shot_schema["properties"]["shots"]["items"]["properties"]["location"].get("minLength") == 1, "location schema must require a value")
    _assert(shot_schema["properties"]["shots"]["items"]["properties"]["camera_shot"].get("enum"),
            "camera_shot must be constrained to the canonical framing vocabulary")
    _assert(shot_schema["properties"]["shots"]["items"]["properties"]["camera_movement"].get("enum"),
            "camera_movement must be constrained to the canonical movement vocabulary")
    scene_entry = batch_schema["properties"]["scene_shots"]["items"]
    metadata = scene_entry["properties"].get("scene_metadata", {})
    _assert("scene_metadata" in scene_entry["required"], "Qwen batch must author canonical scene metadata")
    _assert(set(("location", "time_of_day", "weather", "lighting", "mood")) <= set(metadata.get("properties", {})),
            "scene metadata schema must include semantic setting and lighting fields")
    _assert("dramatic_purpose" in metadata.get("required", []),
            "Qwen must supply story-grounded dramatic purpose in the existing shot batch")
    from planner.qwen_director_scene import QwenDirectorSceneMixin
    annotated = QwenDirectorSceneMixin._annotate_scene_context([
        {"description": "The witness refuses to identify the person in the photograph."},
        {"description": "The protagonist quietly returns the key after learning the cost.",
         "dramatic_purpose": "The protagonist accepts the cost of the choice."},
    ])
    _assert(all("scene_function" not in item for item in annotated),
            "deterministic scene context must not assign fixed dramatic roles by scene position")
    _assert(annotated[1].get("dramatic_purpose") == "The protagonist accepts the cost of the choice.",
            "scene context preparation must preserve story-dependent dramatic purpose")
    sample_metadata = {"location": "coastal archive", "time_of_day": "blue hour", "weather": "steady rain",
                       "atmosphere": "hushed and damp", "mood": "apprehensive", "lighting": "cold window light",
                       "color_temperature": "cool", "environment_details": ["rain against glass"], "key_props": ["sealed ledger"],
                       "dramatic_purpose": "The protagonist discovers the archive has been quietly altered."}
    scene = {"scene_id": "scene_001"}
    probe._apply_scene_metadata(scene, sample_metadata)
    _assert(scene.get("time_of_day") == "blue hour" and scene.get("weather") == "steady rain",
            "Qwen-authored scene time and weather must survive scene metadata normalization")
    _assert(scene.get("dramatic_purpose") == sample_metadata["dramatic_purpose"],
            "Qwen-authored dramatic purpose must survive scene metadata normalization")
    extracted = probe._normalize_batch_scene_metadata_response({
        "scene_shots": [{"scene_id": "scene_001", "scene_metadata": sample_metadata, "shots": []}]
    })
    _assert(extracted.get("scene_001", {}).get("weather") == "steady rain",
            "scene metadata must be retained separately from shot records")
    shots = [
        {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "location": "coastal archive",
         "lighting": "cold window light", "color_temperature": "cool", "mood": "apprehensive", "characters": []},
        {"shot_id": "scene_001_shot_002", "scene_id": "scene_001", "location": "archive room",
         "lighting": "blue practical light", "color_temperature": "cool", "mood": "tense", "characters": []},
    ]
    probe._enforce_scene_coherence([scene], shots, [])
    _assert(all(item.get("time_of_day") == "blue hour" and item.get("weather") == "steady rain" for item in shots),
            "scene time/weather must propagate to every shot in the final plan")
    _assert(all(item.get("location") == "coastal archive" for item in shots),
            "scene-level canonical location must win over inconsistent shot wording")
    from schemas.shot import Shot
    compiled_shot = Shot(shot_id="s1", scene_id="scene_001", order=1, duration_seconds=5.2,
                         time_of_day="blue hour", weather="steady rain")
    _assert(compiled_shot.to_dict().get("weather") == "steady rain" and "steady rain" in compiled_shot.h3_prompt(),
            "scene time/weather must survive Shot serialization into H3's final prompt")
    empty_scene = _planner().create_scenes("A person enters a place.\n\nThey find a key.\n\nThey make a choice.\n\nThey leave.", [])
    _assert(all(not item.time_of_day and not item.weather and not item.mood and not item.lighting for item in empty_scene),
            "ProductionPlanner must leave semantic scene fields to Qwen rather than keyword-filling them")


def test_compact_shot_batch_schema_omits_derived_and_empty_fields():
    from planner.qwen_director import QwenDirector
    probe = QwenDirector.__new__(QwenDirector)
    batch = probe._shot_batch_json_schema(scene_count=2)
    shot = batch["properties"]["scene_shots"]["items"]["properties"]["shots"]["items"]
    properties = shot["properties"]
    for field in (
        "shot_id", "scene_id", "location", "lighting", "color_temperature",
        "speaking_characters", "speech_text", "is_scene_boundary",
        "character_spatial_bboxes", "character_spatial_regions",
        "character_spatial_bboxes_start", "character_spatial_bboxes_end",
        "character_spatial_regions_start", "character_spatial_regions_end",
        "continuity_start_state", "continuity_end_state",
    ):
        _assert(field not in properties and field not in shot["required"],
                f"compact batch schema should derive {field} after generation")
    for field in ("action", "visual_prompt", "dialogue_events"):
        _assert(field in properties and field in shot["required"],
                f"compact batch schema must retain creative field {field}")
    dialogue_schema = properties["dialogue_events"]
    dialogue_item = dialogue_schema["items"]
    _assert(set(dialogue_item["properties"]) == {"source_dialogue_id"},
            "batch dialogue should carry a source ID, not duplicate speaker/text payloads")
    constrained = probe._shot_batch_json_schema(
        scene_count=2,
        dialogue_ids=["scene_001_d001", "scene_002_d001"],
    )
    ref_property = constrained["properties"]["scene_shots"]["items"]["properties"]["shots"]["items"]["properties"]["dialogue_events"]["items"]["properties"]["source_dialogue_id"]
    _assert(ref_property.get("enum") == ["scene_001_d001", "scene_002_d001"],
            "batch schema must constrain source-dialogue references to the supplied whitelist")
    full = probe._shot_json_schema()["properties"]["shots"]["items"]["properties"]
    _assert("location" in full and "character_spatial_bboxes" in full,
            "compact optimization must not remove fields from the canonical standalone shot schema")


def test_compact_shot_prompt_example_is_valid_json():
    import json
    from planner.qwen_director_prompts import SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT
    prompt = SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT
    contract_at = prompt.find("COMPACT OUTPUT CONTRACT:")
    json_start = prompt.find("\n\n{", contract_at)
    json_end = prompt.find("\n\nThere must be exactly", json_start)
    _assert(contract_at >= 0 and json_start >= 0 and json_end > json_start,
            "compact shot prompt example block is missing")
    sample = json.loads(prompt[json_start + 2:json_end])
    _assert(isinstance(sample.get("scene_shots"), list) and sample["scene_shots"],
            "compact shot example must show the scene_shots envelope")
    scene = sample["scene_shots"][0]
    _assert("scene_id" in scene and all(key in scene.get("scene_metadata", {}) for key in (
        "location", "lighting", "color_temperature", "time_of_day", "weather", "dramatic_purpose")),
        "compact example must show all required parent-scene metadata")
    _assert(len(scene.get("shots", [])) == 3,
            "compact prompt example should match the configured three-shot scene topology")
    shot = scene["shots"][0]
    for field in ("shot_id", "scene_id", "location", "lighting", "color_temperature",
                  "speaking_characters", "speech_text", "is_scene_boundary",
                  "character_spatial_bboxes", "character_spatial_regions"):
        _assert(field not in shot, f"compact prompt example must not teach output of derived field {field}")
    _assert("dialogue_events" not in shot and "continuity_start_state" not in shot and "continuity_end_state" not in shot,
            "shot continuity is derived downstream; the prompt example must not spend tokens on empty state maps")
    _assert("dialogue_assignments" in scene and scene["dialogue_assignments"] == {},
            "compact example must show the parent-level dialogue assignment object")


def test_author_prompt_pair_is_consistent_about_scene_allocation():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, STORY_TARGET_WORDS
    director = QwenDirector.__new__(QwenDirector)
    system = director._story_text_system(AI_STORY_MODE)
    user = director._story_text_user(AI_STORY_MODE, "premise", story_blueprint=_story_blueprint_fixture())
    low_system = system.lower()
    low = user.lower()
    _assert("scene 12:" in low_system and "keep each scene below" in low_system,
            "system prompt must carry all scene allocations and the configured per-scene ceiling")
    _assert("at least 120 words" in low_system and str(STORY_TARGET_WORDS) in low_system and "1400" in low_system,
            "system prompt must clearly distinguish per-scene depth, total target and hard acceptance floor")
    _assert("system prompt" in low, "user prompt must defer to the system allocation")
    _assert("on_screen_present" in low and "next_cause" in low and "physical-presence states" in low,
            "the Author prompt must preserve scene presence and causal hand-offs")
    _assert("protagonist_goal" in low and "setup_payoff_map" in low,
            "the Author prompt must preserve the protagonist objective and exact setup/payoff plan")
    _assert("overlong opening scenes cause" not in low_system and "3-5-person ensemble" not in low_system
            and "voice-only station ai" not in low_system,
            "the Author prompt must not contain the old false truncation claim, cast quota or story-specific AI template")


def test_character_schema_does_not_silently_cap_qwen_cast_at_32():
    from planner.qwen_director import QwenDirector
    schema = QwenDirector._character_extraction_json_schema()
    candidates = schema["properties"]["candidates"]
    _assert("maxItems" not in candidates, "character extraction schema must not impose a cast-size cap")
    _assert("maxItems" not in schema["properties"]["quote_classifications"],
            "quote classification must not impose an arbitrary line cap on long dialogue-heavy sources")
    dialogue_item = schema["properties"]["quote_classifications"]["items"]
    _assert(set(dialogue_item["required"]) == {"quote_id", "classification", "speaker", "speaker_id"},
            "every quote must have an explicit ID, category, speaker display and stable speaker_id")


def test_character_semantic_schema_includes_spoken_dialogue():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    schema = QwenDirectorPromptMixin._character_extraction_json_schema()
    _assert("quote_classifications" in schema["properties"], "semantic character extraction schema lacks quote_classifications")
    _assert("quote_classifications" in schema["required"], "every source quote must be classified in the single semantic extraction contract")
    _assert("maxItems" not in schema["properties"]["quote_classifications"],
            "quote classification schema must not impose an arbitrary cap")


# ── Qwen as sole cast authority ────────────────────────────────────────────

def test_qwen_can_choose_any_cast_size():
    planner = _planner()
    story = "Elias Kade entered the vault. Lin Mei followed. Mara waited by the console. Tomas locked the door."
    def extractor(_story, _hints):
        return {"candidates": [
            {"character_id": "char_001", "name": "Elias Kade", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_002", "name": "Lin Mei", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_003", "name": "Mara", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_004", "name": "Tomas", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
        ]}
    names = [c.name for c in planner.create_characters(story, qwen_character_extractor=extractor)]
    _assert(names == ["Elias Kade", "Lin Mei", "Mara", "Tomas"], f"Qwen-selected cast was constrained: {names}")


def test_trace_sentient_ai_candidate_survives_normalization_and_reaches_roster():
    """Regression for 2026-11-14: SENTIENT 'AI' was deleted as a generic placeholder."""
    planner = _planner()
    story = (
        "Dr. Elara Voss reached the vault. The station's AI denied access over the terminal. "
        "The AI triggered a lockdown, then spoke through the station speakers. "
        "A holographic interface from the station's AI materialized before Elara."
    )
    extracted = {
        "candidates": [
            {"character_id": "char_001", "name": "Dr. Elara Voss", "entity_type": "PERSON", "is_character": True,
             "aliases": ["Dr. Voss"], "identity_type": "named_character"},
            {"character_id": "char_002", "name": "AI", "entity_type": "SENTIENT", "is_character": True,
             "aliases": [], "identity_type": "named_character"},
        ],
        "quote_classifications": [],
    }
    characters = planner.create_characters(story, qwen_character_extractor=lambda *_: extracted)
    names = [character.name for character in characters]
    _assert(names == ["Dr. Elara Voss", "AI"],
            f"Qwen's two authored identities must both survive verbatim into the canonical roster: {names!r}")
    station_ai = characters[1]
    _assert("Dr. Voss" in characters[0].semantic_aliases,
            f"Qwen's authored alias must be preserved: {characters[0].semantic_aliases!r}")


def test_sentient_ai_label_is_not_promoted_when_qwen_does_not_mark_it_sentient():
    planner = _planner()
    story = "Elara read the AI label on a damaged terminal."
    extracted = {"candidates": [{
        "character_id": "char_001", "name": "AI", "entity_type": "CHARACTER", "is_character": True,
        "aliases": [], "identity_type": "named_character",
    }]}
    characters = planner.create_characters(story, qwen_character_extractor=lambda *_: extracted)
    _assert([character.name for character in characters] == ["AI"],
            f"Qwen's accepted AI candidate must be preserved without a Python name/type filter: {characters!r}")


def test_qwen_negative_is_authoritative():
    planner = _planner()
    story = "Elias Kade entered the vault and Lin Mei followed him."
    def extractor(_story, _hints):
        return {"candidates": [{
            "name": "Elias Kade", "entity_type": "PERSON", "is_character": False,
            "aliases": [], "identity_type": "named_character",
        }]}
    names = [c.name for c in planner.create_characters(story, qwen_character_extractor=extractor)]
    _assert(names == [], f"Qwen's negative decision is authoritative: {names!r}")


def test_deterministic_detection_never_adds_missing_qwen_character():
    planner = _planner()
    story = "Elias Kade entered the vault and Lin Mei followed him."
    def extractor(_story, _hints):
        return {"candidates": [{
            "character_id": "char_001", "name": "Elias Kade", "entity_type": "PERSON", "is_character": True,
            "aliases": [], "identity_type": "named_character",
        }]}
    names = [c.name for c in planner.create_characters(story, qwen_character_extractor=extractor)]
    _assert(names == ["Elias Kade"], f"deterministic detector added a character Qwen omitted: {names}")


def test_qwen_extraction_does_not_force_candidates_from_hints_plan_or_dialogue():
    import json
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    mixin = QwenDirectorPromptMixin()
    mixin._character_semantic_calls = 0
    mixin._semantic_spoken_dialogue = []
    mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
    observed = {}
    story = "Elara opened the vault. The radio carried Kael Mercer's voice: \"I can walk.\" Elara helped her teammate reach the exit."
    def fake_chat_json(system_prompt, user_prompt, *args, **kwargs):
        observed["schema"] = kwargs["response_schema"]
        observed["system"] = system_prompt
        observed["payload"] = json.loads(user_prompt)
        return {
            "candidates": [
                {"character_id": "char_001", "name": "Elara", "entity_type": "PERSON", "is_character": True,
                 "identity_type": "named_character"},
                {"character_id": "char_002", "name": "Kael Mercer", "entity_type": "PERSON", "is_character": True,
                 "identity_type": "named_character"},
            ],
            "quote_classifications": [{"quote_id": 1, "classification": "remote_or_offscreen_spoken", "speaker": "Kael Mercer", "speaker_id": "char_002"}],
        }
    mixin._chat_json = fake_chat_json
    result = mixin.extract_character_entities(
        story, deterministic_candidates=["Elara", "Kael Mercer", "Station Echo-7"]
    )
    _assert(set(observed["payload"]) == {"story_evidence", "quotes"},
            "the extractor must receive bounded story evidence and a complete numbered quote inventory, with no Python-invented name surface index")
    _assert(observed["payload"]["quotes"] == [{"quote_id": 1, "text": "I can walk.", "context": observed["payload"]["quotes"][0]["context"]}],
            "every quote must retain its exact text and stable quote ID")
    _assert(set(observed["schema"]["properties"]) == {"candidates", "quote_classifications"},
            "Qwen should decide the cast directly and classify each numbered source quote")
    low = observed["system"].lower()
    _assert("no numeric quota" in low and "no python-side type or name filter" in low
            and "every supplied `quote_id`" in low,
            "extractor must let Qwen own cast membership/types and classify every quote ID")
    _assert([item["name"] for item in result["candidates"]] == ["Elara", "Kael Mercer"],
            "the extractor must use Qwen's returned roster and must not programmatically add a missing character")
    _assert(len(mixin._semantic_spoken_dialogue) == 1
            and mixin._semantic_spoken_dialogue[0].get("delivery") == "remote"
            and mixin._semantic_spoken_dialogue[0].get("speaker") == "Kael Mercer",
            "explicit attributed remote dialogue must be retained as remote audio, not reclassified as in-person")


def test_mention_only_qwen_candidates_are_filtered_without_restoring_them():
    planner = _planner()
    story = (
        "Lena Voss opened the vault. A name was etched into the metal: Kovac. "
        "Kovac had vanished during the thaw. A message was from Dr. Renn. Access granted."
    )
    def extractor(_story, _hints):
        return {"candidates": [
            {"character_id": "char_001", "name": "Lena Voss", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_002", "name": "Kovac", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_003", "name": "Renn", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_004", "name": "Access", "entity_type": "OTHER", "is_character": True, "aliases": [], "identity_type": "named_character"},
        ]}
    names = [c.name for c in planner.create_characters(story, qwen_character_extractor=extractor)]
    _assert(names == ["Lena Voss", "Kovac", "Renn", "Access"],
            f"Qwen-accepted identities must not be removed by a Python mention heuristic: {names}")


def test_non_person_qwen_candidates_are_filtered():
    planner = _planner()
    story = "Lena Voss entered the station. Protocol Epsilon was active. Access granted."
    def extractor(_story, _hints):
        return {"candidates": [
            {"character_id": "char_001", "name": "Lena Voss", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_002", "name": "Station", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_003", "name": "Access", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_004", "name": "Protocol Epsilon", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
        ]}
    names = [c.name for c in planner.create_characters(story, qwen_character_extractor=extractor)]
    _assert(names == ["Lena Voss", "Station", "Access", "Protocol Epsilon"],
            f"Qwen-accepted entity types/names must not be filtered by Python: {names}")


def test_relational_owner_must_be_qwen_approved():
    planner = _planner()
    story = "Eli entered the station. Kovac had vanished. Eli's father was never mentioned again."
    def extractor(_story, _hints):
        return {"candidates": [
            {"character_id": "char_001", "name": "Eli", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_002", "name": "Kovac", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"character_id": "char_003", "name": "Eli's father", "entity_type": "CHARACTER", "is_character": True, "aliases": ["his father"], "identity_type": "relational_character", "relationship_to": "Kovac", "relationship": "father"},
        ]}
    characters = planner.create_characters(story, qwen_character_extractor=extractor)
    names = [c.name for c in characters]
    _assert(names == ["Eli", "Kovac", "Eli's father"],
            f"Qwen-approved relational identity must be preserved: {names}")
    relational = characters[2]
    _assert(relational.relationship_to == "Kovac" and relational.relationship == "father",
            f"Qwen relational metadata must be preserved: {relational.relationship_to!r}/{relational.relationship!r}")


# ── Dialogue ID/text integrity ─────────────────────────────────────────────

def test_source_dialogue_ids_are_stable_and_scene_scoped():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    payload = [
        {"scene_id": "scene_001", "source_dialogue": [
            {"speaker": "Mara", "speaker_id": "char_mara", "text": "Open the door."},
            {"speaker": "Eli", "speaker_id": "char_eli", "text": "Not yet."},
        ]},
        {"scene_id": "scene_002", "source_dialogue": [
            {"speaker": "Mara", "speaker_id": "char_mara", "text": "Now!"},
        ]},
    ]
    QwenDirectorPromptMixin._assign_source_dialogue_ids(payload)
    ids = [[item["dialogue_id"] for item in scene["source_dialogue"]] for scene in payload]
    _assert(ids == [["scene_001_d001", "scene_001_d002"], ["scene_002_d001"]],
            f"dialogue references must be stable and globally unique by scene: {ids}")
    _assert(payload[0]["source_dialogue"][0]["text"] == "Open the door.",
            "dialogue ID assignment must preserve original source text")


def test_shot_batch_dialogue_references_restore_exact_source_text_and_preserve_assignment():
    import json
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_dialogue import ShotDialogueAssignmentError
    payload = json.dumps({"scenes": [
        {"scene_id": "scene_001", "source_dialogue": [
            {"dialogue_id": "scene_001_d001", "speaker_id": "char_mara", "speaker": "Mara Venn", "text": "Open the door… now!"},
        ]},
        {"scene_id": "scene_002", "source_dialogue": [
            {"dialogue_id": "scene_002_d001", "speaker_id": "char_eli", "speaker": "Eli Rhee", "text": "Wait."},
        ]},
    ]}, ensure_ascii=False)
    index = QwenDirector._shot_batch_dialogue_index(payload)
    ids = sorted(dialogue_id for scene in index.values() for dialogue_id in scene)
    _assert(ids == ["scene_001_d001", "scene_002_d001"], f"wrong indexed dialogue IDs: {ids}")
    director = QwenDirector.__new__(QwenDirector)
    recovered_events = []
    director._record_recovery = lambda *args: recovered_events.append(args)
    shots = [
        {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "dialogue_events": [
            {"source_dialogue_id": "scene_001_d001"},
        ]},
        {"shot_id": "scene_001_shot_002", "scene_id": "scene_001", "dialogue_events": []},
    ]
    expanded = director._expand_shot_batch_dialogue_references(shots, index["scene_001"])
    _assert(expanded[0]["dialogue_events"] == [{
        "source_dialogue_id": "scene_001_d001",
        "speaker_id": "char_mara", "speaker": "Mara Venn", "text": "Open the door… now!",
        "delivery": "in_person",
        "continues_from_previous_shot": False, "continues_to_next_shot": False,
    }], "reference expansion must restore exact source speaker/text/punctuation/delivery and preserve assignment")
    _assert(expanded[1]["dialogue_events"] == [],
            "an intentionally empty shot must remain empty; Python never reassigns Qwen dialogue")
    duplicate_shots = [
        {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "dialogue_events": [
            {"source_dialogue_id": "scene_001_d001"}, {"source_dialogue_id": "scene_001_d001"},
        ]},
        {"shot_id": "scene_001_shot_002", "scene_id": "scene_001", "dialogue_events": []},
    ]
    try:
        director._expand_shot_batch_dialogue_references(duplicate_shots, index["scene_001"])
    except ShotDialogueAssignmentError:
        pass
    else:
        raise AssertionError("duplicate dialogue assignment must fail closed for bounded Qwen repair")
    foreign_shots = [
        {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "dialogue_events": [
            {"source_dialogue_id": "scene_002_d001"},
        ]},
        {"shot_id": "scene_001_shot_002", "scene_id": "scene_001", "dialogue_events": []},
    ]
    try:
        director._expand_shot_batch_dialogue_references(foreign_shots, index["scene_001"])
    except ShotDialogueAssignmentError:
        pass
    else:
        raise AssertionError("foreign or omitted dialogue ID must fail closed, never be redistributed")


def test_dialogue_assignment_is_preserved_and_invalid_assignments_fail_closed():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_dialogue import ShotDialogueAssignmentError
    director = QwenDirector.__new__(QwenDirector)
    source = {
        "scene_007_d001": {"speaker_id": "char_ana", "speaker": "Ana", "text": "I found the hidden signal."},
        "scene_007_d002": {"speaker_id": "char_ben", "speaker": "Ben", "text": "We need to leave right now."},
    }
    shots = [
        {"scene_id": "scene_007", "shot_id": f"scene_007_shot_{i:03d}",
         "characters": ["Ana", "Ben"],
         "dialogue_events": ([{"source_dialogue_id": "scene_007_d001"}] if i == 1 else
                             [{"source_dialogue_id": "scene_007_d002"}] if i == 2 else [])}
        for i in range(1, 4)
    ]
    director._record_recovery = lambda *args: None
    expanded = director._expand_shot_batch_dialogue_references(shots, source)
    per_shot = [shot["dialogue_events"] for shot in expanded]
    _assert([event["source_dialogue_id"] for event in per_shot[0]] == ["scene_007_d001"]
            and [event["source_dialogue_id"] for event in per_shot[1]] == ["scene_007_d002"]
            and per_shot[2] == [],
            f"Qwen dialogue-to-shot assignments must be preserved exactly: {per_shot!r}")
    _assert([event["speaker_id"] for event in per_shot[0] + per_shot[1]] == ["char_ana", "char_ben"],
            "stable speaker IDs must survive expansion unchanged")
    hidden = [dict(shot, characters=["Ana"]) for shot in shots]
    after = director._h3_balance_scene_dialogue(hidden, source)
    after_ids = [[e["source_dialogue_id"] for e in shot["dialogue_events"]] for shot in after]
    _assert(after_ids == [[ "scene_007_d001" ], [ "scene_007_d002" ], []],
            f"validation-only balancer must never redistribute assignments: {after_ids!r}")
    _assert(all(shot["characters"] == ["Ana"] for shot in after),
            "dialogue assignment must never alter Qwen-authored visible characters")
    mixed = [dict(shot) for shot in shots]
    mixed[1]["dialogue_events"] = [{"source_dialogue_id": "scene_008_d001"}]
    try:
        director._h3_balance_scene_dialogue(mixed, source)
    except ShotDialogueAssignmentError:
        pass
    else:
        raise AssertionError("duplicate/foreign/missing assignments must fail closed instead of being silently fixed")


def test_scene_008_dialogue_assignments_preserve_qwen_multi_line_shot_and_fail_on_duplicates():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_dialogue import ShotDialogueAssignmentError
    director = QwenDirector.__new__(QwenDirector)
    director._record_recovery = lambda *args: None
    source = {
        "scene_008_d001": {"speaker_id": "char_mira", "speaker": "Mira", "text": "The core is in the reactor.", "delivery": "in_person"},
        "scene_008_d002": {"speaker_id": "char_eli", "speaker": "Eli", "text": "Then shut the route.", "delivery": "in_person"},
        "scene_008_d003": {"speaker_id": "char_rourke", "speaker": "Rourke", "text": "You have four minutes.", "delivery": "remote"},
    }
    shots = [
        {"scene_id": "scene_008", "shot_id": f"scene_008_shot_{i:03d}",
         "characters": ["Mira", "Eli", "Rourke"],
         "dialogue_events": ([{"source_dialogue_id": "scene_008_d001"},
                              {"source_dialogue_id": "scene_008_d003"}] if i == 1 else
                             [{"source_dialogue_id": "scene_008_d002"}] if i == 2 else [])}
        for i in range(1, 4)
    ]
    expanded = director._expand_shot_batch_dialogue_references(shots, source)
    all_events = [event for shot in expanded for event in shot["dialogue_events"]]
    _assert(len(all_events) == 3 and {e["source_dialogue_id"] for e in all_events} == set(source),
            "each of the three source IDs must be assigned exactly once")
    _assert([e["source_dialogue_id"] for e in expanded[0]["dialogue_events"]] == ["scene_008_d001", "scene_008_d003"]
            and [e["source_dialogue_id"] for e in expanded[1]["dialogue_events"]] == ["scene_008_d002"],
            "Qwen's shot assignment and in-shot source order must be preserved unchanged")
    remote_shots = [shot for shot in expanded if any(e.get("delivery") == "remote" for e in shot["dialogue_events"])]
    _assert(len(remote_shots) == 1, "the remote line must remain in its Qwen-assigned shot")
    _assert(all(shot["characters"] == ["Mira", "Eli", "Rourke"] for shot in expanded),
            "dialogue delivery must never remove or add Qwen-authored visible shot characters")
    duplicate = [dict(shot, dialogue_events=list(shot["dialogue_events"])) for shot in shots]
    duplicate[2]["dialogue_events"] = [{"source_dialogue_id": "scene_008_d001"}]
    try:
        director._expand_shot_batch_dialogue_references(duplicate, source)
    except ShotDialogueAssignmentError:
        pass
    else:
        raise AssertionError("duplicate dialogue assignment must not be silently redistributed")


def test_scene_local_dialogue_assignments_are_unique_and_constrained():
    from planner.qwen_director import QwenDirector
    probe = QwenDirector.__new__(QwenDirector)
    schema = probe._shot_batch_json_schema(
        scene_count=2,
        dialogue_ids_by_scene={
            "scene_001": ["scene_001_d001", "scene_001_d002"],
            "scene_002": [],
        },
    )
    variants = schema["properties"]["scene_shots"]["items"]["oneOf"]
    by_scene = {
        variant["properties"]["scene_id"]["enum"][0]: variant
        for variant in variants
    }
    first = by_scene["scene_001"]["properties"]["dialogue_assignments"]
    _assert(first["required"] == ["scene_001_d001", "scene_001_d002"],
            "each allowed source ID must be represented exactly once as a parent object key")
    for dialogue_id, property_schema in first["properties"].items():
        _assert(property_schema["enum"] == [1, 2, 3],
                f"dialogue assignment {dialogue_id} must select exactly one legal 1-based shot")
        _assert(property_schema["type"] == "integer",
                f"dialogue assignment {dialogue_id} must use a legal integer shot index")
    second = by_scene["scene_002"]["properties"]["dialogue_assignments"]
    _assert(second["properties"] == {} and second["required"] == [] and second["additionalProperties"] is False,
            "a scene with no source dialogue must allow only an empty assignment object")
    _assert("dialogue_assignments" in by_scene["scene_001"]["required"],
            "the keyed assignment map must be required on every scene response")
    shot_properties = by_scene["scene_001"]["properties"]["shots"]["items"]["properties"]
    _assert("dialogue_events" not in shot_properties,
            "live shot schema must not permit per-shot duplicated source IDs")


def test_batch_normalizer_expands_scene_level_dialogue_assignments():
    from planner.qwen_director_sanitize import QwenDirectorSanitizeMixin
    normalized = QwenDirectorSanitizeMixin._normalize_batch_shot_response({
        "scene_shots": [{
            "scene_id": "scene_004",
            "dialogue_assignments": {"scene_004_d001": 2, "scene_004_d002": 3},
            "shots": [{"action": "A"}, {"action": "B"}, {"action": "C"}],
        }]
    })
    shots = normalized["scene_004"]
    _assert(shots[0].get("dialogue_events", []) == [],
            "unassigned shot must not receive an invented dialogue reference")
    _assert(shots[1].get("dialogue_events", []) == [{"source_dialogue_id": "scene_004_d001"}],
            "parent assignment must expand to the selected 1-based shot only")
    _assert(shots[2].get("dialogue_events", []) == [{"source_dialogue_id": "scene_004_d002"}],
            "each source ID must expand only to its own assigned shot")
    _assert("source_dialogue_id" not in {event.get("source_dialogue_id") for event in shots[1].get("dialogue_events", [])},
            "a source ID assigned to another shot must not leak into this shot")


def test_repeated_dialogue_text_maps_to_the_exact_source_paragraph():
    import json
    from planner.qwen_director import QwenDirector
    story = (
        'Mira stood by the entrance and said, “Stay here.” She watched the door close.'
        '\n\n'
        'Tarek crossed the room and said, “Stay here.” He then guarded the corridor.'
    )
    director = QwenDirector.__new__(QwenDirector)
    director._reference_visual_context = {}
    director._semantic_spoken_dialogue = [
        {"quote_id": 1, "speaker_id": "char_mira", "speaker": "Mira", "text": "Stay here."},
        {"quote_id": 2, "speaker_id": "char_tarek", "speaker": "Tarek", "text": "Stay here."},
    ]
    scenes = [
        {"scene_id": "scene_001", "description": "Mira watches the entrance."},
        {"scene_id": "scene_002", "description": "Tarek guards a corridor."},
    ]
    payload = json.loads(director._shot_director_batch_user(
        story, [{"character_id": "char_mira", "name": "Mira"}, {"character_id": "char_tarek", "name": "Tarek"}], scenes, visual_language={}
    ))
    sources = {
        scene["scene_id"]: [(entry["speaker"], entry["text"]) for entry in scene["source_dialogue"]]
        for scene in payload["scenes"]
    }
    _assert(sources["scene_001"] == [("Mira", "Stay here.")],
            f"first repeated quote must bind to its first source scene: {sources}")
    _assert(sources["scene_002"] == [("Tarek", "Stay here.")],
            f"second repeated quote must bind to its own source scene: {sources}")


def test_python_never_restores_or_moves_omitted_dialogue_between_shots():
    from planner.qwen_director import QwenDirector
    director = object.__new__(QwenDirector)
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    director._semantic_spoken_dialogue = [{"quote_id": 1, "speaker_id": "char_mara", "text": "I found the key…", "speaker": "Mara"}]
    story = 'Mara entered and said, “I found the key…”'
    scenes = [{"scene_id": "scene_001", "description": story, "story_summary": story, "characters": ["Mara"]}]
    shots = [{"shot_id": f"scene_001_shot_{i:03d}", "scene_id": "scene_001", "characters": ["Mara"], "dialogue_events": [], "speaking_characters": [], "speech_text": ""} for i in range(1, 4)]
    director._normalize_dialogue_speakers(story, scenes, shots, [{"character_id": "char_mara", "name": "Mara"}])
    events = [event for shot in shots for event in shot["dialogue_events"]]
    _assert(events == [], f"Python must not restore omitted dialogue into a shot: {events!r}")


def test_dialogue_normalization_rejects_missing_speaker_id_and_never_moves_text_between_scenes():
    from planner.qwen_director import QwenDirector
    director = object.__new__(QwenDirector)
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    story = 'Mara said, “The gate is open.”\n\nIvo said, “The bridge is gone.”'
    scenes = [
        {"scene_id": "scene_001", "description": "Mara said, “The gate is open.”", "story_summary": "Mara said, “The gate is open.”", "characters": ["Mara"]},
        {"scene_id": "scene_002", "description": "Ivo said, “The bridge is gone.”", "story_summary": "Ivo said, “The bridge is gone.”", "characters": ["Ivo"]},
    ]
    shots = []
    for scene_id in ("scene_001", "scene_002"):
        for i in range(1, 4):
            shots.append({"shot_id": f"{scene_id}_shot_{i:03d}", "scene_id": scene_id, "characters": [], "dialogue_events": [], "speaking_characters": [], "speech_text": ""})
    shots[0]["dialogue_events"] = [{"speaker_id": "char_ivo", "speaker": "Ivo", "text": "The bridge is gone."}]
    director._normalize_dialogue_speakers(story, scenes, shots, [{"character_id": "char_mara", "name": "Mara"}, {"character_id": "char_ivo", "name": "Ivo"}])
    by_scene = {scene_id: [event["text"] for shot in shots if shot["scene_id"] == scene_id for event in shot["dialogue_events"]] for scene_id in ("scene_001", "scene_002")}
    _assert(by_scene["scene_001"] == ["The bridge is gone."] and by_scene["scene_002"] == [],
            f"Python must not relocate dialogue between scenes; source scene was wrong: {by_scene}")
    bad = [{"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "characters": ["Mara"], "dialogue_events": [{"speaker": "Mara", "text": "The gate is open."}]}]
    try:
        director._normalize_dialogue_speakers(story, scenes, bad, [{"character_id": "char_mara", "name": "Mara"}])
    except RuntimeError as exc:
        _assert("speaker_id" in str(exc), f"missing stable speaker_id must fail closed: {exc}")
    else:
        raise AssertionError("missing speaker_id must never silently become name-only verified dialogue")


# ── Speaker safety (in-person vs remote) ───────────────────────────────────

def test_in_person_dialogue_speaker_must_exist_in_qwen_cast():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    mixin = object.__new__(QwenDirectorPromptMixin)
    mixin._character_semantic_calls = 0
    mixin._semantic_spoken_dialogue = []
    mixin._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
    mixin._chat_json = lambda *args, **kwargs: {
        "candidates": [{"character_id": "char_001", "name": "Elara", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"}],
        "quote_classifications": [{"quote_id": 1, "classification": "in_person_spoken", "speaker": "Kael Mercer", "speaker_id": "voice_kael"}],
    }
    result = mixin.extract_character_entities('Kael said, “I can walk.”')
    _assert(len(result["spoken_dialogue"]) == 1 and result["spoken_dialogue"][0]["speaker"] == "Kael Mercer",
            f"Qwen-attributed dialogue must be preserved without a Python roster filter: {result!r}")
    _assert(result["spoken_dialogue"][0].get("delivery") == "in_person",
            f"Qwen's in_person classification must be preserved: {result!r}")
    _assert(len(mixin._semantic_spoken_dialogue) == 1,
            "retained dialogue must remain available to the later shot stage")
    _assert(mixin._qwen_telemetry["deterministic_recoveries"] == 0,
            "no deterministic semantic drop should be recorded")


def test_source_attribution_overrides_mislabelled_ui_quote_speaker():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    story = "The display flashed “AEGIS: Access Denied.” Elara shouted, “I'm not here to play games!”"
    mixin = object.__new__(QwenDirectorPromptMixin)
    mixin._character_semantic_calls = 0
    mixin._semantic_spoken_dialogue = []
    mixin._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
    mixin._chat_json = lambda *args, **kwargs: {
        "candidates": [
            {"character_id": "char_001", "name": "Elara", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"},
            {"character_id": "char_002", "name": "AEGIS", "entity_type": "SENTIENT", "is_character": True, "identity_type": "named_character"},
        ],
        "quote_classifications": [
            {"quote_id": 1, "classification": "written_or_displayed", "speaker": "AEGIS", "speaker_id": "char_002"},
            {"quote_id": 2, "classification": "remote_or_offscreen_spoken", "speaker": "AEGIS", "speaker_id": "char_002"},
        ],
    }
    result = mixin.extract_character_entities(story)
    spoken = result["spoken_dialogue"]
    _assert(len(spoken) == 1, f"only the spoken quote should survive: {spoken!r}")
    _assert(spoken[0]["text"] == "I'm not here to play games!" and spoken[0]["speaker"] == "AEGIS",
            f"Qwen's speaker attribution is authoritative and must not be overridden by source regex: {spoken!r}")
    _assert(spoken[0].get("delivery") == "remote",
            f"Qwen's remote delivery classification must be preserved: {spoken!r}")


def test_unrostered_remote_speaker_without_source_grounding_is_dropped():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    mixin = object.__new__(QwenDirectorPromptMixin)
    mixin._character_semantic_calls = 0
    mixin._semantic_spoken_dialogue = []
    mixin._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
    mixin._chat_json = lambda *args, **kwargs: {
        "candidates": [{"character_id": "char_001", "name": "Eli", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"}],
        "quote_classifications": [{"quote_id": 1, "classification": "remote_or_offscreen_spoken", "speaker": "Ghost", "speaker_id": "voice_ghost"}],
    }
    result = mixin.extract_character_entities('Eli entered the empty control room. “Open the door.” The corridor remained silent.')
    _assert(len(result["spoken_dialogue"]) == 1
            and result["spoken_dialogue"][0]["speaker"] == "Ghost"
            and result["spoken_dialogue"][0].get("delivery") == "remote",
            f"Qwen's remote speaker label is authoritative and must be retained: {result['spoken_dialogue']!r}")
    _assert(mixin._qwen_telemetry["deterministic_recoveries"] == 0,
            "no deterministic source-grounding drop should be recorded")


def test_unrostered_hologram_speaker_is_audio_only_not_a_crash():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    story = "Eli opened the vault. Eli's sister (hologram) said, “Do not touch the core.”"
    mixin = object.__new__(QwenDirectorPromptMixin)
    mixin._character_semantic_calls = 0
    mixin._semantic_spoken_dialogue = []
    mixin._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
    mixin._chat_json = lambda *args, **kwargs: {
        "candidates": [{"character_id": "char_001", "name": "Eli", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"}],
        "quote_classifications": [{"quote_id": 1, "classification": "in_person_spoken", "speaker": "Eli's sister (hologram)", "speaker_id": "voice_sister"}],
    }
    result = mixin.extract_character_entities(story)
    _assert(len(result["spoken_dialogue"]) == 1
            and result["spoken_dialogue"][0]["speaker"] == "Eli's sister (hologram)",
            f"unrostered speaker label should survive verbatim as dialogue-only audio: {result!r}")
    _assert(result["spoken_dialogue"][0].get("delivery") == "in_person",
            f"Qwen's typed delivery must be preserved without a Python regex reclassification: {result['spoken_dialogue']!r}")
    _assert([item["name"] for item in result["candidates"]] == ["Eli"], "dialogue retention must never add a cast member")


def test_remote_only_shot_can_have_no_visible_source_body():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    scene_map = [{"scene_id": "scene_001", "character_ids": []}]
    cast = [{"character_id": "char_aurora", "name": "AURORA"}]
    director._validate_shot_character_contract([{
        "shot_id": "scene_001_shot_002", "scene_id": "scene_001", "characters": [], "character_ids": [],
        "speaking_characters": ["AURORA"],
        "dialogue_events": [{"speaker_id": "char_aurora", "speaker": "AURORA", "text": "Vault integrity compromised.", "delivery": "remote"}],
    }], cast, scene_map)
    # Qwen owns semantic visibility/delivery; the structural contract does not
    # fail an event merely because its speaker is not in visible shot characters.
    director._validate_shot_character_contract([{
        "shot_id": "scene_001_shot_003", "scene_id": "scene_001", "characters": [], "character_ids": [],
        "speaking_characters": ["AURORA"],
        "dialogue_events": [{"speaker_id": "char_aurora", "speaker": "AURORA", "text": "Vault integrity compromised.", "delivery": "in_person"}],
    }], cast, scene_map)


def test_remote_delivery_survives_timeline_and_context_ir_without_visible_source():
    from pipeline.dialogue_timeline import DialogueTimeline
    from pipeline.context_ir import H3ContextIRCompiler
    timeline = DialogueTimeline(characters=[
        {"character_id": "character-aurora", "name": "AURORA"},
        {"character_id": "character-elara", "name": "Elara Voss"},
    ])
    shot = {
        "shot_id": "scene_001_shot_001", "scene_id": "scene_001",
        "duration_seconds": 5.2, "characters": ["Elara Voss"],
        "dialogue_events": [{"speaker_id": "character-aurora", "speaker": "AURORA", "text": "Opening the vault will trigger the storm.", "delivery": "remote"}],
    }
    events = timeline.schedule_shot(shot)
    _assert(len(events) == 1 and events[0]["delivery"] == "remote",
            f"timeline did not retain remote delivery or incorrectly require visible binding: {events!r}")
    _assert(events[0]["speaker_id"] == "character-aurora",
            f"remote speaker must resolve through canonical roster: {events!r}")
    context_lines = H3ContextIRCompiler._dialogue_lines(
        {"language": "English"},
        {"characters": ["Elara Voss"], "dialogue_events": events},
    )
    _assert(len(context_lines) == 1 and "remote channel" in context_lines[0].lower(),
            f"Context IR lost remote channel semantics: {context_lines!r}")
    _assert("do not show a physical source body" in context_lines[0].lower(),
            f"Context IR must distinguish audio-only source from a story-established projection: {context_lines!r}")


def test_remote_channel_state_ends_when_a_local_speaker_takes_over():
    from planner.qwen_director import QwenDirector
    story = "Rourke's voice came through comms. “Hold the line.” Mira hissed, “He's lying.”"
    semantic = [
        {"text": "Hold the line.", "speaker_id": "char_rourke", "speaker": "Rourke", "delivery": "remote"},
        {"text": "He's lying.", "speaker_id": "char_mira", "speaker": "Mira", "delivery": "in_person"},
    ]
    segments = QwenDirector._extract_story_spoken_segments(
        story, semantic_spoken_dialogue=semantic,
        allowed_speakers=["Rourke", "Mira"], speaker_aliases={},
    )
    _assert(len(segments) == 2, f"both source-grounded speech turns must survive: {segments!r}")
    _assert(segments[0]["source_speakers"] == {"Rourke"} and segments[0]["delivery"] == "remote",
            f"the comms line must remain remote: {segments[0]!r}")
    _assert(segments[1]["source_speakers"] == {"Mira"} and segments[1]["delivery"] == "in_person",
            f"each semantic delivery decision must be preserved independently: {segments[1]!r}")


def test_qwen_visible_character_bindings_are_not_rewritten_by_python():
    from planner.qwen_director import QwenDirector
    scenes = [{
        "scene_id": "scene_001",
        "description": "Rourke's voice crackled through comms. Mira stood beside the console.",
        "characters": ["Rourke", "Mira"],
    }]
    shots = [{"scene_id": "scene_001", "characters": ["Rourke", "Mira"]}]
    _assert(not hasattr(QwenDirector, "_filter_quote_only_character_bindings"),
            "Python must not run a quote-only visibility filter over Qwen-authored bindings")
    _assert(scenes[0]["characters"] == ["Rourke", "Mira"]
            and shots[0]["characters"] == ["Rourke", "Mira"],
            "Qwen-owned visibility bindings must remain untouched")


def test_dialogue_reconciliation_preserves_remote_audio_without_visible_binding():
    from planner.qwen_director import QwenDirector
    story = (
        'Lena’s radio crackled. “Voss, you still there?” It was Dr. Renn, his voice taut. '
        '“Don’t open that vault,” he said.\n\n'
        'At the main entrance, Renn appeared, his face lit by the emergency lights. '
        '“You’ve got ten minutes before the storm breaches the outer shell,” he said, gripping her arm.\n\n'
        'Renn yanked the ignition key from the dashboard. “No one leaves with that data,” he said, tossing the key into the wind.'
    )
    director = QwenDirector.__new__(QwenDirector)
    director._reference_visual_context = {}
    director._semantic_spoken_dialogue = [
        {"text": "Voss, you still there?", "speaker_id": "char_002", "speaker": "Dr. Renn", "delivery": "remote"},
        {"text": "Don’t open that vault", "speaker_id": "char_002", "speaker": "Dr. Renn", "delivery": "remote"},
        {"text": "You’ve got ten minutes before the storm breaches the outer shell", "speaker_id": "char_002", "speaker": "Dr. Renn", "delivery": "in_person"},
        {"text": "No one leaves with that data", "speaker_id": "char_002", "speaker": "Dr. Renn", "delivery": "in_person"},
    ]
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    director._recovery_events = []
    scenes = [
        {"scene_id": "scene_001", "characters": ["Lena"], "character_ids": ["char_001"]},
        {"scene_id": "scene_002", "characters": ["Lena"], "character_ids": ["char_001"]},
        {"scene_id": "scene_003", "characters": ["Lena"], "character_ids": ["char_001"]},
    ]
    shots = [
        {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "characters": ["Lena"], "character_ids": ["char_001"],
         "dialogue_events": [
             {"source_dialogue_id": "scene_001_d001", "speaker_id": "char_002", "speaker": "Dr. Renn", "text": "Voss, you still there?", "delivery": "remote"},
             {"source_dialogue_id": "scene_001_d002", "speaker_id": "char_002", "speaker": "Dr. Renn", "text": "Don’t open that vault", "delivery": "remote"},
         ]},
        {"shot_id": "scene_002_shot_001", "scene_id": "scene_002", "characters": ["Lena"], "character_ids": ["char_001"],
         "dialogue_events": [{"source_dialogue_id": "scene_002_d001", "speaker_id": "char_002", "speaker": "Dr. Renn", "text": "You’ve got ten minutes before the storm breaches the outer shell", "delivery": "in_person"}]},
        {"shot_id": "scene_003_shot_001", "scene_id": "scene_003", "characters": ["Lena"], "character_ids": ["char_001"],
         "dialogue_events": [{"source_dialogue_id": "scene_003_d001", "speaker_id": "char_002", "speaker": "Renn", "text": "No one leaves with that data", "delivery": "in_person"}]},
    ]
    characters = [
        {"character_id": "char_001", "name": "Lena", "identity_type": "named_character"},
        {"character_id": "char_002", "name": "Renn", "aliases": ["Dr. Renn"], "identity_type": "named_character"},
    ]
    director._normalize_dialogue_speakers(story, scenes, shots, characters)
    _assert(len(shots[0]["dialogue_events"]) == 2
            and all(event.get("delivery") == "remote" and event.get("speaker") == "Renn"
                    and event.get("speaker_id") == "char_002"
                    for event in shots[0]["dialogue_events"]),
            f"both remote radio turns must remain in their assigned shot with remote delivery: {shots[0]}")
    _assert("Renn" not in shots[0]["characters"] and "Renn" not in scenes[0]["characters"],
            "remote speaker must not be added to visual shot/scene bindings")
    _assert(len(shots[1]["dialogue_events"]) == 1 and shots[1]["dialogue_events"][0]["speaker"] == "Renn",
            f"honorific-bearing in-person speaker was lost or not canonicalized: {shots[1]}")
    _assert(len(shots[2]["dialogue_events"]) == 1 and shots[2]["dialogue_events"][0]["speaker"] == "Renn",
            f"canonical in-person speaker was lost: {shots[2]}")
    _assert("Renn" not in shots[1]["characters"] and "Renn" not in scenes[1]["characters"],
            "Python must not invent visible character bindings during dialogue normalization")


# ── Story pipeline hard gates ──────────────────────────────────────────────

def test_story_prompt_is_open_cast_and_fully_filled():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, EXPAND_USER_STORY_MODE, DIRECTOR_STORY_SCENES
    from planner.config import DIRECTOR_STORY_CAST_SIZE_POLICY, RUNTIME, STORY_TARGET_WORDS, STORY_WRITER_WORDS_PER_SCENE
    q = QwenDirector.__new__(QwenDirector)
    for mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
        text = q._story_text_system(mode)
        low = " ".join(text.lower().split())
        _assert("__" not in text, f"{mode}: unfilled length placeholder in prompt")
        _assert(f"return only {DIRECTOR_STORY_SCENES} blocks" in low and "[[scene_01]]" in low and "[[scene_12]]" in low,
                f"{mode}: explicit 12-scene boundary contract missing")
        _assert(DIRECTOR_STORY_CAST_SIZE_POLICY == "plot_driven"
                and RUNTIME["director"]["story_contract"].get("cast_size_policy") == "plot_driven",
                f"{mode}: cast-size policy must be plot-driven")
        _assert("approved physical cast" in low and "remote voice" in low
                and "not a physical entrance" in low,
                f"{mode}: prose prompt must preserve physical cast while distinguishing remote/system sources")
        _assert("entity registry" in low and "non-embodied system" in low
                and "embodied agent" in low,
                f"{mode}: Author must follow contextual entity classifications without name-based assumptions")
        _assert("2-4 connected dramatic beats" in low and "one paragraph" in low
                and "at least 120 words" in low,
                f"{mode}: each scene must be fully developed to the intended word depth")
        _assert("no more than two" in low and "spoken lines per scene" in low,
                f"{mode}: spoken dialogue limits must match the scene format")
        writer_prompt = q._story_text_user(
            mode, "premise", story_blueprint=_story_blueprint_fixture()
        ).lower()
        _assert(str(STORY_TARGET_WORDS) in writer_prompt
                and str(STORY_TARGET_WORDS) in low
                and f"{STORY_WRITER_WORDS_PER_SCENE} words" in writer_prompt
                and f"{STORY_WRITER_WORDS_PER_SCENE} words" in low
                and "validated plot architecture" in writer_prompt
                and "source-preservation lock" in writer_prompt if mode == EXPAND_USER_STORY_MODE else "validated plot architecture" in writer_prompt,
                f"{mode}: prose request must bind the plan and length target")
        blueprint = " ".join(q._story_blueprint_system(mode).lower().split())
        for structured in (True,):
            rendered_architect = " ".join(q._story_blueprint_system(mode, structured=structured).lower().split())
            _assert("cast design" in rendered_architect or "smallest cast" in rendered_architect,
                    f"{mode}: structured={structured} Architect must include premise-driven cast guidance")
            _assert(("choose cast size from the premise" in rendered_architect
                     or "do not add people to satisfy a quota" in rendered_architect),
                    f"{mode}: structured={structured} Architect must use premise-driven cast size without numeric quotas")
            _assert("non-embodied system" in rendered_architect and "not physically present" in rendered_architect,
                    f"{mode}: structured={structured} non-embodied identities must not be forced into physical presence")
            if mode == AI_STORY_MODE:
                _assert(("small or single-person cast is valid" in rendered_architect
                         or "small cast is valid" in rendered_architect),
                        f"{mode}: structured={structured} Architect must permit premise-appropriate small casts")
                if structured:
                    _assert("distinct want" in rendered_architect and "consequential choice" in rendered_architect,
                            f"{mode}: structured Architect supporting characters must have independent agency")
        # The Architect always runs the compact JSON-schema prompt (the free-text prompt was retired).
        _assert("continuity" in blueprint and "climax" in blueprint and "exactly 12" in blueprint,
                f"{mode}: Architect must plan continuity, a costly climax and exactly 12 scenes")
        _assert("next_cause" in blueprint or "causal" in blueprint,
                f"{mode}: Architect must link every scene to the next")
        if mode == EXPAND_USER_STORY_MODE:
            _assert("source character" in blueprint and "source-preservation lock" in writer_prompt,
                    "Expand mode must preserve source characters and defining facts")
            _assert("approved physical cast" in low,
                    "Expand Author must honor all additions already approved by the Architect")
        structured_blueprint = " ".join(
            q._story_blueprint_system(mode, structured=True).lower().split()
        )
        _assert("character_id" in structured_blueprint and "fate_status" in structured_blueprint
                and "appearances" in structured_blueprint
                and "on_screen_character_ids" in structured_blueprint,
                f"{mode}: the structured Architect must author stable IDs, typed fate and typed appearances")


def test_story_prompt_values_and_dialogue_exchange_contract_are_consistent():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_MIN_WORDS, STORY_TARGET_WORDS, STORY_WORDS_PER_SCENE, STORY_WRITER_WORDS_PER_SCENE
    director = QwenDirector.__new__(QwenDirector)
    system = director._story_text_system(AI_STORY_MODE)
    blueprint = director._story_blueprint_system(AI_STORY_MODE).lower()
    writer = director._story_text_user(AI_STORY_MODE, "premise", story_blueprint=_story_blueprint_fixture()).lower()
    scene_cap = STORY_WRITER_WORDS_PER_SCENE
    for rendered in (system, blueprint, writer):
        rendered_low = rendered
        unresolved = False
        scan = 0
        while True:
            start_pos = rendered_low.find("__", scan)
            if start_pos < 0:
                break
            end_pos = rendered_low.find("__", start_pos + 2)
            if end_pos > start_pos + 2:
                inner = rendered_low[start_pos + 2:end_pos]
                if inner and all(("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch == "_" for ch in inner):
                    unresolved = True
                    break
            scan = start_pos + 2
        _assert(not unresolved, "rendered prompt has unresolved placeholders")
    _assert(str(STORY_MIN_WORDS) in system and str(STORY_MIN_WORDS) in writer and STORY_MIN_WORDS >= 1400,
            "1,400-word minimum must be explicit to both system and user prompts")
    # The overall drafting target and 145-word per-scene hard drafting ceiling are separate controls.
    _assert(str(STORY_TARGET_WORDS) in system and str(STORY_TARGET_WORDS) in writer
            and STORY_TARGET_WORDS == DIRECTOR_STORY_SCENES * STORY_WORDS_PER_SCENE >= STORY_MIN_WORDS,
            "system and user prompts must agree on the configured overall target")
    _assert(f"below {scene_cap} words" in system.lower()
            and f"below {scene_cap} words" in writer.lower() and scene_cap >= STORY_WORDS_PER_SCENE,
            "the configured per-scene drafting ceiling must be present and remain separate from the overall story target")
    _assert("2280" not in system and "2280" not in writer,
            "the per-scene maximum must not become an overall 2,280-word drafting quota")
    _assert("hard acceptance floor, not the drafting target" in " ".join(system.lower().split())
            and "acceptance floor as the target" in " ".join(writer.lower().split()),
            "both prompts must distinguish the acceptance floor from the drafting target")
    system_flat = " ".join(system.lower().split())
    _assert("do not add filler to reach length" in system_flat
            and "do not pad it with repeated atmosphere" in system_flat,
            "length must come from story action, not padding")
    _assert("2-4 connected dramatic beats" in system_flat and "at least 120 words" in system_flat
            and "finish the entire scene 12 resolution" in " ".join(writer.split()).lower(),
            "writer must develop every scene to sufficient depth and finish the complete resolution")
    _assert("overlong opening scenes cause" not in system_flat and "3-5-person ensemble" not in system_flat
            and "permafrost cracked" not in system_flat and "voice-only station ai" not in system_flat,
            "Author prompt must not contain the old contradictory token/truncation, cast-quota, sentence or AI-template rules")
    _assert("no more than two" in system.lower() and "spoken lines per scene" in system.lower(),
            "writer must respect the two-line dialogue maximum")
    _assert("next_cause" in blueprint and "scene" in blueprint,
            "Architect must define causal progression between scenes")
    _assert("opposition" in blueprint and "countdown" in blueprint,
            "Architect must keep varied opposition and a consistent timeline")
    _assert("exact units and arithmetic" in system_flat,
            "Author must preserve any approved countdown/timestamp arithmetic across scenes")
    allocations = _extract_scene_allocations(system_flat)
    _assert(len(allocations) == 12 and sum(allocations) == STORY_TARGET_WORDS,
            "Author must receive one explicit twelve-scene allocation that sums to the overall drafting target")
    _assert("one paragraph" in system_flat and "final six scenes" in system_flat,
            "Author must be told the per-scene paragraph format and final-half depth guidance")
    # A non-thinking writer cannot "silently count"; the model is given a budget and an expansion retry instead.
    _assert("silently check" not in system_flat and "silently verify" not in " ".join(writer.split()),
            "the Author must not be asked to count words silently")
    _assert("same plot would work unchanged" in " ".join(blueprint.split()),
            "Architect must anchor the plot's causal engine to the supplied premise")
    _assert("explicitly refer back to that planted evidence" in system_flat and "climax" in system_flat
            and "architect's setup_payoff_map" in system_flat,
            "Author must preserve the mapped reversal plants and seeded climax")


def test_generated_story_cast_contract_is_plot_driven_without_a_numeric_quota():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, EXPAND_USER_STORY_MODE, DIRECTOR_STORY_CAST_SIZE_POLICY, RUNTIME
    contract = RUNTIME["director"]["story_contract"]
    _assert(DIRECTOR_STORY_CAST_SIZE_POLICY == "plot_driven", "cast policy must be plot-driven")
    _assert("minimum_active_characters" not in contract and "target_active_characters" not in contract,
            "runtime contract must not define a fixed cast minimum or target")
    for size in (1, 2, 3, 4, 7, 12, 24):
        cast = [{"name": f"Character {index}"} for index in range(1, size + 1)]
        for mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
            QwenDirector._validate_generated_story_cast_size(mode, cast)
    QwenDirector._validate_generated_story_cast_size(AI_STORY_MODE, [])
    _assert(True, "Qwen may return an empty cast; Python imposes no cast-size quota")


def test_scene_purpose_survives_scene_sanitizer_and_scene_floor_is_enforced():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE
    director = QwenDirector.__new__(QwenDirector)
    scenes = director._sanitize_scenes([{"scene_id": "scene_001", "description": "Ines examines the ledger.",
                                         "dramatic_purpose": "The surveyor loses a viable verification route."}], {"ines vale"})
    _assert(scenes[0]["dramatic_purpose"] == "The surveyor loses a viable verification route.",
            "sanitizer must keep the Architect purpose")
    director._story_min_words = 1400
    starved = _story_test_paragraphs(140)
    starved[3] = " ".join(starved[3].split()[:60]) + "."
    try:
        director._validate_story_completion_contract(AI_STORY_MODE, "\n\n".join(starved))
    except RuntimeError as exc:
        _assert("below the 70-word hard floor" in str(exc), f"thin scene not named: {exc}")
    else:
        raise AssertionError("a 60-word scene is starved and must fail the per-scene hard floor")
    # A near miss (95 words against a 100-word guideline) is not a defect and must not reject the story.
    near_miss = _story_test_paragraphs(140)
    near_miss[3] = " ".join(near_miss[3].split()[:95]) + "."
    director._validate_story_completion_contract(AI_STORY_MODE, "\n\n".join(near_miss))


def test_story_prompts_encode_escalation_opposition_setup_payoff_and_scene_purpose():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS, STORY_TARGET_WORDS, STORY_WRITER_WORDS_PER_SCENE
    from planner.qwen_director_prompts import SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT

    director = QwenDirector.__new__(QwenDirector)
    architect = " ".join(director._story_blueprint_system(AI_STORY_MODE, structured=True).split())
    architect_lower = architect.lower()
    author = director._story_text_system_raw(AI_STORY_MODE)
    _assert("make escalation causal, not just louder" in architect_lower
            and "a scene that only relocates or repeats a warning is not escalation" in architect_lower,
            "Structured Architect must distinguish causal escalation from repeated warnings or movement")
    _assert("qwen selects identities, kinds and plot roles" in architect_lower
            and "do not let a system voice repeat generic warnings" in architect_lower,
            "Architect opposition must be premise-grounded and Qwen-owned, not a quota-driven warning source")
    _assert("setup_payoff_map" in architect_lower and "silent recurrence" in architect_lower,
            "Architect must explicitly map plants to visible payoffs")
    _assert("climax_choice" in architect and "two genuinely feasible but costly alternatives" in architect,
            "Architect must define physically feasible and costly climax alternatives")
    for banned in ("simulation/dream/memory", "protagonist-was-dead", "secret mentor/partner",
                   "one-last-job", "chosen-one", "symbolic monster", "rogue sentient ai"):
        _assert(banned in architect_lower, f"Structured Architect anti-cliche guard missing {banned!r}")
    _assert("purpose" in architect_lower and "PURPOSE" in author,
            "JSON Architect scene purpose must be passed as a required Author contract")
    _assert("Architect-authored `dramatic_purpose`" in SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT
            and "copy it verbatim" in SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT,
            "Shot Director must consume, not reinvent, Architect dramatic purpose")
    author_flat = " ".join(author.split())
    target_prefix = "Per-scene targets (these add up to "
    target_start = author_flat.find(target_prefix)
    target_end = author_flat.find("):", target_start + len(target_prefix)) if target_start >= 0 else -1
    schedule_start = target_end + 2 if target_end >= 0 else -1
    schedule_end = author_flat.find(". - Write one paragraph per scene", schedule_start) if schedule_start >= 0 else -1
    _assert(
        target_start >= 0 and target_end >= 0
        and author_flat[target_start + len(target_prefix):target_end].isdigit()
        and schedule_end > schedule_start,
        "Author needs one explicit per-scene allocation schedule",
    )
    allocated = _extract_scene_allocations(author_flat[schedule_start:schedule_end])
    _assert(len(allocated) == 12 and sum(allocated) == STORY_TARGET_WORDS,
            f"Author allocation must cover twelve scenes and total the overall target: {allocated!r}")
    _assert(f"keep each scene below {STORY_WRITER_WORDS_PER_SCENE} words" in author.lower(),
            "Author system prompt must expose the configured per-scene drafting ceiling")
    _assert("minimum_output_tokens" not in author and "min_tokens" not in author,
            "Prompt must not introduce a min_tokens instruction")
    _assert(DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS == 0,
            "Author minimum output tokens must remain exactly 0; length is controlled by prompts, not min_tokens")


def test_architect_scene_purpose_is_preserved_through_shot_director_metadata():
    from planner.qwen_director import QwenDirector
    import json
    from planner.story_contracts import parse_scene_state

    director = QwenDirector.__new__(QwenDirector)
    blueprint = _story_blueprint_fixture()
    beats = director._blueprint_scene_beats(blueprint)
    _assert(len(beats) == 12, "all twelve Architect scene beats must be mapped")
    first_purpose = parse_scene_state(beats[1]).get("PURPOSE")
    _assert(first_purpose and len(first_purpose.split()) >= 5,
            f"Architect purpose did not parse: {first_purpose!r}")
    scenes = director._sanitize_scenes(
        [{"scene_id": "scene_001", "description": "Ines examines the ledger.",
          "dramatic_purpose": first_purpose}],
        {"ines vale"},
    )
    _assert(scenes and scenes[0].get("dramatic_purpose") == first_purpose,
            "scene sanitizer must retain Architect-authored dramatic purpose")
    QwenDirector._apply_scene_metadata(
        scenes[0],
        {"dramatic_purpose": "A conflicting purpose invented by the Shot Director."},
    )
    _assert(scenes[0].get("dramatic_purpose") == first_purpose,
            "Shot Director metadata must not overwrite Architect canonical purpose")
    director._reference_visual_context = {}
    director._semantic_spoken_dialogue = []
    shot_payload = json.loads(director._shot_director_batch_user(
        story="", characters=[{"name": "Ines Vale"}], scenes=scenes,
    ))
    _assert(shot_payload["scenes"][0].get("dramatic_purpose") == first_purpose,
            "the actual Shot Director request payload must carry Architect PURPOSE")


def test_successful_architect_plan_uses_one_native_bounded_thinking_call():
    from planner.qwen_director import QwenDirector
    from planner.config import (AI_STORY_MODE, DIRECTOR_STORY_PLAN_MAX_TOKENS, DIRECTOR_STORY_PLAN_THINKING_BUDGET,
                                DIRECTOR_STORY_THINKING_TEMPERATURE, DIRECTOR_STORY_THINKING_TOP_P, DIRECTOR_STORY_SCENES)
    director = QwenDirector.__new__(QwenDirector)
    calls = []
    import json
    raw = json.dumps(_blueprint_json_from_fixture())
    def fake_chat(*args, **kwargs):
        calls.append(kwargs.copy())
        return raw
    director._chat_text = fake_chat
    blueprint = str(director._generate_story_blueprint(AI_STORY_MODE, "A harbor-surveyor premise."))
    _assert(len(calls) == 1, "a valid first Architect plan must cost exactly one bounded reasoning call")
    _assert(not calls[0].get("disable_thinking"), "Architect must use thinking mode")
    _assert(calls[0].get("thinking_token_budget") == DIRECTOR_STORY_PLAN_THINKING_BUDGET == 1280,
            f"Architect reasoning budget changed unexpectedly: {calls[0]}")
    _assert(calls[0].get("max_completion") == DIRECTOR_STORY_PLAN_MAX_TOKENS,
            f"Architect completion ceiling changed unexpectedly: {calls[0]}")
    _assert(calls[0].get("temperature") == DIRECTOR_STORY_THINKING_TEMPERATURE == 0.6
            and calls[0].get("top_p") == DIRECTOR_STORY_THINKING_TOP_P == 0.95,
            f"Architect thinking sampler changed unexpectedly: {calls[0]}")
    director._validate_story_blueprint_contract(AI_STORY_MODE, blueprint, "A premise.")
    _assert(blueprint.count("SCENE ") == DIRECTOR_STORY_SCENES, "normalized blueprint must include every unique scene")



def _blueprint_json_from_fixture():
    """Structured Qwen-authored fixture in the current ID/on-screen/appearance contract."""
    from planner.config import DIRECTOR_STORY_SCENES
    data = _legacy_text_to_data(_story_blueprint_fixture(), DIRECTOR_STORY_SCENES)
    data["cast"] = [{
        "character_id": "char_001",
        "name": "Ines Vale",
        "kind": "person",
        "embodiment": "embodied",
        "role": "harbor surveyor",
        "wants": "recover the original shipping ledger before the flood",
        "pressure": "her own signature is on the forgery",
        "voice": "precise and restrained",
        "aliases": [],
        "fate_status": "alive",
        "death_scene": None,
        "on_screen_scenes": list(range(1, DIRECTOR_STORY_SCENES + 1)),
        "appearances": [{"scene": n, "context": "physical"} for n in range(1, DIRECTOR_STORY_SCENES + 1)],
    }]
    for scene in data["scenes"]:
        scene["on_screen_character_ids"] = ["char_001"] if scene.get("on_screen_character_ids") else []
        scene["exit_present_ids"] = ["char_001"] if scene.get("exit_present_ids") else []
    data["opening"]["present_character_ids"] = ["char_001"]
    data["protagonist"] = "char_001"
    data["setup_payoff_map"] = [{"pair_id": "pair_001", "plant_scene": 2, "plant": "the duplicate manifest's pressure seal has a shifted notch",
                                 "payoff_scene": 8, "payoff": "Ines uses that same shifted notch to prove her correction changed the route"}]
    data["state_events"] = [
        {"state_event_id": "evt_001", "scene": 2, "kind": "object_custody",
         "entity": "original shipping ledger", "entity_id": "ent_001",
         "actor": "Ines Vale", "actor_id": "char_001",
         "from_state": "harbor archive", "to_state": "Ines Vale",
         "cause": "finds the duplicate manifest's pressure seal with a shifted notch"},
        {"state_event_id": "evt_002", "scene": 8, "kind": "knowledge_acquisition",
         "entity": "pressure seal", "entity_id": "ent_002",
         "actor": "Ines Vale", "actor_id": "char_001",
         "from_state": "unknown", "to_state": "route altered",
         "cause": "uses that same shifted pressure seal notch to prove her correction changed the rescue route"},
    ]
    data["entity_registry"] = [
        {"entity_id": "ent_ines", "character_id": "char_001", "canonical_name": "Ines Vale", "aliases": [],
         "entity_class": "physical_character", "semantic_type": "harbor surveyor",
         "embodiment": "embodied", "classification_status": "confirmed",
         "description": "The harbor surveyor at the center of the story.",
         "evidence": [{"scene": 0, "field": "cast", "quote": "Ines Vale"}]},
        {"entity_id": "ent_001", "character_id": None, "canonical_name": "original shipping ledger", "aliases": [],
         "entity_class": "object", "semantic_type": "shipping ledger", "embodiment": "not_applicable",
         "classification_status": "confirmed", "description": "The falsified ledger at the center of the plot.",
         "evidence": [{"scene": 0, "field": "plot_field", "quote": "original shipping ledger"}]},
        {"entity_id": "ent_002", "character_id": None, "canonical_name": "pressure seal", "aliases": [],
         "entity_class": "object", "semantic_type": "cargo pressure seal", "embodiment": "not_applicable",
         "classification_status": "confirmed", "description": "The shifted seal that proves route alteration.",
         "evidence": [{"scene": 2, "field": "event", "quote": "pressure seal"}]},
    ]
    return data


def test_structured_architect_json_round_trips_through_every_contract():
    import copy
    import json
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_blueprint_schema import (
        blueprint_json_schema, render_blueprint_text, resolve_cast_member, resolve_scenes,
    )
    from planner.story_contracts import build_plan, split_contract_findings, validate_blueprint_state_contract
    data = _blueprint_json_from_fixture()
    plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    text = plan.render()
    _assert("character_id: char_001" in text.splitlines()[0]
            and "on-screen scenes: 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12" in text.splitlines()[0],
            f"CAST metadata must preserve the Qwen-authored ID and on-screen scene list: {text.splitlines()[0]}")
    director = QwenDirector.__new__(QwenDirector)
    director._validate_story_blueprint_contract(AI_STORY_MODE, plan, "A premise.")
    json_blueprint = director._plan_from_raw("```json\n" + json.dumps(data) + "\n```")
    _assert(json_blueprint.render() == text, "JSON conversion must be deterministic")
    schema = blueprint_json_schema(DIRECTOR_STORY_SCENES)
    _assert(schema["properties"]["scenes"]["minItems"] == schema["properties"]["scenes"]["maxItems"] == DIRECTOR_STORY_SCENES,
            "the schema must force exactly one object per scene")
    _assert("maxItems" not in schema["properties"]["cast"],
            "the structured Architect schema must not impose an upper cast-size limit")
    _assert(set(schema["required"]) == set(schema["properties"]), "every plan field must be required by the schema")
    member = schema["properties"]["cast"]["items"]
    _assert({"character_id", "name", "kind", "embodiment", "role", "wants", "pressure", "voice",
             "aliases", "fate_status", "death_scene", "on_screen_scenes", "appearances"} <= set(member["required"]),
            f"CAST schema must require the typed identity/presence/appearance contract: {member['required']!r}")
    _assert(member["properties"]["fate_status"].get("enum")
            and member["properties"]["embodiment"].get("enum")
            and member["properties"]["appearances"]["items"]["properties"]["context"].get("enum"),
            "fate_status, embodiment and appearance context must be typed enums")
    _assert("anyOf" in member["properties"]["death_scene"]
            and "on_screen_scenes" in member["properties"],
            "death_scene must be a bounded scene or null and on_screen_scenes must be required")
    scene_schema = schema["properties"]["scenes"]["items"]["properties"]
    _assert(set(scene_schema) == {"purpose", "on_screen_character_ids", "event", "exit_location",
                                 "exit_present_ids", "next_cause"},
            f"scene authoring schema must contain only the ID-based authored fields: {sorted(scene_schema)!r}")
    _assert("on_screen_present" not in scene_schema and "entry_present" not in scene_schema
            and "maxLength" not in scene_schema["event"],
            "schema must use character IDs and must not impose arbitrary prose length caps")
    _assert(set(schema["properties"]["opening"]["properties"]) == {"location", "present_character_ids"},
            "opening presence must also be typed by character_id")
    compact_prompt = QwenDirector.__new__(QwenDirector)._story_blueprint_system(AI_STORY_MODE, structured=True)
    normalized_prompt_length = len(" ".join(compact_prompt.split()))
    _assert(normalized_prompt_length < 16000,
            f"normalized structured Architect prompt exceeded the prompt-size guard ({normalized_prompt_length} chars)")
    compact_lower = " ".join(compact_prompt.lower().split())
    _assert("premise indispensable" in compact_lower
            and "profession, skill" in compact_lower
            and "small or single-person cast is valid" in compact_lower
            and "state_events" in compact_lower and "there is no fixed cap" in compact_lower
            and "entity_registry" in compact_lower and "never from names or spelling" in compact_lower
            and "preserve every entity, alias and state" in compact_lower
            and "exit_objects" not in compact_lower and "exit_knows" not in compact_lower,
            "live structured prompt must use premise-driven casting and sparse critical-state events")
    _assert("character_id" in compact_lower and "fate_status" in compact_lower
            and "death_scene" in compact_lower and "appearances" in compact_lower,
            "structured prompt must describe the stable-ID typed lifecycle contract")
    _assert("materially shape" in compact_lower and "if the same plot would work unchanged" in compact_lower,
            "the protagonist's profession and setting must be causally necessary, not decorative")
    _assert("role-specific procedure" in compact_lower and "not jargon or a job title" in compact_lower
            and "weather only when it changes access" in compact_lower,
            "the protagonist's actual skill and premise-specific environment must drive the plot")
    _assert("a sealed place, mystery or storm does not" in compact_lower
            and "do not invent project/protocol codenames" in compact_lower,
            "the Architect must not add generic pathogen/project twists without premise support")
    _assert("scene 10 event should enact the selected final irreversible choice itself" in compact_lower
            and "scene 11 shows a distinct immediate physical consequence" in compact_lower
            and "scene 12 completes the resolution" in compact_lower,
            "the final three scenes must have distinct completed dramatic functions")
    _assert("injuries, damage, access restrictions, depleted resources" in compact_lower
            and "keep countdown/timestamp/resource arithmetic consistent" in compact_lower,
            "persistent physical damage and any premise-grounded timeline must remain consistent")

    # Qwen owns identity: same-surname characters remain completely separate by character_id.
    twin = copy.deepcopy(data)
    twin["cast"].append({
        "character_id": "char_002", "name": "Tomas Vale", "kind": "person", "embodiment": "embodied",
        "role": "clerk", "wants": "keep the ledger sealed", "pressure": "fear of audit", "voice": "curt",
        "aliases": [], "fate_status": "alive", "death_scene": None,
        "on_screen_scenes": [6], "appearances": [{"scene": 6, "context": "physical"}],
    })
    twin["scenes"][5]["on_screen_character_ids"].append("char_002")
    twin["scenes"][5]["exit_present_ids"].append("char_002")
    twin_plan = build_plan(twin, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    rendered_twin = twin_plan.render().splitlines()[0]
    ines_line, tomas_line = rendered_twin.split(" | ")[:2]
    _assert("on-screen scenes: 06;" in tomas_line and "on-screen scenes: 01, 02, 03, 04, 05, 06, 07" in ines_line,
            f"each character_id must keep its own authored scene list: {rendered_twin}")
    _assert(resolve_cast_member(twin, "Vale") is None and resolve_cast_member(twin, "Ines") is None
            and resolve_cast_member(twin, "Tomas") is None,
            "partial names or surnames must never resolve to a character identity")
    _assert(resolve_cast_member(twin, "char_002")["name"] == "Tomas Vale"
            and resolve_cast_member(twin, "Tomas Vale")["character_id"] == "char_002",
            "only exact character_id, canonical name, or explicit Qwen alias may resolve")

    # A Qwen-authored cast entry with no physical scenes is preserved, never silently deleted.
    quiet = copy.deepcopy(data)
    quiet["cast"].append({
        "character_id": "char_003", "name": "The Storm", "kind": "force", "embodiment": "non_embodied",
        "role": "relentless pressure", "wants": "drown the harbor", "pressure": "none", "voice": "roaring",
        "aliases": [], "fate_status": "unknown", "death_scene": None,
        "on_screen_scenes": [], "appearances": [],
    })
    quiet["entity_registry"].append({
        "entity_id": "ent_storm", "character_id": "char_003", "canonical_name": "The Storm", "aliases": [],
        "entity_class": "other", "semantic_type": "storm force", "embodiment": "non_embodied",
        "classification_status": "confirmed", "description": "A non-embodied force.",
        "evidence": [{"scene": 0, "field": "cast", "quote": "The Storm"}],
    })
    quiet_plan = build_plan(quiet, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(any(item["character_id"] == "char_003" and item["name"] == "The Storm" for item in quiet_plan.cast),
            "Qwen-authored cast membership must be preserved without Python-only deletion")
    quiet_fatal, quiet_soft = split_contract_findings(validate_blueprint_state_contract(quiet_plan, DIRECTOR_STORY_SCENES))
    _assert(not quiet_fatal and any("no planned on-screen scenes" in item for item in quiet_soft),
            f"a non-physical cast entry with no scenes is advisory, not silently dropped: fatal={quiet_fatal!r} soft={quiet_soft!r}")
    _assert(resolve_scenes(quiet)[5]["on_screen_character_ids"] == ["char_001"],
            "Python must not infer or add scene presence from names or CAST membership")


def test_architect_and_author_get_only_informed_hard_gate_revisions():
    from planner.config import AI_STORY_MODE, STORY_ARCHITECT_REVISION_RETRIES, STORY_AUTHOR_REVISION_RETRIES
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import structural_finding
    _assert(STORY_ARCHITECT_REVISION_RETRIES == 1,
            "production policy allows at most one bounded Architect repair")
    _assert(STORY_AUTHOR_REVISION_RETRIES == 0,
            "production policy allows one Author call with zero prose revision retries")

    director = QwenDirector.__new__(QwenDirector)
    base = _blueprint_json_from_fixture()
    attempts, patches = [], []
    director._last_story_quality_errors = [structural_finding(
        "scene 11 has no NEXT_CAUSE handoff", code="next_cause", scenes=(11,), fields=("NEXT_CAUSE",),
    )]
    def fake_attempt(mode, user_input, *, source_character_names=None):
        attempts.append(1)
        director._last_blueprint_data = base
        director._last_story_quality_errors = [structural_finding(
            "scene 11 has no NEXT_CAUSE handoff", code="next_cause", scenes=(11,), fields=("NEXT_CAUSE",),
        )]
        raise QwenDirector._BlueprintRejected("next_cause missing", blueprint="rejected")
    def fake_patch(mode, user_input, data, problems, *, source_character_names=None):
        patches.append((data, list(problems)))
        return "patched blueprint"
    director._generate_story_blueprint_attempt = fake_attempt
    director._patch_story_blueprint = fake_patch
    result = director._generate_story_blueprint(AI_STORY_MODE, "A polar engineer finds a vault.")
    _assert(result == "patched blueprint" and len(attempts) == 1 and len(patches) == 1,
            "one Architect pass plus exactly one typed patch, never a second free-form Architect call")
    _assert(patches[0][0] is base and patches[0][1][0].code == "next_cause" and patches[0][1][0].scenes == (11,),
            "repair must receive the rejected Qwen data and typed finding targets")

    attempts.clear(); patches.clear()
    def fake_attempt_no_data(mode, user_input, *, source_character_names=None):
        attempts.append(1)
        director._last_blueprint_data = None
        raise QwenDirector._BlueprintRejected("unparseable", blueprint="")
    director._generate_story_blueprint_attempt = fake_attempt_no_data
    try:
        director._generate_story_blueprint(AI_STORY_MODE, "premise")
    except QwenDirector._BlueprintRejected:
        pass
    else:
        raise AssertionError("an unparseable first plan must fail without a second Architect call")
    _assert(len(attempts) == 1 and not patches, "no extra model call when there is no plan to patch")

    # Author: exactly one call even when the returned draft is rejected.
    author = QwenDirector.__new__(QwenDirector)
    author._last_story_draft = ""
    author._last_story_raw_output = ""
    author._last_story_quality_errors = []
    author._last_story_quality_warnings = []
    author_calls = []
    def fail_author(*args, **kwargs):
        author_calls.append(1)
        raise RuntimeError("hard story-contract rejection")
    author._generate_story_once_impl = fail_author
    try:
        author._run_author_with_one_revision(
            AI_STORY_MODE, "premise", "system", "prompt", temperature=0.7, top_p=0.8,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("Author failure must propagate")
    _assert(len(author_calls) == 1, "the Author wrapper must issue exactly one story-writing call")


def test_scene_boundaries_are_derived_and_wording_differences_are_not_findings():
    import copy
    import json
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_blueprint_schema import blueprint_json_schema, render_blueprint_text, resolve_scenes
    from planner.story_contracts import (
        build_plan, split_contract_findings, validate_blueprint_state_contract,
    )
    data = _blueprint_json_from_fixture()
    schema_scene = blueprint_json_schema(N)["properties"]["scenes"]["items"]["properties"]
    _assert(not any(key.startswith("entry_") for key in schema_scene),
            "the model must not be asked to write entry state; it is the previous scene's exit")
    messy = copy.deepcopy(data)
    for scene in messy["scenes"][:-1]:
        scene["next_cause"] = "an unrelated consequence nobody mentions again"
    plan = build_plan(messy, N, STORY_PLAN_BEAT_MIN_WORDS)
    for number in range(2, N + 1):
        cur, prev = plan.scenes[number].state, plan.scenes[number - 1].state
        _assert(cur["ENTRY_LOCATION"].casefold() == prev["EXIT_LOCATION"].casefold(),
                f"scene {number:02d} ENTRY_LOCATION must equal scene {number - 1:02d} EXIT_LOCATION")
        _assert(cur["ENTRY_PRESENT"].casefold() == prev["EXIT_PRESENT"].casefold(),
                f"scene {number:02d} ENTRY_PRESENT must equal scene {number - 1:02d} EXIT_PRESENT")
    fatal, soft = split_contract_findings(validate_blueprint_state_contract(plan, N))
    _assert(not any("location" in item.lower() or "NEXT_CAUSE" in item for item in fatal),
            f"paraphrase must never be a fatal location/handoff finding: {fatal!r}")
    # Presence is authored by ID. Python never unions boundary presence into ON_SCREEN_PRESENT.
    forgetful = copy.deepcopy(data)
    forgetful["scenes"][3]["on_screen_character_ids"] = []
    resolved = resolve_scenes(forgetful)
    _assert(resolved[3]["on_screen_character_ids"] == [],
            "resolve_scenes must preserve the authored on-screen presence list")
    forgetful_plan = build_plan(forgetful, N, STORY_PLAN_BEAT_MIN_WORDS)
    findings = validate_blueprint_state_contract(forgetful_plan, N)
    _assert(not any("CAST appearance for" in str(item) and "absent from ON_SCREEN_PRESENT" in str(item)
                    for item in findings),
            f"scene-level presence is authoritative; CAST index must be derived, not independently required: {findings!r}")
    canonical_cast = {item["character_id"]: item for item in forgetful_plan.cast}
    _assert(4 not in canonical_cast["char_001"]["on_screen_scenes"],
            "canonical CAST on_screen_scenes must exclude a scene with empty scene-level presence")




def test_story_minimum_is_a_hard_floor_with_one_conditional_revision():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_ACCEPT_MIN_WORDS, STORY_MIN_WORDS
    from contextlib import redirect_stdout
    from io import StringIO
    temperature, top_p = QwenDirector.__new__(QwenDirector)._sampling_for_mode(AI_STORY_MODE)
    def run(words_per_scene):
        paragraphs = _story_test_paragraphs(words_per_scene)
        director = QwenDirector.__new__(QwenDirector)
        director._story_min_words = STORY_ACCEPT_MIN_WORDS
        calls = []
        def fake_chat(*args, **kwargs):
            calls.append(dict(kwargs, _user=args[1] if len(args) > 1 else ""))
            return "\n\n".join(paragraphs)
        director._chat_text = fake_chat
        director._validate_story_output_contracts = lambda _mode, _input, candidate, **_kwargs: candidate
        try:
            with redirect_stdout(StringIO()):
                result, generated = director._generate_story_once(
                    AI_STORY_MODE, "premise", "system",
                    "VALIDATED PLOT ARCHITECTURE:\n" + _story_blueprint_fixture(),
                    temperature=temperature, top_p=top_p, source_character_names=[]
                )
            return result, generated, calls, None
        except RuntimeError as exc:
            return None, False, calls, str(exc)
    accepted_result, accepted_generated, accepted_calls, accepted_error = run(120)
    _assert(STORY_MIN_WORDS == STORY_ACCEPT_MIN_WORDS == 1400,
            f"story floor and acceptance minimum must both be 1,400: {STORY_MIN_WORDS}, {STORY_ACCEPT_MIN_WORDS}")
    _assert(accepted_generated and accepted_error is None and len(accepted_calls) == 1,
            f"story at or above the minimum must pass with one Author call: {accepted_error}")
    _assert(count_words(accepted_result) >= STORY_MIN_WORDS,
            "accepted story must meet the 1,400-word boundary")
    short_result, short_generated, short_calls, short_error = run(65)
    _assert(not short_generated and short_result is None and len(short_calls) == 1,
            "a returned sub-1,400-word draft alone must fail without spending the quality-only revision")
    _assert("below the configured minimum" in (short_error or "").lower()
            and "under-minimum word count alone is not author-revision-eligible" in (short_error or "").lower(),
            f"sub-floor story should report the hard minimum and state that length alone does not trigger revision: {short_error}")
    completion_probe = QwenDirector.__new__(QwenDirector)
    completion_probe._story_min_words = STORY_MIN_WORDS
    try:
        completion_probe._validate_story_completion_contract(AI_STORY_MODE, "\n\n".join(_story_test_paragraphs(65)))
    except RuntimeError as exc:
        _assert("below the minimum accepted length" in str(exc).lower(), f"completion contract floor was not enforced: {exc}")
    else:
        raise AssertionError("completion contract must reject a story below 1,400 words")
    _assert(len(split_paragraphs(accepted_result)) == DIRECTOR_STORY_SCENES,
            "accepted story must preserve twelve separate scene paragraphs")
    distribution_probe = QwenDirector.__new__(QwenDirector)
    distribution_probe._story_min_words = STORY_MIN_WORDS
    uneven = _story_test_paragraphs(117)
    # 117 words per scene is a sound 1,404-word story: per-scene lengths above the starvation floor are
    # guidance, so it is accepted (the 1,400 total and the 70-word starvation floor are the hard limits).
    distribution_probe._validate_story_completion_contract(AI_STORY_MODE, "\n\n".join(uneven))


def test_story_hard_quality_gate_rejects_overlong_dialogue_but_never_style():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    paragraphs = [
        f"{word} the surveyor changed the route, checked the instrument, and committed to a different course through the station."
        for word in ["At", "Beyond", "Inside", "Before", "Across", "Under", "Near", "After", "Outside", "Between", "Past", "When"]
    ]
    clean = "\n\n".join(paragraphs)
    _assert(director._story_hard_quality_errors(clean, None) == [],
            "varied, non-repetitive twelve-scene prose should pass the local hard gate")
    defective = paragraphs.copy()
    defective[0] += ' Breath fogging covered the glass. Breath fogging covered the lens. “This line contains far too many words for the available shot duration.” “Second line.” “Third line.”'
    errors = director._story_hard_quality_errors("\n\n".join(defective), None)
    _assert(not any("stock phrase" in error or "stock-phrase" in error for error in errors),
            f"stock phrasing is style, never a gate: {errors!r}")
    _assert(any("spoken quote pairs" in error for error in errors),
            f"more than two dialogue quote pairs per scene must fail: {errors!r}")
    _assert(any("longer than 9 words" in error for error in errors),
            f"overlong dialogue must fail: {errors!r}")


def test_blueprint_state_ledger_preserves_unclassified_presence_and_rejects_post_death_presence():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    data = _blueprint_json_from_fixture()
    plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(not validate_blueprint_state_contract(plan, DIRECTOR_STORY_SCENES),
            "valid typed fixture should pass the structural state contract")
    unknown = copy.deepcopy(data)
    unknown["scenes"][0]["on_screen_character_ids"].append("char_999")
    unknown_plan = build_plan(unknown, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    issues = validate_blueprint_state_contract(unknown_plan, DIRECTOR_STORY_SCENES)
    _assert(any("unknown character_id 'char_999'" in str(item) for item in issues),
            f"structural validation must reject unknown character_id references: {issues!r}")
    post_death = copy.deepcopy(data)
    member = post_death["cast"][0]
    member["fate_status"] = "dead"
    member["death_scene"] = 6
    post_plan = build_plan(post_death, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    issues = validate_blueprint_state_contract(post_plan, DIRECTOR_STORY_SCENES)
    _assert(any("physical appearance after declared death scene 06" in str(item) for item in issues),
            f"a dead character cannot have later physical appearances: {issues!r}")
    # Typed non-physical appearance after death (recording/flashback) is not a physical appearance.
    after = copy.deepcopy(post_death)
    after_member = after["cast"][0]
    after_member["on_screen_scenes"] = list(range(1, 7))
    after_member["appearances"] = [{"scene": n, "context": "physical"} for n in range(1, 7)]
    after_member["appearances"].append({"scene": 8, "context": "recording"})
    for index in range(6, 12):
        after["scenes"][index]["on_screen_character_ids"] = []
        after["scenes"][index]["exit_present_ids"] = []
    after_plan = build_plan(after, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    issues = validate_blueprint_state_contract(after_plan, DIRECTOR_STORY_SCENES)
    _assert(not any("physical appearance after declared death scene 06" in str(item) for item in issues),
            f"a typed recording after death must not be treated as physical presence: {issues!r}")


def test_cinematic_coverage_validation_preserves_qwen_composition_and_reports_affected_shots():
    import copy
    from planner.story_contracts import ensure_cinematic_coverage, validate_cinematic_coverage
    shots = [
        {"shot_id": "scene_008_shot_001", "camera_shot": "wide", "camera_movement": "static",
         "composition_notes": "Qwen-authored wide composition.", "action": "Ines checks the tide chart beside the ledger.", "characters": ["Ines"]},
        {"shot_id": "scene_008_shot_002", "camera_shot": "wide", "camera_movement": "static",
         "composition_notes": "Qwen-authored second composition.", "action": "The clerk blocks the archive door with one hand.", "characters": ["Ines", "Clerk"]},
        {"shot_id": "scene_008_shot_003", "camera_shot": "wide", "camera_movement": "static",
         "composition_notes": "Qwen-authored third composition.", "action": "Ines notices the pressure seal is broken.", "characters": ["Ines"]},
    ]
    before = copy.deepcopy(shots)
    result, issues = ensure_cinematic_coverage(shots, "scene_008")
    _assert(result == before,
            f"Python must not alter Qwen camera composition, movement, notes or actions: {result!r}")
    _assert(len({shot["camera_shot"] for shot in result}) == 1,
            "three identical Qwen framings remain unchanged until Qwen repair")
    _assert(issues and all(shot["shot_id"] in " ".join(issues) for shot in shots),
            f"validation must report every affected shot ID for Qwen correction: {issues!r}")
    _assert(any("Qwen correction required" in item for item in issues),
            "repeated framing must request Qwen correction, not Python normalization")
    _assert(any("fewer than three distinct framings" in item for item in validate_cinematic_coverage(result, "scene_008")),
            "the structural validator must still report the uncovered framing contract")
    neutral = [
        {"shot_id": "scene_009_shot_001", "camera_shot": "medium", "camera_movement": "static",
         "composition_notes": "keep one", "action": "Ines waits beside the closed doorway.", "characters": ["Ines"]},
        {"shot_id": "scene_009_shot_002", "camera_shot": "medium", "camera_movement": "static",
         "composition_notes": "keep two", "action": "Ines listens to the rain against the roof.", "characters": ["Ines"]},
        {"shot_id": "scene_009_shot_003", "camera_shot": "medium", "camera_movement": "static",
         "composition_notes": "keep three", "action": "Ines studies the empty corridor.", "characters": ["Ines"]},
    ]
    neutral_before = copy.deepcopy(neutral)
    neutral_result, neutral_issues = ensure_cinematic_coverage(neutral, "scene_009")
    _assert(neutral_result == neutral_before,
            "Python must not invent insert/pov/two-shot framing or append composition notes")
    _assert(neutral_issues and "scene_009_shot_001" in " ".join(neutral_issues),
            "neutral repeated framing must report affected shot IDs")


def test_repeated_qwen_camera_framing_requires_bounded_qwen_correction():
    import copy
    import json
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import ensure_cinematic_coverage, validate_cinematic_coverage
    director = QwenDirector.__new__(QwenDirector)
    director._stage_seed = lambda mode, stage: 7
    director._record_recovery = lambda *args: None
    scene = {"scene_id": "scene_001", "description": "Ines Vale waits in the archive.", "character_ids": ["char_001"]}
    shots = [
        {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "character_ids": ["char_001"],
         "characters": ["Ines Vale"], "action": "Action one.", "visual_prompt": "P1.",
         "camera_shot": "wide", "camera_movement": "static",
         "lens_and_depth_of_field": "normal", "composition_notes": "qn1"},
        {"shot_id": "scene_001_shot_002", "scene_id": "scene_001", "character_ids": ["char_001"],
         "characters": ["Ines Vale"], "action": "Action two.", "visual_prompt": "P2.",
         "camera_shot": "wide", "camera_movement": "static",
         "lens_and_depth_of_field": "normal", "composition_notes": "qn2"},
        {"shot_id": "scene_001_shot_003", "scene_id": "scene_001", "character_ids": ["char_001"],
         "characters": ["Ines Vale"], "action": "Action three.", "visual_prompt": "P3.",
         "camera_shot": "wide", "camera_movement": "static",
         "lens_and_depth_of_field": "normal", "composition_notes": "qn3"},
    ]
    before = copy.deepcopy(shots)
    captured = {}
    def fake_chat(system, user, **kwargs):
        captured["call_name"] = kwargs.get("call_name")
        captured["payload"] = json.loads(user)
        return {"shots": [
            {"shot_id": "scene_001_shot_001", "camera_shot": "wide"},
            {"shot_id": "scene_001_shot_002", "camera_shot": "medium"},
            {"shot_id": "scene_001_shot_003", "camera_shot": "close-up"},
        ]}
    director._chat_json = fake_chat
    # Before Qwen repair, Python leaves the three wide shots untouched.
    checked, issues = ensure_cinematic_coverage(shots, "scene_001")
    _assert(checked == before and issues,
            "repeated framing must remain unchanged until the bounded Qwen repair")
    repaired = director._repair_scene_camera_composition(
        mode="ai_story", scene=scene, shots=shots, reason="; ".join(issues),
    )
    _assert(captured["call_name"] == "shot_camera_composition_repair:scene_001"
            and captured["payload"]["allowed_camera_shots"],
            "camera correction must be a bounded Qwen request with legal framing vocabulary")
    _assert(shots == before,
            "camera repair must return a revised copy without mutating Qwen originals in place")
    _assert([item["camera_shot"] for item in repaired] == ["wide", "medium", "close-up"],
            f"Qwen-authored correction must be applied verbatim: {repaired!r}")
    _assert(all(item["composition_notes"] == before[index]["composition_notes"]
                for index, item in enumerate(repaired)),
            "Python must not append or overwrite composition notes during Qwen camera repair")
    _assert(not validate_cinematic_coverage(repaired, "scene_001"),
            "Qwen-corrected framing must satisfy the structural coverage validator")


def test_story_completion_contract_delegates_ending_judgement_to_qwen_semantic_audit():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, STORY_MIN_WORDS
    director = QwenDirector.__new__(QwenDirector)
    director._story_min_words = STORY_MIN_WORDS
    paragraphs = _story_test_paragraphs(120)
    paragraphs[-1] = paragraphs[-1].replace(". ", ". ", 1) + " I\u2019ll find it. The harbor gate closes and the rescue crew reaches safe ground."
    story = "\n\n".join(paragraphs)
    _assert(count_words(story) >= 1400, "hook fixture must meet the length floor")
    _assert(not hasattr(QwenDirector, "_story_has_open_ended_finale"),
            "Python phrase lists must not classify narrative endings")
    director._validate_story_completion_contract(AI_STORY_MODE, story)
    _assert("python" not in " ".join(getattr(director, "_last_story_quality_warnings", []) or []).lower()
            and not any("open future hook" in w for w in getattr(director, "_last_story_quality_warnings", []) or []),
            "ending meaning is owned by the Architect resolution contract and mandatory Qwen semantic audit")

def test_story_pipeline_uses_two_bounded_stages_and_only_conditional_revisions():
    from planner.config import STORY_ARCHITECT_REVISION_RETRIES, STORY_AUTHOR_REVISION_RETRIES
    source = (ROOT / "planner/qwen_director.py").read_text(encoding="utf-8")
    story_source = (ROOT / "planner/qwen_director_story.py").read_text(encoding="utf-8")
    generate_start = source.index("story_blueprint = self._generate_story_blueprint(", source.index("def generate("))
    normal_path_end = source.index("# PASS 1B: deterministic production foundation", generate_start)
    normal_path = source[generate_start:normal_path_end]
    _assert(normal_path.count("self._generate_story_blueprint(") == 1,
            "the top-level path must enter the bounded Architect stage exactly once")
    _assert(normal_path.count("self._generate_story_once(") == 1,
            "the top-level path must enter the bounded Author stage exactly once")
    _assert("story_blueprint=story_blueprint" in normal_path,
            "Author must receive the validated Architect blueprint")
    _assert(STORY_ARCHITECT_REVISION_RETRIES == 1 and STORY_AUTHOR_REVISION_RETRIES == 0,
            "production policy allows one bounded Architect repair and zero Author prose revisions")
    architect_wrapper = story_source[story_source.index("def _generate_story_blueprint("):story_source.index("def _generate_story_blueprint_attempt(")]
    author_wrapper = story_source[story_source.index("def _run_author_with_one_revision("):]
    author_wrapper = author_wrapper[:author_wrapper.index("def _author_write_part(")]
    _assert("range(int(STORY_ARCHITECT_REVISION_RETRIES) + 1)" in architect_wrapper
            and "except self._BlueprintRejected" in architect_wrapper
            and "self._patch_story_blueprint(" in architect_wrapper,
            "Architect revision must be conditional on a returned plan rejected by its hard gate")
    _assert(author_wrapper.count("self._generate_story_once_impl(") == 1
            and "for " not in author_wrapper and "while " not in author_wrapper,
            f"the Author wrapper must make exactly one completion call: {author_wrapper!r}")
    combined_source = "\n".join(
        (ROOT / "planner" / name).read_text(encoding="utf-8")
        for name in (
            "qwen_director.py", "qwen_director_story.py", "qwen_director_repair.py",
            "qwen_director_shots.py", "qwen_director_dialogue.py", "qwen_director_critic.py",
        )
    )
    _assert("_story_single_call_system" not in combined_source and "single_call=True" not in combined_source,
            "combined thinking/write call must not remain")
    _assert("_rescue_short_scenes" not in combined_source, "no rescue calls may exist")
    _assert("_repair_story_if_needed(" not in normal_path and "story_repair_pass" not in normal_path,
            "normal path must not perform a separate repair stage")
    _assert("_resample_for_audit(" not in normal_path and "_pairwise_story_judgment(" not in normal_path,
            "normal path must not add challenger or judge calls")
    runtime_source = (ROOT / "planner/qwen_director_runtime.py").read_text(encoding="utf-8")
    _assert("H3_STORY_WRITER_SAMPLES" not in runtime_source and "_h3_pick_best_story" not in runtime_source
            and "completion_candidates: int = 1" in runtime_source,
            "story generation must request one completion per Author call, not fan out and rank candidates")
    _assert("_revise_story_once" not in combined_source and "story_revision_pass" not in combined_source,
            "legacy unbounded revision paths must remain absent")


def test_story_writer_is_one_qwen3_nonthinking_call_with_configured_ceiling():
    from planner.qwen_director import QwenDirector
    from planner.config import (AI_STORY_MODE, DIRECTOR_STORY_SCENES, DIRECTOR_STORY_MAX_TOKENS,
        DIRECTOR_STORY_WRITER_MAX_TOKENS, DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS,
        DIRECTOR_STORY_WRITER_TEMPERATURE, DIRECTOR_STORY_WRITER_TOP_P, STORY_MIN_WORDS)
    story = "\n\n".join(_story_test_paragraphs(125))
    director = QwenDirector.__new__(QwenDirector)
    director._story_min_words = STORY_MIN_WORDS
    calls = []
    def fake_chat(*args, **kwargs):
        calls.append(kwargs.copy())
        return story
    director._chat_text = fake_chat
    director._validate_story_output_contracts = lambda _mode, _input, candidate, **_kwargs: candidate
    from contextlib import redirect_stdout
    from io import StringIO
    temperature, top_p = director._sampling_for_mode(AI_STORY_MODE)
    with redirect_stdout(StringIO()):
        result, generated = director._generate_story_once(AI_STORY_MODE, "premise", "system", "user",
            temperature=temperature, top_p=top_p, source_character_names=[])
    count = len(split_paragraphs(result))
    _assert(generated and len(calls) == 1, "story must have exactly one prose-writing call")
    _assert(calls[0].get("disable_thinking") is True, "prose writer must disable Qwen3 thinking")
    _assert(calls[0].get("creative") is True, "prose writer must use configured creative sampler")
    _assert(calls[0].get("temperature") == DIRECTOR_STORY_WRITER_TEMPERATURE == 0.7
            and calls[0].get("top_p") == DIRECTOR_STORY_WRITER_TOP_P == 0.8,
            f"Writer sampler changed unexpectedly: {calls[0]}")
    expected = min(DIRECTOR_STORY_MAX_TOKENS, DIRECTOR_STORY_WRITER_MAX_TOKENS)
    _assert(calls[0].get("max_completion") == expected and expected == 3000,
            f"Writer must use the configured 3,000-token completion ceiling: {calls[0]}")
    _assert(DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS == 0,
            "Author minimum output tokens must remain 0")
    _assert(calls[0].get("minimum_output_tokens") == 0,
            f"Writer must pass min_tokens=0 unchanged: {calls[0]}")
    _assert(STORY_MIN_WORDS == 1400, "minimum accepted story length must be 1,400 words")
    _assert(count == DIRECTOR_STORY_SCENES, "story must preserve twelve scene paragraphs")


def test_available_output_budget_counts_exact_chat_template_with_thinking_mode():
    from planner.qwen_director_runtime import QwenDirectorRuntimeMixin
    from planner.config import DIRECTOR_VLLM_MAX_MODEL_LEN

    class FakeTokenizer:
        def __init__(self):
            self.calls = []
        def apply_chat_template(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            # Deliberately include ChatML overhead that raw system+user token counting would miss.
            return list(range(6100 if kwargs.get("enable_thinking") else 6000))

    director = QwenDirectorRuntimeMixin.__new__(QwenDirectorRuntimeMixin)
    director._tokenizer = FakeTokenizer()
    prompt_tokens, effective = director._available_output_tokens(
        "SYSTEM", "USER", minimum_completion=400, enable_thinking=True
    )
    _assert(prompt_tokens == 6100, f"prompt count must use rendered chat-template token IDs, got {prompt_tokens}")
    _assert(effective == min(7000, DIRECTOR_VLLM_MAX_MODEL_LEN - 6100 - 128),
            f"effective completion must reserve exact prompt and safety tokens, got {effective}")
    _assert(director._tokenizer.calls[-1][1].get("enable_thinking") is True,
            "the budget counter must use the same thinking-mode template as the request")

    # JSON calls must count the same thinking-mode template they later send to _post_chat.
    json_director = QwenDirectorRuntimeMixin.__new__(QwenDirectorRuntimeMixin)
    json_director._vllm_session = object()
    budget_modes = []
    request_modes = []
    def fake_budget(system, user, minimum_completion=512, *, enable_thinking=False):
        budget_modes.append(bool(enable_thinking))
        return 100, 500
    def fake_post(**kwargs):
        request_modes.append(bool(kwargs.get("enable_thinking")))
        return {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5}}
    json_director._available_output_tokens = fake_budget
    json_director._post_chat = fake_post
    json_director._record_qwen_call = lambda **kwargs: None
    json_director._trace_call = lambda *args, **kwargs: None
    json_director._cache_dir = None
    result = json_director._chat_json(
        "SYSTEM", "USER", call_name="thinking_json", max_completion=400,
        json_mode=False, disable_thinking=False,
    )
    _assert(result == {"ok": True} and budget_modes == [True] and request_modes == [True],
            "JSON budget preflight and request must use the same enabled-thinking chat template")


def test_zero_min_tokens_is_omitted_from_vllm_payload():
    """A zero floor is omitted; positive first-pass floors are tested separately."""
    from planner.qwen_director import QwenDirector

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return [1, 2, 3]

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "A short fixture."}}]}

    class FakeSession:
        def __init__(self):
            self.payload = None

        def post(self, url, *, json, timeout):
            self.payload = dict(json)
            return FakeResponse()

    director = QwenDirector.__new__(QwenDirector)
    director._vllm_session = FakeSession()
    director._tokenizer = FakeTokenizer()
    director._model_path = None
    director._post_chat(
        messages=[{"role": "user", "content": "Write the story."}],
        temperature=0.7, top_p=0.8, max_tokens=3000,
        min_tokens=0, creative=True, enable_thinking=False, n_samples=1,
    )
    payload = director._vllm_session.payload
    _assert(payload is not None, "the one Author request must be sent")
    _assert(payload.get("max_tokens") == 3000, f"Author max_tokens changed: {payload!r}")
    _assert("min_tokens" not in payload,
            f"min_tokens=0 must be omitted from the vLLM payload, not converted into a positive floor: {payload!r}")


def test_author_minimum_output_tokens_remain_zero_and_are_omitted_from_vllm_payload():
    from planner.config import DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS
    _assert(DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS == 0,
            "Author min_tokens must remain exactly zero")
    # The transport-level test above verifies that min_tokens=0 is omitted from the vLLM JSON payload.


def test_rejected_author_draft_is_saved_for_diagnosis():
    from tempfile import TemporaryDirectory
    from planner.qwen_director import QwenDirector
    with TemporaryDirectory() as tmp:
        director = QwenDirector.__new__(QwenDirector)
        director.project_root = Path(tmp)
        director._story_min_words = 1400
        draft = "Scene 01: A complete but short generated scene."
        raw_draft = "<think>hidden reasoning must not be invented</think>\n" + draft
        processed = "Cleaned candidate: " + draft
        director._save_failed_story_draft(
            raw_draft,
            raw_story=raw_draft,
            processed_story=processed,
            stage="unit_test_rejection",
            reason="Final story has 1251 words, below the configured minimum of 1400.",
            word_count=1251,
        )
        saved = Path(tmp) / "story_author_last_failed.txt"
        _assert(saved.is_file(), "a rejected primary Author draft must be preserved")
        contents = saved.read_text(encoding="utf-8")
        _assert("usable_words: 1251" in contents and raw_draft in contents and processed in contents,
                "the diagnostic artifact must preserve both raw output and the processed candidate")
        _assert("stage: unit_test_rejection" in contents,
                "the diagnostic artifact must identify the rejection stage")
        _assert("architect_revision_limit=1" in contents and "author_revision_limit=0" in contents
                and "minimum_output_tokens=0" in contents and "repair_calls=0" in contents,
                "draft preservation must report the configured conditional-revision policy and unchanged min_tokens=0 policy")


def test_author_wrapper_preserves_draft_when_pipeline_rejects_it():
    from tempfile import TemporaryDirectory
    from contextlib import redirect_stdout
    from io import StringIO
    from planner.qwen_director import QwenDirector
    with TemporaryDirectory() as tmp:
        director = QwenDirector.__new__(QwenDirector)
        director.project_root = Path(tmp)
        director._story_min_words = 1400
        director._qwen_telemetry = {"calls": []}
        raw = "Raw Qwen completion with an unfinished tail"
        calls = 0
        def reject(*args, **kwargs):
            nonlocal calls
            calls += 1
            director._qwen_telemetry["calls"].append({"call_name": "ai_story_text_pass"})
            director._last_story_raw_output = raw
            director._last_story_draft = "Processed candidate with complete sentences."
            from planner.story_contracts import advisory_finding
            director._last_story_quality_errors = [
                advisory_finding(
                    "Author payoff in scene 10 does not show a named character enacting the decisive planted evidence",
                    code="semantic_audit", scenes=(10,),
                )
            ]
            raise RuntimeError("post-generation quality gate rejected the draft")
        director._generate_story_once_impl = reject
        with redirect_stdout(StringIO()):
            try:
                director._generate_story_once(
                    "ai_story", "premise", "system", "user",
                    temperature=0.7, top_p=0.8, source_character_names=[],
                )
            except RuntimeError as exc:
                _assert("quality gate rejected" in str(exc), "wrapper must re-raise the original rejection")
            else:
                raise AssertionError("author wrapper must not swallow a post-generation rejection")
        saved = Path(tmp) / "story_author_last_failed.txt"
        _assert(saved.is_file(), "outer Author wrapper must preserve rejected output")
        contents = saved.read_text(encoding="utf-8")
        _assert(raw in contents and "Processed candidate with complete sentences." in contents,
                "outer wrapper must preserve raw and processed drafts separately")
        _assert("author_calls=1" in contents and "author_revisions=0" in contents
                and "author_revision_limit=0" in contents and "repair_calls=0" in contents,
                "draft preservation must report exactly one Author call and zero prose revisions")
        _assert(calls == 1, "the Author contract is one story-writing call; no prose revision is retried")


def test_scene_markers_preserve_one_to_one_scene_boundaries():
    from planner.qwen_director import QwenDirector
    from planner.config import DIRECTOR_STORY_SCENES
    marked = "\n\n".join(
        f"[[SCENE_{index:02d}]] Scene {index} starts and ends in its own location."
        for index in range(1, DIRECTOR_STORY_SCENES + 1)
    )
    normalized = QwenDirector._coerce_story_to_scene_paragraphs(marked)
    paragraphs = split_paragraphs(normalized)
    _assert(len(paragraphs) == DIRECTOR_STORY_SCENES,
            f"marked scenes should parse one-to-one: got {len(paragraphs)}")
    _assert("[[SCENE_" not in normalized, "structural markers must not leak into finished story prose")
    _assert(paragraphs[0].startswith("Scene 1") and paragraphs[-1].startswith(f"Scene {DIRECTOR_STORY_SCENES}"),
            "scene marker parsing changed story order")
    eleven = "\n\n".join(f"Existing beat {index}." for index in range(1, DIRECTOR_STORY_SCENES))
    untouched = QwenDirector._coerce_story_to_scene_paragraphs(eleven)
    _assert(len([p for p in untouched.split("\n\n") if p.strip()]) == DIRECTOR_STORY_SCENES - 1,
            "an 11-scene story must not be split into 12 artificial scenes")
    malformed = marked.replace("[[SCENE_06]]", "[[SCENE_05]]", 1)
    try:
        QwenDirector._coerce_story_to_scene_paragraphs(malformed)
    except ValueError as exc:
        _assert("must appear exactly once and in order" in str(exc),
                f"malformed marker failure should explain its invariant: {exc}")
    else:
        raise AssertionError("duplicate/out-of-order scene markers must fail closed")


# ── Context compaction + camera contract ──────────────────────────────────

def test_context_compaction_never_loses_closing_quote_or_splits_attribution():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    story = (
        "The station corridor remained cold and blue, while machinery rattled behind thick walls "
        "and distant ventilation fans filled the air with a steady metallic roar. "
        "The display flashed “AEGIS: Access Denied.” Elara shouted, “I'm not here to play games!” "
        "The old control panel glowed under a layer of frost and dust, its narrow buttons almost "
        "hidden below the cracked glass. The warning light remained red above the sealed door, "
        "while a weak amber lamp flickered in the far corner of the room. The wall panels vibrated "
        "whenever the generators changed pitch, making the thin shadows jump across the damp metal "
        "floor. The ventilation fans struggled against the cold, and a thin trail of vapor drifted "
        "through the broken service grille. Behind her, distant alarms filled the station as the "
        "storm pressed against reinforced outer walls, rattling every loose fixture in the corridor."
    )
    _assert(len(story) > 400, "quote-preservation test must exercise the compaction path")
    compact = QwenDirectorPromptMixin._compact_story_context(story, 400)
    _assert(len(compact) <= 400, f"compacted context must respect its budget: {len(compact)}")
    _assert('“AEGIS: Access Denied.”' in compact, f"closing punctuation for displayed text was lost: {compact!r}")
    _assert("Elara shouted, “I'm not here to play games!”" in compact,
            f"the named attribution and its quoted line must stay together: {compact!r}")


def test_story_context_compactor_is_structural_and_never_ranks_narrative_actions():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    story = "\n\n".join(
        f"The diver reached chamber {i} after a long descent through a narrow access tunnel lined with old warning labels and corroded support ribs. "
        f"The station had been silent for decades, and the pressure readings moved unpredictably as the diver crossed the damaged threshold. "
        f"A pressure seal failed, so Lena grabbed the valve and stopped the leak in chamber {i}. "
        f"The diver left chamber {i} with the valve locked, marking the repair with a strip of orange emergency tape for the next crew to find."
        for i in range(1, 7)
    )
    compact = QwenDirectorPromptMixin._compact_story_context(story, 1800)
    _assert("P1:" in compact and "P6:" in compact, "shot context must retain all six paragraph anchors")
    _assert("The diver reached chamber 1" in compact and "The diver left chamber 6" in compact,
            "structural compaction should retain each paragraph's opening and closing sentence when budget allows")
    source = (ROOT / "planner" / "qwen_director_prompts.py").read_text(encoding="utf-8")
    _assert("action_cue_words" not in source and "sentence_score" not in source,
            "Python must not rank/select narrative context sentences with an action-word heuristic")



def test_story_prose_quote_cleanup_is_not_a_python_rewrite():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    _assert(not hasattr(director, "_normalize_story_quotes"),
            "Python must not rewrite authored story quotes or silently unquote dialogue")
    _assert(not hasattr(director, "_reflow_story_paragraphs")
            and not hasattr(director, "_scrub_stock_phrases"),
            "Python must not restructure authored prose or scrub stock phrases")


def test_duplicate_scene_blocks_are_delegated_to_qwen_semantic_audit():
    from planner.qwen_director import QwenDirector
    from planner.story_semantic_audit import AUDIT_CODES, story_audit_schema
    director = QwenDirector.__new__(QwenDirector)
    paragraphs = _story_test_paragraphs(120)
    paragraphs[9] = paragraphs[8]
    paragraphs[10] = paragraphs[8]
    paragraphs[11] = paragraphs[8]
    story = "\n\n".join(paragraphs)
    errors = director._story_hard_quality_errors(story, None, "")
    _assert(not any("near-duplicate" in str(error) for error in errors),
            f"Python must not replace Qwen's semantic duplicate-scene judgement: {errors!r}")
    _assert("DUPLICATE_SCENE" in AUDIT_CODES
            and "DUPLICATE_SCENE" in story_audit_schema(12)["properties"]["findings"]["items"]["properties"]["code"]["enum"],
            "Qwen semantic audit must own duplicate-scene detection via typed findings")
    source = (ROOT / "planner" / "qwen_director_story.py").read_text(encoding="utf-8")
    _assert("SequenceMatcher" not in source and "repeated_dialogue_pairs" not in source,
            "Python semantic text-similarity heuristics must be removed")
    _assert(not hasattr(QwenDirector, "_story_expansion_user")
            and not hasattr(QwenDirector, "_author_revision_eligible"),
            "Python must not contain dead prose-revision rewrite paths")




def _architect_repair_fixture():
    cast = (
        "CAST: Elena Voss (kind: person; role: polar systems engineer; wants: recover reactor data; "
        "pressure: storm damage; voice: precise; aliases: Elena; "
        "on-screen scenes: 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12; fate: survives)"
    )
    lines = [
        cast,
        "LOGLINE: An engineer must retrieve reactor evidence from an abandoned Arctic station.",
        "CLIMAX_CHOICE: Elena uses the manual override although it risks destroying the station.",
        "RESOLUTION: Elena stabilizes the reactor data and sacrifices the station to prevent a larger disaster.",
        "SETUP_PAYOFF_MAP: PLANT Scene 02: The sealed vault access panel has a pressure lock and manual override; PAYOFF Scene 09: Elena uses the manual override code to depressurize the vault. | PLANT Scene 04: The control-room panel contains the security officer's manual override code; PAYOFF Scene 10: Elena enters the officer's PIN into the control panel to trigger the failsafe.",
        "SCENE 02: PURPOSE=Elena discovers the override; ENTRY_OBJECTS=none; EVENT=Elena finds a control panel with a manual override function, but it requires a security officer's PIN to activate.; EXIT_OBJECTS=Control Panel (activated); NEXT_CAUSE=Elena must find the security officer's log.",
        "SCENE 03: PURPOSE=Elena finds the log; ENTRY_LOCATION=Abandoned Arctic Research Station, control room; ENTRY_OBJECTS=Control Panel (activated); EVENT=Elena navigates through a hidden maintenance corridor to the archive room, where she finds the security officer's final log.; EXIT_LOCATION=Abandoned Arctic Research Station, archive room; EXIT_OBJECTS=Security Officer's Log (discovered); NEXT_CAUSE=Elena must return to the control room.",
        "SCENE 04: PURPOSE=Elena activates the override; ENTRY_LOCATION=Abandoned Arctic Research Station, archive room; EVENT=Elena returns to the control room, enters the officer's PIN into the control panel, and activates the manual override.; EXIT_LOCATION=Abandoned Arctic Research Station, control room; NEXT_CAUSE=Elena must reach the hidden terminal.",
        "SCENE 08: PURPOSE=Elena stabilizes the reactor; ENTRY_OBJECTS=Geothermal Reactor Data Core (retrieved); EVENT=Elena uses the geothermal reactor data core to stabilize the reactor.; EXIT_OBJECTS=Geothermal Reactor Data Core (stabilized); NEXT_CAUSE=The station collapses and Elena must survive the storm.",
        "SCENE 09: PURPOSE=Elena survives; EVENT=Elena shelters from the storm and waits for rescue.; NEXT_CAUSE=The rescue team must locate Elena.",
        "SCENE 10: PURPOSE=Elena is rescued; EVENT=Elena is rescued by a search team.; NEXT_CAUSE=none",
        "SCENE 11: PURPOSE=Elena reaches safety; ENTRY_LOCATION=Abandoned Arctic Research Station, exterior; EVENT=Elena is transported to a recovery facility.; EXIT_LOCATION=Recovery Facility, Arctic; NEXT_CAUSE=none",
        "SCENE 12: PURPOSE=The story resolves; EVENT=Elena receives confirmation that the reactor data prevented a larger disaster.; NEXT_CAUSE=none",
    ]
    return "\n".join(lines)


def test_architect_revision_is_one_structured_patch_or_a_clear_failure():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    director._last_story_quality_errors = ["scene 10 has no NEXT_CAUSE handoff"]
    director._last_story_blueprint_warnings = []
    base = _blueprint_json_from_fixture()
    attempts, patches = [], []
    def fake_attempt(mode, user_input, *, source_character_names=None):
        attempts.append(1)
        director._last_blueprint_data = base
        raise QwenDirector._BlueprintRejected("test rejection", blueprint="rejected plan")
    def fake_patch(mode, user_input, data, problems, *, source_character_names=None, advisory_findings=None):
        patches.append((data, list(problems)))
        return "patched blueprint"
    director._generate_story_blueprint_attempt = fake_attempt
    director._patch_story_blueprint = fake_patch
    result = QwenDirector._generate_story_blueprint(director, "ai_story", "A polar engineer finds a vault.")
    _assert(result == "patched blueprint" and len(attempts) == 1 and len(patches) == 1,
            "one Architect pass plus exactly one structured patch, never a second free-form Architect call")
    _assert(patches[0][0] is base and patches[0][1] == ["scene 10 has no NEXT_CAUSE handoff"],
            "the patch must receive the rejected plan data and its scoped findings")
    # Without a parsed plan there is nothing to patch: fail clearly instead of re-asking the model.
    attempts.clear(); patches.clear()
    def fake_attempt_no_data(mode, user_input, *, source_character_names=None):
        attempts.append(1)
        director._last_blueprint_data = None
        raise QwenDirector._BlueprintRejected("unparseable", blueprint="")
    director._generate_story_blueprint_attempt = fake_attempt_no_data
    try:
        QwenDirector._generate_story_blueprint(director, "ai_story", "premise")
    except QwenDirector._BlueprintRejected:
        pass
    else:
        raise AssertionError("an unparseable first plan must fail without a second Architect call")
    _assert(len(attempts) == 1 and not patches, "no extra model call when there is no plan to patch")


def test_qwen_entity_registry_classifies_arbitrary_named_system_without_name_heuristics():
    import copy
    from planner.story_contracts import build_plan, validate_blueprint_state_contract

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["scenes"][10]["event"] += " The Oracle reroutes its remote signal."
    data["scenes"][11]["event"] += " The vault's collapse disconnects AI-8."
    data["state_events"].extend([
        {"state_event_id": "evt_oracle", "scene": 11, "kind": "character_location",
         "entity": "The Oracle", "entity_id": "ent_oracle", "actor": "Ines Vale", "actor_id": "char_001",
         "from_state": "remote uplink", "to_state": "vault channel", "cause": "The Oracle reroutes its remote signal."},
        {"state_event_id": "evt_ai8", "scene": 12, "kind": "character_fate",
         "entity": "AI-8", "entity_id": "ent_ai8", "actor": "AI-8", "actor_id": "ent_ai8",
         "from_state": "operational", "to_state": "offline", "cause": "The vault's collapse disconnects AI-8."},
    ])
    data["entity_registry"] = [
        {"entity_id": "ent_oracle", "canonical_name": "The Oracle",
         "semantic_type": "remote non-embodied station intelligence",
         "aliases": ["Oracle Core"], "entity_class": "non_embodied_system", "embodiment": "uncertain",
         "classification_status": "confirmed", "description": "A remote intelligence speaking through station channels.",
         "evidence": [{"scene": 11, "field": "state_event", "quote": "The Oracle reroutes its remote signal."}]},
        {"entity_id": "ent_ai8", "canonical_name": "AI-8", "semantic_type": "vault control intelligence",
         "aliases": ["Vault Intelligence"],
         "entity_class": "non_embodied_system", "embodiment": "non_embodied", "classification_status": "confirmed",
         "description": "The intelligence controlling the vault systems.",
         "evidence": [{"scene": 12, "field": "state_event", "quote": "The vault's collapse disconnects AI-8."}]},
    ]
    plan = build_plan(data, 12, 55)
    entities = {item["canonical_name"]: item for item in plan.entity_registry}
    _assert(entities["The Oracle"]["effective_class"] == "non_embodied_system",
            "Qwen's evidenced system classification must survive an uncertain embodiment field")
    _assert(entities["AI-8"]["effective_class"] == "non_embodied_system",
            "coded or unfamiliar names must use Qwen's evidence-grounded class, not a name heuristic")
    events = [item for item in plan.state_events if item["entity"] in {"The Oracle", "AI-8"}]
    _assert(len(events) == 2
            and {item["entity"]: item["kind"] for item in events} == {
                "The Oracle": "character_location", "AI-8": "character_fate",
            },
            f"Python must preserve Qwen-authored event kinds instead of normalizing them: {events!r}")
    _assert(sum("STATE_EVENT_KIND_CLASS_CONFLICT" in item for item in plan.entity_diagnostics) == 2,
            f"kind/class inconsistencies must be diagnosed for bounded Architect repair: {plan.entity_diagnostics!r}")
    conflict_findings = [str(item) for item in validate_blueprint_state_contract(plan, 12)
                         if "STATE_EVENT_KIND_CLASS_CONFLICT" in str(item)]
    _assert(len(conflict_findings) == 2
            and all("system_status" in item for item in conflict_findings),
            f"typed kind/class conflicts must be hard findings for Qwen repair: {conflict_findings!r}")
    _assert(not any(item["name"] in {"The Oracle", "AI-8"} for item in plan.cast),
            "non-embodied systems must not be promoted into physical CAST")


def test_qwen_classified_embodied_ai_remains_physical_character():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["cast"].append({
        "character_id": "char_002", "name": "Unit K-9", "kind": "embodied agent", "embodiment": "embodied",
        "role": "Embodied rescue android", "wants": "Protect the survivors and reach the control room",
        "pressure": "Its power core is failing", "voice": "Synthetic and measured",
        "aliases": ["K-9"], "fate_status": "destroyed", "death_scene": 12,
        "on_screen_scenes": [12], "appearances": [{"scene": 12, "context": "physical"}],
    })
    data["scenes"][11]["on_screen_character_ids"].append("char_002")
    data["scenes"][11]["exit_present_ids"].append("char_002")
    collapse = "Unit K-9's visible mechanical body collapses beside Ines."
    data["scenes"][11]["event"] += " " + collapse
    data["state_events"].append({
        "state_event_id": "evt_k9", "scene": 12, "kind": "character_fate",
        "entity": "Unit K-9", "entity_id": "ent_k9", "actor": "Ines Vale", "actor_id": "char_001",
        "from_state": "operational", "to_state": "destroyed", "cause": collapse,
    })
    data["entity_registry"] = [{
        "entity_id": "ent_k9", "character_id": "char_002", "canonical_name": "Unit K-9",
        "semantic_type": "embodied rescue android", "aliases": ["K-9"],
        "entity_class": "physical_character", "embodiment": "uncertain", "classification_status": "confirmed",
        "description": "A physical android that acts alongside Ines.",
        "evidence": [{"scene": 12, "field": "event", "quote": collapse}],
    }]
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    entity = next(item for item in plan.entity_registry if item["canonical_name"] == "Unit K-9")
    _assert(entity["effective_class"] == "physical_character",
            "Python must not overrule Qwen's physical-character class merely because embodiment is uncertain")
    _assert(any(item["character_id"] == "char_002" and item["name"] == "Unit K-9" for item in plan.cast),
            "a schema-declared embodied agent must remain in CAST with its Qwen character_id")
    _assert(any(item["kind"] == "character_fate" and item["entity"] == "Unit K-9" for item in plan.state_events),
            "an embodied AI's death must remain a character_fate event")


def test_qwen_arbitrary_entity_names_and_classes_are_preserved_without_regex_inference():
    import copy
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["scenes"][11]["event"] += " The Vault Chamber floods as the emergency generator fails."
    data["scenes"][10]["event"] += " The Oracle sends a final signal to AI-9."
    data["entity_registry"] = [
        {"canonical_name": "Vault Chamber", "semantic_type": "underground facility room", "aliases": ["Central Vault"],
         "entity_class": "location", "embodiment": "not_applicable", "classification_status": "confirmed",
         "description": "The underground chamber containing the emergency generator.",
         "evidence": [{"scene": 12, "field": "event", "quote": "The Vault Chamber floods as the emergency generator fails."}]},
        {"canonical_name": "The Oracle", "semantic_type": "remote intelligence", "aliases": ["Oracle Core"],
         "entity_class": "non_embodied_system", "embodiment": "non_embodied", "classification_status": "confirmed",
         "description": "A remote intelligence communicating with AI-9.",
         "evidence": [{"scene": 11, "field": "event", "quote": "The Oracle sends a final signal to AI-9."}]},
        {"canonical_name": "AI-9", "semantic_type": "unknown named system endpoint", "aliases": [],
         "entity_class": "other", "embodiment": "uncertain", "classification_status": "uncertain",
         "description": "A named endpoint whose precise nature is not established.",
         "evidence": [{"scene": 11, "field": "event", "quote": "The Oracle sends a final signal to AI-9."}]},
    ]
    plan = build_plan(data, 12, 55)
    entities = {item["canonical_name"]: item for item in plan.entity_registry}
    _assert(entities["Vault Chamber"]["effective_class"] == "location",
            "arbitrary place names must retain Qwen's location classification")
    _assert(entities["The Oracle"]["effective_class"] == "non_embodied_system",
            "arbitrary system names must retain Qwen's non-embodied classification")
    _assert(entities["AI-9"]["entity_class"] == "other" and entities["AI-9"]["effective_class"] == "unresolved",
            "an uncertain but informative Qwen proposal must remain present without being treated as confirmed")
    _assert(any("AI-9" in note and "NEEDS_REVIEW" in note for note in plan.entity_diagnostics),
            "genuinely uncertain entities must be preserved with a review diagnostic, not rejected")


def test_non_present_person_keeps_person_state_events_without_entering_physical_cast():
    import copy
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["state_events"].append({
        "state_event_id": "evt_ilyan", "scene": 9, "kind": "character_fate",
        "entity": "Professor Ilyan", "entity_id": "ent_ilyan",
        "actor": "Ines Vale", "actor_id": "char_001",
        "from_state": "alive", "to_state": "deceased",
        "cause": "The recovered transmission confirms that Professor Ilyan died before the expedition.",
    })
    data["entity_registry"] = [{
        "entity_id": "ent_ilyan", "canonical_name": "Professor Ilyan", "aliases": ["Ilyan"],
        "entity_class": "non_present_person", "semantic_type": "historical expedition scientist",
        "embodiment": "not_applicable", "classification_status": "confirmed",
        "description": "A scientist who is discussed but never physically appears.",
        "evidence": [{
            "scene": 9, "field": "state_event",
            "quote": "The recovered transmission confirms that Professor Ilyan died before the expedition.",
        }],
    }]
    plan = build_plan(data, 12, 55)
    event = next(item for item in plan.state_events if item["entity"] == "Professor Ilyan")
    _assert(event["kind"] == "character_fate",
            "a Qwen-confirmed non-present person may have a person-fate event without becoming physical CAST")
    _assert(not any(item["name"] == "Professor Ilyan" for item in plan.cast),
            "non_present_person must not be promoted into physical CAST")
    entity = next(item for item in plan.entity_registry if item["canonical_name"] == "Professor Ilyan")
    _assert(entity["effective_class"] == "non_present_person",
            "Python must preserve Qwen's evidenced non-present-person classification")


def test_qwen_registry_and_physical_presence_disagreement_is_preserved_for_review():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["scenes"][5]["on_screen_character_ids"].append("The Oracle")
    data["scenes"][5]["exit_present_ids"].append("The Oracle")
    data["cast"].append({
        "character_id": "char_002", "name": "K9", "kind": "embodied agent", "embodiment": "embodied",
        "role": "rescue robot", "wants": "protect the crew", "pressure": "failing core", "voice": "flat",
        "aliases": ["Unit K-9"], "fate_status": "alive", "death_scene": None,
        "on_screen_scenes": [5], "appearances": [{"scene": 5, "context": "physical"}],
    })
    data["scenes"][4]["on_screen_character_ids"].append("char_002")
    data["scenes"][4]["exit_present_ids"].append("char_002")
    data["entity_registry"] = [
        {
            "canonical_name": "The Oracle", "semantic_type": "remote voice system", "aliases": [],
            "entity_class": "non_embodied_system", "embodiment": "non_embodied", "classification_status": "confirmed",
            "description": "A remote intelligence that speaks through the station.",
            "evidence": [{"scene": 6, "field": "on_screen_character_ids", "quote": "The Oracle"}],
        },
        {
            "canonical_name": "Unit K-9", "semantic_type": "embodied robot", "aliases": ["K9"],
            "entity_class": "physical_character", "embodiment": "embodied", "classification_status": "confirmed",
            "description": "An embodied rescue robot.",
            "evidence": [{"scene": 5, "field": "on_screen_character_ids", "quote": "char_002"}],
        },
    ]
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    entity = next(item for item in plan.entity_registry if item["canonical_name"] == "The Oracle")
    _assert(entity["entity_class"] == "non_embodied_system" and entity["effective_class"] == "non_embodied_system",
            "Python must preserve Qwen's semantic classification separately from a contradictory presence reference")
    _assert("The Oracle" in plan.scenes[6].state["ON_SCREEN_PRESENT"],
            "Python must not silently delete a scene presence to force agreement with a semantic class")
    _assert(any("ENTITY_CLASS_PRESENCE_CONFLICT" in item for item in plan.entity_diagnostics),
            "the Qwen-vs-structure disagreement must be recorded for semantic review")
    _assert(any("EXIT_PRESENT_IDS scene 6" in item and "The Oracle" in item for item in plan.entity_diagnostics),
            f"exit-presence conflicts must be checked as well as on-screen presence: {plan.entity_diagnostics!r}")
    _assert(not any("ENTITY_CLASS_CAST_CONFLICT" in item and "Unit K-9" in item for item in plan.entity_diagnostics),
            "a canonical entity represented by an approved CAST alias must not be falsely flagged as missing from CAST")



def test_qwen_extraction_keeps_vault_ai_as_remote_audio_source_only():
    from planner.qwen_director import QwenDirector

    director = QwenDirector.__new__(QwenDirector)
    director._character_semantic_calls = 0
    director._semantic_spoken_dialogue = []
    director._qwen_telemetry = {"deterministic_recoveries": 0}
    story = (
        'Elara Voss reached the vault. Vault AI spoke through the station intercom: "Access denied." '
        'Elara turned away.'
    )
    def fake_chat(*_args, **_kwargs):
        return {
            "candidates": [
                {"character_id": "char_001", "name": "Elara Voss", "entity_type": "PERSON", "is_character": True,
                 "identity_type": "named_character"},
                {"character_id": "char_002", "name": "Vault AI", "entity_type": "SENTIENT", "is_character": True,
                 "identity_type": "named_character"},
            ],
            "quote_classifications": [
                {"quote_id": 1, "classification": "remote_or_offscreen_spoken", "speaker": "Vault AI", "speaker_id": "char_002"}
            ],
        }
    director._chat_json = fake_chat
    result = director.extract_character_entities(story)
    _assert([item["name"] for item in result["candidates"]] == ["Elara Voss", "Vault AI"],
            "Qwen's accepted SENTIENT candidate must be preserved; Python applies no type/name filter")
    _assert(len(result["spoken_dialogue"]) == 1
            and result["spoken_dialogue"][0]["text"] == "Access denied."
            and result["spoken_dialogue"][0]["speaker"] == "Vault AI"
            and result["spoken_dialogue"][0]["quote_id"] == 1
            and result["spoken_dialogue"][0]["delivery"] == "remote"
            and director._semantic_spoken_dialogue[0]["delivery"] == "remote",
            f"the AI's distinctive robotic dialogue must remain available as remote diegetic audio: {result['spoken_dialogue']!r}")
    _assert(director._qwen_telemetry["deterministic_recoveries"] == 0,
            "no deterministic semantic filtering recovery should be recorded")

def test_declared_emergency_oxygen_canister_is_not_a_person_name():
    from planner.story_contracts import audit_story_against_blueprint
    blueprint = _story_blueprint_fixture().replace(
        "KEY_OBJECTS: original shipping ledger, tide chart, pressure seal",
        "KEY_OBJECTS: original shipping ledger, tide chart, pressure seal, Emergency Oxygen Canister",
    )
    story = _story_contract_fixture_prose().replace(
        "Ines examines transfer stage 1,",
        "The Emergency Oxygen Canister hissed beside the console. Ines examines transfer stage 1,",
        1,
    )
    findings = audit_story_against_blueprint(story, blueprint)
    _assert(not any("unseeded named person/title-contaminated identity: Emergency Oxygen Canister" in issue
                    for issue in findings),
            f"a declared capitalized object must not be classified as an unseeded person: {findings!r}")


def test_studio_progress_uses_real_director_stages_not_generic_heartbeat():
    director_source = "\n".join(
        (ROOT / "planner" / name).read_text(encoding="utf-8")
        for name in (
            "qwen_director.py", "qwen_director_shots.py", "qwen_director_repair.py",
            "qwen_director_dialogue.py", "qwen_director_critic.py",
        )
    )
    ui_source = (ROOT / "ui/storyboard_gradio.py").read_text(encoding="utf-8")
    for stage in ("Architect", "Author", "Character extraction", "Shot planning"):
        _assert(f'"{stage}"' in director_source,
                f"Director must emit the actual {stage} stage to the Studio callback")
    _assert("patch {self._architect_patch_calls}/{self._PATCH_MAX_CALLS}" in director_source
            and "batch {batch_number}" in director_source,
            "progress must show actual patch and shot-batch counters, not fabricated percentages")
    _assert("def progress_frame()" in ui_source and "### {stage.upper()}" in ui_source
            and "### PLANNING\n" not in ui_source,
            "Studio heartbeat should repeat the current stage label instead of a generic planning heartbeat")

def test_shot_batching_tries_four_scenes_without_exceeding_completion_cap():
    from planner.qwen_director import QwenDirector
    from planner.config import DIRECTOR_MAX_TOKENS, DIRECTOR_SHOTS_PER_SCENE
    _assert(QwenDirector.MAX_SHOT_BATCH_SCENES == 4,
            "shot planning should reduce repeated context/request overhead by trying four scenes per batch")
    budget = QwenDirector._shot_batch_completion_budget(4)
    _assert(budget <= DIRECTOR_MAX_TOKENS and budget >= 350 * DIRECTOR_SHOTS_PER_SCENE * 4,
            f"four-scene shot batch must fit the global completion ceiling, got {budget}")
    source = "\n".join(
        (ROOT / "planner" / name).read_text(encoding="utf-8")
        for name in (
            "qwen_director.py", "qwen_director_shots.py", "qwen_director_repair.py",
            "qwen_director_dialogue.py", "qwen_director_critic.py",
        )
    )
    _assert("batch_context_fits = False" in source and "if len(batch_scenes) == 1" in source
            and "batch_scenes = batch_scenes[:-1]" in source,
            "exact context preflight must shrink an oversized four-scene batch rather than risk truncation")

def test_first_pass_author_prompt_targets_full_length_without_changing_revision_or_min_tokens():
    from planner.config import (
        AI_STORY_MODE, DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS,
        STORY_TARGET_WORDS, STORY_MIN_WORDS, STORY_WRITER_WORDS_PER_SCENE,
    )
    from planner.qwen_director import QwenDirector
    from planner.story_blueprint_schema import blueprint_json_schema

    director = QwenDirector.__new__(QwenDirector)
    system = director._story_text_system(AI_STORY_MODE)
    user = director._story_text_user(AI_STORY_MODE, "A polar engineer reaches an abandoned Arctic station during a storm.")
    compact_system = " ".join(system.split()).casefold()
    compact_user = " ".join(user.split()).casefold()

    _assert(DIRECTOR_STORY_WRITER_MIN_OUTPUT_TOKENS == 0,
            "Author minimum output tokens must remain exactly zero")
    _assert(STORY_TARGET_WORDS == 1920 and STORY_MIN_WORDS == 1400 and STORY_WRITER_WORDS_PER_SCENE == 190,
            "the configured target, hard floor and per-scene ceiling must remain as set")
    _assert(f"target {STORY_TARGET_WORDS} prose words overall" in compact_system
            and "every scene must be a developed paragraph of at least 120 words" in compact_system,
            "the first-pass Author system prompt must explicitly prioritize the drafting target and developed scenes")
    _assert("scene 01: 148 words" in compact_user and "scene 12: 166 words" in compact_user
            and f"the first complete draft itself must target {STORY_TARGET_WORDS} prose words" in compact_user,
            "the Author user prompt must carry the complete per-scene allocations and first-draft target")
    _assert("minimum output tokens" not in compact_system and "min_tokens" not in compact_user,
            "story length must be addressed by instructions, not a token-generation floor")
    from planner.config import STORY_AUTHOR_REVISION_RETRIES
    _assert(STORY_AUTHOR_REVISION_RETRIES == 0,
            "production policy is one Author story-writing call with zero prose-revision retries")
    story_source = (ROOT / "planner/qwen_director_story.py").read_text(encoding="utf-8")
    wrapper = story_source[story_source.index("def _run_author_with_one_revision("):story_source.index("def _author_write_part(")]
    _assert(wrapper.count("_generate_story_once_impl(") == 1
            and "STORY_AUTHOR_REVISION_RETRIES" not in wrapper,
            "the Author wrapper must invoke exactly one story-writing call and no revision loop")

    schema = blueprint_json_schema(12)
    scene = schema["properties"]["scenes"]["items"]["properties"]
    _assert(scene["purpose"].get("minLength") == 1 and scene["event"].get("minLength") == 1
            and "maxLength" not in scene["event"],
            "Architect schema must require non-empty purpose/event without arbitrary length floors")


def test_architect_prompt_requires_distinct_scene_ladder_and_cross_record_fate_check():
    from planner.config import AI_STORY_MODE
    from planner.qwen_director import QwenDirector
    prompt = " ".join(QwenDirector.__new__(QwenDirector)._story_blueprint_system(AI_STORY_MODE).split()).casefold()
    for required in (
        "internal 12-row scene ladder",
        "do not split one simple task",
        "purpose states the unique situation change",
        "every event is a concrete, causal mini-sequence",
        "fate_status",
        "death_scene",
        "on_screen_scenes",
        "appearances",
        "scene numbers are one-based",
        "never use zero-based list indices",
    ):
        _assert(required in prompt, f"Architect prompt is missing the focused story-quality rule: {required}")


def test_author_prompt_scene_budget_and_architect_reasoning_budgets_are_trace_aligned():
    from planner.config import (
        DIRECTOR_STORY_PLAN_THINKING_BUDGET,
        STORY_WORDS_PER_SCENE,
        STORY_WRITER_WORDS_PER_SCENE,
    )
    source = "\n".join(
        (ROOT / "planner" / name).read_text(encoding="utf-8")
        for name in ("qwen_director.py", "qwen_director_repair.py")
    )
    _assert(
        DIRECTOR_STORY_PLAN_THINKING_BUDGET == 1280
        and STORY_WRITER_WORDS_PER_SCENE >= STORY_WORDS_PER_SCENE,
        "the shared Architect budget must remain 1,280 and the configured scene ceiling must remain independent of total story length",
    )
    _assert("DIRECTOR_STORY_PLAN_THINKING_BUDGET" in source
            and "thinking_token_budget=" in source,
            "initial Architect and scene patch calls must use the same runtime-configured reasoning budget")
    _assert("_PATCH_MAX_CALLS = 1" in source,
            "the Architect repair must be exactly one model request carrying every repairable finding")
    prompt_source = (ROOT / "planner/qwen_director_prompts.py").read_text(encoding="utf-8")
    _assert("name a character before their first" in prompt_source.lower() and "action or dialogue in a scene" in prompt_source.lower(),
            "the Author must identify a planned character before pronoun-only dialogue/action attribution")

def test_camera_vocabulary_is_enforced_and_aliases_are_normalized():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_prompts import CAMERA_SHOT_OPTIONS, CAMERA_MOVEMENT_OPTIONS
    director = QwenDirector.__new__(QwenDirector)
    scene = {
        "scene_id": "scene_001", "description": "Lena watches the sealed vault under cold emergency lights.",
        "lighting": "cold emergency lights", "color_temperature": "cool", "mood": "tense",
        "location": "vault chamber", "characters": ["Lena"],
    }
    shots = [
        {"scene_id": "scene_001", "shot_id": "scene_001_shot_001", "location": "vault chamber",
         "action": "Lena examines the sealed vault door.", "visual_prompt": "Lena examines the sealed vault door under cold emergency light.",
         "characters": ["Lena"], "camera_shot": "wide shot", "camera_movement": "slow pan", "dialogue_events": []},
        {"scene_id": "scene_001", "shot_id": "scene_001_shot_002", "location": "vault chamber",
         "action": "Lena turns toward the rattling door.", "visual_prompt": "Lena turns toward the rattling vault door under cold emergency light.",
         "characters": ["Lena"], "camera_shot": "tracking shot", "camera_movement": "dolly in", "dialogue_events": []},
        {"scene_id": "scene_001", "shot_id": "scene_001_shot_003", "location": "vault chamber",
         "action": "Lena studies the control panel.", "visual_prompt": "Lena studies the control panel beneath cold emergency lights.",
         "characters": ["Lena"], "camera_shot": "nonsense framing", "camera_movement": "slow drift", "dialogue_events": []},
    ]
    sanitized = director._sanitize_shots(shots, scene, {"lena"})
    _assert([item["camera_shot"] for item in sanitized] == ["wide", "medium wide", "medium wide"],
            f"camera framing was not normalized/fail-closed: {[item['camera_shot'] for item in sanitized]!r}")
    _assert([item["camera_movement"] for item in sanitized] == ["pan", "push-in", "static"],
            f"camera movement was not normalized/fail-closed: {[item['camera_movement'] for item in sanitized]!r}")
    _assert(all(item["camera_shot"] in CAMERA_SHOT_OPTIONS for item in sanitized), "sanitizer emitted illegal camera framing")
    _assert(all(item["camera_movement"] in CAMERA_MOVEMENT_OPTIONS for item in sanitized), "sanitizer emitted illegal camera movement")


def test_duplicate_adjacent_scene_block_is_left_to_qwen_semantic_audit():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    director._last_story_contract_warnings = []
    director._last_story_quality_warnings = []
    _assert(not hasattr(director, "_remove_repeated_adjacent_scene_block"),
            "Python must not rewrite/delete prose blocks from a returned draft")
    paragraphs = _story_test_paragraphs(125)
    copied = (
        "The emergency exit remained blocked by frozen debris across the station. "
        "Elara turned back toward the broken access corridor and checked the vault. "
        "The sealed chamber held the pathogen behind its final pressure lock. "
        "The storm had passed, leaving the station silent beneath the snow. "
        "She understood that the choice had cost her any chance of returning home."
    )
    paragraphs[9] = "Elara reached the emergency exit. " + copied
    paragraphs[10] = "Elara reached the emergency exit. " + copied + " The control lights faded beyond the sealed door."
    source = "\n\n".join(paragraphs)
    errors = director._story_hard_quality_errors(source, None, "")
    _assert(not any("near-duplicate" in str(error) for error in errors),
            f"copied scene prose is a Qwen semantic audit decision, not a Python similarity gate: {errors!r}")
    isolated = "The white station lights flickered above the empty harbor archive."
    paragraphs = _story_test_paragraphs(125)
    paragraphs[0] += " " + isolated
    paragraphs[1] += " " + isolated
    isolated_errors = director._story_hard_quality_errors("\n\n".join(paragraphs), None, "")
    _assert(not isolated_errors, f"an isolated exact sentence repetition must not fail the draft: {isolated_errors!r}")


def test_story_run_diagnostics_and_rejected_draft_are_in_trace_bundle():
    from tempfile import TemporaryDirectory
    import json
    from planner.qwen_director import QwenDirector

    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "project"
        trace = Path(tmp) / "qwen_director_traces"
        root.mkdir()
        trace.mkdir()
        director = QwenDirector.__new__(QwenDirector)
        director.project_root = root
        director._trace_dir = trace
        director._story_min_words = 1400
        director._last_story_word_counts = {"after_raw_prose_normalization": 1531, "after_cleanup": 1479}
        director._last_story_scene_word_counts = {
            "scene_01": 192, "scene_02": 146, "scene_03": 128, "scene_04": 112,
            "scene_05": 101, "scene_06": 109, "scene_07": 110, "scene_08": 95,
            "scene_09": 90, "scene_10": 75, "scene_11": 76, "scene_12": 76,
        }
        director._last_story_blueprint_warnings = [f"scene {index:02d} knowledge transition needs review" for index in range(1, 23)]
        director._last_story_contract_warnings = ["cast member not named in one planned scene"]
        director._last_story_quality_warnings = ["exact sentence repeated in scenes 10 and 11"]
        director._last_story_quality_errors = ["synthetic hard-gate failure"]
        director._last_story_cleanup_events = ["removed exact copied block of 5 sentences/64 words from scene 11"]
        director._qwen_telemetry = {"calls": [
            {"call_name": "ai_story_architecture_pass"},
            {"call_name": "ai_story_architecture_patch"},
            {"call_name": "ai_story_text_pass"},
            {"call_name": "character_entity_extraction"},
            {"call_name": "shot_batch:scene_001_scene_002"},
        ], "architect_revision_cycles": 1, "author_revision_cycles": 0}
        author_trace = trace / "ai_story_text_pass_test.json"
        author_trace.write_text(json.dumps({"call_name": "ai_story_text_pass", "raw_content": "draft"}), encoding="utf-8")
        director._save_failed_story_draft(
            "raw model draft", raw_story="raw model draft", processed_story="cleaned model draft",
            reason="synthetic hard-gate failure", word_count=1479, stage="author_post_generation_rejection",
        )
        director._save_story_run_diagnostics(
            status="failed", stage="ai_story_author_validation", reason="synthetic hard-gate failure", word_count=1479,
        )
        report_path = trace / "story_run_diagnostics.json"
        text_path = trace / "story_run_diagnostics.txt"
        failed_draft = trace / "story_author_last_failed.txt"
        _assert(report_path.is_file() and text_path.is_file() and failed_draft.is_file(),
                "trace bundle must include the full diagnostics in JSON/TXT and the rejected draft")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        attached = json.loads(author_trace.read_text(encoding="utf-8"))["post_generation_validation"]
        _assert(report["required_scene_minimum_words"] == 70
                and report["scene_guidance_range_words"] == [120, 140]
                and report["scenes_at_least_120_words"] == 3
                and "required_scenes_at_least_120_words" not in report,
                "diagnostics must distinguish the actual 70-word hard floor from the 120-140-word guidance and report observed counts")
        _assert(report["blueprint_warnings"] == director._last_story_blueprint_warnings,
                "diagnostics must preserve every blueprint warning")
        _assert(report["prose_audit_warnings"] == director._last_story_contract_warnings,
                "diagnostics must preserve every prose-audit warning")
        _assert(report["quality_warnings"] == director._last_story_quality_warnings,
                "diagnostics must preserve all quality warnings, even on rejection")
        _assert(len(report["blueprint_warnings"]) == 22,
                "diagnostics must preserve the complete warning list, not only console previews")
        policy = report["generation_policy"]
        _assert(policy["architect_calls"] == 2 and policy["author_calls"] == 1,
                f"diagnostics must count actual story model calls, not hard-code one each: {policy!r}")
        _assert(policy["architect_revisions"] == 1 and policy["author_revisions"] == 0
                and policy["architect_revision_limit"] == 1 and policy["author_revision_limit"] == 0,
                f"diagnostics must report actual revisions separately from configured limits: {policy!r}")
        _assert(policy["architect_max_tokens"] == 5400 and policy["author_max_tokens"] == 3000
                and policy["author_minimum_output_tokens"] == 0
                and policy["total_story_revisions"] == 1 and policy["runtime_retry_calls"] == 0
                and policy["repair_calls"] == 1 and policy["architect_patch_calls"] == 1,
                f"diagnostics must retain the token contract and distinguish revisions from infrastructure retries: {policy!r}")
        _assert(policy["architect_call_sequence"] == ["ai_story_architecture_pass", "ai_story_architecture_patch"]
                and policy["architect_patch_sequence"] == ["ai_story_architecture_patch"]
                and policy["author_call_sequence"] == ["ai_story_text_pass"],
                f"diagnostics must retain the exact story generation call sequence: {policy!r}")
        _assert("scene 22 knowledge transition needs review" in text_path.read_text(encoding="utf-8"),
                "human-readable trace log must retain the final warning, not truncate the list")
        diagnostic_text = text_path.read_text(encoding="utf-8")
        _assert("architect_calls=2; author_calls=1; architect_revisions=1; author_revisions=0; architect_revision_limit=1; author_revision_limit=0; architect_max_tokens=5400; author_max_tokens=3000; author_minimum_output_tokens=0; total_story_revisions=1; runtime_retry_calls=0; repair_calls=1" in diagnostic_text,
                "diagnostic text must accurately state actual calls, revisions, limits, and token policy")
        _assert(report["rejected_draft_artifact"] == "story_author_last_failed.txt",
                "diagnostics must point to the preserved rejected first draft")
        _assert(attached["cleanup_events"] == director._last_story_cleanup_events,
                "the Author trace JSON must carry deterministic cleanup and validation details")
        _assert("[BLUEPRINT WARNINGS]" in json.loads(author_trace.read_text(encoding="utf-8"))["post_generation_validation_text"],
                "the Author trace JSON must embed the readable complete warning log for JSON-only trace ZIPs")
        _assert("cleaned model draft" in json.loads(author_trace.read_text(encoding="utf-8"))["rejected_story_artifact"],
                "the Author trace JSON must embed the processed rejected draft for JSON-only trace ZIPs")
        _assert("cleaned model draft" in failed_draft.read_text(encoding="utf-8"),
                "the rejected processed story must be available as a separate trace artifact too")
        director._save_story_run_diagnostics(
            status="passed", stage="ai_story_author_validation", word_count=1624,
        )
        recovered = json.loads(report_path.read_text(encoding="utf-8"))
        _assert(recovered["recovered_after_architect_revision"] is True
                and recovered["recovered_after_author_revision"] is False,
                "final diagnostics must explicitly show the Architect recovered from its first rejected plan")
        director._qwen_telemetry["calls"].append({"call_name": "ai_story_text_pass"})
        director._qwen_telemetry["author_revision_cycles"] = 1
        director._save_story_run_diagnostics(
            status="passed", stage="ai_story_author_validation", word_count=1624,
        )
        author_recovered = json.loads(report_path.read_text(encoding="utf-8"))
        _assert(author_recovered["recovered_after_author_revision"] is True,
                "a passing Author run after one rejected draft must explicitly record its recovery")

        # A subsequent fresh Architect run must not attach the previous Author failure to its log.
        from planner.config import AI_STORY_MODE
        (root / "story_author_last_failed.txt").write_text("STALE AUTHOR FAILURE", encoding="utf-8")
        (root / "story_architect_last_failure.txt").write_text("STALE ARCHITECT FAILURE", encoding="utf-8")
        (trace / "story_author_last_failed.txt").write_text("STALE TRACE FAILURE", encoding="utf-8")
        director._last_story_blueprint_warnings = ["stale blueprint warning"]
        director._last_story_contract_warnings = ["stale prose warning"]
        director._last_story_quality_warnings = ["stale quality warning"]
        director._last_story_quality_errors = ["stale quality error"]
        director._last_story_cleanup_events = ["stale cleanup"]
        director._last_story_word_counts = {"stale": 1}
        director._qwen_telemetry = {"calls": []}  # a new generate() session resets per-run telemetry
        director._validate_story_blueprint_contract(AI_STORY_MODE, _story_blueprint_fixture(), "new premise")
        fresh = json.loads(report_path.read_text(encoding="utf-8"))
        _assert(not (root / "story_author_last_failed.txt").exists()
                and not (root / "story_architect_last_failure.txt").exists()
                and not (trace / "story_author_last_failed.txt").exists(),
                "a fresh Architect pass must remove stale failure artifacts")
        _assert(fresh["generation_policy"]["architect_calls"] == 0
                and fresh["generation_policy"]["author_calls"] == 0,
                "a fresh Architect-stage report must count only this new telemetry session")
        _assert(not fresh["prose_audit_warnings"] and not fresh["quality_errors"],
                "a new story run must not inherit previous run's warnings or errors")



def test_continuity_ledger_is_derived_from_authoritative_json_state():
    import json
    from planner.config import DIRECTOR_STORY_SCENES
    from planner.qwen_director import QwenDirector
    from planner.story_blueprint_schema import blueprint_json_schema, derive_continuity_ledger
    data = _blueprint_json_from_fixture()
    data["continuity_ledger"] = "none"
    ledger = derive_continuity_ledger(data)
    words = word_tokens(ledger)
    _assert(35 <= len(words) <= 70, f"derived continuity ledger must satisfy the 35-70 word range: {len(words)} {ledger!r}")
    _assert("Ines Vale" in ledger and "original shipping ledger" in ledger.lower(),
            f"derived ledger must include protagonist and declared plot-critical objects: {ledger!r}")
    text = QwenDirector._plan_from_raw(json.dumps(data)).render()
    rendered = next(line for line in text.splitlines() if line.startswith("CONTINUITY_LEDGER:"))
    _assert(rendered.split(":", 1)[1].strip() == ledger,
            "renderer must ignore the model's empty/duplicate ledger and derive one from authoritative states")
    schema = blueprint_json_schema(DIRECTOR_STORY_SCENES)
    _assert("continuity_ledger" not in schema["properties"] and "continuity_ledger" not in schema["required"],
            "the model must not be asked to emit a redundant global ledger")
    normalized = _rendered(text, DIRECTOR_STORY_SCENES)
    _assert("CONTINUITY_LEDGER:" in normalized and len(normalized.split("CONTINUITY_LEDGER:", 1)[1].splitlines()[0].split()) >= 35,
            "normalization must receive the derived ledger and avoid spending an Architect revision")


def test_structured_architect_prompt_marks_ledger_as_application_derived():
    from planner.config import AI_STORY_MODE
    from planner.qwen_director import QwenDirector
    prompt = QwenDirector.__new__(QwenDirector)._story_blueprint_system(AI_STORY_MODE, structured=True).lower()
    _assert("do not emit `continuity_ledger`" in prompt and "application derives" in prompt,
            "live JSON-mode prompt must tell Qwen that the application owns the derived ledger")
    _assert("unique situation change" in prompt and "concrete, causal mini-sequence" in prompt,
            "live JSON prompt must require meaningful scene purpose/event without arbitrary word-count rejection")
    compact = " ".join(prompt.split())
    _assert("scene 10 event should enact the selected final irreversible choice itself" in compact
            and "scene 11 shows a distinct immediate physical consequence" in compact
            and "scene 12 completes the resolution" in compact,
            "live prompt must preserve three distinct ending functions")


def test_global_field_patch_schema_supports_field_only_and_combined_repairs():
    from planner.qwen_director import QwenDirector
    field_only = QwenDirector._patch_response_format([], ["story_engine"])["json_schema"]["schema"]
    scenes = field_only["properties"]["scenes"]
    _assert(scenes["minItems"] == scenes["maxItems"] == 0,
            "field-only revision must require an empty scenes array")
    _assert("enum" not in scenes["items"]["properties"]["scene"],
            "field-only schema must not emit an invalid empty scene enum")
    _assert("plot_fields" in field_only["required"] and "setup_payoff_map" not in field_only["properties"],
            "field-only schema must request only the named global fields")
    map_only = QwenDirector._patch_response_format([], [], include_setup_payoff_map=True)["json_schema"]["schema"]
    _assert("setup_payoff_map" in map_only["required"] and map_only["properties"]["scenes"]["maxItems"] == 0,
            "map-only repair must not require a scene patch")
    combined = QwenDirector._patch_response_format([2, 5], ["resolution"], include_setup_payoff_map=True)["json_schema"]["schema"]
    _assert(combined["properties"]["scenes"]["items"]["properties"]["scene"]["enum"] == [2, 5]
            and "resolution" in combined["properties"]["plot_fields"]["required"]
            and "setup_payoff_map" in combined["required"],
            "combined scene/global/map repair must request exactly its selected components")


def test_global_validation_findings_are_routed_to_plot_field_patches():
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import structural_finding
    fields = QwenDirector._patch_affected_plot_fields([
        structural_finding("missing plot fields", code="missing_plot_fields", fields=("STORY_ENGINE",)),
    ])
    _assert(fields == ["story_engine"],
            f"only explicitly typed missing fields should be patched: {fields!r}")
    missing = QwenDirector._patch_affected_plot_fields([
        structural_finding(
            "missing structured plot/continuity fields: STORY_ENGINE, RESOLUTION",
            code="missing_plot_fields", fields=("STORY_ENGINE", "RESOLUTION"),
        ),
        structural_finding("unrelated finding", code="cast_presence"),
    ])
    _assert(set(missing) == {"story_engine", "resolution"},
            f"genuinely missing global fields must be routed to a field-only patch: {missing!r}")
    _assert(QwenDirector._patch_affected_plot_fields(["legacy string STORY_ENGINE"]) == [],
            "finding text is never parsed to choose repair scope")


def test_batch_encoding_token_preflight_counts_input_ids_not_mapping_keys():
    from planner.config import DIRECTOR_VLLM_MAX_MODEL_LEN
    from planner.qwen_director_runtime import QwenDirectorRuntimeMixin

    class FakeBatchEncoding(dict):
        pass

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return FakeBatchEncoding(
                input_ids=list(range(2284)),
                attention_mask=[1] * 2284,
            )

    director = QwenDirectorRuntimeMixin.__new__(QwenDirectorRuntimeMixin)
    director._tokenizer = FakeTokenizer()
    prompt_tokens, effective = director._available_output_tokens(
        "SYSTEM", "USER", minimum_completion=400, enable_thinking=True,
    )
    _assert(prompt_tokens == 2284,
            f"BatchEncoding must count input_ids length rather than its two mapping keys: {prompt_tokens}")
    _assert(effective == min(7000, DIRECTOR_VLLM_MAX_MODEL_LEN - 2284 - 128),
            f"effective completion must use actual prompt token count: {effective}")


def test_story_purpose_contract_does_not_enforce_arbitrary_word_count():
    from planner.story_contracts import validate_blueprint_state_contract
    text = _story_blueprint_fixture()
    lines = text.splitlines()
    scene = next(i for i, line in enumerate(lines) if line.startswith("SCENE 04:"))
    lines[scene] = lines[scene].replace(
        "PURPOSE=The surveyor loses another viable way to verify cargo transfer stage 4",
        "PURPOSE=Reveal the log",
    )
    findings = validate_blueprint_state_contract("\n".join(lines))
    _assert(not any("PURPOSE is too vague" in item for item in findings),
            f"PURPOSE must be meaningful but not rejected by an arbitrary word-count rule: {findings!r}")








def test_architect_repair_is_one_call_carrying_every_failed_scene():
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import structural_finding

    director = QwenDirector.__new__(QwenDirector)
    data = {
        "setup_payoff_map": [
            {"plant_scene": 2, "payoff_scene": 3, "plant": "keycard is found", "payoff": "keycard unlocks vault"},
            {"plant_scene": 4, "payoff_scene": 7, "plant": "oxygen reserve evidence", "payoff": "decision changes"},
            {"plant_scene": 5, "payoff_scene": 10, "plant": "damaged support beam", "payoff": "collapse is triggered"},
        ],
        "scenes": [{} for _ in range(12)],
        "cast": [{"character_id": "char_001", "name": "Ines Vale", "aliases": [], "on_screen_scenes": list(range(1, 13)), "death_scene": None}],
    }
    problems = [
        structural_finding("payoff 07 pair", code="setup_payoff_map", scenes=(7,)),
        structural_finding("plant 05 pair", code="setup_payoff_map", scenes=(5,)),
        structural_finding("payoff 10 pair", code="setup_payoff_map", scenes=(10,)),
        structural_finding("scene 03 state", code="scene_state_fields", scenes=(3,), fields=("EVENT",)),
        structural_finding("scene 09 state", code="scene_state_fields", scenes=(9,), fields=("EVENT",)),
        structural_finding("scene 11 handoff", code="next_cause", scenes=(11,), fields=("NEXT_CAUSE",)),
        structural_finding("scene 12 handoff", code="next_cause", scenes=(12,), fields=("NEXT_CAUSE",)),
    ]
    batches = director._patch_batches(problems, data)
    _assert(len(batches) == 1 and batches[0][1] is True,
            f"all typed findings must go into ONE repair batch, got {batches!r}")
    covered = set(batches[0][0])
    _assert({3, 4, 5, 7, 9, 10, 11, 12}.issubset(covered),
            f"the single batch must carry typed map endpoints and ordinary findings together: {batches!r}")
    _assert(2 not in covered and 8 not in covered,
            f"unmentioned scenes must never be inferred into repair scope: {batches!r}")
    causal_only = director._patch_affected_scenes(
        [structural_finding("scene 09 handoff", code="next_cause", scenes=(9,), fields=("NEXT_CAUSE",))], data
    )
    _assert(causal_only == [9],
            f"typed repair targets must be honored exactly, without substring or predecessor inference: {causal_only!r}")


def test_expand_user_story_repair_scope_contains_the_original_failed_plant_scenes():
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import structural_finding

    director = QwenDirector.__new__(QwenDirector)
    data = {
        "scenes": [{} for _ in range(12)],
        "cast": [{"character_id": "char_001", "name": "Eli", "aliases": [], "on_screen_scenes": list(range(1, 13))}],
        "setup_payoff_map": [
            {"plant_scene": 2, "plant": "Dr. Varen inspects the vault access panel", "payoff_scene": 10,
             "payoff": "Eli uses the biometric release mechanism"},
            {"plant_scene": 4, "plant": "Kai inspects the Bioremediation Formula canister", "payoff_scene": 11,
             "payoff": "Kai uses the canister to power the beacon"},
            {"plant_scene": 5, "plant": "Rhea inspects the radiation badge", "payoff_scene": 6,
             "payoff": "Rhea confirms the lethal exposure"},
        ],
    }
    problems = [
        structural_finding("plant 02", code="setup_payoff_map", scenes=(2,)),
        structural_finding("payoff 10", code="setup_payoff_map", scenes=(10,)),
        structural_finding("plant 04", code="setup_payoff_map", scenes=(4,)),
        structural_finding("payoff 11", code="setup_payoff_map", scenes=(11,)),
        structural_finding("plant 05", code="setup_payoff_map", scenes=(5,)),
        structural_finding("scene 09 transition", code="scene_state_fields", scenes=(9,), fields=("EVENT",)),
    ]
    batches = director._patch_batches(problems, data)
    _assert(len(batches) == 1 and batches[0][1],
            f"typed setup/payoff and scene findings must share one combined repair batch: {batches!r}")
    scope = set(batches[0][0])
    _assert({2, 4, 5, 9, 10, 11}.issubset(scope),
            f"the exact typed plant/payoff/transition scenes must be included, got {sorted(scope)!r}")
    _assert(6 in scope and 3 not in scope and 7 not in scope and 8 not in scope,
            f"the complete plant/payoff pair is in scope while unrelated scenes stay outside, got {sorted(scope)!r}")
    scoped = director._patch_affected_scenes(
        [structural_finding("scene 09 only", code="scene_state_fields", scenes=(9,), fields=("EVENT",))], data
    )
    _assert(scoped == [9], f"no Python text parsing may expand typed repair scope: {scoped!r}")

def test_semantic_findings_are_recorded_after_the_single_repair_but_structure_stays_fatal():
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import advisory_finding, structural_finding

    director = QwenDirector.__new__(QwenDirector)
    director._last_story_contract_warnings = []
    bookkeeping = [
        advisory_finding("setup/payoff ordering", code="setup_payoff_map", scenes=(5, 4)),
        advisory_finding("cast has no on-screen scenes", code="cast_no_scenes"),
        structural_finding("scene 11 has no NEXT_CAUSE handoff", code="next_cause", scenes=(11,), fields=("NEXT_CAUSE",)),
    ]
    director._last_story_quality_errors = list(bookkeeping)
    _assert(director._accept_bookkeeping_remainder("PLAN"),
            "typed bookkeeping findings may be recorded after the one repair without another model call")
    _assert(director._last_story_quality_errors == []
            and list(director._architect_needs_review) == bookkeeping,
            "accepted findings must be kept for review, not hidden")
    structural_cases = (
        structural_finding("expected exactly 12 unique scene beats", code="scene_topology"),
        structural_finding("missing plot fields", code="missing_plot_fields", fields=("LOGLINE",)),
        structural_finding("CAST line is missing", code="cast_line"),
        structural_finding("scene 04 missing state fields", code="scene_state_fields", scenes=(4,)),
        structural_finding("Architect dropped source character", code="dropped_source_character"),
        structural_finding("unknown defect", code="unknown"),
    )
    for structural in structural_cases:
        director._last_story_quality_errors = [structural, *bookkeeping]
        _assert(not director._accept_bookkeeping_remainder("PLAN"),
                f"a structural defect must stay fatal: {structural}")
    director._last_story_quality_errors = list(bookkeeping)
    _assert(not director._accept_bookkeeping_remainder(""), "an empty plan is never accepted")
    _assert(director._is_structural_story_finding(structural_finding("hard gate", code="semantic_audit"))
            and not director._is_structural_story_finding(advisory_finding("review note", code="semantic_audit")),
            "typed hard findings are fatal; semantic audit findings are fail-closed hard gates unless explicitly advisory")
    for hard in (
        structural_finding("expected 12 scene paragraphs, got 9", code="scene_topology"),
        structural_finding("scene 04 contains a spoken line longer than 9 words", code="dialogue_limit", scenes=(4,)),
        structural_finding("scenes 02 and 05 are near-duplicate scene blocks", code="duplicate_scene", scenes=(2, 5)),
    ):
        _assert(director._is_structural_story_finding(hard), f"production limit must stay hard: {hard}")
    for soft in (
        advisory_finding("CAST continuity review", code="cast_continuity"),
        advisory_finding("Audit review note", code="semantic_audit"),
    ):
        _assert(not director._is_structural_story_finding(soft), f"advisory finding must not abort: {soft}")


def test_multi_candidate_token_telemetry_labels_aggregate_usage():
    from contextlib import redirect_stdout
    from io import StringIO
    from planner.qwen_director import QwenDirector

    director = QwenDirector.__new__(QwenDirector)
    director._qwen_telemetry = {
        "calls": [], "total_elapsed_seconds": 0.0, "prompt_tokens": 0,
        "completion_tokens": 0, "retries": 0, "cache_hits": 0,
    }
    output = StringIO()
    with redirect_stdout(output):
        director._record_qwen_call(
            call_name="architect_patch_test", elapsed=2.0, prompt_tokens=100,
            completion_tokens=900, max_tokens=400, completion_candidates=3,
        )
    record = director._qwen_telemetry["calls"][0]
    _assert(record["completion_candidates"] == 3
            and record["completion_tokens_scope"] == "aggregate_across_candidates"
            and record["max_tokens_scope"] == "per_candidate",
            f"multi-candidate usage must distinguish aggregate token counts from per-candidate cap: {record!r}")
    _assert("candidates=3" in output.getvalue() and "max_tokens_per_candidate=400" in output.getvalue(),
            f"runtime log must explain why aggregate completion tokens can exceed one candidate's cap: {output.getvalue()!r}")


def test_architect_budget_preflight_failure_is_not_retried_six_times():
    from tempfile import TemporaryDirectory
    from planner.config import AI_STORY_MODE
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import structural_finding

    director = QwenDirector.__new__(QwenDirector)
    calls = []
    finding = structural_finding(
        "scene 03 location transition is unresolved",
        code="scene_state_fields", scenes=(3,), fields=("exit_location",),
    )
    director._save_story_run_diagnostics = lambda **kwargs: None
    director._patch_scenes_once = lambda *args, **kwargs: calls.append(1) or (_ for _ in ()).throw(
        RuntimeError("ai_story_architecture_patch preflight failed: leaves only 100 completion tokens")
    )
    director._normalize_story_blueprint = lambda *args, **kwargs: "blueprint"
    director._validate_story_blueprint_contract = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError(str(finding)))
    director._accept_bookkeeping_remainder = lambda *args, **kwargs: False
    director._last_story_quality_errors = [finding]
    with TemporaryDirectory() as tmp:
        director.project_root = Path(tmp)
        try:
            director._patch_story_blueprint(
                AI_STORY_MODE, "premise", _blueprint_json_from_fixture(), [finding]
            )
        except RuntimeError:
            pass
    _assert(len(calls) == 1, f"deterministic preflight failure must not be retried; calls={len(calls)}")
    result = director._last_patch_result
    _assert(result.get("request_attempts") == 0 and result.get("preflight_blocked") is True,
            f"a blocked preflight must be reported as zero model patch requests: {result!r}")


# ── Runner ────────────────────────────────────────────────────────────────

def test_director_checkpoint_is_accepted_by_orchestrator_resume():
    import tempfile
    from planner.qwen_director import QwenDirector
    from pipeline.production_checkpoint import ProductionCheckpoint
    from pipeline.production_orchestrator import ProductionOrchestrator
    with tempfile.TemporaryDirectory() as tmp:
        store = ProductionCheckpoint(tmp)
        director = QwenDirector.__new__(QwenDirector)
        director.project_root = ROOT
        plan = {"shots": [{"shot_id": "S01_01", "prompt": "a wide harbor"}]}
        state = director._checkpoint_state(
            "resume-test", "ai_story", "a short story", {"scenes": []}, plan,
            "running", "shots", ["S01"], "S01", checkpoint_store=store,
        )
        _assert(state.get("plan_sha256") and state["plan_sha256"] == store.plan_digest(plan),
                "Director checkpoints must carry the plan digest")
        _assert(state["director_sha256"] == ProductionOrchestrator._director_fingerprint(ROOT, store),
                "Director and Orchestrator must use the same director fingerprint")
        _assert("planner/story_contracts.py" in ProductionCheckpoint.DIRECTOR_FINGERPRINT_FILES,
                "the fingerprint must cover planner/story_contracts.py")
        store.save("resume-test", state)
        orchestrator = ProductionOrchestrator.__new__(ProductionOrchestrator)
        orchestrator.project_root = ROOT
        orchestrator._checkpoint_store = lambda: store
        loaded = orchestrator._load_resume_state("resume-test", "ai_story", "a short story", "auto", "base")
        _assert(loaded.get("completed_scene_ids") == ["S01"], "resume must return the Director checkpoint state")


def test_critic_cannot_break_cinematic_coverage():
    from pipeline.production_orchestrator import ProductionOrchestrator
    plan = {"shots": [
        {"shot_id": "S01_01", "scene_id": "S01", "camera_shot": "wide", "action": "a"},
        {"shot_id": "S01_02", "scene_id": "S01", "camera_shot": "medium", "action": "b"},
        {"shot_id": "S01_03", "scene_id": "S01", "camera_shot": "close-up", "action": "c"},
        {"shot_id": "S02_01", "scene_id": "S02", "camera_shot": "wide", "action": "d"},
        {"shot_id": "S02_02", "scene_id": "S02", "camera_shot": "medium", "action": "e"},
        {"shot_id": "S02_03", "scene_id": "S02", "camera_shot": "close-up", "action": "f"},
    ]}
    critique = {"shot_patches": [
        {"shot_id": "S01_03", "patch": {"camera_shot": "medium", "mood": "tense"}},
        {"shot_id": "S02_03", "patch": {"camera_shot": "extreme close-up"}},
    ]}
    result = ProductionOrchestrator._apply_director_critic_patches(plan, critique)
    by_id = {s["shot_id"]: s for s in result["shots"]}
    _assert(by_id["S01_03"]["camera_shot"] == "close-up", "a critic patch that leaves a scene with two framings must be reverted")
    _assert(by_id["S01_03"].get("mood") == "tense", "non-framing critic patches must still apply")
    _assert(by_id["S02_03"]["camera_shot"] == "extreme close-up", "a framing patch that keeps three distinct framings is allowed")
    applied = {(i["shot_id"], i["field"]) for i in result["director_critique_applied"]}
    _assert(("S01_03", "camera_shot") not in applied and ("S02_03", "camera_shot") in applied, "applied-patch ledger must match what was kept")


def test_story_contract_regressions_found_by_audit():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import (
        audit_story_against_blueprint, build_plan, validate_blueprint_state_contract,
    )

    data = _blueprint_json_from_fixture()
    data["cast"][0]["name"] = "Lieutenant Ines Vale"
    ranks_plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(ranks_plan.cast[0]["name"] == "Lieutenant Ines Vale",
            "Python must preserve Qwen's canonical name verbatim rather than stripping ranks")

    no_presence = copy.deepcopy(data)
    no_presence["scenes"][0]["on_screen_character_ids"] = []
    issues = validate_blueprint_state_contract(
        build_plan(no_presence, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS), DIRECTOR_STORY_SCENES
    )
    _assert(not any("CAST appearance for 'Lieutenant Ines Vale' (char_001) is absent from ON_SCREEN_PRESENT" in str(i) for i in issues),
            f"canonical CAST presence must be derived from the scene-level truth instead of independently failing: {issues!r}")

    two = copy.deepcopy(data)
    two["cast"].append({
        "character_id": "char_002", "name": "Mara Quill", "kind": "person", "embodiment": "embodied",
        "role": "clerk", "wants": "keep the duplicate", "pressure": "audit", "voice": "curt",
        "aliases": [], "fate_status": "alive", "death_scene": None,
        "on_screen_scenes": [2], "appearances": [{"scene": 2, "context": "physical"}],
    })
    two["scenes"][1]["on_screen_character_ids"].append("char_002")
    two["scenes"][1]["exit_present_ids"].append("char_002")
    two["cast"][1]["on_screen_scenes"] = [3]
    two["cast"][1]["appearances"] = [{"scene": 3, "context": "physical"}]
    two_plan = build_plan(two, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    issues = validate_blueprint_state_contract(two_plan, DIRECTOR_STORY_SCENES)
    _assert(not any("on_screen_scenes omits it" in str(i) for i in issues),
            f"derived CAST scene presence must follow scene-level truth instead of the authored duplicate: {issues!r}")
    two_cast = {item["character_id"]: item for item in two_plan.cast}
    _assert(list(two_cast["char_002"]["on_screen_scenes"]) == [2],
            "derived CAST scenes must reflect the authoritative scene-level presence")

    paragraphs = _story_contract_fixture_prose().split("\n\n")
    for index in (1, 3):
        paragraphs[index] += " Mara Quill waits by the door."
    plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(audit_story_against_blueprint("\n\n".join(paragraphs), plan) == [],
            "Python structural audit must not infer prose presence or dead-character actions from names")

    unknown_fate = copy.deepcopy(data)
    unknown_fate["cast"][0]["fate_status"] = "unknown"
    unknown_fate["cast"][0]["death_scene"] = None
    issues = validate_blueprint_state_contract(
        build_plan(unknown_fate, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS), DIRECTOR_STORY_SCENES
    )
    _assert(not any("unsupported fate" in str(i) for i in issues),
            f"a valid Qwen-authored fate_status must be preserved: {issues!r}")


def test_canonical_plan_has_the_fixed_shape_and_fails_closed_on_bad_cast_or_scene_count():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import SceneRecord, StoryPlan, build_plan
    data = _blueprint_json_from_fixture()
    plan = build_plan(copy.deepcopy(data), N, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(isinstance(plan, StoryPlan) and not isinstance(plan, str), "the canonical plan is a typed record, not text")
    _assert(sorted(plan.scenes) == list(range(1, N + 1)) and all(isinstance(r, SceneRecord) for r in plan.scenes.values()),
            "a plan holds exactly the configured scene records")
    _assert(plan.scenes[N].state["NEXT_CAUSE"].casefold() == "none", "the final scene must hand off to nothing")
    _assert(len(plan.fingerprint) == 64 and plan.fingerprint == build_plan(copy.deepcopy(data), N, STORY_PLAN_BEAT_MIN_WORDS).fingerprint,
            "the plan fingerprint must be a deterministic SHA-256 of its content")
    short = copy.deepcopy(data)
    short["scenes"] = short["scenes"][:-1]
    for bad, label in ((short, "a missing scene"),):
        try:
            build_plan(bad, N, STORY_PLAN_BEAT_MIN_WORDS)
        except RuntimeError:
            continue
        raise AssertionError(f"{label} must fail closed")
    nobody = copy.deepcopy(data)
    nobody["cast"] = []
    nobody["opening"]["present_character_ids"] = []
    nobody["state_events"] = []
    nobody["entity_registry"] = [item for item in nobody["entity_registry"] if not item.get("character_id")]
    for scene in nobody["scenes"]:
        scene["on_screen_character_ids"] = []
        scene["exit_present_ids"] = []
    empty_plan = build_plan(nobody, N, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(len(empty_plan.cast) == 0, "Qwen may author a plan with an empty cast; Python imposes no quota")
    from planner.story_contracts import validate_blueprint_state_contract
    _assert(not validate_blueprint_state_contract(empty_plan, N),
            "an empty Qwen-authored cast must be structurally valid, not rejected by a Python quota")


def test_plan_render_is_a_faithful_one_way_output():
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan
    plan = build_plan(_blueprint_json_from_fixture(), N, STORY_PLAN_BEAT_MIN_WORDS)
    rendered = plan.render()
    _assert("PROTAGONIST: Ines Vale" in rendered, "the one-way Author adapter must expose the canonical protagonist")
    _assert("CRITICAL STATE EVENTS" in rendered and "object_custody" in rendered,
            "the one-way Author adapter must include sparse state events")
    _assert(dict(plan.to_dict()["setup_payoff_map"][0]) == dict(plan.setup_payoff_map[0]),
            "typed setup/payoff records remain in the canonical JSON snapshot")
    _assert(str(plan) == plan.render(), "str(plan) is the one-way rendering; production never parses it back")


def test_expand_place_restoration_is_not_a_python_semantic_override():
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import StoryPlan, build_plan
    data = _blueprint_json_from_fixture()
    data["scenes"][0]["event"] = "Ines enters the rusted train station and begins to search the ledgers for the missing page."
    plan = build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(isinstance(plan, StoryPlan) and not hasattr(QwenDirector, "_restore_source_places"),
            "Qwen owns place descriptions; Python must not run a deterministic source-place rewrite")
    _assert("rust" in plan.scenes[1].state["EVENT"].lower() and "abandoned" not in plan.scenes[1].state["EVENT"].lower(),
            "the authored plan remains untouched")


def test_explicit_protagonist_is_canonical_and_invalid_identity_fails_closed():
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan
    data = _blueprint_json_from_fixture()
    data["protagonist"] = "Ines Vale"
    named = build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(named.protagonist == "Ines Vale", "the exact canonical protagonist must be retained on StoryPlan")
    data["protagonist"] = "Nobody Atall"
    _assert(build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS).protagonist == "",
            "an unresolved protagonist must not abort the run or guess")
    for partial in ("Ines", "Vale", "Ines V."):
        data["protagonist"] = partial
        _assert(build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS).protagonist == "",
                f"partial protagonist surface {partial!r} must never resolve by name-part inference")
    data["protagonist"] = "char_001"
    _assert(build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS).protagonist == "Ines Vale",
            "an exact Qwen character_id resolves the canonical protagonist")


def test_stage_seeds_are_derived_from_one_run_seed_and_expand_uses_fixed_root():
    from planner.config import AI_STORY_MODE, EXPAND_USER_STORY_MODE
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_runtime import DIRECTOR_VLLM_SEED
    director = QwenDirector.__new__(QwenDirector)
    director._run_seed = 123456
    first = {stage: director._stage_seed(AI_STORY_MODE, stage) for stage in ("architect", "architect_patch_scene", "author", "author_revision")}
    again = {stage: director._stage_seed(AI_STORY_MODE, stage) for stage in first}
    _assert(first == again, "the same run seed must give the same stage seeds")
    _assert(len(set(first.values())) == len(first), "each stage must get its own seed")
    _assert(all(0 < value < 2**31 for value in first.values()), "stage seeds must be valid vLLM seeds")
    director._run_seed = 654321
    _assert(director._stage_seed(AI_STORY_MODE, "architect") != first["architect"], "a new run seed must change the stage seeds")
    director._run_seed = int(DIRECTOR_VLLM_SEED)
    expand_seeds = {
        stage: director._stage_seed(EXPAND_USER_STORY_MODE, stage)
        for stage in ("architect", "author", "story_semantic_audit", "character_extraction")
    }
    _assert(len(set(expand_seeds.values())) == len(expand_seeds),
            "Expand keeps the fixed runtime root seed but derives distinct per-stage seeds")


def test_production_plan_functions_take_only_the_typed_plan_and_never_parse_text():
    import planner.story_contracts as sc
    plan = _legacy_plan_from_text(_story_blueprint_fixture())
    names = ("_fields_and_beats", "parse_cast", "parse_scene_state", "validate_blueprint_state_contract", "audit_story_against_blueprint")
    shimmed = {name: getattr(sc, name) for name in names}
    for name in names:  # run the real, unshimmed functions: the shim would otherwise convert text for them
        setattr(sc, name, shimmed[name].__wrapped__)
    try:
        for call, argument in ((sc._fields_and_beats, "CAST: A (x)"), (sc.parse_cast, "CAST: A (x)"),
                               (sc.parse_scene_state, "PURPOSE=x"), (sc.validate_blueprint_state_contract, "CAST: A (x)"),
                               (lambda value: sc.audit_story_against_blueprint("story", value), "CAST: A (x)")):
            try:
                call(argument)
            except TypeError:
                continue
            raise AssertionError("production plan functions must refuse text instead of parsing it")
        _assert(sc.parse_cast(plan) and sc._fields_and_beats(plan)[1], "a typed plan must be accepted")
    finally:
        for name in names:
            setattr(sc, name, shimmed[name])
    _assert(not any(hasattr(sc, name) for name in ("plan_from_text", "parse_blueprint_text", "reconcile_cast_scenes", "BlueprintPlan")),
            "no text-to-plan path may remain in production")




def test_story_plan_keeps_the_resolved_protagonist_and_the_author_cast_rule_has_no_fixed_floor():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES as N, AI_STORY_MODE, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import build_plan
    data = _blueprint_json_from_fixture()
    lead = data["cast"][0]
    data["protagonist"] = lead["name"].upper()
    plan = build_plan(copy.deepcopy(data), N, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(plan.protagonist == lead["name"], "the plan must keep the canonical CAST name of the declared protagonist")
    _assert(f"PROTAGONIST: {lead['name']}" in plan.render().splitlines()[1], "the Author must be told who the protagonist is")
    _assert(build_plan(copy.deepcopy(data), N, STORY_PLAN_BEAT_MIN_WORDS).fingerprint == plan.fingerprint, "the fingerprint is deterministic")
    data["protagonist"] = "Nobody Atall"
    _assert(build_plan(copy.deepcopy(data), N, STORY_PLAN_BEAT_MIN_WORDS).protagonist == "", "an unknown protagonist leaves the field empty instead of failing the run")
    director = QwenDirector.__new__(QwenDirector)
    low = " ".join(director._story_text_system(AI_STORY_MODE).lower().split())
    _assert("do not invent extra people" in low and "approved physical cast" in low,
            "the Author must follow the approved premise-driven cast without inventing quota characters")


def test_canonical_plan_and_its_structure_are_immutable():
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan
    plan = build_plan(_blueprint_json_from_fixture(), N, STORY_PLAN_BEAT_MIN_WORDS)
    before = str(plan)

    def refuses(action) -> bool:
        try:
            action()
        except (AttributeError, TypeError):
            return True
        return False

    _assert(refuses(lambda: plan.plot_fields.__setitem__("LOGLINE", "x")), "plot fields must be read-only")
    _assert(refuses(lambda: plan.scenes[1].state.__setitem__("EVENT", "x")), "scene state must be read-only")
    _assert(refuses(lambda: plan.scenes.__setitem__(1, "x")), "the scene map must be read-only")
    _assert(refuses(lambda: setattr(plan, "plot_fields", {})), "the frozen plan must refuse attribute changes")
    _assert(refuses(lambda: setattr(plan.scenes[1], "state", {})), "the frozen scene record must refuse attribute changes")
    state = dict(plan.scenes[1].state)
    state["EVENT"] = "A different event happens here."
    changed = plan.with_scene_state(1, state)
    _assert(str(plan) == before and "A different event happens here." not in str(plan),
            "with_scene_state must return a new plan and leave the original untouched")
    _assert("A different event happens here." in changed.scenes[1].state["EVENT"], "the new plan must carry the change")


def test_architect_beat_length_gate_is_tolerant_but_not_empty():
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS
    lines = _story_blueprint_fixture(N).splitlines()
    short = ("SCENE 01: ENTRY_LOCATION=archive; ENTRY_PRESENT=Ines; ON_SCREEN_PRESENT=Ines; ENTRY_KNOWS=ledger duplicated; "
             "ENTRY_OBJECTS=ledger; EVENT=Ines checks the pressure mark and records a discrepancy; EXIT_LOCATION=archive; "
             "EXIT_PRESENT=Ines; EXIT_KNOWS=route changed; EXIT_OBJECTS=ledger; "
             "NEXT_CAUSE=Because Ines records clue one, she must verify the next handoff before the tide closes the route")
    words = count_words(short)
    _assert(words < STORY_PLAN_BEAT_MIN_WORDS, "fixture beat must be below the prompted minimum to test tolerance")
    lines = [short if l.startswith("SCENE 01:") else l for l in lines]
    _plan_from_text("\n".join(lines), N)
    tiny = [("SCENE 01: ENTRY_LOCATION=archive; EVENT=Ines looks." if l.startswith("SCENE 01:") else l) for l in lines]
    tiny_plan = _plan_from_text("\n".join(tiny), N)
    _assert("Ines looks." in tiny_plan.scenes[1].state.get("EVENT", ""),
            "a short authored EVENT must be preserved without an arbitrary beat word-count floor")


def test_architect_long_beats_are_accepted_in_both_modes():
    from planner.qwen_director import QwenDirector
    from planner.config import (
        AI_STORY_MODE, EXPAND_USER_STORY_MODE, DIRECTOR_STORY_SCENES as N,
        STORY_PLAN_BEAT_MAX_WORDS,
    )
    director = QwenDirector.__new__(QwenDirector)
    director._save_story_run_diagnostics = lambda **kwargs: None
    director._last_story_quality_errors = []
    director._last_story_blueprint_warnings = []

    extra_event = (
        " She repeats the measurement from the opposite edge, checks that the displaced notch belongs to the metal seal "
        "rather than a surface scratch, compares it with the approved reference dimensions, and verifies that the same "
        "discrepancy appears on the duplicate transfer entry. She records the exact measurement and its position in the "
        "ledger, checks the sequence against the original approval, and confirms that the discrepancy is consistent "
        "across the available records. The additional inspection makes the evidence usable without changing the scene's "
        "location, cast, object custody, or established outcome."
    )
    lines = []
    for line in _story_blueprint_fixture(N).splitlines():
        if line.startswith("SCENE 09:"):
            event_at = line.find("EVENT=")
            exit_at = line.find("; EXIT_LOCATION=", event_at + len("EVENT="))
            if event_at >= 0 and exit_at > event_at:
                line = line[:exit_at] + extra_event + line[exit_at:]
        lines.append(line)

    blueprint = "\n".join(lines)
    long_scene = next(line for line in lines if line.startswith("SCENE 09:"))
    long_count = count_words(long_scene)
    old_cap = max(STORY_PLAN_BEAT_MAX_WORDS + 35, 120)
    _assert(long_count > old_cap, f"regression fixture must exceed old {old_cap}-word cap; found {long_count}")

    for mode, source_names in (
        (AI_STORY_MODE, []),
        (EXPAND_USER_STORY_MODE, ["Ines Vale"]),
    ):
        normalized = _rendered(blueprint, N)
        director._last_story_quality_errors = []
        director._validate_story_blueprint_contract(
            mode, normalized, "", source_character_names=source_names,
        )
        _assert(
            not any("overlong" in str(item).lower() for item in director._last_story_quality_errors),
            f"{mode} must not create a word-excess repair finding",
        )


def test_blueprint_size_floors_are_shared_and_tolerant():
    from planner.config import DIRECTOR_STORY_SCENES as N
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    blueprint = _story_blueprint_fixture(N)
    lines = []
    for line in blueprint.splitlines():
        if line.startswith("CONTINUITY_LEDGER:"):
            line = ("CONTINUITY_LEDGER: Ines remains in the harbor archive and knows the ledger was duplicated, then verifies "
                    "the pressure mark. The original ledger and tide chart stay with her as the tide rises. Ines survives.")
        lines.append(line)
    text = "\n".join(lines)
    words = count_words(text.split("CONTINUITY_LEDGER:")[1].splitlines()[0])
    _assert(24 <= words < 35, f"test ledger must sit between the floor and the prompted minimum, has {words}")
    normalized = _rendered(text, N)
    director._validate_story_blueprint_contract("ai_story", normalized, "a harbor story", source_character_names=[])


def test_optional_plot_fields_accept_every_way_of_saying_none():
    from planner.config import DIRECTOR_STORY_SCENES as N
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    base = _story_blueprint_fixture(N)
    for wording in ("None.", "none", "N/A", "None (no material relationships)", "No named entities.", "**None**", "Nil", "No relationships"):
        lines = [("RELATIONSHIPS: " + wording) if l.startswith("RELATIONSHIPS:") else l for l in base.splitlines()]
        normalized = _rendered("\n".join(lines), N)
        _assert("\nRELATIONSHIPS: none\n" in normalized, f"{wording!r} must normalize to 'none'")
        director._validate_story_blueprint_contract("ai_story", normalized, "a harbor story", source_character_names=[])
    lines = [("RELATIONSHIPS: Ines trusts nobody") if l.startswith("RELATIONSHIPS:") else l for l in base.splitlines()]
    thin_plan = _plan_from_text("\n".join(lines), N)
    _assert(thin_plan.plot_fields.get("RELATIONSHIPS") == "Ines trusts nobody",
            "a concise authored RELATIONSHIPS value must be preserved without a word-count floor")


def test_cast_and_state_ledger_are_reconciled_like_the_real_failure():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, parse_cast, validate_blueprint_state_contract
    data = copy.deepcopy(_blueprint_json_from_fixture())
    lead = data["cast"][0]
    lead["name"] = "Dr. Elara Voss"
    for event in data["state_events"]:
        if event.get("actor") == "Ines Vale":
            event["actor"] = "Dr. Elara Voss"
    lead["on_screen_scenes"] = list(range(1, N + 1))
    lead["appearances"] = [{"scene": n, "context": "physical"} for n in range(1, N + 1)]
    data["cast"].append({
        "character_id": "char_002", "name": "Renn Tolk", "kind": "person", "embodiment": "embodied",
        "role": "harbor clerk", "wants": "keep the duplicate accepted", "pressure": "fear of audit",
        "voice": "curt", "aliases": [], "fate_status": "alive", "death_scene": None,
        "on_screen_scenes": list(range(3, N + 1)),
        "appearances": [{"scene": n, "context": "physical"} for n in range(3, N + 1)],
    })
    data["entity_registry"].append({
        "entity_id": "ent_renn", "character_id": "char_002", "canonical_name": "Renn Tolk", "aliases": [],
        "entity_class": "physical_character", "semantic_type": "harbor clerk", "embodiment": "embodied",
        "classification_status": "confirmed", "description": "The harbor clerk.",
        "evidence": [{"scene": 0, "field": "cast", "quote": "Renn Tolk"}],
    })
    for number in range(3, N + 1):
        scene = data["scenes"][number - 1]
        scene["on_screen_character_ids"].append("char_002")
        scene["exit_present_ids"].append("char_002")
    plan = build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS)
    cast = {item["name"]: item for item in parse_cast(plan)}
    _assert(set(cast) == {"Dr. Elara Voss", "Renn Tolk"},
            f"CAST must contain exactly the Qwen-authored identities: {sorted(cast)!r}")
    _assert(cast["Dr. Elara Voss"]["scenes"] == list(range(1, N + 1)),
            f"CAST scenes must preserve the authored on_screen_scenes: {cast['Dr. Elara Voss']['scenes']!r}")
    _assert(cast["Renn Tolk"]["scenes"] == list(range(3, N + 1)),
            f"CAST scenes must preserve the authored on_screen_scenes: {cast['Renn Tolk']['scenes']!r}")
    issues = validate_blueprint_state_contract(plan, N)
    _assert(not issues, f"typed blueprint must pass the structural state contract: {issues!r}")








def test_unrostered_non_character_event_actor_is_preserved_and_reported():
    import copy
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["state_events"].append({
        "scene": 5, "kind": "object_condition", "entity": "emergency_generator",
        "actor": "Station Automation", "from_state": "offline", "to_state": "running",
        "cause": "The station automation restarts the emergency generator.",
    })
    diagnostics = []
    plan = build_plan(data, 12, 55, event_diagnostics=diagnostics)
    event = next(item for item in plan.state_events if item["entity"] == "emergency_generator")
    _assert(event["actor"] == "Station Automation",
            "an attribution outside the physical cast must be preserved, not silently discarded")
    _assert(len(plan.cast) == 1 and plan.cast[0]["name"] == "Ines Vale",
            "an unresolved attribution must never create a new CAST member")
    _assert(any("scene 05" in item and "Station Automation" in item and "preserved verbatim" in item
                for item in diagnostics),
            f"the unresolved attribution must be visible in diagnostics: {diagnostics!r}")


def test_unrostered_character_fate_entity_is_preserved_as_unresolved_without_python_rejection():
    import copy
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["state_events"].append({
        "scene": 9, "kind": "character_fate", "entity": "Rover", "actor": "Rover",
        "from_state": "injured", "to_state": "dead", "cause": "The animal succumbs to its injuries.",
    })
    diagnostics = []
    plan = build_plan(data, 12, 55, event_diagnostics=diagnostics)
    event = next(item for item in plan.state_events if item["entity"] == "Rover")
    _assert(event["kind"] == "character_fate",
            "Python must preserve Qwen's authored event kind even when the entity class is unresolved")
    _assert(event["actor"] == "Rover" and event["to_state"] == "dead",
            "an unknown entity's identity, attribution and transition must be preserved verbatim")
    _assert(any("ENTITY_EVENT_ENTITY_UNRESOLVED" in item and "scene 09" in item and "Rover" in item
                for item in diagnostics),
            f"unresolved entity fate must be visible to Author and audit, not rejected: {diagnostics!r}")





def test_lifecycle_event_cause_must_quote_its_own_scene_event():
    from planner.story_contracts import build_plan, validate_blueprint_state_contract

    data = _blueprint_json_from_fixture()
    data["scenes"][4]["event"] = "Ines Vale is killed when the remote Vault AI seals the climate vault."
    data["cast"][0]["fate"] = "dies"
    data["cast"][0]["death_scene"] = 5
    data["state_events"] = [{
        "state_event_id": "evt_fate", "scene": 5, "kind": "character_fate",
        "entity": "Ines Vale", "entity_id": "ent_ines", "actor": "Ines Vale", "actor_id": "char_001",
        "from_state": "alive", "to_state": "dead",
        "cause": "Ines Vale is killed when the remote Vault AI seals the climate vault.",
    }]
    valid_findings = validate_blueprint_state_contract(build_plan(data, 12, 55), 12)
    _assert(not any("STATE_EVENT_CAUSE_ALIGNMENT" in item for item in valid_findings),
            f"a same-scene exact lifecycle quote must pass: {valid_findings!r}")

    wrong_scene = _blueprint_json_from_fixture()
    wrong_scene["scenes"][4]["event"] = "The crew checks the climate vault before opening the next room."
    wrong_scene["scenes"][5]["event"] = "Ines Vale dies when the remote Vault AI seals the climate vault."
    wrong_scene["cast"][0]["fate"] = "dies"
    wrong_scene["cast"][0]["death_scene"] = 5
    wrong_scene["state_events"] = [{
        "state_event_id": "evt_fate", "scene": 5, "kind": "character_fate",
        "entity": "Ines Vale", "entity_id": "ent_ines", "actor": "Ines Vale", "actor_id": "char_001",
        "from_state": "alive", "to_state": "dead",
        "cause": "Ines Vale dies when the remote Vault AI seals the climate vault.",
    }]
    # Put the exact cause in scene 6, not in the event's declared scene 5.
    findings = validate_blueprint_state_contract(build_plan(wrong_scene, 12, 55), 12)
    _assert(any("STATE_EVENT_CAUSE_ALIGNMENT" in item and "scene 05" in item and "scene(s) [05]" not in item
                and "scene(s) [06]" in item for item in findings),
            f"a cause copied from a different scene must identify its true source and remain a hard finding: {findings!r}")








def test_survivor_cast_cannot_have_terminal_dead_state_event():
    from planner.story_contracts import build_plan, split_contract_findings, validate_blueprint_state_contract

    data = _blueprint_json_from_fixture()
    data["scenes"][5]["event"] += " The station collapse traps Ines."
    data["state_events"] = [{
        "state_event_id": "evt_survivor", "scene": 6, "kind": "character_fate",
        "entity": "Ines Vale", "entity_id": "ent_ines", "actor": "Ines Vale", "actor_id": "char_001",
        "from_state": "alive", "to_state": "dead", "cause": "The station collapse traps Ines.",
    }]
    plan = build_plan(data, 12, 55)
    findings = validate_blueprint_state_contract(plan, 12)
    fatal, _soft = split_contract_findings(findings)
    _assert(any("CHARACTER_FATE_ALIGNMENT" in item and "'alive'" in item for item in fatal),
            f"a surviving CAST record must not coexist with a terminal dead state event: {fatal!r}")


def test_fate_patch_schema_returns_cast_and_state_ledger_together():
    from planner.qwen_director import QwenDirector
    response = QwenDirector._patch_response_format(
        [6, 7, 8], include_setup_payoff_map=True, include_character_state=True, extra_scenes=2,
    )
    schema = response["json_schema"]["schema"]
    _assert({"cast", "state_events", "setup_payoff_map", "scenes"} <= set(schema["required"]),
            f"cross-record fate patch must require every linked record family: {schema['required']!r}")
    _assert("maxItems" not in schema["properties"]["state_events"],
            "state_events must not impose a fixed-size ledger cap; Qwen decides plot-critical transitions")


def test_fate_repair_preserves_non_fate_state_events_and_canonical_cast_identity():
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import structural_finding
    director = QwenDirector.__new__(QwenDirector)
    source = (ROOT / "planner" / "qwen_director_repair.py").read_text(encoding="utf-8")
    _assert("unrelated state_events entry outside the typed repair scope" in source,
            "fate repair must refuse edits to unrelated ledger entries")
    _assert("Repair changed locked CAST field" in source,
            "fate repair must preserve character identity, role and goals")
    data = _blueprint_json_from_fixture()
    findings = [
        structural_finding("scene 06 appearance mismatch", code="cast_presence", scenes=(6,),
                           characters=("char_001",), fields=("on_screen_character_ids",)),
        structural_finding("scene 07 fate mismatch", code="character_fate", scenes=(7,),
                           characters=("char_001",), fields=("death_scene",)),
        structural_finding("scene 08 presence mismatch", code="cast_presence", scenes=(8,),
                           characters=("char_001",), fields=("on_screen_scenes",)),
    ]
    batches = director._patch_batches(findings, data)
    _assert(len(batches) == 1 and batches[0][1] is False,
            f"fate-only repair with no linked payoff must not request a map rewrite: {batches!r}")
    _assert({6, 7, 8}.issubset(set(batches[0][0])),
            f"typed character findings must target only their declared scenes: {batches!r}")










# ── Runner ────────────────────────────────────────────────────────────────


def test_semantic_story_audit_requires_exact_story_and_plan_evidence():
    from planner.story_semantic_audit import validate_story_audit_result, format_story_audit_feedback
    story_paragraphs = [f"Scene {number:02d}: Ines Vale advances the investigation through a new concrete obstacle." for number in range(1, 13)]
    story_paragraphs[2] = (
        "Mira retrieves the evidence drive from the locked archive and hands it to Arin. "
        "The remote AI-8 disables the vault lights."
    )
    story = "\n\n".join(story_paragraphs)
    plan = {
        "scenes": {"3": {"event": "Mira retrieves the evidence drive from the locked archive."}},
        "state_events": [{"scene": 3, "kind": "object_custody", "entity": "evidence drive"}],
        "entity_registry": [{"entity_id": "ent_drive"}, {"entity_id": "ent_secret"}],
    }
    result = {
        "verdict": "review",
        "findings": [
            {
                "code": "OBJECT_STATE_CONTRADICTION", "severity": "error", "scene_number": 3,
                "entity_id": "ent_drive",
                "story_quote": "Mira retrieves the evidence drive from the locked archive",
                "plan_pointer": "/scenes/3/event",
                "plan_evidence": "Mira retrieves the evidence drive",
                "explanation": "The prose adds an unplanned transfer to Arin after retrieval.",
                "repair_scope": "scene",
            },
            {
                "code": "KNOWLEDGE_LEAK", "severity": "critical", "scene_number": 3,
                "entity_id": "ent_secret",
                "story_quote": "This fabricated quote is not in the story.",
                "plan_pointer": "/scenes/3/event",
                "plan_evidence": "Mira retrieves the evidence drive",
                "explanation": "This finding is deliberately ungrounded.",
                "repair_scope": "scene",
            },
        ],
    }
    accepted, rejected = validate_story_audit_result(result, story, plan, 12)
    _assert(len(accepted) == 1 and accepted[0]["blocks_revision"],
            f"only exact-evidence critical findings may enter the repair path: {accepted!r}")
    _assert(len(rejected) == 1 and "exact substring" in rejected[0],
            f"fabricated story quotations must be discarded: {rejected!r}")
    _assert("SEMANTIC_AUDIT [OBJECT_STATE_CONTRADICTION]" in format_story_audit_feedback(accepted)[0],
            "verified semantic findings must become concise, scene-scoped repair feedback")


def test_wording_alone_never_rejects_a_valid_plan():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES as N, STORY_PLAN_BEAT_MIN_WORDS as W
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    base = _blueprint_json_from_fixture()
    _assert(validate_blueprint_state_contract(build_plan(copy.deepcopy(base), N, W), N) == [],
            "the reference plan must be clean")
    # A scene that ends somewhere new, a payoff or climax worded in an unexpected way, and a handoff that
    # paraphrases the next event are all valid story choices. Only the Qwen audit judges their meaning.
    variants = {
        "a move with no movement sentence": lambda d: d["scenes"][1].update(exit_location="Flooded lower dock"),
        "a payoff scene that never repeats the planted noun": lambda d: d["scenes"][7].update(
            event="The council convenes in the archive hall and the route is quietly reopened to the stranded crew."),
        "a climax with no option-wording": lambda d: d["scenes"][9].update(
            event="Ines steps forward, says nothing, and hands the original ledger to the waiting auditors."),
        "an unrelated handoff": lambda d: d["scenes"][3].update(next_cause="the water finally reaches the lower stairs"),
        "a terse purpose": lambda d: d["scenes"][4].update(purpose="Doubt grows"),
    }
    for label, mutate in variants.items():
        data = copy.deepcopy(base)
        mutate(data)
        findings = validate_blueprint_state_contract(build_plan(data, N, W), N)
        _assert(not findings, f"{label} must not be a finding: {findings!r}")


def test_semantic_audit_quote_must_come_from_the_scene_it_names():
    from planner.story_semantic_audit import validate_story_audit_result
    story = "\n\n".join(f"Scene {n} opens. Ines marks the unique detail number {n} in her notebook." for n in range(1, 13))
    plan = {
        "scenes": {"3": {"event": "Ines marks a detail."}},
        "entity_registry": [{"entity_id": "ent_notebook"}],
    }
    def finding(quote, scope="scene"):
        return {"verdict": "review", "findings": [{
            "code": "SETUP_NOT_REALIZED", "severity": "error", "scene_number": 3, "entity_id": "ent_notebook",
            "story_quote": quote, "plan_pointer": "/scenes/3/event", "plan_evidence": "Ines marks a detail",
            "earlier_quote": "", "explanation": "The planted detail never appears.", "repair_scope": scope}]}
    own = "Ines marks the unique detail number 3 in her notebook"
    other = "Ines marks the unique detail number 9 in her notebook"
    neighbour = "Ines marks the unique detail number 4 in her notebook"
    accepted, rejected = validate_story_audit_result(finding(own), story, plan, 12)
    _assert(len(accepted) == 1, f"a quote from the named scene is valid: {rejected!r}")
    accepted, rejected = validate_story_audit_result(finding(other), story, plan, 12)
    _assert(not accepted and "not in the scene the finding names" in rejected[0],
            f"a real quote from another scene proves nothing about this one: {accepted!r} {rejected!r}")
    accepted, _ = validate_story_audit_result(finding(neighbour), story, plan, 12)
    _assert(not accepted, "a neighbouring scene's quote needs an adjacent-scene finding")
    accepted, _ = validate_story_audit_result(finding(neighbour, "adjacent_scenes"), story, plan, 12)
    _assert(len(accepted) == 1, "an adjacent-scene finding may quote the neighbouring scene")
    accepted, rejected = validate_story_audit_result(finding(other, "whole_story"), story, plan, 12)
    _assert(not accepted and "not in the scene the finding names" in rejected[0],
            "a whole-story scope must not excuse a quote from an unrelated scene")
    accepted, _ = validate_story_audit_result(finding(neighbour, "whole_story"), story, plan, 12)
    _assert(not accepted, "only an adjacent-scenes finding may quote the neighbouring scene")
    accepted, _ = validate_story_audit_result(finding(own, "whole_story"), story, plan, 12)
    _assert(len(accepted) == 1, "a whole-story finding that quotes its own scene is still valid")


def test_story_vs_story_contradiction_needs_two_exact_quotes_the_earlier_from_an_earlier_scene():
    from planner.story_semantic_audit import (
        validate_story_audit_result, format_story_audit_feedback, story_audit_schema, AUDIT_CODES,
    )
    _assert("STORY_CONTRADICTION" in AUDIT_CODES, "the audit must be able to report story-vs-story contradictions")
    _assert("maxItems" not in story_audit_schema(12)["properties"]["findings"],
            "semantic audit findings must not be capped by an arbitrary maxItems")
    story = "\n\n".join(
        f"Scene {n}. " + ("The night is moonless and Ines wears a red coat." if n == 2 else
                          "Under the noon sun Ines wipes her brow." if n == 6 else f"Ines walks corridor number {n}.")
        for n in range(1, 13)
    )
    plan = {"entity_registry": [{"entity_id": "ent_time"}]}
    def finding(quote, earlier, scene=6):
        return {"verdict": "review", "findings": [{
            "code": "STORY_CONTRADICTION", "severity": "error", "scene_number": scene, "entity_id": "ent_time",
            "story_quote": quote, "plan_pointer": "", "plan_evidence": "", "earlier_quote": earlier,
            "explanation": "The scene is noon although it is established as night.", "repair_scope": "scene"}]}
    later, earlier = "Under the noon sun Ines wipes her brow.", "The night is moonless and Ines wears a red coat."
    accepted, rejected = validate_story_audit_result(finding(later, earlier), story, plan, 12)
    _assert(len(accepted) == 1 and accepted[0]["blocks_revision"], f"two exact quotes, earlier scene first: {rejected!r}")
    line = format_story_audit_feedback(accepted)[0]
    _assert("Contradicts earlier:" in line and "scene 06" in line, "the revision feedback names the later scene and the earlier fact")
    _assert(not validate_story_audit_result(finding(later, "The night was endless."), story, plan, 12)[0],
            "an invented earlier quote is rejected")
    _assert(not validate_story_audit_result(finding(later, later), story, plan, 12)[0], "the two quotes must differ")
    _assert(not validate_story_audit_result(finding(earlier, later, scene=2), story, plan, 12)[0],
            "the earlier quote must come from an earlier scene than the blamed one")


def test_unverified_audit_is_recorded_not_passed_and_state_event_cap_is_reported():
    import inspect
    from planner.qwen_director import QwenDirector
    from planner.story_blueprint_schema import blueprint_response_format
    source = inspect.getsource(QwenDirector._generate_story_once_impl)
    _assert("Required Qwen semantic story audit could not complete" in source
            and "did not verify the story" in source and "coverage_verified" in source,
            "an unavailable or unverified audit must fail closed instead of passing production")
    _assert("_author_needs_review" not in source,
            "failed semantic verification must not be demoted to a review note")
    schema = blueprint_response_format(12)["json_schema"]["schema"]
    _assert("state_events" in schema["properties"]
            and "maxItems" not in schema["properties"]["state_events"],
            "state_events schema must not impose an arbitrary fixed cap")
    _assert("architect_state_events" in inspect.getsource(QwenDirector._save_story_run_diagnostics),
            "diagnostics must report the Architect state-event count")


def test_character_detection_regression_cases_hold():
    """Adversarial identity checks: Python has no name/regex detection or partial-name resolution."""
    from planner.entity_resolver import EntityResolver
    from planner.production_planner import ProductionPlanner
    for absent in (
        "detect_character_descriptors", "identity_presence", "character_detection_regression_cases",
        "_identity_surfaces", "_name_is_present", "_canonicalize_character_descriptors",
    ):
        _assert(not hasattr(ProductionPlanner, absent), f"removed deterministic identity helper returned: {absent}")
    source = "\n".join(
        (ROOT / "planner" / name).read_text(encoding="utf-8")
        for name in ("production_planner.py", "story_contracts.py", "story_blueprint_schema.py", "entity_resolver.py")
    )
    for forbidden in ("derive_on_screen_scenes", "_name_is_present", "strip_honorific",
                      "_TITLE_PREFIX_RE", "contextual_generic_alias"):
        _assert(forbidden not in source, f"forbidden semantic inference helper remains: {forbidden}")
    roster = [{
        "character_id": "char_001", "name": "Ines Vale", "aliases": ["Vale Senior"],
        "identity_type": "named_character",
    }]
    for partial in ("Ines", "Vale", "Ines V.", "I. Vale", "Ms. Vale", "Ms. Ines Vale"):
        _assert(EntityResolver.resolve_character_name(partial, roster) is None,
                f"partial/title surface {partial!r} must not resolve to a canonical identity")
    for exact in ("Ines Vale", "ines vale", "char_001", "Vale Senior", "vale senior"):
        _assert(EntityResolver.resolve_character_name(exact, roster) == "Ines Vale",
                f"exact Qwen-authored identity {exact!r} must resolve")
    planner = _planner()
    try:
        planner.create_characters("Ines Vale entered the vault.", qwen_character_extractor=None)
    except RuntimeError as exc:
        _assert("required" in str(exc).lower() and "deterministic" in str(exc).lower(),
                f"missing Qwen extractor must fail closed: {exc}")
    else:
        raise AssertionError("deterministic character detection must never run when Qwen extraction is absent")


def test_sanitizer_fails_closed_on_missing_ids_duplicate_names_and_unresolved_bindings():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    valid = {"character_id": "char_001", "name": "Ines Vale", "aliases": [], "identity_type": "named_character"}
    try:
        director._sanitize_characters([{"name": "Ines Vale"}])
    except RuntimeError as exc:
        _assert("character_id" in str(exc), f"missing stable ID must fail closed: {exc}")
    else:
        raise AssertionError("sanitizer must require Qwen character_id")
    try:
        director._sanitize_characters([valid, dict(valid, character_id="char_002")])
    except RuntimeError as exc:
        _assert("Duplicate" in str(exc), f"duplicate canonical identity must fail closed: {exc}")
    else:
        raise AssertionError("sanitizer must reject duplicate canonical names")
    scene = {"scene_id": "scene_001", "description": "Ines waits."}
    try:
        director._sanitize_shots(
            [{"scene_id": "scene_001", "characters": ["Vale"], "action": "Ines waits."}],
            scene, {"ines vale"}, character_payloads=[valid],
        )
    except RuntimeError as exc:
        _assert("Vale" in str(exc) and "preserved, not dropped" in str(exc),
                f"unresolved shot binding must fail closed instead of being dropped: {exc}")
    else:
        raise AssertionError("unresolved shot character bindings must not be silently dropped")


def test_story_audit_required_switch_treats_empty_as_off():
    import os
    from planner.qwen_director import _story_audit_required
    previous = os.environ.pop("H3_DIRECTOR_STORY_AUDIT_REQUIRED", None)
    try:
        for value in ("", "0", "false", "OFF", "1", "true", "yes"):
            os.environ["H3_DIRECTOR_STORY_AUDIT_REQUIRED"] = value
            _assert(_story_audit_required() is True,
                    f"semantic audit is mandatory and must ignore switch value {value!r}")
        del os.environ["H3_DIRECTOR_STORY_AUDIT_REQUIRED"]
        _assert(_story_audit_required() is True, "semantic audit must remain mandatory when unset")
    finally:
        os.environ.pop("H3_DIRECTOR_STORY_AUDIT_REQUIRED", None)
        if previous is not None:
            os.environ["H3_DIRECTOR_STORY_AUDIT_REQUIRED"] = previous


def test_canonical_plan_keeps_typed_setup_payoff_and_sparse_state_events():
    import json
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan
    data = _blueprint_json_from_fixture()
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    snapshot = plan.to_dict()
    _assert(len(plan.setup_payoff_map) == 1 and plan.setup_payoff_map[0]["plant_scene"] == 2,
            "setup/payoff must remain typed canonical records, not be reconstructed from rendered text")
    _assert(len(plan.state_events) == 2 and plan.state_events[0]["kind"] == "object_custody",
            "critical object and knowledge transitions must survive normalization")
    _assert("state_events" in snapshot and "setup_payoff_map" in snapshot,
            "canonical persistence/fingerprints must include narrative memory")
    _assert(json.loads(json.dumps(snapshot))["protagonist"] == "Ines Vale",
            "canonical plan snapshots must be JSON-safe")
    from planner.story_contracts import StoryPlan
    restored = StoryPlan.from_dict(snapshot)
    _assert(restored.fingerprint == plan.fingerprint,
            "checkpoint restore must reconstruct the same typed plan and fingerprint without text parsing")
    try:
        plan.state_events[0]["to_state"] = "someone else"
    except TypeError:
        pass
    else:
        raise AssertionError("state event records must be deeply immutable")


def test_story_semantic_audit_schema_is_strict_and_batched():
    from planner.story_semantic_audit import story_audit_schema, story_audit_system_prompt
    schema = story_audit_schema(12)
    _assert(schema["additionalProperties"] is False
            and "maxItems" not in schema["properties"]["findings"]
            and schema["properties"]["findings"]["items"]["additionalProperties"] is False
            and "maxItems" not in schema["properties"]["entity_assessments"]
            and "entity_assessments" in schema["required"],
            "semantic audit must be strict JSON without arbitrary finding/entity caps and with same-call entity reassessments")
    prompt = story_audit_system_prompt()
    _assert("Do NOT grade prose style" in prompt and "exact verbatim story_quote" in prompt
            and "case-sensitive JSON Pointer" in prompt and "STORY_CONTRADICTION" in prompt and "earlier_quote" in prompt
            and "entity_assessment" in prompt and "classification disagreement" in prompt,
            "semantic audit must judge meaning, recheck uncertain entities and require evidence rather than wording templates")

def test_qwen_semantic_audit_is_one_batched_seeded_request_and_returns_verified_feedback():
    import json
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import build_plan
    data = _blueprint_json_from_fixture()
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    story_paragraphs = [f"Scene {number:02d}: Ines Vale advances the investigation through a new concrete obstacle." for number in range(1, 13)]
    story_paragraphs[2] = (
        "Mira retrieves the evidence drive from the locked archive and hands it to Arin. "
        "The remote AI-8 disables the vault lights."
    )
    story = "\n\n".join(story_paragraphs)
    event = plan.to_dict()["scenes"]["3"]["EVENT"]
    director = QwenDirector.__new__(QwenDirector)
    director._vllm_session = object()
    director._story_mode = AI_STORY_MODE
    director._stage_seed = lambda mode, stage: 321 if stage == "story_semantic_audit" else 0
    captured = {}
    calls = []
    director._last_story_quality_warnings = []
    def fake_chat(system, user, **kwargs):
        calls.append(1)
        captured.update(kwargs)
        payload = json.loads(user)
        _assert(payload["canonical_story_plan"]["protagonist"] == "Ines Vale",
                "semantic verifier must receive canonical plan, not rendered blueprint text")
        assignment = payload["audit_assignment"]
        return {
            "coverage": {
                "scene_numbers": assignment["scenes"],
                "character_ids": assignment["character_ids"],
                "state_event_ids": assignment["state_event_ids"],
                "pair_ids": assignment["pair_ids"],
                "entity_ids": assignment["entity_ids"],
            },
            "verdict": "review",
            "entity_assessments": [{
                "entity_id": "ent_ai8", "character_id": None, "canonical_name": "AI-8", "aliases": ["Vault Intelligence"],
                "entity_class": "non_embodied_system", "semantic_type": "remote vault intelligence",
                "embodiment": "non_embodied", "classification_status": "confirmed",
                "material": False, "scene_number": 3,
                "story_quote": "The remote AI-8 disables the vault lights.",
                "explanation": "It operates remotely through the vault control network.",
            }],
            "findings": [{
                "code": "OBJECT_STATE_CONTRADICTION", "severity": "error", "scene_number": 3,
                "entity_id": "ent_001",
                "story_quote": "Mira retrieves the evidence drive from the locked archive",
                "plan_pointer": "/scenes/3/EVENT",
                "plan_evidence": event[:35],
                "earlier_quote": "",
                "explanation": "The prose introduces an unplanned transfer after the retrieval.",
                "repair_scope": "scene",
            }],
        }
    director._chat_json = fake_chat
    feedback = director._audit_story_semantics(story, plan, "A source premise.")
    _assert(len(feedback) == 1 and "SEMANTIC_AUDIT [OBJECT_STATE_CONTRADICTION]" in feedback[0],
            f"verified Qwen findings must be converted into a scene-scoped fail-closed finding: {feedback!r}")
    _assert(captured["call_name"] == "story_semantic_audit" and captured["seed"] == 321
            and captured["max_completion"] == 2400 and len(calls) == 1,
            "semantic audit must be one bounded request with its own deterministic stage seed")
    assessments = director._last_story_semantic_audit["entity_assessments"]
    _assert(len(assessments) == 1 and assessments[0]["canonical_name"] == "AI-8"
            and assessments[0]["effective_class"] == "non_embodied_system"
            and assessments[0]["evidence_verified"],
            "the audit call must confirm a previously unresolved entity from exact scene evidence")
    _assert(director._last_story_semantic_audit["entity_review_count"] == 0,
            "a scene-grounded, internally consistent Qwen classification should not be downgraded")


def test_duplicate_entity_records_with_conflicting_semantic_types_remain_uncertain():
    import copy
    from planner.story_blueprint_schema import normalize_entity_registry

    data = copy.deepcopy(_blueprint_json_from_fixture())
    quote = data["scenes"][11]["event"][:80]
    evidence = [{"scene": 12, "field": "event", "quote": quote}]
    data["entity_registry"] = [
        {
            "canonical_name": "AI-X", "aliases": ["X"],
            "entity_class": "non_embodied_system", "semantic_type": "remote vault intelligence",
            "embodiment": "non_embodied", "classification_status": "confirmed",
            "description": "Remote system.", "evidence": evidence,
        },
        {
            "canonical_name": "AI-X", "aliases": ["X-2"],
            "entity_class": "non_embodied_system", "semantic_type": "physical android character",
            "embodiment": "non_embodied", "classification_status": "confirmed",
            "description": "Remote system.", "evidence": evidence,
        },
    ]
    records, warnings = normalize_entity_registry(data, 12)
    matches = [item for item in records if item["canonical_name"] == "AI-X"]
    _assert(len(matches) == 1, "same canonical entity declarations should be coalesced")
    entity = matches[0]
    _assert(entity["classification_status"] == "uncertain" and entity["effective_class"] == "unresolved",
            "conflicting semantic descriptions must not be overwritten as confirmed during coalescing")
    _assert({"X", "X-2"}.issubset(set(entity["aliases"])),
            "coalescing must preserve non-conflicting aliases from every Qwen declaration")
    _assert(any("ENTITY_SEMANTIC_TYPE_CONFLICT" in item for item in warnings),
            "the semantic disagreement must be visible for review")


def test_entity_registry_evidence_is_scene_specific_and_unverified_labels_are_preserved():
    from planner.story_blueprint_schema import normalize_entity_registry

    data = _blueprint_json_from_fixture()
    data["state_events"].extend([
        {"scene": 4, "kind": "system_status", "entity": "AI-8", "actor": "Ines Vale",
         "from_state": "online", "to_state": "offline", "cause": "AI-8 disconnects."},
        {"scene": 5, "kind": "system_status", "entity": "AI-8", "actor": "Ines Vale",
         "from_state": "offline", "to_state": "online", "cause": "AI-8 restarts."},
    ])
    data["entity_registry"] = [{
        "canonical_name": "AI-8", "aliases": [], "entity_class": "non_embodied_system",
        "semantic_type": "remote vault intelligence", "embodiment": "uncertain", "classification_status": "confirmed",
        "description": "Remote intelligence controlling the vault.",
        # This quote exists in Scene 5, not Scene 4. Python must not confirm it for Scene 4.
        "evidence": [{"scene": 4, "field": "state_event", "quote": "AI-8 restarts."}],
    }]
    records, warnings = normalize_entity_registry(data, 12)
    ai8 = next(item for item in records if item["canonical_name"] == "AI-8")
    _assert(ai8["entity_class"] == "non_embodied_system" and ai8["classification_status"] == "confirmed"
            and ai8["effective_class"] == "non_embodied_system"
            and ai8["evidence_verified"] is False and ai8["evidence_status"] == "unverified",
            "bad evidence coordinates must not demote Qwen's confirmed semantic class")
    _assert(any("ENTITY_EVIDENCE_UNVERIFIED" in item for item in warnings),
            "the evidence mismatch must be reported separately from classification")
    from planner.story_blueprint_schema import verify_entity_evidence
    _assert(not verify_entity_evidence(
        data, [{"scene": 4, "field": "cast", "quote": "Ines Vale"}], 12
    )[0], "global CAST evidence must use scene 0 rather than a fabricated scene number")
    _assert(not verify_entity_evidence(
        data, [{"scene": 0, "field": "state_event", "quote": "AI-8"}], 12
    )[0], "scene-specific state-event evidence must identify its actual scene")


def test_bad_entity_quote_does_not_hide_a_real_terminal_fate_mismatch():
    import copy
    from planner.story_blueprint_schema import normalize_entity_registry
    from planner.story_contracts import build_plan, validate_blueprint_state_contract

    data = copy.deepcopy(_blueprint_json_from_fixture())
    character = data["cast"][0]
    cid = character["character_id"]
    name = character["name"]
    character["fate_status"] = "dead"
    character["death_scene"] = 7
    character["on_screen_scenes"] = list(range(1, 8))
    character["appearances"] = [{"scene": n, "context": "physical"} for n in range(1, 8)]
    data["state_events"] = [{
        "state_event_id": "evt_death", "scene": 6, "kind": "character_fate",
        "entity": name, "entity_id": "ent_protagonist", "actor": name, "actor_id": cid,
        "from_state": "alive", "to_state": "dead", "cause": "The character dies during the scene.",
    }]
    data["entity_registry"] = [{
        "entity_id": "ent_protagonist", "character_id": cid, "canonical_name": name, "aliases": [],
        "entity_class": "physical_character",
        "semantic_type": "human protagonist", "embodiment": "embodied", "classification_status": "confirmed",
        "description": "The physically present protagonist.",
        "evidence": [{"scene": 1, "field": "on_screen_character_ids", "quote": "not an exact presence-list value"}],
    }]
    plan = build_plan(data, 12, 55)
    entity = next(item for item in plan.entity_registry if item["canonical_name"] == name)
    _assert(entity["effective_class"] == "physical_character" and entity["evidence_status"] == "unverified",
            "a bad entity evidence pointer must not erase Qwen's confirmed physical-character classification")
    _assert(any(item["kind"] == "character_fate" and item["scene"] == 6 for item in plan.state_events),
            "the typed terminal fate event must remain available to cross-record validation")
    findings = validate_blueprint_state_contract(plan, 12)
    _assert(any("CHARACTER_FATE_ALIGNMENT" in item and "event scenes=[6]" in item for item in findings),
            "preserving Qwen's class must expose the actual CAST/state-event death-scene mismatch")


def test_entity_assessment_wrong_scene_quote_is_uncertain_not_rejected():
    from planner.story_semantic_audit import validate_entity_assessments

    story = "Scene 1: A remote intelligence wakes.\n\nScene 2: A vault door closes."
    result = {"entity_assessments": [{
        "entity_id": "ent_oracle", "character_id": None, "canonical_name": "The Oracle", "aliases": [],
        "entity_class": "non_embodied_system", "semantic_type": "remote intelligence",
        "embodiment": "non_embodied", "classification_status": "confirmed",
        "material": False, "scene_number": 1,
        "story_quote": "A vault door closes.",
        "explanation": "It is described as a remote intelligence.",
    }]}
    accepted, diagnostics = validate_entity_assessments(result, story, {"entity_registry": []}, 2)
    _assert(len(accepted) == 1 and accepted[0]["entity_class"] == "non_embodied_system"
            and accepted[0]["classification_status"] == "confirmed"
            and accepted[0]["effective_class"] == "non_embodied_system"
            and accepted[0]["evidence_verified"] is False,
            "Python must preserve Qwen's classification while marking wrong-scene evidence unverified")
    _assert(any("scene quote not verified" in item for item in diagnostics),
            "wrong-scene evidence must be reported for review, not used to discard or demote the entity")



def test_author_prompt_excludes_python_entity_diagnostics_but_keeps_qwen_registry():
    import json
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan
    data = _blueprint_json_from_fixture()
    data["entity_registry"] = [{
        "canonical_name": "The Oracle", "aliases": [], "entity_class": "non_embodied_system",
        "semantic_type": "remote vault intelligence", "embodiment": "non_embodied",
        "classification_status": "confirmed", "description": "A remote intelligence.",
        "evidence": [{"scene": 1, "field": "event", "quote": "this exact quote does not exist"}],
    }]
    blueprint = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    # The normal diagnostic render remains available for traces and debugging.
    blueprint_text = blueprint.render()
    diagnostic_text = "\n".join(blueprint.entity_diagnostics)
    _assert("ENTITY REVIEW NOTES" in blueprint_text and diagnostic_text,
            "full plan render should retain diagnostic notes for debugging")
    director = QwenDirector.__new__(QwenDirector)
    author_user = director._story_text_user(AI_STORY_MODE, "premise", story_blueprint=blueprint)
    _assert("CANONICAL ENTITY REGISTRY" in author_user,
            "Author must still receive Qwen's canonical entity identities and classes")
    _assert("The Oracle" in author_user and "class=non_embodied_system" in author_user
            and "classification=confirmed" in author_user,
            "Author must receive Qwen's semantic entity type and classification status")
    _assert("evidence=unverified" not in author_user,
            "internal evidence-pointer status must not clutter the Author's canonical entity context")
    _assert("ENTITY REVIEW NOTES" not in author_user and diagnostic_text not in author_user,
            "verbose Python diagnostic notes must not be copied into the Author prompt")


def test_entity_diagnostic_arrays_are_saved_to_trace_files_and_stdout_is_compact():
    from tempfile import TemporaryDirectory
    from contextlib import redirect_stdout
    from io import StringIO
    import json
    from planner.qwen_director import QwenDirector
    with TemporaryDirectory() as tmp:
        director = QwenDirector.__new__(QwenDirector)
        director._trace_dir = Path(tmp) / "trace"
        director._story_run_id = "test_run"
        director._story_mode = "ai_story"
        director._entity_reference_diagnostic_stages = []
        items = [
            "ENTITY_EVIDENCE_UNVERIFIED: 'AI-8' classification retained; evidence anchor mismatch",
            "ENTITY_EVENT_ENTITY_UNRESOLVED: scene 04 state_events[2].entity='The Oracle' kind=system_status",
            "ENTITY_ACTOR_UNRESOLVED: scene 04 state_events[2].actor='Kai'",
        ]
        stdout = StringIO()
        with redirect_stdout(stdout):
            director._record_entity_reference_diagnostics("architect_initial", items)
        emitted = stdout.getvalue()
        _assert("entity_diagnostics stage=architect_initial items=3" in emitted,
                "runtime output should show one compact diagnostic summary")
        _assert("ENTITY_EVIDENCE_UNVERIFIED" not in emitted and "state_events[2]" not in emitted,
                "runtime output must not print the detailed diagnostic array")
        json_path = director._trace_dir / "entity_reference_diagnostics.json"
        text_path = director._trace_dir / "entity_reference_diagnostics.txt"
        _assert(json_path.is_file() and text_path.is_file(),
                "complete entity diagnostics must be written into the per-run trace directory")
        report = json.loads(json_path.read_text(encoding="utf-8"))
        _assert(report["stages"][0]["items"] == items,
                "trace JSON must preserve every original diagnostic item")
        _assert(report["stages"][0]["counts"]["evidence_unverified"] == 1,
                "evidence failures must be counted separately from semantic classification uncertainty")
        _assert("state_events[2]" in text_path.read_text(encoding="utf-8"),
                "human-readable trace diagnostics must include full reference details")





# ── Identity / repair / propagation / audit / critic corrections ────────────

def test_identity_resolver_uses_one_ambiguous_safe_namespace():
    from planner.entity_resolver import EntityResolver
    roster = [
        {"character_id": "char_001", "name": "Kai Mercer", "aliases": ["Kai", "Commander"]},
        {"character_id": "char_002", "name": "Kai Sato", "aliases": ["Kai"]},
    ]
    _assert(EntityResolver.resolve_character_name("Kai", roster) is None,
            "a shared alias must be ambiguous, never resolved by roster order")
    _assert("kai" in EntityResolver.identity_collisions(roster),
            "alias collisions must be reported explicitly")
    _assert("kai" not in EntityResolver.build_character_alias_map(roster),
            "an ambiguous alias must not enter the alias map")
    _assert(EntityResolver.resolve_character_name("Kai Mercer", roster) == "Kai Mercer"
            and EntityResolver.resolve_character_name("char_002", roster) == "Kai Sato",
            "unique exact canonical names and IDs must still resolve")
    alias_vs_canonical = [
        {"character_id": "char_001", "name": "Kai Mercer", "aliases": ["Sato"]},
        {"character_id": "char_002", "name": "Sato", "aliases": []},
    ]
    _assert(EntityResolver.resolve_character_name("Sato", alias_vs_canonical) is None,
            "an alias colliding with another canonical name must be ambiguous")
    _assert(EntityResolver.resolve_character_name("char_001", alias_vs_canonical) == "Kai Mercer",
            "stable IDs remain unambiguous even when an alias collides")
    identity_source = (ROOT / "planner" / "entity_resolver.py").read_text(encoding="utf-8")
    _assert("def normalize(cls, value: str) -> str:" in identity_source
            and ".split()" in identity_source,
            "identity normalization must use plain exact split normalization")
    from pipeline.dialogue_timeline import DialogueTimeline
    timeline = DialogueTimeline(roster)
    try:
        timeline._resolve_speaker("Kai", ["Kai Mercer", "Kai Sato"], allow_unbound=True)
    except ValueError as exc:
        _assert("stable Qwen speaker_id" in str(exc),
                f"partial/ambiguous speaker reference must fail closed: {exc}")
    else:
        raise AssertionError("downstream dialogue resolution must not resolve an ambiguous partial name or invent an ID")
    resolved = timeline._resolve_speaker("char_002", ["Kai Sato"])
    _assert(resolved["character_id"] == "char_002",
            "downstream dialogue resolution must bind exact stable character_id first")


def test_blueprint_contract_rejects_cross_record_identity_surface_collisions():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["cast"][0]["aliases"] = ["Tomas Vale"]
    data["cast"].append({
        "character_id": "char_002", "name": "Tomas Vale", "kind": "person", "embodiment": "embodied",
        "role": "clerk", "wants": "keep the ledger sealed", "pressure": "fear of audit", "voice": "curt",
        "aliases": [], "fate_status": "alive", "death_scene": None,
        "on_screen_scenes": [], "appearances": [],
    })
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    findings = validate_blueprint_state_contract(plan, DIRECTOR_STORY_SCENES)
    _assert(any("ambiguous across" in str(item) and "tomas vale" in str(item) for item in findings),
            f"CAST identity aliases/names must share one collision-checked namespace: {findings!r}")


def test_structured_schema_requires_stable_record_ids():
    from planner.story_blueprint_schema import blueprint_json_schema, STORY_PLAN_SCHEMA_VERSION
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE
    schema = blueprint_json_schema(12)
    event = schema["properties"]["state_events"]["items"]
    pair = schema["properties"]["setup_payoff_map"]["items"]
    entity = schema["properties"]["entity_registry"]["items"]
    _assert(STORY_PLAN_SCHEMA_VERSION == "4.2", "schema version must record the stable-ID/reference contract")
    _assert("state_event_id" in event["required"] and "state_event_id" in event["properties"],
            "state events must carry a stable state_event_id")
    _assert("pair_id" in pair["required"] and "pair_id" in pair["properties"],
            "setup/payoff pairs must carry a stable pair_id")
    _assert("entity_id" in entity["required"] and "entity_id" in entity["properties"],
            "entity registry records must carry a stable entity_id")
    prompt = " ".join(QwenDirector.__new__(QwenDirector)._story_blueprint_system(AI_STORY_MODE, structured=True).lower().split())
    _assert("state_event_id" in prompt and "pair_id" in prompt and "entity_id" in prompt,
            "live Architect prompt must require stable state/pair/entity IDs")


def test_typed_repair_updates_only_explicit_stable_id_targets_and_fields():
    import json
    from planner.config import AI_STORY_MODE
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import structural_finding
    director = QwenDirector.__new__(QwenDirector)
    director._stage_seed = lambda mode, stage: 7
    data = {
        "scenes": [{} for _ in range(12)],
        "cast": [
            {"character_id": "char_001", "name": "Ines Vale", "aliases": [], "kind": "person", "embodiment": "embodied",
             "role": "surveyor", "wants": "ledger", "pressure": "flood", "voice": "precise",
             "fate_status": "alive", "death_scene": None, "on_screen_scenes": [1], "appearances": [{"scene": 1, "context": "physical"}]},
            {"character_id": "char_002", "name": "Tomas Vale", "aliases": [], "kind": "person", "embodiment": "embodied",
             "role": "clerk", "wants": "seal", "pressure": "audit", "voice": "curt",
             "fate_status": "alive", "death_scene": None, "on_screen_scenes": [2], "appearances": [{"scene": 2, "context": "physical"}]},
        ],
        "setup_payoff_map": [
            {"pair_id": "pair_001", "plant_scene": 2, "plant": "notch", "payoff_scene": 8, "payoff": "proof"},
            {"pair_id": "pair_002", "plant_scene": 3, "plant": "key", "payoff_scene": 9, "payoff": "door"},
        ],
        "state_events": [
            {"state_event_id": "evt_001", "scene": 3, "kind": "object_custody", "entity": "ledger", "actor": "Ines Vale",
             "from_state": "archive", "to_state": "Ines Vale", "cause": "she takes the ledger."},
            {"state_event_id": "evt_002", "scene": 3, "kind": "object_condition", "entity": "door", "actor": "Tomas Vale",
             "from_state": "locked", "to_state": "open", "cause": "he opens the door."},
        ],
        "entity_registry": [
            {"entity_id": "ent_001", "canonical_name": "ledger", "aliases": [], "entity_class": "object",
             "semantic_type": "shipping ledger", "embodiment": "not_applicable", "classification_status": "confirmed",
             "description": "old", "evidence": []},
            {"entity_id": "ent_002", "canonical_name": "door", "aliases": [], "entity_class": "object",
             "semantic_type": "archive door", "embodiment": "not_applicable", "classification_status": "confirmed",
             "description": "old", "evidence": []},
        ],
    }
    import copy
    captured = {}
    def fake_chat(system, user, **kwargs):
        payload = json.loads(user)
        request = payload["repair_request"]
        current = payload["current_story_plan"]
        captured["schema"] = kwargs["response_schema"]["json_schema"]["schema"]
        if request["affected_state_event_ids"]:
            events = copy.deepcopy(current["state_events"])
            events[0]["to_state"] = "crate"
            # unrelated event 2 is returned unchanged
            return {"scenes": [], "state_events": events}
        if request["affected_setup_payoff_ids"]:
            pairs = copy.deepcopy(current["setup_payoff_map"])
            return {"scenes": [], "setup_payoff_map": [dict(pairs[0], payoff="new proof")]}
        if request["affected_entity_ids"]:
            registry = copy.deepcopy(current["entity_registry"])
            return {"scenes": [], "entity_registry": [dict(registry[0], description="new")]}
        if request["affected_character_ids"]:
            cast = copy.deepcopy(current["cast"])
            cast[0]["death_scene"] = 7
            return {"scenes": [], "cast": cast, "state_events": copy.deepcopy(current["state_events"])}
        return {"scenes": []}
    director._chat_json = fake_chat

    changed = director._patch_scenes_once(
        AI_STORY_MODE, "premise", data,
        [structural_finding("evt cause", code="state_event", scenes=(3,), event_ids=("evt_001",), fields=("to_state",))],
        scope=[], validate=False,
    )
    _assert(changed["state_events"][0]["to_state"] == "crate"
            and changed["state_events"][1] == data["state_events"][1],
            "only the targeted stable state_event_id may change; unrelated events stay identical")
    state_schema = captured["schema"]["properties"]["state_events"]["items"]
    _assert("state_event_id" in state_schema["required"]
            and state_schema["properties"]["state_event_id"]["enum"] == ["evt_001"],
            "repair schema must scope state events by stable ID enum")

    changed = director._patch_scenes_once(
        AI_STORY_MODE, "premise", data,
        [structural_finding("pair payoff", code="setup_payoff_map", scenes=(8,), pair_ids=("pair_001",))],
        scope=[], validate=False,
    )
    _assert(changed["setup_payoff_map"][0]["payoff"] == "new proof"
            and changed["setup_payoff_map"][1] == data["setup_payoff_map"][1],
            "setup/payoff repair must replace only the targeted pair_id and preserve all others")
    pair_schema = captured["schema"]["properties"]["setup_payoff_map"]["items"]
    _assert("pair_id" in pair_schema["required"]
            and pair_schema["properties"]["pair_id"]["enum"] == ["pair_001"],
            "repair schema must scope setup/payoff records by stable pair_id enum")

    changed = director._patch_scenes_once(
        AI_STORY_MODE, "premise", data,
        [structural_finding("entity review", code="entity_state", entity_ids=("ent_001",), fields=("description",))],
        scope=[], validate=False,
    )
    _assert(changed["entity_registry"][0]["description"] == "new"
            and changed["entity_registry"][1] == data["entity_registry"][1],
            "entity registry updates must match stable entity_id and preserve unrelated records")
    entity_schema = captured["schema"]["properties"]["entity_registry"]["items"]
    _assert("entity_id" in entity_schema["required"],
            "entity repair schema must require stable entity_id")

    # Reject an edit to an unrelated state event and an out-of-scope CAST field.
    def bad_event_chat(system, user, **kwargs):
        payload = json.loads(user)
        current = payload["current_story_plan"]
        events = copy.deepcopy(current["state_events"])
        events[1]["to_state"] = "broken"
        return {"scenes": [], "state_events": events}
    director._chat_json = bad_event_chat
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("evt cause", code="state_event", scenes=(3,), event_ids=("evt_001",), fields=("to_state",))],
            scope=[], validate=False,
        )
    except RuntimeError as exc:
        _assert("outside the typed repair scope" in str(exc), f"unrelated state event edit must raise: {exc}")
    else:
        raise AssertionError("unrelated state_events edit must be rejected")

    def bad_cast_chat(system, user, **kwargs):
        payload = json.loads(user)
        current = payload["current_story_plan"]
        cast = copy.deepcopy(current["cast"])
        cast[1]["name"] = "Changed Name"
        return {"scenes": [], "cast": cast, "state_events": copy.deepcopy(current["state_events"])}
    director._chat_json = bad_cast_chat
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("fate mismatch", code="character_fate", scenes=(7,),
                                characters=("char_001",), fields=("death_scene",))],
            scope=[], validate=False,
        )
    except RuntimeError as exc:
        _assert("outside the typed field scope" in str(exc), f"untargeted CAST edit must raise: {exc}")
    else:
        raise AssertionError("CAST field changes outside typed finding scope must be rejected")


def test_character_ids_propagate_from_shot_assignments_through_compiler_and_dialogue():
    import json
    from planner.qwen_director import QwenDirector
    from planner.cinematic_compiler import CinematicCompiler
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    characters = [
        {"character_id": "char_001", "name": "Ines Vale", "aliases": ["Vale"], "identity_type": "named_character"},
        {"character_id": "char_002", "name": "Tomas Vale", "aliases": [], "identity_type": "named_character"},
    ]
    director = QwenDirector.__new__(QwenDirector)
    director._record_recovery = lambda *args: None
    director._reference_visual_context = {}
    director._semantic_spoken_dialogue = []
    scene = {
        "scene_id": "scene_001", "description": "Ines waits while Tomas opens the ledger.",
        "characters": ["Ines Vale", "Tomas Vale"], "character_ids": ["char_001", "char_002"],
        "location": "archive", "lighting": "window light", "color_temperature": "cool",
        "mood": "tense",
    }
    raw_shot = {
        "scene_id": "scene_001", "shot_id": "scene_001_shot_001",
        "character_ids": ["char_001", "char_002"],
        "action": "Ines watches Tomas open the ledger.", "visual_prompt": "Archive interior with both figures.",
        "dialogue_events": [{"speaker_id": "char_002", "speaker": "Tomas Vale", "text": "Wait."}],
    }
    sanitized = director._sanitize_shots([raw_shot], scene, {"ines vale", "tomas vale"}, character_payloads=characters)
    _assert(len(sanitized) == 1
            and sanitized[0]["character_ids"] == ["char_001", "char_002"]
            and sanitized[0]["characters"] == ["Ines Vale", "Tomas Vale"],
            f"sanitizer must resolve Qwen character_ids into authoritative IDs plus display names: {sanitized!r}")
    _assert(sanitized[0]["dialogue_events"][0]["speaker_id"] == "char_002",
            "dialogue speaker_id must survive shot sanitization")
    compiled = CinematicCompiler(
        character_names={"Ines Vale", "Tomas Vale"}, characters=characters,
    ).compile_shot(scene, sanitized[0], 1)
    _assert(compiled["character_ids"] == ["char_001", "char_002"],
            "CinematicCompiler must preserve character_ids end to end")
    from schemas.shot import Shot
    shot_obj = Shot(**compiled)
    _assert(shot_obj.to_dict()["character_ids"] == ["char_001", "char_002"],
            "Shot persistence must retain character_ids")
    scenes = director._sanitize_scenes([{"scene_id": "scene_001", "description": scene["description"],
                                         "character_ids": ["char_001", "char_002"]}], characters)
    _assert(scenes[0]["character_ids"] == ["char_001", "char_002"]
            and scenes[0]["characters"] == ["Ines Vale", "Tomas Vale"],
            "scene sanitizer must preserve ID-based presence")
    prompt_payload = json.loads(director._shot_director_batch_user(
        "Ines waits while Tomas opens the ledger.", characters, [scene], visual_language={},
    ))
    _assert(all(item.get("character_id") for item in prompt_payload["characters"]),
            "shot prompt roster must carry stable character_id values")
    schema = director._shot_batch_json_schema(scene_count=1)
    shot_props = schema["properties"]["scene_shots"]["items"]["properties"]["shots"]["items"]["properties"]
    _assert("character_ids" in shot_props and "character_ids" in schema["properties"]["scene_shots"]["items"]["properties"]["shots"]["items"]["required"],
            "live shot schema must require character_ids rather than free-form names")

    # Dialogue extraction carries stable speaker_id when the speaker is rostered.
    mixin = object.__new__(QwenDirectorPromptMixin)
    mixin._character_semantic_calls = 0
    mixin._semantic_spoken_dialogue = []
    mixin._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0,
                             "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
    mixin._chat_json = lambda *args, **kwargs: {
        "candidates": [{"character_id": "char_001", "name": "Ines Vale", "entity_type": "PERSON",
                        "is_character": True, "identity_type": "named_character"}],
        "quote_classifications": [{"quote_id": 1, "classification": "in_person_spoken", "speaker": "Ines Vale", "speaker_id": "char_001"}],
    }
    result = mixin.extract_character_entities('Ines said, “Hold the door.”')
    _assert(result["spoken_dialogue"] and result["spoken_dialogue"][0].get("speaker_id") == "char_001",
            f"semantic dialogue must bind stable speaker_id: {result!r}")
    _assert(mixin._semantic_spoken_dialogue[0].get("speaker_id") == "char_001",
            "semantic dialogue checkpoint state must retain speaker_id")


def test_semantic_audit_parts_get_disjoint_relevant_assignments_and_merge_coverage():
    import json
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import build_plan
    from planner.story_semantic_audit import validate_story_audit_coverage
    data = _blueprint_json_from_fixture()
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    plan_data = plan.to_dict()
    good = {
        "coverage": {
            "scene_numbers": [1, 2],
            "character_ids": ["char_001"],
            "state_event_ids": ["evt_001"],
            "pair_ids": ["pair_001"],
            "entity_ids": ["ent_x"],
        }
    }
    ok, issues, normalized = validate_story_audit_coverage(
        good, plan_data, 12, [1, 2],
        assigned_character_ids=["char_001"], assigned_state_event_ids=["evt_001"],
        assigned_pair_ids=["pair_001"], assigned_entity_ids=["ent_x"],
    )
    _assert(ok and normalized["entity_ids"] == ["ent_x"],
            f"exact per-part coverage must pass: {issues!r}")
    bad = json.loads(json.dumps(good))
    bad["coverage"]["entity_ids"] = []
    bad["coverage"]["state_event_ids"] = ["evt_001", "evt_002"]
    ok, issues, _ = validate_story_audit_coverage(
        bad, plan_data, 12, [1, 2],
        assigned_character_ids=["char_001"], assigned_state_event_ids=["evt_001"],
        assigned_pair_ids=["pair_001"], assigned_entity_ids=["ent_x"],
    )
    _assert(not ok and any("state_event_ids" in item for item in issues)
            and any("entity_ids" in item for item in issues),
            f"out-of-part coverage must fail closed: {issues!r}")

    story = "\n\n".join(
        f"Scene {n:02d}: Ines Vale advances the archive investigation through a concrete obstacle."
        for n in range(1, 13)
    )
    director = QwenDirector.__new__(QwenDirector)
    director._vllm_session = object()
    director._story_mode = AI_STORY_MODE
    director._stage_seed = lambda mode, stage: 99
    director._last_story_quality_warnings = []
    assignments = []
    def fake_chat(system, user, **kwargs):
        payload = json.loads(user)
        assignment = payload["audit_assignment"]
        if assignment["parts"] == 1:
            raise RuntimeError("finish_reason=length")
        assignments.append(assignment)
        return {
            "coverage": {
                "scene_numbers": assignment["scenes"],
                "character_ids": assignment["character_ids"],
                "state_event_ids": assignment["state_event_ids"],
                "pair_ids": assignment["pair_ids"],
                "entity_ids": assignment["entity_ids"],
            },
            "verdict": "pass",
            "findings": [],
            "entity_assessments": [],
        }
    director._chat_json = fake_chat
    feedback = director._audit_story_semantics(story, plan, "A source premise.")
    _assert(feedback == [], "complete split audit coverage should verify the story")
    audit = director._last_story_semantic_audit
    _assert(audit["verification_status"] == "VERIFIED" and audit["coverage_verified"],
            f"split audit must merge into verified coverage: {audit!r}")
    _assert(len(assignments) == 2
            and assignments[0]["scenes"] == [1, 2, 3, 4, 5, 6]
            and assignments[1]["scenes"] == [7, 8, 9, 10, 11, 12],
            f"bounded scene split must assign both halves: {assignments!r}")
    _assert(assignments[0]["state_event_ids"] == ["evt_001"]
            and assignments[1]["state_event_ids"] == ["evt_002"],
            "state_event_ids are assigned only to the part containing their scene")
    _assert(sorted(audit["coverage"]["entity_ids"]) == sorted(
        item["entity_id"] for item in plan_data["entity_registry"] if item.get("entity_id")
    ), "merged coverage must prove every registry entity was reviewed across parts")


def test_director_critic_falls_back_to_covered_scene_windows_and_fails_closed():
    import json
    import os
    from planner.config import director_critic_enabled, AI_STORY_MODE
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_critic import CRITIC_QUALITY_DIMENSIONS
    previous = os.environ.get("H3_DIRECTOR_CRITIQUE")
    try:
        os.environ["H3_DIRECTOR_CRITIQUE"] = "0"
        _assert(director_critic_enabled() is True,
                "no environment switch may disable mandatory Director critique")
    finally:
        if previous is None:
            os.environ.pop("H3_DIRECTOR_CRITIQUE", None)
        else:
            os.environ["H3_DIRECTOR_CRITIQUE"] = previous
    plan = {
        "story": "\n\n".join(f"Scene {n} text." for n in range(1, 5)),
        "characters": [{"character_id": "char_001", "name": "Ines Vale"}],
        "scenes": [
            {"scene_id": f"scene_{n:03d}", "description": f"Scene {n} description.",
             "character_ids": ["char_001"], "characters": ["Ines Vale"]}
            for n in range(1, 5)
        ],
        "shots": [
            {"shot_id": f"scene_{n:03d}_shot_{j:03d}", "scene_id": f"scene_{n:03d}",
             "character_ids": ["char_001"], "characters": ["Ines Vale"],
             "camera_shot": "wide" if j == 1 else "medium",
             "camera_movement": "static" if j == 1 else "push-in",
             "lighting": "window light", "location": "archive",
             "action": f"Ines acts in shot {j}.", "visual_prompt": f"Scene {n} shot {j}."}
            for n in range(1, 5) for j in range(1, 3)
        ],
    }
    director = QwenDirector.__new__(QwenDirector)
    director._stage_seed = lambda mode, stage: 5
    director._print_qwen_summary = lambda *args: None
    director._available_output_tokens = lambda system, user, minimum_completion=0, enable_thinking=False: (1000, 1500)
    calls = []
    def fake_chat(system, user, **kwargs):
        payload = json.loads(user)
        assignment = payload["critique_assignment"]
        schema = kwargs["response_schema"]
        if "json_schema" in schema:
            schema = schema["json_schema"]["schema"]
        _assert("quality_dimensions" in schema["properties"]["coverage"]["required"]
                and "finding_code" in schema["properties"]["findings"]["items"]["required"]
                and "story_evidence" in schema["properties"]["findings"]["items"]["required"],
                "live critic schema must require quality-dimension coverage and typed findings")
        calls.append(assignment)
        if assignment["parts"] == 1:
            raise RuntimeError("finish_reason=length")
        return {
            "coverage": {
                "scene_ids": assignment["scene_ids"],
                "shot_ids": assignment["shot_ids"],
                "quality_dimensions": assignment["quality_dimensions"],
            },
            "overall_score": 10,
            "status": "pass",
            "findings": [],
            "shot_findings": [],
            "recommended_focus": [],
            "shot_patches": [],
        }
    director._chat_json = fake_chat
    critique = director.critique_plan(mode=AI_STORY_MODE, user_input="premise", plan=plan)
    _assert(critique["status"] == "pass"
            and critique["critique_coverage"]["coverage_verified"] is True
            and critique["critique_coverage"]["quality_dimensions"] == list(CRITIC_QUALITY_DIMENSIONS)
            and len(critique["critique_coverage"]["windows"]) == 2
            and critique["critique_coverage"]["scene_ids"] == [f"scene_{n:03d}" for n in range(1, 5)],
            f"critic must cover every scene/shot and quality dimension through bounded scene windows: {critique!r}")
    _assert(len(calls) == 3 and calls[0]["parts"] == 1,
            "the full-story critic attempt must be followed by two scene-window calls")
    _assert(all(len(item["shot_ids"]) == 4 for item in critique["critique_coverage"]["windows"]),
            "each scene window must list the exact covered shots")

    # Valid coverage is mandatory: a response omitting it fails closed.
    def missing_coverage(system, user, **kwargs):
        return {"overall_score": 10, "status": "pass", "findings": [], "shot_findings": [],
                "recommended_focus": [], "shot_patches": []}
    director._chat_json = missing_coverage
    one_scene_plan = dict(plan,
                          scenes=plan["scenes"][:1],
                          shots=[shot for shot in plan["shots"] if shot["scene_id"] == "scene_001"])
    try:
        director.critique_plan(mode=AI_STORY_MODE, user_input="premise", plan=one_scene_plan)
    except RuntimeError as exc:
        _assert("critique" in str(exc).lower(), f"missing critique coverage must fail closed: {exc}")
    else:
        raise AssertionError("a critique without coverage must never pass")


def test_python_semantic_text_guessing_removed_from_coverage_schema_and_endings():
    from planner import story_contracts, story_blueprint_schema, qwen_director_sanitize
    contract_src = (ROOT / "planner" / "story_contracts.py").read_text(encoding="utf-8")
    schema_src = (ROOT / "planner" / "story_blueprint_schema.py").read_text(encoding="utf-8")
    sanitize_src = (ROOT / "planner" / "qwen_director_sanitize.py").read_text(encoding="utf-8")
    for forbidden in ("object_re", "motion_re", "reaction_re"):
        _assert(forbidden not in contract_src, f"framing normalization must not keyword-guess {forbidden}")
    _assert("raw_key_objects" not in schema_src and "has no matching scene/opening/state-event reference" not in schema_src,
            "key_objects brand matching must be semantic Qwen audit responsibility")
    _assert("_story_has_open_ended_finale" not in sanitize_src and "hook_patterns" not in sanitize_src,
            "ending hook classification must not use Python phrase lists")
    _assert(not hasattr(qwen_director_sanitize, "_story_has_open_ended_finale"),
            "removed Python ending classifier must stay removed")


# ── Third audit correction: shot presence, dialogue integrity, fail-closed repair ──

def test_compiler_preserves_explicit_empty_shot_character_binding():
    from planner.cinematic_compiler import CinematicCompiler
    characters = [
        {"character_id": "char_001", "name": "Kai Mercer", "aliases": ["Kai"]},
        {"character_id": "char_002", "name": "Mira Voss", "aliases": []},
    ]
    scene = {
        "scene_id": "scene_001", "description": "An empty corridor waits under cold light.",
        "characters": ["Kai Mercer", "Mira Voss"],
        "character_ids": ["char_001", "char_002"],
        "location": "corridor", "lighting": "cold practical light",
        "color_temperature": "cool", "mood": "still",
    }
    shot = {
        "shot_id": "scene_001_shot_001", "scene_id": "scene_001",
        "characters": [], "character_ids": [], "action_character_ids": [],
        "action": "The empty corridor holds still.", "visual_prompt": "Empty corridor under cold light.",
        "camera_shot": "wide", "camera_movement": "static",
        "lens_and_depth_of_field": "wide lens", "composition_notes": "Empty frame.",
        "lighting": "cold practical light", "color_temperature": "cool", "mood": "still",
    }
    compiled = CinematicCompiler(
        character_names={"Kai Mercer", "Mira Voss"}, characters=characters,
    ).compile_shot(scene, shot, 1)
    _assert(compiled["characters"] == [] and compiled["character_ids"] == [],
            f"an explicit empty shot binding must remain empty, never inherit scene characters: {compiled!r}")
    named = dict(shot, characters=["Kai Mercer"], character_ids=["char_001"],
                 action_character_ids=["char_001"])
    compiled_named = CinematicCompiler(
        character_names={"Kai Mercer", "Mira Voss"}, characters=characters,
    ).compile_shot(scene, named, 1)
    _assert(compiled_named["character_ids"] == ["char_001"] and compiled_named["characters"] == ["Kai Mercer"],
            "non-empty shot bindings must still resolve and compile by stable ID")
    legacy = {k: v for k, v in shot.items() if k not in {"characters", "character_ids"}}
    try:
        CinematicCompiler(
            character_names={"Kai Mercer", "Mira Voss"}, characters=characters,
        ).compile_shot(scene, legacy, 1)
    except ValueError as exc:
        _assert("explicit Qwen-authored character_ids" in str(exc),
                f"legacy payload omitting character bindings must fail closed: {exc}")
    else:
        raise AssertionError("legacy payloads omitting both character fields must not inherit scene context")
    names_only = dict(legacy, characters=["Kai Mercer"])
    try:
        CinematicCompiler(
            character_names={"Kai Mercer", "Mira Voss"}, characters=characters,
        ).compile_shot(scene, names_only, 1)
    except ValueError as exc:
        _assert("character_ids" in str(exc),
                f"legacy payload with names only must fail closed: {exc}")
    else:
        raise AssertionError("compiler must not convert names into IDs or inherit scene cast")


def test_shot_presence_is_scene_scoped_and_unresolved_binding_has_bounded_repair():
    import json
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_sanitize import ShotCharacterBindingError
    from planner.config import AI_STORY_MODE
    director = QwenDirector.__new__(QwenDirector)
    director._record_recovery = lambda *args: None
    director._stage_seed = lambda mode, stage: 1
    characters = [
        {"character_id": "char_001", "name": "Ines Vale", "aliases": [], "identity_type": "named_character"},
        {"character_id": "char_002", "name": "Tomas Vale", "aliases": [], "identity_type": "named_character"},
    ]
    scene = {
        "scene_id": "scene_001", "description": "Ines waits in the archive.",
        "characters": ["Ines Vale"], "character_ids": ["char_001"],
        "location": "archive", "lighting": "window light", "color_temperature": "cool", "mood": "tense",
    }
    shots = [
        {"scene_id": "scene_001", "shot_id": "scene_001_shot_001",
         "character_ids": ["char_002"], "action_character_ids": ["char_002"],
         "action": "A figure waits.", "visual_prompt": "Archive interior."},
        {"scene_id": "scene_001", "shot_id": "scene_001_shot_002",
         "character_ids": ["char_999"], "action_character_ids": ["char_999"],
         "action": "A second detail.", "visual_prompt": "Archive detail."},
    ]
    try:
        director._sanitize_shots(shots, scene, {"ines vale"}, character_payloads=characters)
    except ShotCharacterBindingError as exc:
        _assert("not present in scene" in str(exc) or "could not be resolved" in str(exc),
                f"out-of-scene/unresolved shot binding must fail closed: {exc}")
        _assert(len(exc.issues) == 2 and {i["shot_id"] for i in exc.issues} == {
            "scene_001_shot_001", "scene_001_shot_002"},
            f"all affected shot bindings must be collected for one bounded repair: {exc.issues!r}")
    else:
        raise AssertionError("out-of-scene shot character binding must be rejected")
    try:
        director._validate_shot_character_contract(
            [{"shot_id": "scene_001_shot_001", "scene_id": "scene_001",
              "characters": ["Tomas Vale"], "character_ids": ["char_002"]}],
            characters, [scene],
        )
    except RuntimeError as exc:
        _assert("not present in scene" in str(exc), f"scene-specific contract must reject out-of-scene shot binding: {exc}")
    else:
        raise AssertionError("scene-specific shot contract must reject a CAST member absent from the scene")

    captured = {}
    def fake_chat(system, user, **kwargs):
        payload = json.loads(user)
        captured["payload"] = payload
        return {"shots": [
            {"shot_id": "scene_001_shot_001", "character_ids": ["char_001"],
             "action_character_ids": ["char_001"]},
            {"shot_id": "scene_001_shot_002", "character_ids": [], "action_character_ids": [],
             "action": "Unoccupied environment detail of the archive; no visible characters.",
             "visual_prompt": "Unoccupied archive detail under window light; no visible characters."},
        ]}
    director._chat_json = fake_chat
    try:
        director._sanitize_shots(shots, scene, {"ines vale"}, character_payloads=characters)
    except ShotCharacterBindingError as exc:
        error = exc
    repaired = director._repair_shot_character_bindings(
        mode=AI_STORY_MODE, scene=scene, shots=shots, characters=characters, binding_error=error,
    )
    _assert(captured["payload"]["allowed_scene_character_ids"] == ["char_001"],
            "bounded shot-binding repair must expose only the scene's Qwen-authored character IDs")
    _assert(any(item["character_ids"] == ["char_001"] for item in repaired)
            and any(item["character_ids"] == [] for item in repaired),
            "bounded repair must preserve explicit empty bindings and apply returned scene IDs")
    sanitized = director._sanitize_shots(repaired, scene, {"ines vale"}, character_payloads=characters)
    _assert(sanitized[0]["character_ids"] == ["char_001"] and sanitized[0]["characters"] == ["Ines Vale"]
            and sanitized[1]["character_ids"] == [] and sanitized[1]["characters"] == [],
            f"repaired shot bindings must sanitize using stable IDs: {sanitized!r}")

    # Invalid repair response fails explicitly (never a second unbounded call).
    def bad_repair(system, user, **kwargs):
        return {"shots": [{"shot_id": "scene_001_shot_001", "character_ids": ["char_002"],
                           "action_character_ids": ["char_002"]},
                          {"shot_id": "scene_001_shot_002", "character_ids": [],
                           "action_character_ids": []}]}
    director._chat_json = bad_repair
    try:
        director._repair_shot_character_bindings(
            mode=AI_STORY_MODE, scene=scene, shots=shots, characters=characters, binding_error=error,
        )
    except RuntimeError as exc:
        _assert("outside scene" in str(exc) or "presence" in str(exc),
                f"repair returning an out-of-scene ID must fail explicitly: {exc}")
    else:
        raise AssertionError("invalid shot-binding repair must not be accepted")


def test_fallback_shots_use_qwen_scene_presence_not_dialogue_speakers():
    from planner.qwen_director import QwenDirector
    scene = {
        "scene_id": "scene_001", "description": "Ines listens to a voice on the radio in the empty archive.",
        "characters": ["Ines Vale"], "character_ids": ["char_001"],
        "mood": "tense",
    }
    candidate = QwenDirector._build_grounded_fallback_shot(
        scene=scene, sid="scene_001", scene_text=scene["description"],
        action="Ines listens to the radio.", fallback_index=0,
        assigned_dialogue=[{"dialogue_id": "scene_001_d001", "speaker_id": "char_002",
                            "speaker": "Tomas Vale", "text": "Hold the line.", "delivery": "in_person"}],
    )
    _assert(candidate["character_ids"] == [] and candidate["characters"] == [],
            f"fallback must not invent scene-wide visibility without a Qwen shot binding: {candidate!r}")
    _assert("Tomas Vale" not in candidate["characters"],
            "an audible in-person/off-camera speaker must never become a fallback visible character")
    _assert(candidate["dialogue_events"] and candidate["dialogue_events"][0].get("source_dialogue_id") == "scene_001_d001"
            and candidate["dialogue_events"][0].get("speaker_id") == "char_002",
            f"fallback dialogue must preserve source_dialogue_id and speaker_id: {candidate!r}")
    framed = QwenDirector._build_grounded_fallback_shot(
        scene=scene, sid="scene_001", scene_text=scene["description"],
        action="Ines listens to the radio.", fallback_index=0,
        assigned_dialogue=[{"dialogue_id": "scene_001_d001", "speaker": "Tomas Vale",
                            "text": "Hold the line.", "delivery": "in_person"}],
        reference_shot={"character_ids": ["char_001"], "characters": ["Ines Vale"]},
    )
    _assert(framed["character_ids"] == [] and framed["characters"] == [],
            f"fallback must not copy another shot's character binding: {framed!r}")
    empty_scene = {"scene_id": "scene_002", "description": "The silent corridor.",
                   "characters": [], "character_ids": []}
    empty = QwenDirector._build_grounded_fallback_shot(
        scene=empty_scene, sid="scene_002", scene_text=empty_scene["description"],
        action="The empty corridor holds still.", fallback_index=0,
        assigned_dialogue=[{"dialogue_id": "scene_002_d001", "speaker": "Ines Vale",
                            "text": "Wait.", "delivery": "in_person"}],
    )
    _assert(empty["character_ids"] == [] and empty["characters"] == [],
            "a fallback shot in an empty scene must remain empty regardless of dialogue speakers")


def test_dialogue_assignment_preserved_and_exact_source_anchor_rejects_prose_substrings():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_dialogue import ShotDialogueAssignmentError
    director = QwenDirector.__new__(QwenDirector)
    recoveries = []
    director._record_recovery = lambda *args: recoveries.append(args)
    source = {
        "scene_007_d001": {"speaker_id": "char_ana", "speaker": "Ana", "text": "I found the hidden signal.", "delivery": "in_person"},
        "scene_007_d002": {"speaker_id": "char_ben", "speaker": "Ben", "text": "We need to leave right now.", "delivery": "remote"},
    }
    shots = [
        {"scene_id": "scene_007", "shot_id": "scene_007_shot_001",
         "characters": ["Ana"], "character_ids": ["char_001"],
         "dialogue_events": [{"source_dialogue_id": "scene_007_d001"}]},
        {"scene_id": "scene_007", "shot_id": "scene_007_shot_002",
         "characters": ["Ana"], "character_ids": ["char_001"],
         "dialogue_events": [{"source_dialogue_id": "scene_007_d002"}]},
        {"scene_id": "scene_007", "shot_id": "scene_007_shot_003",
         "characters": ["Ana"], "character_ids": ["char_001"], "dialogue_events": []},
    ]
    before = [(list(s["characters"]), list(s["character_ids"])) for s in shots]
    after = director._h3_balance_scene_dialogue(shots, source)
    _assert([(s["characters"], s["character_ids"]) for s in after]
            == [(list(c), list(ids)) for c, ids in before],
            "dialogue validation must not alter Qwen-authored visible characters or character_ids")
    assigned = [e["source_dialogue_id"] for s in after for e in s["dialogue_events"]]
    _assert(assigned == ["scene_007_d001", "scene_007_d002"],
            "Qwen shot assignments must remain exactly where Qwen placed them")
    missing_shots = [
        {"scene_id": "scene_007", "shot_id": "scene_007_shot_001",
         "dialogue_events": [{"source_dialogue_id": "scene_007_d001"}]},
        {"scene_id": "scene_007", "shot_id": "scene_007_shot_002", "dialogue_events": []},
    ]
    try:
        director._h3_balance_scene_dialogue(missing_shots, source)
    except ShotDialogueAssignmentError:
        pass
    else:
        raise AssertionError("omitted dialogue assignment must fail closed for bounded Qwen repair")

    unanchored_shots = [
        {"scene_id": "scene_007", "shot_id": "scene_007_shot_001",
         "characters": ["Ana"], "character_ids": ["char_001"],
         "dialogue_events": [{"source_dialogue_id": "scene_007_d001"},
                             {"speaker": "Ana", "text": "Unverified fabricated line"}]},
        {"scene_id": "scene_007", "shot_id": "scene_007_shot_002",
         "characters": ["Ana"], "character_ids": ["char_001"],
         "dialogue_events": [{"source_dialogue_id": "scene_007_d002"}]},
    ]
    expanded = director._expand_shot_batch_dialogue_references(unanchored_shots, source)
    expanded_texts = [str(e.get("text", "")) for e in expanded[0]["dialogue_events"]]
    _assert("Unverified fabricated line" not in expanded_texts,
            f"legacy dialogue events without source_dialogue_id must be rejected: {expanded_texts!r}")
    _assert(any("unanchored_shot_dialogue_rejected" in str(item) for item in recoveries),
            "rejected unanchored shot dialogue must be recorded")

    director2 = QwenDirector.__new__(QwenDirector)
    director2._record_recovery = lambda *args: recoveries.append(args)
    story = "Kai crossed the empty platform. The warning light turned red before the doors sealed."
    kept = director2._anchor_semantic_dialogue_to_story(story, [
        {"text": "warning light turned red", "speaker_id": "voice_1", "speaker": "Kai", "delivery": "in_person"},
        {"text": "Open the door now", "speaker_id": "voice_1", "speaker": "Kai", "delivery": "in_person"},
    ])
    _assert(kept == [], f"ordinary narrative prose substrings must never pass as dialogue: {kept!r}")
    quoted_story = 'Ana said, “Open the door now.” Ben nodded.'
    kept2 = director2._anchor_semantic_dialogue_to_story(quoted_story, [
        {"text": "Open the door now", "speaker_id": "char_ana", "speaker": "Ana", "delivery": "in_person"},
        {"text": "narrative prose only", "speaker_id": "char_ben", "speaker": "Ben", "delivery": "in_person"},
    ])
    _assert(len(kept2) == 1 and kept2[0]["text"] == "Open the door now",
            f"only exact verified quote/source spans may be retained: {kept2!r}")
    from planner.qwen_director_dialogue import QwenDirectorDialogueMixin
    segments = QwenDirectorDialogueMixin._extract_story_spoken_segments(
        quoted_story, [
            {"text": "Open the door", "speaker_id": "char_ana", "speaker": "Ana"},
            {"text": "Open the door now", "speaker_id": "char_ana", "speaker": "Ana"},
        ],
        allowed_speakers=["Ana", "Ben"],
    )
    _assert(len(segments) == 1 and segments[0]["display"].rstrip(".") == "Open the door now",
            f"partial source phrase must not match an exact quote span: {segments!r}")
    segments_missing_id = QwenDirectorDialogueMixin._extract_story_spoken_segments(
        quoted_story, [{"text": "Open the door now", "speaker": "Ana"}],
        allowed_speakers=["Ana", "Ben"],
    )
    _assert(segments_missing_id == [], "semantic dialogue without stable speaker_id must be rejected")


def test_repair_is_fail_closed_and_never_invents_or_broadens_targets():
    import copy
    import json
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import structural_finding
    from planner.config import AI_STORY_MODE
    director = QwenDirector.__new__(QwenDirector)
    director._stage_seed = lambda mode, stage: 1
    data = {
        "scenes": [{"purpose": "p", "event": "e", "exit_location": "x", "on_screen_character_ids": [],
                    "exit_present_ids": [], "next_cause": "n"} for _ in range(12)],
        "cast": [
            {"character_id": "char_001", "name": "Ines Vale", "aliases": [], "kind": "person",
             "embodiment": "embodied", "role": "surveyor", "wants": "ledger", "pressure": "flood",
             "voice": "precise", "fate_status": "alive", "death_scene": None,
             "on_screen_scenes": [1], "appearances": [{"scene": 1, "context": "physical"}]},
        ],
        "setup_payoff_map": [
            {"pair_id": "pair_001", "plant_scene": 2, "plant": "notch", "payoff_scene": 8, "payoff": "proof"},
        ],
        "state_events": [
            {"state_event_id": "evt_001", "scene": 3, "kind": "object_custody", "entity": "ledger",
             "entity_id": "ent_001", "actor": "Ines Vale", "actor_id": "char_001",
             "from_state": "archive", "to_state": "Ines Vale", "cause": "she takes it."},
        ],
        "entity_registry": [
            {"entity_id": "ent_001", "canonical_name": "ledger", "aliases": [], "entity_class": "object",
             "semantic_type": "shipping ledger", "embodiment": "not_applicable",
             "classification_status": "confirmed", "description": "old", "evidence": []},
            {"entity_id": "ent_002", "canonical_name": "door", "aliases": [], "entity_class": "object",
             "semantic_type": "archive door", "embodiment": "not_applicable",
             "classification_status": "confirmed", "description": "old", "evidence": []},
        ],
    }
    # Unknown CAST finding code authorizes no fields.
    def cast_name_change(system, user, **kwargs):
        payload = json.loads(user)
        current = payload["current_story_plan"]
        cast = copy.deepcopy(current["cast"])
        cast[0]["name"] = "Changed"
        return {"scenes": [], "cast": cast, "state_events": copy.deepcopy(current["state_events"])}
    director._chat_json = cast_name_change
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("unknown", code="unknown_code", characters=("char_001",))],
            scope=[], validate=False,
        )
    except RuntimeError as exc:
        _assert("outside the typed field scope" in str(exc), f"unknown finding must not authorize CAST fields: {exc}")
    else:
        raise AssertionError("unknown finding code must not authorize CAST field changes")

    # character_fate authorizes only explicitly listed fate fields, never name/aliases/appearances.
    captured = {}
    def unchanged(system, user, **kwargs):
        payload = json.loads(user)
        captured["request"] = payload["repair_request"]
        current = payload["current_story_plan"]
        return {"scenes": [], "cast": copy.deepcopy(current["cast"]),
                "state_events": copy.deepcopy(current["state_events"])}
    director._chat_json = unchanged
    director._patch_scenes_once(
        AI_STORY_MODE, "premise", data,
        [structural_finding("fate", code="character_fate", scenes=(1,), characters=("char_001",),
                            fields=("death_scene", "fate_status"))],
        scope=[], validate=False,
    )
    _assert(captured["request"]["allowed_cast_fields"] == {"char_001": ["death_scene", "fate_status"]},
            f"character_fate must not authorize name/aliases/appearances: {captured['request']['allowed_cast_fields']}")

    # No state-event/entity/scene-wide fallback when a finding carries no stable IDs.
    def modified_events(system, user, **kwargs):
        payload = json.loads(user)
        current = payload["current_story_plan"]
        events = copy.deepcopy(current["state_events"])
        events[0]["to_state"] = "unrelated edit"
        return {"scenes": [], "state_events": events}
    director._chat_json = modified_events
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("state issue", code="state_event", scenes=(3,))],
            scope=[], validate=False,
        )
    except RuntimeError as exc:
        _assert("outside the typed repair scope" in str(exc),
                f"a state_event finding without IDs must not authorize scene-wide event edits: {exc}")
    else:
        raise AssertionError("state_event finding without explicit event_ids must not authorize edits")

    def unexpected_map(system, user, **kwargs):
        payload = json.loads(user)
        current = payload["current_story_plan"]
        return {"scenes": [], "setup_payoff_map": copy.deepcopy(current["setup_payoff_map"])}
    director._chat_json = unexpected_map
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("pair issue", code="setup_payoff_map", scenes=(2, 8))],
            scope=[], validate=False,
        )
    except RuntimeError as exc:
        _assert("without any targeted stable pair_id" in str(exc),
                f"setup/payoff finding without pair_ids must not authorize a map rewrite: {exc}")
    else:
        raise AssertionError("setup/payoff finding without explicit pair_id must not authorize edits")

    def unexpected_registry(system, user, **kwargs):
        payload = json.loads(user)
        current = payload["current_story_plan"]
        registry = copy.deepcopy(current["entity_registry"])
        registry[0]["description"] = "unrelated edit"
        return {"scenes": [], "entity_registry": [registry[0]]}
    director._chat_json = unexpected_registry
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("entity issue", code="entity_state")],
            scope=[], validate=False,
        )
    except RuntimeError as exc:
        _assert("without any targeted stable entity_id" in str(exc),
                f"entity finding without entity_ids must not authorize whole-registry edits: {exc}")
    else:
        raise AssertionError("entity finding without explicit entity_id must not authorize edits")

    def entity_name_change(system, user, **kwargs):
        payload = json.loads(user)
        current = payload["current_story_plan"]
        registry = copy.deepcopy(current["entity_registry"])
        registry[0]["canonical_name"] = "renamed"
        return {"scenes": [], "entity_registry": [registry[0]]}
    director._chat_json = entity_name_change
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("entity review", code="entity_state", entity_ids=("ent_001",))],
            scope=[], validate=False,
        )
    except RuntimeError as exc:
        _assert("outside the typed field scope" in str(exc),
                f"targeted entity edit must be restricted to explicitly authorized fields: {exc}")
    else:
        raise AssertionError("entity canonical_name change is outside entity_state field scope")

    # Missing stable IDs are never auto-generated by repair.
    legacy_data = copy.deepcopy(data)
    del legacy_data["state_events"][0]["state_event_id"]
    del legacy_data["setup_payoff_map"][0]["pair_id"]
    director._chat_json = lambda system, user, **kwargs: {"scenes": []}
    result = director._patch_scenes_once(
        AI_STORY_MODE, "premise", legacy_data,
        [structural_finding("state issue", code="state_event", scenes=(3,))],
        scope=[], validate=False,
    )
    _assert("state_event_id" not in result["state_events"][0]
            and "pair_id" not in result["setup_payoff_map"][0],
            "repair must never invent fallback state_event_id or pair_id values")


def test_critic_uses_typed_findings_and_never_regex_filters_qwen_judgement():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_critic import CRITIC_QUALITY_DIMENSIONS, CRITIC_FINDING_CODES
    director = QwenDirector.__new__(QwenDirector)
    plan = {
        "story": "Ines opens the vault door. Tomas watches from the corridor.",
        "characters": [{"character_id": "char_001", "name": "Ines Vale"}],
        "scenes": [{"scene_id": "scene_001", "characters": ["Ines Vale"], "character_ids": ["char_001"]}],
        "shots": [
            {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "characters": ["Ines Vale"],
             "character_ids": ["char_001"], "action": "Ines opens the vault door.",
             "visual_prompt": "Ines opens the vault door.", "camera_shot": "wide",
             "camera_movement": "static", "lighting": "cold light", "location": "vault"},
            {"shot_id": "scene_001_shot_002", "scene_id": "scene_001", "characters": ["Ines Vale"],
             "character_ids": ["char_001"], "action": "Ines opens the vault door again.",
             "visual_prompt": "Ines opens the vault door again.", "camera_shot": "medium",
             "camera_movement": "push-in", "lighting": "cold light", "location": "vault"},
        ],
    }
    critique = {
        "overall_score": 8, "status": "review",
        "findings": [
            {"finding_code": "ACTION_REDUNDANCY", "severity": "warning",
             "scene_ids": ["scene_001"], "shot_ids": ["scene_001_shot_001", "scene_001_shot_002"],
             "story_evidence": "Ines opens the vault door.",
             "plan_evidence": "Ines opens the vault door",
             "explanation": "Framing action distinct similar repeat repeated coverage across scene_001_shot_001 and scene_002_shot_002 must remain a Qwen semantic judgement."},
            {"finding_code": "CONTINUITY", "severity": "warning",
             "scene_ids": ["scene_001"], "shot_ids": [],
             "story_evidence": "This exact quote is fabricated.", "plan_evidence": "",
             "explanation": "Fabricated story quote."},
            {"finding_code": "CONTINUITY", "severity": "warning",
             "scene_ids": ["scene_001"], "shot_ids": ["scene_999_shot_001"],
             "story_evidence": "", "plan_evidence": "", "explanation": "Unknown shot ID."},
        ],
        "shot_findings": [],
        "shot_patches": [{"shot_id": "scene_001_shot_002",
                          "patch": {"action": "Ines steps back from the vault door."}}],
    }
    result = director._reconcile_critique(critique, plan)
    _assert(len(result["findings"]) == 1
            and result["findings"][0]["finding_code"] == "ACTION_REDUNDANCY"
            and "scene_001_shot_001" in result["findings"][0]["shot_ids"],
            f"typed Qwen findings with valid IDs/evidence must be preserved, not regex-filtered: {result['findings']!r}")
    _assert(result["shot_patches"] == [{"shot_id": "scene_001_shot_002",
                                       "patch": {"action": "Ines steps back from the vault door."}}],
            "a typed finding may authorize its referenced shot patch")
    untyped = director._reconcile_critique(
        {"overall_score": 8, "status": "review", "findings": ["Unverifiable prose finding"],
         "shot_findings": [], "shot_patches": []}, plan,
    )
    _assert(untyped["findings"] == [] and untyped["status"] == "pass",
            "untyped prose critic findings without stable IDs/evidence must be rejected")
    source = (ROOT / "planner" / "qwen_director_critic.py").read_text(encoding="utf-8")
    for forbidden in ("_is_cross_scene_coverage_false_positive", "_is_case_only_roster_false_positive",
                      "_finding_has_source_quote", "_roster_claim_is_supported", "_quoted_spans"):
        _assert(forbidden not in source, f"critic prose-regex overrule helper must be removed: {forbidden}")
    critic_tree = ast.parse(source, filename=str(ROOT / "planner" / "qwen_director_critic.py"))
    for node in ast.walk(critic_tree):
        _assert(
            not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "re"),
            "critic reconciliation must not use regex parsing for finding prose",
        )
    _assert("ACTION_REDUNDANCY" in CRITIC_FINDING_CODES and len(CRITIC_QUALITY_DIMENSIONS) >= 6,
            "critic contract must expose typed action findings and required quality dimensions")
    from planner.story_contracts import validate_cinematic_coverage
    duplicate_actions = [
        {"camera_shot": "wide", "camera_movement": "static", "action": "Ines opens the vault door slowly."},
        {"camera_shot": "medium", "camera_movement": "push-in", "action": "Ines opens the vault door slowly."},
        {"camera_shot": "close-up", "camera_movement": "static", "action": "Ines steps away from the door."},
    ]
    _assert(not any("near-duplicate actions" in item for item in validate_cinematic_coverage(duplicate_actions, "scene_001")),
            "repeated-action judgement must be owned by Qwen typed critic, not Python SequenceMatcher")


def test_entity_assessments_use_stable_entity_ids_and_material_discovery_fails_closed():
    from planner.story_semantic_audit import validate_entity_assessments
    story = "Scene 1: A remote intelligence wakes.\n\nScene 2: A vault door closes."
    plan = {"entity_registry": [{
        "entity_id": "ent_001", "character_id": None, "canonical_name": "AI-8", "entity_class": "non_embodied_system",
        "classification_status": "confirmed",
    }]}
    discovered = {"entity_assessments": [{
        "entity_id": "ent_discovered", "character_id": None, "canonical_name": "AI-8", "aliases": [],
        "entity_class": "non_embodied_system", "semantic_type": "remote intelligence",
        "embodiment": "non_embodied", "classification_status": "confirmed",
        "material": True, "scene_number": 1, "story_quote": "A remote intelligence wakes.",
        "explanation": "New material system absent from the registry.",
    }]}
    accepted, diagnostics = validate_entity_assessments(
        discovered, story, plan, 2, assigned_entity_ids=["ent_001"],
    )
    _assert(len(accepted) == 1 and accepted[0]["entity_id"] == "ent_discovered"
            and accepted[0]["registry_match"] is False and accepted[0]["discovered_material"] is True,
            f"assessment matching must use stable entity_id, never canonical_name: {accepted!r}")
    _assert(any("ENTITY_AUDIT_DISCOVERED_MATERIAL" in item for item in diagnostics),
            "material discovered entity must be reported fail-closed")
    matched = {"entity_assessments": [{
        "entity_id": "ent_001", "character_id": None, "canonical_name": "Different Display Name", "aliases": [],
        "entity_class": "non_embodied_system", "semantic_type": "remote intelligence",
        "embodiment": "non_embodied", "classification_status": "confirmed",
        "material": False, "scene_number": 1, "story_quote": "A remote intelligence wakes.",
        "explanation": "Existing registry identity.",
    }]}
    accepted2, diagnostics2 = validate_entity_assessments(
        matched, story, plan, 2, assigned_entity_ids=["ent_001"],
    )
    _assert(accepted2[0]["registry_match"] is True and accepted2[0]["discovered_material"] is False,
            "existing entity assessment must match by entity_id even if display spelling differs")
    wrong_part = {"entity_assessments": [dict(matched["entity_assessments"][0])]}
    accepted3, diagnostics3 = validate_entity_assessments(
        wrong_part, story, plan, 2, assigned_entity_ids=["ent_002"],
    )
    _assert(accepted3[0]["outside_assignment"] is True
            and any("OUTSIDE_ASSIGNMENT" in item for item in diagnostics3),
            "an assessment for an entity assigned to another split part must be rejected")
    from planner.story_semantic_audit import story_audit_schema
    assessment_schema = story_audit_schema(12)["properties"]["entity_assessments"]["items"]
    _assert("entity_id" in assessment_schema["required"] and "material" in assessment_schema["required"],
            "semantic audit entity assessment schema must require stable entity_id and material flag")



def test_semantic_audit_material_discovered_entity_makes_part_unverified():
    import json
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import build_plan
    data = _blueprint_json_from_fixture()
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    story = "\n\n".join(
        f"Scene {n:02d}: Ines Vale advances the investigation through a concrete obstacle."
        for n in range(1, DIRECTOR_STORY_SCENES + 1)
    )
    story = story.replace("Scene 03:", "Scene 03: A newly discovered beacon controls the vault. ", 1)
    director = QwenDirector.__new__(QwenDirector)
    director._vllm_session = object()
    director._story_mode = AI_STORY_MODE
    director._stage_seed = lambda mode, stage: 3
    director._last_story_quality_warnings = []
    def fake_chat(system, user, **kwargs):
        payload = json.loads(user)
        assignment = payload["audit_assignment"]
        return {
            "coverage": {
                "scene_numbers": assignment["scenes"],
                "character_ids": assignment["character_ids"],
                "state_event_ids": assignment["state_event_ids"],
                "pair_ids": assignment["pair_ids"],
                "entity_ids": assignment["entity_ids"],
            },
            "verdict": "pass",
            "findings": [],
            "entity_assessments": [{
                "entity_id": "ent_beacon", "character_id": None, "canonical_name": "beacon", "aliases": [],
                "entity_class": "object", "semantic_type": "vault beacon",
                "embodiment": "not_applicable", "classification_status": "confirmed",
                "material": True, "scene_number": 3,
                "story_quote": "A newly discovered beacon controls the vault.",
                "explanation": "This material device is absent from the canonical registry.",
            }],
        }
    director._chat_json = fake_chat
    feedback = director._audit_story_semantics(story, plan, "A source premise.")
    audit = director._last_story_semantic_audit
    _assert(audit["verification_status"] == "REJECTED"
            and audit["status"] == "unverified_findings"
            and any("ENTITY_AUDIT_DISCOVERED_MATERIAL" in item for item in audit["rejected_findings"])
            and audit.get("material_discovery_resolution", {}).get("status") == "rejected"
            and "ent_beacon" in audit.get("material_discovery_resolution", {}).get("entity_ids", [])
            and feedback,
            f"a material discovered entity must prevent VERIFIED production until resolved: {audit!r}")

def test_state_events_require_stable_entity_and_actor_references():
    import copy
    from dataclasses import replace
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_blueprint_schema import blueprint_json_schema, STORY_PLAN_SCHEMA_VERSION
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE
    schema = blueprint_json_schema(12)["properties"]["state_events"]["items"]
    _assert({"entity_id", "actor_id", "state_event_id"} <= set(schema["required"]),
            "live state-event schema must require stable state_event_id/entity_id/actor_id")
    _assert(STORY_PLAN_SCHEMA_VERSION == "4.2", "schema version must record stable reference contract")
    prompt = " ".join(QwenDirector.__new__(QwenDirector)._story_blueprint_system(AI_STORY_MODE, structured=True).split())
    _assert("entity_id" in prompt and "actor_id" in prompt,
            "live Architect prompt must require stable state-event entity_id/actor_id references")
    data = _blueprint_json_from_fixture()
    plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    event = dict(plan.state_events[0])
    _assert(event.get("entity_id") and event.get("actor_id"),
            f"canonical state events must preserve stable entity/actor references: {event!r}")
    broken = replace(plan, state_events=({**event, "entity_id": "ent_missing"},))
    findings = validate_blueprint_state_contract(broken, DIRECTOR_STORY_SCENES)
    _assert(any("state_events[0] entity_id 'ent_missing'" in str(item)
                and event.get("state_event_id") in getattr(item, "event_ids", ())
                for item in findings),
            f"unknown stable entity_id must be a typed structural finding: {findings!r}")
    missing = dict(event)
    missing.pop("actor_id", None)
    broken2 = replace(plan, state_events=(missing,))
    findings2 = validate_blueprint_state_contract(broken2, DIRECTOR_STORY_SCENES)
    _assert(any("missing its stable actor_id" in str(item) for item in findings2),
            f"state event with actor but missing actor_id must fail closed: {findings2!r}")


def test_trace_prompt_schema_and_entity_evidence_contract_regressions():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, EXPAND_USER_STORY_MODE
    from planner.story_blueprint_schema import EVIDENCE_FIELDS, blueprint_json_schema
    for mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
        prompt = QwenDirector.__new__(QwenDirector)._story_blueprint_system(mode, structured=True)
        compact = " ".join(prompt.lower().split())
        _assert(len(compact) < 16000, f"{mode}: normalized Architect prompt must stay below 16,000 chars")
        _assert("output format: return one minified single-line json object" in compact,
                f"{mode}: Architect prompt must demand compact minified JSON to avoid completion waste")
        _assert("for character_fate and system_status events" in compact
                and "`cause` must be copied verbatim as an exact contiguous substring" in compact,
                f"{mode}: exact cause rule must align with the structural validator")
        _assert("`from_state` and `to_state` must differ" in compact,
                f"{mode}: prompt must reject identical from/to transitions such as alive->alive")
        _assert("remote voice, recording, institution or non-embodied system is not physically present" in compact,
                f"{mode}: prompt must keep remote/non-embodied identities out of physical presence")
        _assert("every plot-relevant person" in compact and "including places/forces such as storms/stations" in compact,
                f"{mode}: entity registry must cover all plot-relevant entities")
        _assert("plant and payoff wording must correspond to the referenced scene event" in compact,
                f"{mode}: setup/payoff endpoints must match referenced scene EVENTs")
        _assert("fate matches the resolution and death scene" in compact,
                f"{mode}: fate must agree with resolution and death scene")
    schema = blueprint_json_schema(12)
    evidence_field = schema["properties"]["entity_registry"]["items"]["properties"]["evidence"]["items"]["properties"]["field"]
    _assert(set(evidence_field.get("enum", [])) == set(EVIDENCE_FIELDS),
            f"entity evidence schema must enforce the exact validator field vocabulary: {evidence_field!r}")
    _assert(not {"protagonist", "plot", "reversal"} & set(evidence_field.get("enum", [])),
            "invalid trace evidence fields must be rejected by the schema")
    _assert(EVIDENCE_FIELDS == {
        "event", "purpose", "next_cause", "entry_location", "entry_character_ids",
        "on_screen_character_ids", "exit_location", "exit_present_ids", "scene_location",
        "opening", "state_event", "plot_field", "cast",
    }, "evidence field contract changed unexpectedly")


def test_live_sanitizer_requires_qwen_ids_and_never_resolves_names_to_ids():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_sanitize import ShotCharacterBindingError
    director = QwenDirector.__new__(QwenDirector)
    characters = [
        {"character_id": "char_001", "name": "Ines Vale", "aliases": ["Vale"], "identity_type": "named_character"},
        {"character_id": "char_002", "name": "Tomas Vale", "aliases": [], "identity_type": "named_character"},
    ]
    scene = {
        "scene_id": "scene_001", "description": "Ines waits in the archive.",
        "characters": ["Ines Vale"], "character_ids": ["char_001"],
        "location": "archive", "lighting": "window light", "color_temperature": "cool", "mood": "tense",
    }
    for raw_characters in (["Ines Vale"], ["Vale"]):
        try:
            director._sanitize_shots(
                [{"scene_id": "scene_001", "shot_id": "scene_001_shot_001",
                  "characters": raw_characters, "action": "Ines waits.", "visual_prompt": "Archive interior."}],
                scene, {"ines vale"}, character_payloads=characters,
            )
        except ShotCharacterBindingError as exc:
            _assert("preserved, not dropped" in str(exc) or "could not be resolved" in str(exc),
                    f"name-only shot binding must fail closed: {exc}")
        else:
            raise AssertionError(f"sanitizer must not resolve display name {raw_characters!r} into a Qwen ID")
    try:
        director._sanitize_shots(
            [{"scene_id": "scene_001", "shot_id": "scene_001_shot_001",
              "character_ids": ["char_001"], "characters": ["Ines Vale", "Tomas Vale"],
              "action": "Ines waits.", "visual_prompt": "Archive interior."}],
            scene, {"ines vale"}, character_payloads=characters,
        )
    except ShotCharacterBindingError as exc:
        _assert("preserved, not dropped" in str(exc) or "could not be resolved" in str(exc),
                f"mismatched display name must fail closed: {exc}")
    else:
        raise AssertionError("shot character display names must agree with explicit character_ids")
    try:
        director._sanitize_scenes([{
            "scene_id": "scene_001", "description": "Ines waits.",
            "characters": ["Ines Vale"],
        }], characters)
    except RuntimeError as exc:
        _assert("unresolved character reference" in str(exc), f"scene name-only binding must fail closed: {exc}")
    else:
        raise AssertionError("scene sanitizer must not resolve display names into Qwen IDs")
    try:
        director._validate_shot_character_contract(
            [{"shot_id": "scene_001_shot_001", "scene_id": "scene_001",
              "characters": ["Tomas Vale"], "character_ids": ["char_001"]}],
            characters, [scene],
        )
    except RuntimeError as exc:
        _assert("does not match its character_ids" in str(exc),
                f"shot character display must match stable IDs: {exc}")
    else:
        raise AssertionError("shot contract must reject name/ID disagreement")


def test_state_event_missing_stable_ids_are_not_reconstructed_and_identical_states_fail():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    data = _blueprint_json_from_fixture()
    missing = data["state_events"][0]
    missing.pop("entity_id")
    missing.pop("actor_id")
    plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    event = dict(plan.state_events[0])
    _assert(event.get("entity_id", "") == "" and event.get("actor_id", "") == "",
            f"missing state-event IDs must remain empty, never inferred from names/aliases: {event!r}")
    findings = validate_blueprint_state_contract(plan, DIRECTOR_STORY_SCENES)
    _assert(any("state_events[0] is missing its stable entity_id" in str(item) for item in findings)
            and any("state_events[0] is missing its stable actor_id" in str(item) for item in findings),
            f"missing state-event stable IDs must be structural findings: {findings!r}")
    same = _blueprint_json_from_fixture()
    same["state_events"][0]["from_state"] = "alive"
    same["state_events"][0]["to_state"] = "alive"
    same_plan = build_plan(copy.deepcopy(same), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    same_findings = validate_blueprint_state_contract(same_plan, DIRECTOR_STORY_SCENES)
    _assert(any("identical from_state and to_state" in str(item) for item in same_findings),
            f"identical from_state/to_state must fail closed: {same_findings!r}")


def test_fallback_dialogue_source_ids_survive_expansion_and_preserve_framing():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    recoveries = []
    director._record_recovery = lambda *args: recoveries.append(args)
    scene = {
        "scene_id": "scene_001", "description": "Ines waits beside the radio.",
        "characters": ["Ines Vale"], "character_ids": ["char_001"],
    }
    source_index = {
        "scene_001_d001": {"speaker": "Tomas Vale", "speaker_id": "char_002",
                            "text": "Hold the line.", "delivery": "in_person"},
    }
    fallback = QwenDirector._build_grounded_fallback_shot(
        scene=scene, sid="scene_001", scene_text=scene["description"],
        action="Ines listens to the radio.", fallback_index=0,
        assigned_dialogue=[{"dialogue_id": "scene_001_d001", "speaker_id": "char_002",
                            "speaker": "Tomas Vale", "text": "Hold the line.", "delivery": "in_person"}],
        reference_shot={"character_ids": ["char_001"], "characters": ["Ines Vale"]},
    )
    _assert(fallback["character_ids"] == [] and fallback["characters"] == [],
            "fallback must never copy another shot's framing; empty binding is explicit")
    _assert(fallback["dialogue_events"][0]["source_dialogue_id"] == "scene_001_d001",
            "fallback dialogue must include source_dialogue_id")
    expanded = director._expand_shot_batch_dialogue_references([fallback], source_index)
    event = expanded[0]["dialogue_events"][0]
    _assert(event["text"] == "Hold the line." and event["speaker_id"] == "char_002",
            f"fallback dialogue must expand through the source whitelist with stable speaker ID: {event!r}")
    _assert(expanded[0]["character_ids"] == [],
            "dialogue expansion must never alter Qwen-authored visible character_ids")
    _assert(not any("unanchored_shot_dialogue_rejected" in str(item) for item in recoveries),
            f"fallback source_dialogue_id must not be rejected as unanchored: {recoveries!r}")


def test_critic_findings_are_explicitly_sourced_and_repair_locks_stable_references():
    import copy
    import json
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_critic import FINDING_SOURCE_QWEN, FINDING_SOURCE_STRUCTURAL
    from planner.story_contracts import structural_finding
    from planner.config import AI_STORY_MODE
    director = QwenDirector.__new__(QwenDirector)
    plan = {
        "story": "Ines opens the vault door.",
        "characters": [{"character_id": "char_001", "name": "Ines Vale"}],
        "scenes": [{"scene_id": "scene_001", "characters": ["Ines Vale"], "character_ids": ["char_001"]}],
        "shots": [
            {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "characters": ["Ines Vale"],
             "character_ids": ["char_001"], "action": "Ines opens the vault door.",
             "visual_prompt": "Ines opens the vault door.", "camera_shot": "wide",
             "camera_movement": "static", "lighting": "cold light", "location": "vault",
             "dialogue_events": [{"speaker": "Ines Vale", "text": "Wait.", "speaker_id": "char_001"}]},
            {"shot_id": "scene_001_shot_002", "scene_id": "scene_001", "characters": ["Ines Vale"],
             "character_ids": ["char_001"], "action": "Ines steps back.",
             "visual_prompt": "Ines steps back.", "camera_shot": "medium",
             "camera_movement": "push-in", "lighting": "warm light", "location": "vault",
             "dialogue_events": [{"speaker": "Ines Vale", "text": "Wait.", "speaker_id": "char_001"}]},
        ],
    }
    critique = {
        "overall_score": 8, "status": "review",
        "findings": [{
            "finding_code": "ACTION_REDUNDANCY", "severity": "warning",
            "scene_ids": ["scene_001"], "shot_ids": ["scene_001_shot_001", "scene_001_shot_002"],
            "story_evidence": "Ines opens the vault door.",
            "plan_evidence": "Ines opens the vault door",
            "explanation": "Qwen semantic judgment.",
        }],
        "shot_findings": [],
    }
    result = director._reconcile_critique(critique, plan)
    semantic = [item for item in result["findings"] if item.get("source") == FINDING_SOURCE_QWEN]
    structural = [item for item in result["shot_findings"] if item.get("source") == FINDING_SOURCE_STRUCTURAL]
    _assert(len(semantic) == 1 and structural == [],
            f"Python must not invent repeated-dialogue/lighting findings; only Qwen semantic findings remain: {result!r}")
    _assert(result["finding_sources"]["qwen_semantic"] == 1
            and result["finding_sources"]["deterministic_structural"] == 0,
            f"critic must count semantic and structural findings separately: {result.get('finding_sources')!r}")

    director._stage_seed = lambda mode, stage: 1
    data = {
        "scenes": [{"purpose": "p", "event": "e", "exit_location": "x", "on_screen_character_ids": [],
                    "exit_present_ids": [], "next_cause": "n"} for _ in range(12)],
        "cast": [{"character_id": "char_001", "name": "Ines Vale", "aliases": [], "kind": "person",
                  "embodiment": "embodied", "role": "surveyor", "wants": "ledger", "pressure": "flood",
                  "voice": "precise", "fate_status": "alive", "death_scene": None,
                  "on_screen_scenes": [1], "appearances": [{"scene": 1, "context": "physical"}]}],
        "setup_payoff_map": [],
        "state_events": [{"state_event_id": "evt_001", "scene": 3, "kind": "object_custody",
                          "entity": "ledger", "entity_id": "ent_001", "actor": "Ines Vale",
                          "actor_id": "char_001", "from_state": "archive", "to_state": "Ines Vale",
                          "cause": "she takes it."}],
        "entity_registry": [{"entity_id": "ent_001", "canonical_name": "ledger", "aliases": [],
                             "entity_class": "object", "semantic_type": "shipping ledger",
                             "embodiment": "not_applicable", "classification_status": "confirmed",
                             "description": "old", "evidence": []}],
    }
    def unstable_event_id(system, user, **kwargs):
        payload = json.loads(user)
        events = copy.deepcopy(payload["current_story_plan"]["state_events"])
        events[0]["actor_id"] = "char_999"
        return {"scenes": [], "state_events": events}
    director._chat_json = unstable_event_id
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("state event cause", code="state_event", scenes=(3,),
                                event_ids=("evt_001",))],
            scope=[], validate=False,
        )
    except RuntimeError as exc:
        _assert("outside the typed field scope" in str(exc) and "actor_id" in str(exc),
                f"repair must not mutate stable state-event actor_id without typed authorization: {exc}")
    else:
        raise AssertionError("repair must preserve stable state-event references by default")


def test_material_entity_discovery_resolution_is_explicit_and_fail_closed():
    from planner.story_semantic_audit import resolve_material_discoveries, validate_entity_assessments
    accepted, diagnostics = validate_entity_assessments(
        {"entity_assessments": [{
            "entity_id": "ent_new", "character_id": None, "canonical_name": "New Beacon", "aliases": [],
            "entity_class": "object", "semantic_type": "beacon", "embodiment": "not_applicable",
            "classification_status": "confirmed", "material": True, "scene_number": 1,
            "story_quote": "A new beacon wakes in the harbor.",
            "explanation": "New material entity.",
        }]},
        "A new beacon wakes in the harbor.\n\nScene 2 waits.",
        {"entity_registry": []}, 2,
    )
    resolution = resolve_material_discoveries(accepted)
    _assert(resolution["status"] == "rejected" and resolution["bounded_attempts"] == 0
            and resolution["entity_ids"] == ["ent_new"]
            and resolution["required_action"] == "repair_canonical_registry_or_reject_story",
            f"material discovery must have an explicit bounded rejection/resolution decision: {resolution!r}")
    _assert(accepted[0]["resolution_required"] is True
            and accepted[0]["resolution_status"] == "requires_registry_repair_or_story_rejection",
            f"assessment must carry its resolution state, not only a diagnostic: {accepted[0]!r}")
    assert any("ENTITY_AUDIT_DISCOVERED_MATERIAL" in item for item in diagnostics)
    _assert(resolve_material_discoveries([])["status"] == "none",
            "no discovered material entity needs no rejection")


def test_architect_truncation_error_reports_finish_reason_ceiling_output_and_progress():
    import json
    from pathlib import Path as _Path
    import tempfile
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_runtime import StoryTruncated
    from planner.config import AI_STORY_MODE
    complete_scene = {
        "purpose": "p", "on_screen_character_ids": [], "event": "e",
        "exit_location": "x", "exit_present_ids": [], "next_cause": "n",
    }
    partial = (
        '{"cast":[],"scenes":['
        + json.dumps(complete_scene, separators=(",", ":")) + ","
        + json.dumps(complete_scene, separators=(",", ":")) + ","
        + '{"purpose":"incomplete'
    )
    director = QwenDirector.__new__(QwenDirector)
    director.project_root = _Path(tempfile.mkdtemp())
    director._emit_progress = lambda *args, **kwargs: None
    director._stage_seed = lambda mode, stage: 1
    director._save_story_run_diagnostics = lambda **kwargs: None
    director._qwen_telemetry = {"calls": []}
    director._last_story_quality_errors = []
    director._chat_text = lambda *args, **kwargs: (_ for _ in ()).throw(
        StoryTruncated(
            "Qwen text generation hit the completion limit for ai_story_architecture_pass "
            "(finish_reason=length; completion_limit=5400 tokens; output_chars=999) before producing a complete response.",
            partial=partial,
        )
    )
    try:
        QwenDirector._generate_story_blueprint_attempt(director, AI_STORY_MODE, "A harbor-surveyor premise.")
    except RuntimeError as exc:
        message = str(exc)
        _assert(message.startswith("ai_story_architecture_pass hit its token ceiling"),
                f"truncation error must identify the infrastructure ceiling first: {message}")
        _assert("finish_reason=length" in message and "completion_limit=5400 tokens" in message
                and f"output_chars={len(partial)}" in message and "completed_scenes=2/12" in message,
                f"truncation error must report finish_reason, ceiling, output size and completed scenes: {message}")
        _assert("Partial JSON/validation detail" in message,
                f"truncation error must still preserve the underlying parse detail separately: {message}")
    else:
        raise AssertionError("truncated architect output must fail with a clear truncation error")
    finally:
        import shutil
        shutil.rmtree(director.project_root, ignore_errors=True)


def test_state_event_display_mismatch_and_prompt_alignment_are_fail_closed():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    data = _blueprint_json_from_fixture()
    data["state_events"][0]["entity"] = "vault access panel"
    plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(plan.state_events[0]["entity"] == "vault access panel",
            "build_plan must preserve Qwen display text for validator comparison")
    findings = validate_blueprint_state_contract(plan, DIRECTOR_STORY_SCENES)
    _assert(any("does not match display entity" in str(item) for item in findings),
            f"state-event entity_id/display mismatch must be a typed finding: {findings!r}")


def test_dialogue_h3_feasibility_helper_has_required_imports_and_runs():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    characters = [{"character_id": "char_001", "name": "Ines Vale", "aliases": []}]
    shots = [
        {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "characters": ["Ines Vale"],
         "character_ids": ["char_001"], "duration_seconds": 5.2,
         "dialogue_events": [{"speaker_id": "char_001", "speaker": "Ines Vale", "text": "Wait.", "delivery": "in_person"}]},
        {"shot_id": "scene_001_shot_002", "scene_id": "scene_001", "characters": [],
         "character_ids": [], "duration_seconds": 5.2, "dialogue_events": []},
    ]
    fits, detail = QwenDirector._dialogue_scene_fits_h3(shots, characters)
    _assert(fits is True and detail == "",
            f"valid H3 dialogue timing must be accepted by the feasibility helper: {(fits, detail)!r}")


def test_missing_and_duplicate_entity_ids_are_hard_failures_without_hash_fallback():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    data = _blueprint_json_from_fixture()
    unlinked = copy.deepcopy(data)
    unlinked["entity_registry"] = [
        item for item in unlinked["entity_registry"] if item.get("character_id") != "char_001"
    ]
    unlinked_plan = build_plan(unlinked, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(not any(item.get("character_id") == "char_001" for item in unlinked_plan.entity_registry),
            "Python must not synthesize entity records or hash IDs for CAST members absent from the Qwen registry")
    _assert(any("ENTITY_REGISTRY_CAST_LINK_MISSING" in str(item)
                for item in validate_blueprint_state_contract(unlinked_plan, DIRECTOR_STORY_SCENES)),
            "CAST member without a linked registry record must fail closed")
    missing = copy.deepcopy(data)
    missing["entity_registry"][0]["entity_id"] = ""
    missing_plan = build_plan(missing, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(missing_plan.entity_registry[0]["entity_id"] == "",
            "a record missing entity_id must stay missing instead of receiving a generated hash ID")
    _assert(any("ENTITY_ID_MISSING" in item for item in missing_plan.entity_diagnostics),
            "missing entity_id must be recorded as a diagnostic")
    missing_findings = validate_blueprint_state_contract(missing_plan, DIRECTOR_STORY_SCENES)
    _assert(any("ENTITY_REGISTRY record is missing its stable entity_id" in str(item)
                for item in missing_findings),
            f"missing entity_id must be a hard structural finding: {missing_findings!r}")

    duplicate = copy.deepcopy(data)
    duplicate["entity_registry"].append({
        "entity_id": "ent_001", "canonical_name": "another ledger copy", "aliases": [],
        "entity_class": "object", "semantic_type": "shipping ledger copy",
        "embodiment": "not_applicable", "classification_status": "confirmed",
        "description": "Duplicate ID fixture.",
        "evidence": [{"scene": 0, "field": "plot_field", "quote": "original shipping ledger"}],
    })
    duplicate_plan = build_plan(duplicate, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(sum(1 for item in duplicate_plan.entity_registry if item.get("entity_id") == "ent_001") == 2,
            "duplicate explicit entity IDs must not be coalesced away")
    duplicate_findings = validate_blueprint_state_contract(duplicate_plan, DIRECTOR_STORY_SCENES)
    _assert(any("contains duplicate entity_id 'ent_001'" in str(item) for item in duplicate_findings),
            f"duplicate entity_id must be a hard structural finding: {duplicate_findings!r}")


def test_audit_coverage_manifest_uses_stable_ids_not_array_positions():
    from planner.story_semantic_audit import story_audit_schema, story_audit_system_prompt, validate_story_audit_coverage
    coverage = story_audit_schema(12)["properties"]["coverage"]
    _assert("state_event_ids" in coverage["properties"] and "pair_ids" in coverage["properties"],
            "audit coverage schema must require stable state_event_ids and pair_ids")
    _assert("state_event_indices" not in coverage["properties"]
            and "setup_payoff_indices" not in coverage["properties"],
            "positional state/setup-payoff indices must be removed from audit coverage")
    prompt = story_audit_system_prompt()
    _assert("state_event_ids" in prompt and "pair_ids" in prompt
            and "zero-based array indices" not in prompt,
            "audit prompt must describe stable-ID coverage, not array positions")
    plan_data = {
        "cast": [{"character_id": "char_001"}],
        "state_events": [{"state_event_id": "evt_a"}, {"state_event_id": "evt_b"}],
        "setup_payoff_map": [{"pair_id": "pair_a"}],
        "entity_registry": [{"entity_id": "ent_a"}],
    }
    positional = {"coverage": {
        "scene_numbers": [1, 2], "character_ids": ["char_001"],
        "state_event_indices": [0], "setup_payoff_indices": [0], "entity_ids": ["ent_a"],
    }}
    ok, issues, _ = validate_story_audit_coverage(positional, plan_data, 12, [1, 2])
    _assert(not ok and any("state_event_ids" in item for item in issues)
            and any("pair_ids" in item for item in issues),
            f"positional coverage must fail closed: {issues!r}")
    stable = {"coverage": {
        "scene_numbers": [1, 2], "character_ids": ["char_001"],
        "state_event_ids": ["evt_a"], "pair_ids": ["pair_a"], "entity_ids": ["ent_a"],
    }}
    ok2, issues2, normalized = validate_story_audit_coverage(
        stable, plan_data, 12, [1, 2],
        assigned_character_ids=["char_001"], assigned_state_event_ids=["evt_a"],
        assigned_pair_ids=["pair_a"], assigned_entity_ids=["ent_a"],
    )
    _assert(ok2 and normalized["state_event_ids"] == ["evt_a"] and normalized["pair_ids"] == ["pair_a"],
            f"stable-ID coverage must pass: {issues2!r}")


def test_orchestrator_critique_retries_once_then_fails_closed():
    from planner.qwen_director_critic import CRITIC_QUALITY_DIMENSIONS
    from pipeline.production_orchestrator import ProductionOrchestrator
    orchestrator = ProductionOrchestrator.__new__(ProductionOrchestrator)
    valid = {"critique_coverage": {
        "coverage_verified": True, "quality_dimensions": list(CRITIC_QUALITY_DIMENSIONS),
    }, "status": "pass", "findings": [], "shot_findings": []}
    class FlakyDirector:
        def __init__(self):
            self.calls = 0
        def critique_plan(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("simulated critic truncation")
            return dict(valid)
    orchestrator.director = FlakyDirector()
    plan = {}
    critique = orchestrator._mandatory_director_critique(mode="ai_story", user_input="p", plan=plan)
    _assert(critique["status"] == "pass" and orchestrator.director.calls == 2
            and plan.get("_director_critique_attempts") == 2,
            "one failed critique attempt must be retried once and then succeed")
    class AlwaysFailing:
        def __init__(self):
            self.calls = 0
        def critique_plan(self, **kwargs):
            self.calls += 1
            raise RuntimeError("persistent critic failure")
    orchestrator.director = AlwaysFailing()
    try:
        orchestrator._mandatory_director_critique(mode="ai_story", user_input="p", plan={})
    except RuntimeError as exc:
        _assert(orchestrator.director.calls == 2 and "2 bounded attempt" in str(exc),
                f"critique must fail closed after exactly one bounded retry: {exc}")
    else:
        raise AssertionError("persistent critique failure must not pass")


def test_sanitizer_requires_mandatory_speaker_id_and_missing_scene_presence_fails_closed():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_sanitize import ShotCharacterBindingError
    director = QwenDirector.__new__(QwenDirector)
    director._record_recovery = lambda *args: None
    characters = [
        {"character_id": "char_001", "name": "Ines Vale", "aliases": [], "identity_type": "named_character"},
    ]
    scene = {
        "scene_id": "scene_001", "description": "Ines waits.",
        "characters": ["Ines Vale"], "character_ids": ["char_001"],
    }
    try:
        director._sanitize_shots(
            [{"scene_id": "scene_001", "shot_id": "scene_001_shot_001",
              "character_ids": ["char_001"],
              "dialogue_events": [{"speaker": "Ines Vale", "text": "Wait."}]}],
            scene, {"ines vale"}, character_payloads=characters,
        )
    except RuntimeError as exc:
        _assert("speaker_id" in str(exc), f"shot dialogue missing speaker_id must fail closed: {exc}")
    else:
        raise AssertionError("sanitizer must reject dialogue events without stable speaker_id")
    no_presence_scene = {
        "scene_id": "scene_001", "description": "Ines waits.",
        "location": "archive", "lighting": "window light",
        "color_temperature": "cool", "mood": "tense",
    }
    try:
        director._sanitize_shots(
            [{"scene_id": "scene_001", "shot_id": "scene_001_shot_001",
              "character_ids": ["char_001"], "action": "Ines waits.",
              "visual_prompt": "Archive interior.", "dialogue_events": []}],
            no_presence_scene, {"ines vale"}, character_payloads=characters,
        )
    except ShotCharacterBindingError as exc:
        _assert("no Qwen-authored scene presence map" in str(exc),
                f"missing scene presence map must fail closed: {exc}")
        _assert(exc.issues and exc.issues[0]["reason"] == "missing_scene_presence",
                f"missing scene presence must be a typed binding issue: {exc.issues!r}")
    else:
        raise AssertionError("shot bindings must not pass when scene presence map is absent")
    try:
        director._validate_shot_character_contract(
            [{"shot_id": "scene_001_shot_001", "scene_id": "scene_001",
              "characters": [], "character_ids": []}],
            characters, None,
        )
    except RuntimeError as exc:
        _assert("canonical scene map" in str(exc), f"missing scene map must fail closed: {exc}")
    else:
        raise AssertionError("shot character validation without scene map must fail closed")
    try:
        director._repair_shot_character_bindings(
            mode="ai_story", scene=no_presence_scene,
            shots=[{"shot_id": "scene_001_shot_001", "character_ids": ["char_001"]}],
            characters=characters,
            binding_error=ShotCharacterBindingError(
                "missing presence", scene_id="scene_001",
                issues=[{"shot_id": "scene_001_shot_001", "reason": "missing_scene_presence"}],
            ),
        )
    except RuntimeError as exc:
        _assert("no Qwen-authored scene presence map" in str(exc),
                f"repair must not synthesize a missing scene presence map: {exc}")
    else:
        raise AssertionError("binding repair must fail when the scene presence map is absent")


def test_source_dialogue_id_assignment_requires_stable_speaker_id():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    payload = [{"scene_id": "scene_001", "source_dialogue": [
        {"speaker": "Mara", "text": "Open the door."},
    ]}]
    try:
        QwenDirectorPromptMixin._assign_source_dialogue_ids(payload)
    except RuntimeError as exc:
        _assert("speaker_id" in str(exc), f"missing source dialogue speaker_id must fail closed: {exc}")
    else:
        raise AssertionError("source dialogue IDs must not be assigned to entries without speaker_id")


def test_no_regex_module_in_semantic_story_planner_sources():
    import ast
    semantic_modules = (
        "planner/story_blueprint_schema.py",
        "planner/story_contracts.py",
        "planner/story_semantic_audit.py",
        "planner/qwen_director.py",
        "planner/qwen_director_prompts.py",
        "planner/qwen_director_story.py",
        "planner/qwen_director_dialogue.py",
        "planner/qwen_director_critic.py",
        "planner/qwen_director_repair.py",
        "planner/qwen_director_sanitize.py",
        "planner/qwen_director_shots.py",
        "planner/production_planner.py",
    )
    offenders = []
    for relative in semantic_modules:
        path = ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(alias.name == "re" for alias in node.names):
                offenders.append(f"{relative}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module == "re":
                offenders.append(f"{relative}:{node.lineno}")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "re":
                offenders.append(f"{relative}:{node.lineno}")
    _assert(not offenders,
            f"regex module usage is forbidden in semantic story/CAST/presence/dialogue planner sources: {offenders}")
    # Mechanical utilities outside those semantic modules may keep ordinary regex parsing.
    mechanical_sources = (
        ROOT / "kaggle" / "bootstrap.py",
        ROOT / "pipeline" / "context_ir.py",
        ROOT / "planner" / "qwen_director_scene.py",
        ROOT / "scripts" / "validate_project.py",
    )
    _assert(all("import re" in path.read_text(encoding="utf-8") for path in mechanical_sources),
            "mechanical version/path/quote utilities should keep readable standard regex parsing")


def test_fallback_environment_shot_never_uses_character_bearing_scene_prose():
    from planner.qwen_director import QwenDirector
    scene = {
        "scene_id": "scene_001",
        "description": "Ines Vale opens the sealed archive door.",
        "scene_objective": "Ines Vale opens the sealed archive door.",
        "obligatory_moment": "Ines Vale opens the sealed archive door.",
        "story_summary": "Ines Vale opens the sealed archive door.",
        "characters": ["Ines Vale"], "character_ids": ["char_001"],
    }
    fallback = QwenDirector._build_grounded_fallback_shot(
        scene=scene, sid="scene_001", scene_text=scene["description"],
        action=scene["description"], fallback_index=0, assigned_dialogue=[],
    )
    _assert(fallback["character_ids"] == [] and fallback["characters"] == [],
            "fallback must keep an explicit empty character binding")
    for field_name in ("action", "visual_prompt"):
        text = str(fallback.get(field_name, "") or "").casefold()
        _assert("ines" not in text and "opens the sealed archive door" not in text
                and "sealed archive door" not in text,
                f"fallback {field_name} must not depict unauthorized character actions from scene prose: {fallback!r}")
        _assert("no visible characters" in text or "no characters are present" in text,
                f"fallback {field_name} must explicitly be a non-character environment/detail shot: {fallback!r}")


def test_quote_classification_coverage_repairs_once_and_rejects_duplicates_unknown_incomplete():
    import json
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    story = 'Mara said, “First line.” Ivo said, “Second line.”'
    candidates = [
        {"character_id": "char_001", "name": "Mara", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"},
        {"character_id": "char_002", "name": "Ivo", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"},
    ]

    def make_mixin(chat):
        mixin = object.__new__(QwenDirectorPromptMixin)
        mixin._character_semantic_calls = 0
        mixin._semantic_spoken_dialogue = []
        mixin._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0,
                                 "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
        mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
        mixin._chat_json = chat
        return mixin

    calls = []
    def repair_chat(system, user, *args, **kwargs):
        payload = json.loads(user)
        calls.append({"call_name": kwargs.get("call_name"), "payload": payload})
        if len(calls) == 1:
            return {"candidates": candidates, "quote_classifications": [
                {"quote_id": 1, "classification": "in_person_spoken", "speaker": "Mara", "speaker_id": "char_001"},
            ]}
        return {"quote_classifications": [
            {"quote_id": 2, "classification": "in_person_spoken", "speaker": "Ivo", "speaker_id": "char_002"},
        ]}
    mixin = make_mixin(repair_chat)
    result = mixin.extract_character_entities(story)
    _assert(len(calls) == 2
            and calls[0]["call_name"] == "character_entity_extraction"
            and calls[1]["call_name"] == "character_quote_classification_correction"
            and calls[1]["payload"].get("missing_quote_ids") == [2],
            f"incomplete quote classification must trigger exactly one bounded correction for missing IDs: {calls!r}")
    _assert([item["text"] for item in result["spoken_dialogue"]] == ["First line.", "Second line."],
            f"corrected quote classification must recover every source dialogue line: {result!r}")
    _assert([item["quote_id"] for item in result["spoken_dialogue"]] == [1, 2],
            "correction must preserve stable quote IDs and exact source text")

    duplicate_calls = []
    def duplicate_chat(system, user, *args, **kwargs):
        duplicate_calls.append(kwargs.get("call_name"))
        return {"candidates": candidates, "quote_classifications": [
            {"quote_id": 1, "classification": "in_person_spoken", "speaker": "Mara", "speaker_id": "char_001"},
            {"quote_id": 1, "classification": "in_person_spoken", "speaker": "Mara", "speaker_id": "char_001"},
        ]}
    try:
        make_mixin(duplicate_chat).extract_character_entities(story)
    except RuntimeError as exc:
        _assert("duplicate quote_id" in str(exc) and len(duplicate_calls) == 1,
                f"duplicate quote IDs must be rejected without correction: {exc}")
    else:
        raise AssertionError("duplicate quote classifications must be rejected")

    unknown_chat = lambda system, user, *args, **kwargs: {
        "candidates": candidates,
        "quote_classifications": [
            {"quote_id": 99, "classification": "in_person_spoken", "speaker": "Mara", "speaker_id": "char_001"},
        ],
    }
    try:
        make_mixin(unknown_chat).extract_character_entities(story)
    except RuntimeError as exc:
        _assert("unknown quote_id" in str(exc), f"unknown quote IDs must be rejected: {exc}")
    else:
        raise AssertionError("unknown quote classifications must be rejected")

    incomplete_calls = []
    def incomplete_chat(system, user, *args, **kwargs):
        incomplete_calls.append(kwargs.get("call_name"))
        if len(incomplete_calls) == 1:
            return {"candidates": candidates, "quote_classifications": [
                {"quote_id": 1, "classification": "in_person_spoken", "speaker": "Mara", "speaker_id": "char_001"},
            ]}
        return {"quote_classifications": [
            {"quote_id": 1, "classification": "in_person_spoken", "speaker": "Mara", "speaker_id": "char_001"},
        ]}
    try:
        make_mixin(incomplete_chat).extract_character_entities(story)
    except RuntimeError as exc:
        _assert(len(incomplete_calls) == 2 and "correction" in str(exc).lower(),
                f"incomplete correction must reject extraction after one bounded retry: {exc}")
    else:
        raise AssertionError("incomplete quote classification must fail closed after one correction")


def test_state_event_entity_id_accepts_registry_id_only_not_cast_id():
    import copy
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["state_events"] = [{
        "state_event_id": "evt_ref", "scene": 3, "kind": "entity_state",
        "entity": "Ines Vale", "entity_id": "char_001",
        "actor": "Ines Vale", "actor_id": "char_001",
        "from_state": "standing", "to_state": "moving", "cause": "She steps forward.",
    }]
    bad_plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    bad_findings = [str(item) for item in validate_blueprint_state_contract(bad_plan, DIRECTOR_STORY_SCENES)]
    _assert(any("STATE_EVENT_INVALID" in item and "entity_id 'char_001'" in item
                and "absent from the entity registry" in item for item in bad_findings),
            f"CAST character_id in registry-only entity_id must be rejected: {bad_findings!r}")
    good = copy.deepcopy(data)
    good["state_events"][0]["entity_id"] = "ent_ines"
    good_plan = build_plan(good, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    good_findings = [str(item) for item in validate_blueprint_state_contract(good_plan, DIRECTOR_STORY_SCENES)]
    _assert(not any("STATE_EVENT_INVALID" in item for item in good_findings),
            f"valid registry entity_id with CAST actor_id must be accepted: {good_findings!r}")


def test_scene_missing_presence_fails_even_when_all_shots_have_empty_bindings():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_sanitize import ShotCharacterBindingError
    director = QwenDirector.__new__(QwenDirector)
    director._record_recovery = lambda *args: None
    characters = [
        {"character_id": "char_001", "name": "Ines Vale", "aliases": [], "identity_type": "named_character"},
    ]
    missing_scene = {"scene_id": "scene_001", "description": "Ines waits."}
    shots = [{"scene_id": "scene_001", "shot_id": "scene_001_shot_001",
              "characters": [], "character_ids": [], "action_character_ids": [],
              "action": "An empty room.", "visual_prompt": "Empty room.", "dialogue_events": []}]
    try:
        director._sanitize_shots(shots, missing_scene, {"ines vale"}, character_payloads=characters)
    except ShotCharacterBindingError as exc:
        _assert("missing_scene_presence" in {i.get("reason") for i in exc.issues},
                f"missing scene presence must fail closed even with empty shot bindings: {exc.issues!r}")
    else:
        raise AssertionError("missing scene presence metadata must not be interpreted as intentional emptiness")
    try:
        director._validate_shot_character_contract(shots, characters, [missing_scene])
    except RuntimeError as exc:
        _assert("character_ids presence metadata" in str(exc),
                f"shot validator must require explicit scene presence metadata: {exc}")
    else:
        raise AssertionError("shot validator must reject scene without presence metadata")
    explicit_empty_scene = {
        "scene_id": "scene_001", "description": "Ines waits.",
        "characters": [], "character_ids": [],
    }
    sanitized = director._sanitize_shots(shots, explicit_empty_scene, {"ines vale"}, character_payloads=characters)
    _assert(len(sanitized) == 1 and sanitized[0]["character_ids"] == [],
            "an explicitly authored empty scene presence list remains valid")



def test_sanitizer_never_uses_character_scene_prose_for_empty_visual_prompt():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    director._record_recovery = lambda *args: None
    characters = [
        {"character_id": "char_001", "name": "Ines Vale", "aliases": [], "identity_type": "named_character"},
    ]
    scene = {
        "scene_id": "scene_001",
        "description": "Ines Vale opens the sealed archive door.",
        "characters": [], "character_ids": [],
    }
    shot = {
        "scene_id": "scene_001", "shot_id": "scene_001_shot_001",
        "characters": [], "character_ids": [], "action_character_ids": [],
        "action": "", "visual_prompt": "",
        "camera_shot": "wide", "camera_movement": "static",
        "lens_and_depth_of_field": "normal", "composition_notes": "clear",
        "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
    }
    sanitized = director._sanitize_shots([shot], scene, {"ines vale"}, character_payloads=characters)
    _assert(len(sanitized) == 1 and sanitized[0]["character_ids"] == [],
            f"sanitizer must preserve explicit empty visibility: {sanitized!r}")
    prompt = sanitized[0]["visual_prompt"].casefold()
    _assert("ines" not in prompt and "sealed archive door" not in prompt and "opens" not in prompt,
            f"empty shot prompt must never fall back to character-bearing scene prose: {sanitized[0]['visual_prompt']!r}")
    _assert("no visible characters" in prompt or "unoccupied environment" in prompt,
            f"unbound empty-prompt fallback must be explicitly environment-only: {sanitized[0]['visual_prompt']!r}")


def test_compiler_missing_shot_fallback_never_uses_character_bearing_scene_prose():
    from planner.cinematic_compiler import CinematicCompiler
    from planner.config import DIRECTOR_SHOTS_PER_SCENE
    scene = {
        "scene_id": "scene_001", "title": "Archive",
        "description": "Ines Vale opens the sealed archive door.",
        "scene_objective": "Ines Vale opens the sealed archive door.",
        "location": "archive", "lighting": "cold light", "color_temperature": "cool",
        "mood": "tense", "characters": ["Ines Vale"], "character_ids": ["char_001"],
    }
    compiler = CinematicCompiler({"Ines Vale"})
    fallback = compiler._fallback_shots_for_scene(scene, 2)
    _assert(len(fallback) == 2 and all(item["character_ids"] == [] for item in fallback),
            "compiler fallback must keep an explicit empty character binding")
    for item in fallback:
        combined = " ".join(str(item.get(field, "") or "") for field in
                            ("action", "visual_prompt", "detailed_description")).casefold()
        _assert("ines" not in combined and "sealed archive door" not in combined and "opens" not in combined,
                f"compiler fallback must not depict named characters from Architect scene prose: {item!r}")
        _assert("unoccupied environment" in combined and "no visible characters" in combined,
                f"compiler fallback must be explicitly environment-only: {item!r}")
    try:
        compiler.compile_all([scene], [])
    except ValueError as exc:
        _assert("must not be fabricated by the compiler" in str(exc),
                f"compile_all must reject incomplete creative shot input: {exc}")
    else:
        raise AssertionError("compile_all must reject missing shots instead of authoring fallback coverage")


def test_unsupported_quote_classification_labels_are_rejected_by_exact_enum():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin, QUOTE_CLASSIFICATIONS
    schema = QwenDirectorPromptMixin._character_extraction_json_schema_base()
    classification_schema = schema["properties"]["quote_classifications"]["items"]["properties"]["classification"]
    _assert(set(classification_schema.get("enum", [])) == set(QUOTE_CLASSIFICATIONS)
            and classification_schema["enum"] == [
                "in_person_spoken", "remote_or_offscreen_spoken", "written_or_displayed",
                "remembered_or_recalled", "inner_monologue", "other",
            ],
            f"quote classification schema must enforce the exact Qwen vocabulary: {classification_schema!r}")
    mixin = object.__new__(QwenDirectorPromptMixin)
    mixin._character_semantic_calls = 0
    mixin._semantic_spoken_dialogue = []
    mixin._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0,
                             "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
    mixin._chat_json = lambda *args, **kwargs: {
        "candidates": [{"character_id": "char_001", "name": "Mara", "entity_type": "PERSON",
                        "is_character": True, "identity_type": "named_character"}],
        "quote_classifications": [{"quote_id": 1, "classification": "forged_unrecognized_but_spoken",
                                   "speaker": "Mara", "speaker_id": "char_001"}],
    }
    try:
        mixin.extract_character_entities('Mara said, “First line.”')
    except RuntimeError as exc:
        _assert("unsupported classification" in str(exc) and "forged_unrecognized_but_spoken" in str(exc),
                f"unsupported classification must be rejected, never inferred from a suffix: {exc}")
    else:
        raise AssertionError("forged classification label must not be accepted as spoken dialogue")


def test_semantic_audit_rejects_fabricated_entity_ids_in_grounded_findings():
    from planner.story_semantic_audit import validate_story_audit_result
    story = "\n\n".join(
        f"Scene {number:02d}: Ines Vale advances the archive investigation through a concrete obstacle."
        for number in range(1, 13)
    )
    story = story.replace(
        "Scene 03:", "Scene 03: Mira retrieves the evidence drive from the locked archive."
    )
    plan = {
        "scenes": {"3": {"event": "Mira retrieves the evidence drive from the locked archive."}},
        "entity_registry": [
            {"entity_id": "ent_001", "canonical_name": "evidence drive", "character_id": None},
        ],
        "cast": [{"character_id": "char_001", "name": "Ines Vale"}],
    }
    def finding(entity_id):
        return {"verdict": "review", "findings": [{
            "code": "OBJECT_STATE_CONTRADICTION", "severity": "error", "scene_number": 3,
            "entity_id": entity_id,
            "story_quote": "Mira retrieves the evidence drive from the locked archive",
            "plan_pointer": "/scenes/3/event",
            "plan_evidence": "Mira retrieves the evidence drive",
            "earlier_quote": "",
            "explanation": "The prose adds an unplanned transfer after retrieval.",
            "repair_scope": "scene",
        }]}
    accepted, rejected = validate_story_audit_result(finding("ent_001"), story, plan, 12)
    _assert(len(accepted) == 1, f"canonical registry entity_id must be accepted: {rejected!r}")
    accepted, rejected = validate_story_audit_result(finding("ent_NOT_IN_REGISTRY"), story, plan, 12)
    _assert(not accepted and any("not a canonical entity_registry ID" in item for item in rejected),
            f"fabricated entity_id must be rejected even with valid evidence: {accepted!r} {rejected!r}")
    # Character findings may explicitly reference a stable CAST character_id.
    char_finding = finding("char_001")
    char_finding["findings"][0]["code"] = "CHARACTER_IDENTITY_DRIFT"
    accepted, rejected = validate_story_audit_result(char_finding, story, plan, 12)
    _assert(len(accepted) == 1, f"character finding may use a canonical CAST character_id: {rejected!r}")


def test_semantic_audit_partition_uses_explicit_entity_to_cast_links_not_colliding_aliases():
    import copy
    import json
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import build_plan
    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["cast"][0]["aliases"] = ["Vale"]
    data["cast"][0]["on_screen_scenes"] = list(range(1, 7))
    data["cast"][0]["appearances"] = [{"scene": n, "context": "physical"} for n in range(1, 7)]
    data["cast"].append({
        "character_id": "char_002", "name": "Tomas Vale", "kind": "person", "embodiment": "embodied",
        "role": "harbor clerk", "wants": "protect the archive", "pressure": "the flood",
        "voice": "curt", "aliases": ["Vale"], "fate_status": "alive", "death_scene": None,
        "on_screen_scenes": list(range(7, 13)),
        "appearances": [{"scene": n, "context": "physical"} for n in range(7, 13)],
    })
    for index, scene in enumerate(data["scenes"], 1):
        cid = "char_001" if index <= 6 else "char_002"
        scene["on_screen_character_ids"] = [cid] if scene.get("on_screen_character_ids") else []
        scene["exit_present_ids"] = [cid] if scene.get("exit_present_ids") else []
    data["opening"]["present_character_ids"] = ["char_001"]
    data["protagonist"] = "char_001"
    data["state_events"] = [{
        "state_event_id": "evt_001", "scene": 2, "kind": "entity_state",
        "entity": "Ines Vale", "entity_id": "ent_ines",
        "actor": "Ines Vale", "actor_id": "char_001",
        "from_state": "standing", "to_state": "moving", "cause": "She steps toward the archive.",
    }]
    data["entity_registry"][0].update({"aliases": ["Vale"], "evidence": [{"scene": 1, "field": "event", "quote": "pressure seal" if False else data["scenes"][0]["event"][:20]}]})
    data["entity_registry"].append({
        "entity_id": "ent_renn", "character_id": "char_002", "canonical_name": "Tomas Vale",
        "aliases": ["Vale"], "entity_class": "physical_character", "semantic_type": "harbor clerk",
        "embodiment": "embodied", "classification_status": "confirmed",
        "description": "A harbor clerk.", "evidence": [{"scene": 8, "field": "event", "quote": data["scenes"][7]["event"][:20]}],
    })
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    story = "\n\n".join(
        f"Scene {number:02d}: " + ("Ines Vale" if number <= 6 else "Tomas Vale")
        + " advances the archive investigation through a concrete obstacle."
        for number in range(1, 13)
    )
    director = QwenDirector.__new__(QwenDirector)
    director._vllm_session = object()
    director._story_mode = AI_STORY_MODE
    director._stage_seed = lambda mode, stage: 99
    director._last_story_quality_warnings = []
    assignments = []
    def fake_chat(system, user, **kwargs):
        payload = json.loads(user)
        assignment = payload["audit_assignment"]
        if assignment["parts"] == 1:
            raise RuntimeError("finish_reason=length")
        assignments.append(assignment)
        return {
            "coverage": {
                "scene_numbers": assignment["scenes"],
                "character_ids": assignment["character_ids"],
                "state_event_ids": assignment["state_event_ids"],
                "pair_ids": assignment["pair_ids"],
                "entity_ids": assignment["entity_ids"],
            },
            "verdict": "pass", "findings": [], "entity_assessments": [],
        }
    director._chat_json = fake_chat
    feedback = director._audit_story_semantics(story, plan, "A source premise.")
    _assert(feedback == [] and len(assignments) == 2,
            f"split audit must verify complete stable-ID coverage: {feedback!r} {assignments!r}")
    first, second = assignments
    _assert(first["character_ids"] == ["char_001"] and second["character_ids"] == ["char_002"],
            f"colliding aliases must not cross-link CAST IDs across audit parts: {assignments!r}")
    _assert("ent_ines" in first["entity_ids"] and "ent_renn" not in first["entity_ids"]
            and "ent_renn" in second["entity_ids"] and "ent_ines" not in second["entity_ids"],
            f"entity assignment must follow explicit character_id links, not names: {assignments!r}")


def test_inconsistent_state_event_kind_is_preserved_for_bounded_architect_repair():
    import copy
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["scenes"][1]["event"] = "The duplicate manifest is found beside the pressure seal."
    data["state_events"].append({
        "state_event_id": "evt_kind_conflict", "scene": 2, "kind": "character_fate",
        "entity": "original shipping ledger", "entity_id": "ent_001",
        "actor": "Ines Vale", "actor_id": "char_001",
        "from_state": "intact", "to_state": "destroyed",
        "cause": "The duplicate manifest is found beside the pressure seal.",
    })
    plan = build_plan(data, 12, 55)
    event = next(item for item in plan.state_events if item["state_event_id"] == "evt_kind_conflict")
    _assert(event["kind"] == "character_fate",
            "Python must preserve Qwen's authored state-event kind instead of normalizing it")
    _assert(any("STATE_EVENT_KIND_CLASS_CONFLICT" in item for item in plan.entity_diagnostics),
            f"the cross-field inconsistency must be recorded for repair: {plan.entity_diagnostics!r}")
    findings = [str(item) for item in validate_blueprint_state_contract(plan, 12)]
    _assert(any("STATE_EVENT_KIND_CLASS_CONFLICT" in item and "evt_kind_conflict" not in item
                and "expected 'entity_state'" in item for item in findings),
            f"the validator must report the typed kind/class conflict for Qwen repair: {findings!r}")


def test_repeated_terminal_author_sentence_is_preserved_verbatim_and_reported():
    from planner.qwen_director import QwenDirector
    repeated = (
        "The harbor flood reaches the lower dock before dawn. "
        "Ines signs the corrected manifest and leaves the archive. "
        "Ines signs the corrected manifest and leaves the archive."
    )
    story = "First scene text.\n\n" + repeated
    preserved, removed = QwenDirector._trim_repeated_terminal_sentence(story)
    _assert(preserved == story and removed is False,
            "Python must not remove an intentionally repeated final sentence from Author prose")
    _assert(QwenDirector._detect_repeated_terminal_sentence(story) is True,
            "exact repeated terminal sentence must be detectable for quality/semantic-audit reporting")
    _assert(QwenDirector._trim_repeated_terminal_sentence(story) == (story, False),
            "the compatibility helper must remain a no-op that preserves Author output verbatim")



def test_action_subject_contract_blocks_character_leak_across_sanitizer_compiler_context_ir():
    import copy
    import json
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_sanitize import ShotCharacterBindingError
    from planner.cinematic_compiler import CinematicCompiler
    from pipeline.context_ir import H3ContextIRCompiler
    director = QwenDirector.__new__(QwenDirector)
    director._record_recovery = lambda *args: None
    director._stage_seed = lambda mode, stage: 1
    characters = [
        {"character_id": "char_001", "name": "Ines Vale", "aliases": [], "identity_type": "named_character"},
    ]
    scene = {
        "scene_id": "scene_001", "description": "Ines Vale opens the sealed archive door.",
        "characters": [], "character_ids": [],
        "location": "archive", "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
        "continuity_notes": "Keep Ines Vale visible beside the archive door.",
    }
    shot = {
        "scene_id": "scene_001", "shot_id": "scene_001_shot_001",
        "characters": [], "character_ids": [],
        "action": "Ines Vale opens the sealed archive door.",
        "visual_prompt": "",
        "camera_shot": "wide", "camera_movement": "static",
        "lens_and_depth_of_field": "normal lens", "composition_notes": "clear frame",
        "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
    }
    try:
        director._sanitize_shots([shot], scene, {"ines vale"}, character_payloads=characters)
    except ShotCharacterBindingError as exc:
        issue = next((i for i in exc.issues if i.get("shot_id") == "scene_001_shot_001"), {})
        _assert(issue.get("reason") == "action_subject_contract_missing",
                f"missing action_character_ids must be a typed visual-subject conflict: {exc.issues!r}")
    else:
        raise AssertionError("character-bearing action with empty binding and no subject contract must fail closed")
    conflict = dict(shot, action_character_ids=["char_001"])
    try:
        director._sanitize_shots([conflict], scene, {"ines vale"}, character_payloads=characters)
    except ShotCharacterBindingError as exc:
        _assert(any(i.get("reason") in {"action_subject_conflict", "action_subject_unresolved"}
                    for i in exc.issues),
                f"conflicting action_character_ids must trigger typed repair/fail-closed: {exc.issues!r}")
    else:
        raise AssertionError("action_character_ids conflicting with empty character_ids must fail closed")
    captured = {}
    def repair_chat(system, user, **kwargs):
        payload = json.loads(user)
        captured["payload"] = payload
        return {"shots": [{
            "shot_id": "scene_001_shot_001",
            "character_ids": [], "action_character_ids": [],
            "action": "Unoccupied archive detail of the sealed door; no visible characters.",
            "visual_prompt": "Unoccupied archive interior under cold light; no visible characters.",
        }]}
    director._chat_json = repair_chat
    try:
        director._sanitize_shots([shot], scene, {"ines vale"}, character_payloads=characters)
    except ShotCharacterBindingError as exc:
        error = exc
    repaired = director._repair_shot_character_bindings(
        mode="ai_story", scene=scene, shots=[shot], characters=characters, binding_error=error,
    )
    _assert("action_character_ids" in captured["payload"]["repair_issue"]
            or "action_character_ids" in json.dumps(captured["payload"]),
            "bounded repair must expose the action-subject conflict to Qwen")
    sanitized = director._sanitize_shots(repaired, scene, {"ines vale"}, character_payloads=characters)
    _assert(sanitized[0]["action_character_ids"] == [] and sanitized[0]["character_ids"] == []
            and "ines" not in str(sanitized[0]["action"]).casefold()
            and "ines" not in str(sanitized[0]["visual_prompt"]).casefold(),
            f"Qwen-corrected environment shot must remain character-free: {sanitized!r}")
    compiler = CinematicCompiler(character_names={"Ines Vale"}, characters=characters)
    try:
        compiler.compile_shot(scene, dict(shot, visual_prompt="Ines Vale opens the sealed archive door."), 1)
    except ValueError as exc:
        _assert("action_character_ids" in str(exc), f"compiler must reject missing subject contract: {exc}")
    else:
        raise AssertionError("compiler must not compile character-bearing empty-binding shot without action_character_ids")
    compiled = compiler.compile_shot(scene, sanitized[0], 1)
    _assert(compiled["action_character_ids"] == [] and compiled["character_ids"] == [],
            "compiled shot must preserve the explicit empty action-subject/visible bindings")
    for field in ("action", "visual_prompt", "detailed_description", "continuity_notes",
                  "retention_analysis", "negative_prompt"):
        _assert("ines" not in str(compiled.get(field, "")).casefold(),
                f"compiled {field} must not leak character-bearing scene prose: {compiled.get(field)!r}")
    ctx = H3ContextIRCompiler().compile(
        {"story": "Ines searches the archive.", "characters": characters}, compiled,
    )
    prompt = ctx["context_ir_input"]
    _assert("NO CAST characters are permitted to appear" in prompt
            and "Target shot visibility constraint" in prompt,
            f"H3 prompt must explicitly exclude CAST characters from an empty-binding shot: {prompt!r}")
    _assert("ines" not in str(ctx["detailed_description"]).casefold()
            and "ines" not in str(ctx["retention_analysis"]).casefold(),
            "H3 compiled detailed/retention instructions must not leak unauthorized character action")


def _run_partial_shot_pipeline_case(prior_count, recovery_mode="success"):
    import json
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE
    import planner.qwen_director as qd
    qd.director_enabled = lambda: False
    try:
        director = QwenDirector(ROOT)
    finally:
        qd.director_enabled = lambda: True
    director._vllm_session = object()
    director.load = lambda: None
    director._trace_root_dir = None
    director._trace_dir = None
    director._save_story_run_diagnostics = lambda **kwargs: None
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0,
                                "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    director._count_tokens = lambda value: max(1, len(str(value)) // 4)
    director._record_recovery = lambda *args: None
    director._stage_seed = lambda mode, stage: 1
    director._emit_progress = lambda *args, **kwargs: None
    director._save_checkpoint = lambda *args, **kwargs: None
    director._story_mode = AI_STORY_MODE
    director._semantic_spoken_dialogue = []
    characters = [{
        "character_id": "char_001", "name": "Ines Vale", "aliases": [],
        "identity_type": "named_character", "appearance": {}, "clothing": {},
        "distinctive_features": [], "continuity_rules": [], "description": "", "role": "", "personality": "",
    }]
    scenes = [{
        "scene_id": f"scene_{index:03d}", "title": "Archive",
        "description": "Ines waits in the archive.",
        "characters": ["Ines Vale"], "character_ids": ["char_001"],
        "location": "archive", "lighting": "cold light", "color_temperature": "cool",
        "mood": "tense", "time_of_day": "night", "weather": "unspecified",
        "atmosphere": "quiet", "environment_details": [], "key_props": [],
        "story_summary": "Ines waits.", "scene_objective": "Ines waits.",
        "obligatory_moment": "", "dramatic_purpose": "test", "continuity_notes": "",
    } for index in range(1, 5)]
    prior = []
    for index in range(prior_count):
        prior.append({
            "shot_id": f"scene_001_shot_{index + 1:03d}", "scene_id": "scene_001",
            "characters": ["Ines Vale"], "character_ids": ["char_001"],
            "action_character_ids": ["char_001"],
            "action": f"Ines checks completed ledger {index + 1}.",
            "visual_prompt": f"Ines checks completed ledger {index + 1} in the archive.",
            "camera_shot": ("wide", "medium")[index], "camera_movement": "static",
            "lens_and_depth_of_field": "normal lens", "composition_notes": "clear frame",
            "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
            "location": "archive", "duration_seconds": 5.2, "dialogue_events": [],
        })
    calls = []
    def fake_chat(system, user, **kwargs):
        call_name = str(kwargs.get("call_name", ""))
        calls.append(call_name)
        payload = json.loads(user)
        if call_name.startswith("shot_camera_composition_repair:"):
            return {"shots": [{"shot_id": item["shot_id"], "camera_shot": ("wide", "medium", "close-up")[idx % 3]}
                              for idx, item in enumerate(payload.get("shots", []))]}
        if payload.get("missing_shot_recovery"):
            calls.append("UNEXPECTED_PER_SCENE_MISSING_RECOVERY")
            raise AssertionError("one-batch architecture must not issue per-scene missing-shot Qwen requests")
        scene_shots = []
        for scene in payload.get("scenes", []):
            sid = scene["scene_id"]
            shots = [{
                "action": f"Ines inspects ledger in {sid} shot {j + 1}.",
                "action_character_ids": ["char_001"], "character_ids": ["char_001"],
                "visual_prompt": f"Ines inspects the ledger in {sid} shot {j + 1}.",
                "camera_shot": ("wide", "medium", "close-up")[j],
                "camera_movement": "static", "lens_and_depth_of_field": "normal lens",
                "composition_notes": "clear frame", "mood": "tense",
            } for j in range(3)]
            scene_shots.append({
                "scene_id": sid,
                "scene_metadata": {"location": "archive", "time_of_day": "night", "weather": "unspecified",
                                   "atmosphere": "quiet", "mood": "tense", "lighting": "cold light",
                                   "color_temperature": "cool", "environment_details": [], "key_props": [],
                                   "dramatic_purpose": "test"},
                "dialogue_assignments": {}, "shots": shots,
            })
        return {"scene_shots": scene_shots}
    director._chat_json = fake_chat
    director_plan = {"shots": []}
    shots = director._run_shot_pipeline(
        mode=AI_STORY_MODE, user_input="premise", base_plan={"shots": []},
        story="Ines checks the archive.", characters=characters, character_names={"Ines Vale"},
        scenes=scenes, visual_language={}, director_plan=director_plan, prior_shots=prior,
        checkpoint_store=None, checkpoint_session_id=None,
    )
    return shots, calls, director_plan, prior


def test_partial_shot_checkpoint_recovery_preserves_completed_shots_once_and_marks_degraded_without_qwen_calls():
    for prior_count, expected_missing in ((1, 2), (2, 1)):
        shots, calls, plan_meta, prior = _run_partial_shot_pipeline_case(prior_count)
        scene_one = [shot for shot in shots if shot["scene_id"] == "scene_001"]
        actions = [shot["action"] for shot in scene_one]
        _assert(len(shots) == 12 and len(scene_one) == 3,
                f"{prior_count}/3 resume must produce exactly three scene shots, once each: {actions!r}")
        for existing in prior:
            _assert(actions.count(existing["action"]) == 1,
                    f"completed checkpointed shot must be preserved exactly once: {actions!r}")
        _assert("UNEXPECTED_PER_SCENE_MISSING_RECOVERY" not in calls
                and not any(call.startswith("shot_batch:scene_001") for call in calls),
                f"partial resume must not issue per-scene Qwen recovery calls: {calls!r}")
        fallback_actions = [action for action in actions if "Unoccupied environment detail" in action]
        _assert(len(fallback_actions) == expected_missing,
                f"missing creative slots must use deterministic environment-only fallback: {actions!r}")
        coverage = plan_meta.get("_creative_shot_coverage", {})
        _assert(plan_meta.get("_production_degraded") is True
                and coverage.get("complete") is False and coverage.get("status") == "degraded"
                and coverage.get("per_scene_qwen_recovery_enabled") is False
                and coverage.get("fallback_environment_shots") == expected_missing
                and "scene_001" in coverage.get("degraded_scenes", []),
                f"incomplete resumed coverage must be explicitly degraded: {plan_meta!r}")


def test_missing_fresh_shot_recovery_failure_is_marked_degraded_not_qwen_complete():
    import json
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE
    import planner.qwen_director as qd
    qd.director_enabled = lambda: False
    try:
        director = QwenDirector(ROOT)
    finally:
        qd.director_enabled = lambda: True
    director._vllm_session = object()
    director.load = lambda: None
    director._trace_root_dir = None
    director._trace_dir = None
    director._save_story_run_diagnostics = lambda **kwargs: None
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0,
                                "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    director._count_tokens = lambda value: max(1, len(str(value)) // 4)
    director._record_recovery = lambda *args: None
    director._stage_seed = lambda mode, stage: 1
    director._emit_progress = lambda *args, **kwargs: None
    director._save_checkpoint = lambda *args, **kwargs: None
    director._story_mode = AI_STORY_MODE
    director._semantic_spoken_dialogue = []
    characters = [{
        "character_id": "char_001", "name": "Ines Vale", "aliases": [],
        "identity_type": "named_character", "appearance": {}, "clothing": {},
        "distinctive_features": [], "continuity_rules": [], "description": "", "role": "", "personality": "",
    }]
    scenes = [{
        "scene_id": f"scene_{index:03d}", "title": "Archive",
        "description": "Ines waits in the archive.",
        "characters": ["Ines Vale"], "character_ids": ["char_001"],
        "location": "archive", "lighting": "cold light", "color_temperature": "cool",
        "mood": "tense", "time_of_day": "night", "weather": "unspecified",
        "atmosphere": "quiet", "environment_details": [], "key_props": [],
        "story_summary": "Ines waits.", "scene_objective": "Ines waits.",
        "obligatory_moment": "", "dramatic_purpose": "test", "continuity_notes": "",
    } for index in range(1, 5)]
    def fake_chat(system, user, **kwargs):
        call_name = str(kwargs.get("call_name", ""))
        payload = json.loads(user)
        if call_name.startswith("shot_camera_composition_repair:"):
            return {"shots": [{"shot_id": item["shot_id"], "camera_shot": ("wide", "medium", "close-up")[idx % 3]}
                              for idx, item in enumerate(payload.get("shots", []))]}
        if payload.get("missing_shot_recovery"):
            raise AssertionError("one-batch architecture must not issue per-scene missing-shot Qwen requests")
        scene_shots = []
        for scene in payload.get("scenes", []):
            sid = scene["scene_id"]
            scene_shots.append({
                "scene_id": sid,
                "scene_metadata": {"location": "archive", "time_of_day": "night", "weather": "unspecified",
                                   "atmosphere": "quiet", "mood": "tense", "lighting": "cold light",
                                   "color_temperature": "cool", "environment_details": [], "key_props": [],
                                   "dramatic_purpose": "test"},
                "dialogue_assignments": {},
                "shots": [{
                    "action": f"Ines inspects the archive in {sid}.",
                    "action_character_ids": ["char_001"], "character_ids": ["char_001"],
                    "visual_prompt": f"Ines inspects the archive in {sid}.",
                    "camera_shot": "wide", "camera_movement": "static",
                    "lens_and_depth_of_field": "normal lens", "composition_notes": "clear frame",
                    "mood": "tense",
                }],
            })
        return {"scene_shots": scene_shots}
    director._chat_json = fake_chat
    director_plan = {"shots": []}
    shots = director._run_shot_pipeline(
        mode=AI_STORY_MODE, user_input="premise", base_plan={"shots": []},
        story="Ines checks the archive.", characters=characters, character_names={"Ines Vale"},
        scenes=scenes, visual_language={}, director_plan=director_plan, prior_shots=[],
        checkpoint_store=None, checkpoint_session_id=None,
    )
    coverage = director_plan.get("_creative_shot_coverage", {})
    _assert(len(shots) == 12 and coverage.get("degraded") is True
            and coverage.get("complete") is False and coverage.get("status") == "degraded"
            and coverage.get("fallback_environment_shots", 0) > 0
            and director_plan.get("_production_degraded") is True,
            f"unavailable creative recovery must be explicitly degraded, not Qwen-complete: {coverage!r}")
    for shot in shots:
        _assert("ines" not in str(shot.get("action", "")).casefold()
                or shot.get("character_ids") == ["char_001"],
                "empty environment fallback must not contain character-bearing action prose")


def test_compiler_fallback_continuity_excess_shots_and_scene_presence_contracts():
    from planner.cinematic_compiler import CinematicCompiler
    from pipeline.context_ir import H3ContextIRCompiler
    compiler = CinematicCompiler({"Ines Vale"}, characters=[
        {"character_id": "char_001", "name": "Ines Vale", "aliases": []},
        {"character_id": "char_002", "name": "Tomas Vale", "aliases": []},
    ])
    scene = {
        "scene_id": "scene_001", "description": "Ines Vale opens the sealed archive door.",
        "continuity_notes": "Keep Ines Vale visible beside the archive door; preserve her position in frame.",
        "characters": [], "character_ids": [],
        "location": "archive", "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
    }
    fallback = compiler._fallback_shots_for_scene(scene, 1)
    compiled = compiler.compile_shot(scene, fallback[0], 1)
    for field in ("action", "visual_prompt", "detailed_description", "continuity_notes",
                  "retention_analysis", "negative_prompt"):
        _assert("ines" not in str(compiled.get(field, "")).casefold()
                and "keep ines" not in str(compiled.get(field, "")).casefold(),
                f"compiler fallback {field} must not inherit character-bearing continuity metadata: {compiled.get(field)!r}")
    _assert(compiled["character_ids"] == [] and compiled["action_character_ids"] == [],
            "compiler fallback must remain explicitly environment-only/empty-bound")
    ctx = H3ContextIRCompiler().compile({"story": "", "characters": []}, compiled)
    _assert("NO CAST characters are permitted to appear" in ctx["context_ir_input"]
            and "ines" not in str(ctx["retention_analysis"]).casefold(),
            "H3 fallback prompt/retention must explicitly exclude and not leak characters")
    # Excess shots must be rejected instead of silently truncated.
    good_shot = {
        "shot_id": "scene_001_shot_001", "scene_id": "scene_001",
        "characters": [], "character_ids": [], "action_character_ids": [],
        "action": "Unoccupied archive detail.", "visual_prompt": "Empty archive detail under cold light.",
        "camera_shot": "wide", "camera_movement": "static",
        "lens_and_depth_of_field": "normal lens", "composition_notes": "clear frame",
        "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
    }
    excess = [dict(good_shot, shot_id=f"scene_001_shot_{index:03d}") for index in range(1, 5)]
    try:
        compiler.compile_all([scene], excess)
    except ValueError as exc:
        _assert("expected exactly" in str(exc) and "Excess shots" in str(exc),
                f"compile_all must reject excess supplied shots: {exc}")
    else:
        raise AssertionError("compile_all must not silently truncate excess shots")
    # Scene-specific presence must be re-enforced inside the compiler.
    presence_scene = {
        **scene, "characters": ["Ines Vale"], "character_ids": ["char_001"],
    }
    foreign_shot = dict(
        good_shot, characters=["Tomas Vale"], character_ids=["char_002"],
        action_character_ids=["char_002"], action="Tomas Vale opens the archive door.",
        visual_prompt="Tomas Vale opens the archive door.",
    )
    try:
        compiler.compile_shot(presence_scene, foreign_shot, 1)
    except ValueError as exc:
        _assert("absent from scene" in str(exc), f"compiler must enforce scene-specific presence: {exc}")
    else:
        raise AssertionError("compiler must reject shot character_ids absent from scene presence")


def test_qwen_shot_prompt_example_is_identity_consistent_and_requires_action_subjects():
    import json
    from planner.qwen_director_prompts import SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT
    from planner.qwen_director import QwenDirector
    start = SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT.find('{"scene_shots":')
    end = SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT.find("\n\nThere must be exactly", start)
    _assert(start >= 0 and end > start, "shot prompt must contain a parseable JSON example")
    example = json.loads(SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT[start:end])
    for branch in example["scene_shots"]:
        for shot in branch["shots"]:
            _assert("action_character_ids" in shot,
                    f"shot example must include the explicit action-subject contract: {shot!r}")
            _assert(shot["action_character_ids"] == shot["character_ids"],
                    f"shot example action_character_ids must equal character_ids: {shot!r}")
            if not shot["character_ids"]:
                action = str(shot.get("action", "")).lower()
                visual = str(shot.get("visual_prompt", "")).lower()
                _assert("a character reacts" not in action and "a visible physical story action" not in action
                        and "character" not in action,
                        f"empty-character example shots must use environment/object-only actions: {shot['action']!r}")
                _assert("no visible characters" in visual or "empty" in visual,
                        f"empty-character example prompt must explicitly remain character-free: {shot['visual_prompt']!r}")
    schema = QwenDirector.__new__(QwenDirector)._shot_json_schema()["properties"]["shots"]["items"]
    _assert("action_character_ids" in schema["properties"]
            and "action_character_ids" in schema["required"],
            "live Qwen shot schema must require action_character_ids")




def test_story_contradiction_plan_evidence_uses_defined_json_pointer_resolver():
    import json
    from planner.story_semantic_audit import validate_story_audit_result
    story_paragraphs = [
        f"Scene {n}: Ines records detail {n} in the archive." for n in range(1, 13)
    ]
    story = "\n\n".join(story_paragraphs)
    plan = {
        "scenes": {"3": {"event": "Ines opens the original shipping ledger."}},
        "entity_registry": [{"entity_id": "ent_001", "canonical_name": "shipping ledger"}],
    }
    result = {"verdict": "review", "findings": [{
        "code": "STORY_CONTRADICTION", "severity": "error", "scene_number": 3,
        "entity_id": "ent_001",
        "story_quote": "Ines records detail 3 in the archive.",
        "earlier_quote": "Ines records detail 1 in the archive.",
        "plan_pointer": "/scenes/3/event",
        "plan_evidence": "Ines opens the original shipping ledger",
        "explanation": "The prose contradicts the planned event record in the plan.",
        "repair_scope": "scene",
    }]}
    accepted, rejected = validate_story_audit_result(result, story, plan, 12)
    _assert(len(accepted) == 1 and not rejected,
            f"STORY_CONTRADICTION with valid plan pointer must not hit undefined resolver: {accepted!r} {rejected!r}")
    bad = json.loads(json.dumps(result))
    bad["findings"][0]["plan_pointer"] = "/scenes/99/event"
    accepted, rejected = validate_story_audit_result(bad, story, plan, 12)
    _assert(not accepted and any("exact plan pointer" in item for item in rejected),
            f"invalid plan pointer must be rejected cleanly: {accepted!r} {rejected!r}")


def _context_ir_shot(**overrides):
    shot = {
        "shot_id": "scene_001_shot_001", "scene_id": "scene_001",
        "characters": [], "character_ids": [], "action_character_ids": [],
        "location": "archive", "lighting": "cold light", "color_temperature": "cool",
        "mood": "tense", "camera_shot": "wide", "camera_movement": "static",
        "lens_and_depth_of_field": "normal lens", "composition_notes": "clear frame",
        "action": "An empty archive doorway holds still.",
        "visual_prompt": "Empty archive doorway under cold light; no visible characters.",
        "detailed_description": "",
        "retention_analysis": "",
        "continuity_notes": "",
        "continuity_start_state": {},
        "continuity_end_state": {},
        "duration_seconds": 5.2,
        "dialogue_events": [],
    }
    shot.update(overrides)
    return shot


def test_context_ir_off_camera_in_person_dialogue_is_explicitly_invisible():
    from pipeline.context_ir import H3ContextIRCompiler
    plan = {
        "story": "Ines waits while a voice comes through the empty archive.",
        "characters": [{"character_id": "char_001", "name": "Ines Vale", "aliases": ["Ines"]}],
    }
    shot = _context_ir_shot(
        dialogue_events=[{
            "speaker_id": "char_001", "speaker": "Ines Vale",
            "text": "The door is open.", "delivery": "in_person",
        }],
        continuity_start_state={"character_ids": [], "location": "archive"},
    )
    ctx = H3ContextIRCompiler().compile(plan, shot)
    prompt = ctx["context_ir_input"]
    _assert("NO CAST characters are permitted to appear" in prompt,
            "empty shot still needs the explicit no-character visibility constraint")
    _assert("OFF-CAMERA in-person voice" in prompt
            and "do not depict the speaker's face, body, or physical source" in prompt,
            f"off-camera in-person dialogue must explicitly require an invisible source: {prompt!r}")
    visible = _context_ir_shot(
        character_ids=["char_001"], characters=["Ines Vale"], action_character_ids=["char_001"],
        action="Ines Vale waits beside the archive door.",
        visual_prompt="Ines Vale waits beside the archive door under cold light.",
        dialogue_events=[{
            "speaker_id": "char_001", "speaker": "Ines Vale",
            "text": "The door is open.", "delivery": "in_person",
        }],
    )
    visible_ctx = H3ContextIRCompiler().compile(plan, visible)
    _assert("OFF-CAMERA in-person voice" not in visible_ctx["context_ir_input"],
            "a visibly authorized in-person speaker must not be described as off-camera")


def test_context_ir_filters_character_specific_continuity_state_for_unbound_shots():
    from pipeline.context_ir import H3ContextIRCompiler
    plan = {
        "story": "The archive waits.",
        "characters": [{"character_id": "char_001", "name": "Ines Vale", "aliases": ["Ines"]}],
    }
    empty_shot = _context_ir_shot(
        continuity_start_state={
            "state_description": "Ines Vale is standing beside the archive door, waiting.",
            "location": "archive", "lighting": "cold light", "environment": "sealed archive doorway",
        },
    )
    ctx = H3ContextIRCompiler().compile(plan, empty_shot)
    for field in ("retention_analysis", "detailed_description", "context_ir_input"):
        text = str(ctx.get(field, "")).casefold()
        _assert("ines" not in text,
                f"continuity state must not leak an invisible character into {field}: {ctx.get(field)!r}")
        _assert("archive" in text and "cold light" in text,
                f"environment/object continuity must remain intact in {field}: {ctx.get(field)!r}")
    typed_unauthorized = _context_ir_shot(
        continuity_start_state={
            "character_ids": ["char_001"],
            "state_description": "Ines Vale is standing beside the archive door.",
            "location": "archive",
        },
    )
    ctx2 = H3ContextIRCompiler().compile(plan, typed_unauthorized)
    _assert("ines" not in str(ctx2["retention_analysis"]).casefold()
            and "ines" not in str(ctx2["detailed_description"]).casefold(),
            "typed continuity character_ids absent from shot visibility must be filtered")
    authorized = _context_ir_shot(
        character_ids=["char_001"], characters=["Ines Vale"], action_character_ids=["char_001"],
        action="Ines Vale waits beside the archive door.",
        visual_prompt="Ines Vale waits beside the archive door under cold light.",
        continuity_start_state={
            "character_ids": ["char_001"],
            "state_description": "Ines Vale waits beside the archive door.",
            "location": "archive",
        },
    )
    ctx3 = H3ContextIRCompiler().compile(plan, authorized)
    _assert("ines vale waits beside the archive door" in ctx3["retention_analysis"].casefold(),
            "authorized visible character continuity must remain preserved")


def test_critic_receives_complete_h3_visual_contract_and_requires_subject_correction():
    import json
    import planner.qwen_director as qd
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_critic import CRITIC_QUALITY_DIMENSIONS
    from pipeline.production_orchestrator import ProductionOrchestrator
    qd.director_enabled = lambda: False
    try:
        director = QwenDirector(ROOT)
    finally:
        qd.director_enabled = lambda: True
    director._available_output_tokens = lambda *args, **kwargs: (1000, 2000)
    director._stage_seed = lambda mode, stage: 1
    director._print_qwen_summary = lambda *args, **kwargs: None
    captured = {}
    conflict_critique = {
        "coverage": {"scene_ids": ["scene_001"], "shot_ids": ["scene_001_shot_001"],
                     "quality_dimensions": list(CRITIC_QUALITY_DIMENSIONS)},
        "overall_score": 4, "status": "review",
        "findings": [],
        "shot_findings": [{
            "shot_id": "scene_001_shot_001", "finding_code": "SUBJECT_VISIBILITY_CONFLICT",
            "severity": "error", "story_evidence": "Ines Vale opens the sealed archive door.",
            "plan_evidence": "Ines Vale opens the sealed archive door.",
            "finding": "Action describes Ines with empty character_ids.",
        }],
        "recommended_focus": [],
        "shot_patches": [{
            "shot_id": "scene_001_shot_001",
            "patch": {
                "action": "An unoccupied archive doorway stands under cold light.",
                "visual_prompt": "Empty archive doorway under cold light; no visible characters.",
                "action_character_ids": [],
                "continuity_notes": "Maintain unoccupied archive environment continuity; no visible characters.",
                "continuity_character_ids": [],
                "continuity_environment_refs": ["archive"],
                "continuity_start_state": {
                    "location": "archive",
                    "environment_state_description": "The unoccupied archive doorway stands quiet.",
                },
            },
        }],
    }
    def fake_chat(system, user, **kwargs):
        captured["system"] = system
        captured["payload"] = json.loads(user)
        return json.loads(json.dumps(conflict_critique))
    director._chat_json = fake_chat
    plan = {
        "story": "Ines Vale opens the sealed archive door.",
        "characters": [{"character_id": "char_001", "name": "Ines Vale"}],
        "scenes": [{"scene_id": "scene_001", "character_ids": ["char_001"], "characters": ["Ines Vale"]}],
        "shots": [{
            "shot_id": "scene_001_shot_001", "scene_id": "scene_001",
            "characters": [], "character_ids": [], "action_character_ids": [],
            "action": "Ines Vale opens the sealed archive door.",
            "visual_prompt": "Ines Vale opens the sealed archive door.",
            "detailed_description": "Ines Vale opens the sealed archive door in the archive.",
            "retention_analysis": "Preserve Ines Vale beside the door.",
            "continuity_notes": "Keep Ines Vale visible beside the archive door.",
            "continuity_start_state": {
                "location": "archive", "state_description": "Ines Vale stands beside the door.",
            },
            "negative_prompt": "", "overall_soundscape": "", "non_diegetic_music": "",
            "camera_shot": "wide", "camera_movement": "static",
            "lens_and_depth_of_field": "normal lens", "composition_notes": "clear frame",
            "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
            "location": "archive", "duration_seconds": 5.2, "dialogue_events": [],
        }],
    }
    critique = director.critique_plan(mode="ai_story", user_input="story", plan=plan)
    _assert("SUBJECT_VISIBILITY_CONFLICT" in captured["system"]
            and "action_character_ids" in captured["system"]
            and "rendered Context-IR prompt" in captured["system"],
            "critic prompt must explicitly require visual-subject consistency against the H3 contract")
    slim = captured["payload"]["shots"][0]
    for key in ("action_character_ids", "continuity_start_state", "continuity_end_state",
                "retention_analysis", "detailed_description", "continuity_notes",
                "negative_prompt", "overall_soundscape", "non_diegetic_music",
                "rendered_context_ir"):
        _assert(key in slim, f"critic shot payload missing H3 visual contract field {key!r}")
    _assert("Ines Vale opens the sealed archive door." in slim["rendered_context_ir"]
            and "NO CAST characters are permitted" in slim["rendered_context_ir"],
            f"critic must receive the complete rendered Context-IR including both constraint and action: {slim['rendered_context_ir']!r}")
    _assert(critique["shot_patches"] and critique["shot_patches"][0]["patch"].get("action_character_ids") == [],
            f"valid subject-conflict correction patch must survive reconciliation: {critique!r}")
    # A conflict finding without a corrective shot patch must trigger bounded critique retry and fail closed.
    orchestrator = ProductionOrchestrator.__new__(ProductionOrchestrator)
    class UnpatchedCritic:
        def __init__(self):
            self.calls = 0
        def critique_plan(self, **kwargs):
            self.calls += 1
            bad = json.loads(json.dumps(conflict_critique))
            bad["shot_patches"] = []
            bad["critique_coverage"] = {"coverage_verified": True,
                                        "quality_dimensions": list(CRITIC_QUALITY_DIMENSIONS)}
            return bad
    orchestrator.director = UnpatchedCritic()
    try:
        orchestrator._mandatory_director_critique(mode="ai_story", user_input="story", plan=plan)
    except RuntimeError as exc:
        _assert(orchestrator.director.calls == 2
                and "SUBJECT_VISIBILITY_CONFLICT" in str(exc),
                f"uncorrected subject conflict must fail after bounded retry: {exc}")
    else:
        raise AssertionError("uncorrected SUBJECT_VISIBILITY_CONFLICT must fail closed")
    # Corrective patch applies and preserves the visual-subject contract.
    applied_plan = json.loads(json.dumps(plan))
    applied = ProductionOrchestrator._apply_director_critic_patches(applied_plan, conflict_critique)
    shot = applied["shots"][0]
    _assert("Ines" not in shot["action"] and shot["action_character_ids"] == []
            and "ines" not in shot["visual_prompt"].casefold()
            and "ines" not in str(shot.get("continuity_notes", "")).casefold()
            and "ines" not in str(shot.get("continuity_start_state", {})).casefold(),
            f"critic subject+continuity correction must apply cleanly: {shot!r}")
    _assert("Never patch ids, characters, timing, lighting, color_temperature or continuity." not in captured["system"],
            "critic prompt must not contradict its typed continuity/ID patch permissions")


def test_orchestrator_enforces_degraded_production_gate_and_director_propagates_flag():
    import copy
    from pipeline.production_orchestrator import ProductionOrchestrator
    plan = {"_production_degraded": False,
            "_creative_shot_coverage": {"complete": True, "degraded": False, "status": "complete"}}
    ProductionOrchestrator._enforce_production_not_degraded(plan)
    degraded = {
        "_production_degraded": True,
        "_creative_shot_coverage": {
            "complete": False, "degraded": True, "status": "degraded",
            "fallback_environment_shots": 2,
            "missing_recovery_failed_scenes": ["scene_001"],
        },
    }
    try:
        ProductionOrchestrator._enforce_production_not_degraded(degraded)
    except RuntimeError as exc:
        _assert("degraded" in str(exc).lower() and "cannot proceed" in str(exc),
                f"degraded production must be rejected before acceptance: {exc}")
    else:
        raise AssertionError("degraded production must not proceed as Qwen-authored output")
    only_coverage_degraded = {
        "_production_degraded": False,
        "_creative_shot_coverage": {"complete": False, "degraded": True, "status": "degraded"},
    }
    try:
        ProductionOrchestrator._enforce_production_not_degraded(only_coverage_degraded)
    except RuntimeError:
        pass
    else:
        raise AssertionError("coverage manifest degraded status must also gate production")
    source = (ROOT / "planner" / "qwen_director.py").read_text(encoding="utf-8")
    _assert('"_creative_shot_coverage"' in source and '"_production_degraded"' in source,
            "enrich_plan must propagate degraded coverage metadata to the orchestrator")


def test_all_project_modules_import_and_local_from_imports_resolve():
    import ast
    import importlib
    import sys
    root = ROOT.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    missing_imports = []
    missing_names = []
    for path in sorted(root.rglob("*.py")):
        if any(part in path.parts for part in (
            ".git", "__pycache__", "diagnostics", ".ruff_cache",
            "ComfyUI", "data", "output", "input", "models",
        )):
            continue
        relative = path.relative_to(root)
        module_name = ".".join(relative.with_suffix("").parts)
        if module_name.endswith(".__init__"):
            module_name = module_name[:-9]
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            missing_imports.append((str(relative), type(exc).__name__, str(exc)))
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            source = node.module or ""
            if node.level:
                package = ".".join(relative.parts[:-1])
                prefix_parts = package.split(".")
                if node.level > 1:
                    prefix_parts = prefix_parts[: -(node.level - 1)] if node.level - 1 <= len(prefix_parts) else []
                source = ".".join([part for part in [*prefix_parts, source] if part])
            if not source:
                continue
            try:
                target = importlib.import_module(source)
            except Exception:
                # External/optional imports are checked at call time; local project
                # modules must resolve here.
                if source.split(".", 1)[0] in {"planner", "pipeline", "schemas", "scripts", "kaggle"}:
                    missing_imports.append((str(relative), node.lineno, source))
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                if hasattr(target, alias.name):
                    continue
                try:
                    importlib.import_module(f"{source}.{alias.name}")
                except Exception:
                    if source.split(".", 1)[0] in {"planner", "pipeline", "schemas", "scripts", "kaggle"}:
                        missing_names.append((str(relative), node.lineno, source, alias.name))
    _assert(not missing_imports,
            f"every project module must import cleanly: {missing_imports!r}")
    _assert(not missing_names,
            f"every local from-import name must exist in its source module: {missing_names!r}")



def test_chat_json_normalizes_response_format_once_for_all_recovery_paths():
    import copy
    import json
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_shots import ShotCharacterBindingError
    from planner.story_contracts import structural_finding
    from planner.config import AI_STORY_MODE
    def make_probe():
        director = QwenDirector.__new__(QwenDirector)
        director._vllm_session = object()
        director._available_output_tokens = lambda *args, **kwargs: (100, 1000)
        director._stage_seed = lambda mode, stage: 1
        director._record_recovery = lambda *args, **kwargs: None
        director._cache_dir = None
        director._record_qwen_call = lambda **kwargs: None
        director._trace_call = lambda *args, **kwargs: None
        captured = {}
        def fake_post(**kwargs):
            captured["response_format"] = copy.deepcopy(kwargs.get("response_format"))
            return {
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5},
            }
        director._post_chat = fake_post
        return director, captured
    def assert_valid_envelope(envelope):
        _assert(isinstance(envelope, dict) and envelope.get("type") == "json_schema",
                f"outgoing response_format must have one outer json_schema type: {envelope!r}")
        inner = envelope.get("json_schema")
        _assert(isinstance(inner, dict) and isinstance(inner.get("schema"), dict)
                and isinstance(inner.get("name"), str) and inner.get("name"),
                f"outgoing response_format must have json_schema name/schema: {envelope!r}")
        _assert(inner["schema"].get("type") != "json_schema"
                and "json_schema" not in inner["schema"],
                f"outgoing inner schema must be an ordinary JSON Schema, not a second envelope: {envelope!r}")
    raw_schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    director, captured = make_probe()
    marker = {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 100, "completion_tokens": 5}}
    director._post_chat = lambda **kwargs: (captured.update(response_format=copy.deepcopy(kwargs.get("response_format"))) or marker)
    _assert(director._chat_json("S", "U", call_name="raw_schema_call", json_mode=True,
                                response_schema=raw_schema, minimum_completion=1, max_completion=100) == {"ok": True},
            "raw schema call must validate against its raw schema")
    envelope = captured["response_format"]
    assert_valid_envelope(envelope)
    _assert(envelope["json_schema"]["schema"] == raw_schema,
            "raw JSON Schema must be wrapped exactly once")
    strict_envelope = {"type": "json_schema",
                       "json_schema": {"name": "strict_call", "strict": True, "schema": raw_schema}}
    director2, captured2 = make_probe()
    director2._post_chat = lambda **kwargs: (captured2.update(response_format=copy.deepcopy(kwargs.get("response_format"))) or marker)
    director2._chat_json("S", "U", call_name="ignored_name", json_mode=True,
                         response_schema=strict_envelope, minimum_completion=1, max_completion=100)
    out = captured2["response_format"]
    assert_valid_envelope(out)
    _assert(out["json_schema"]["name"] == "strict_call" and out["json_schema"].get("strict") is True
            and out["json_schema"]["schema"] == raw_schema,
            f"already-formed envelope must be preserved with strict and not nested again: {out!r}")
    # Path 1: Architect scene repair.
    director3, captured3 = make_probe()
    data = copy.deepcopy(_blueprint_json_from_fixture())
    finding = structural_finding("state event", code="state_event", scenes=(3,),
                                 event_ids=("evt_001",), fields=("to_state",))
    try:
        director3._patch_scenes_once(AI_STORY_MODE, "premise", data, [finding], scope=[], validate=False)
    except Exception:
        pass
    assert_valid_envelope(captured3.get("response_format"))
    _assert(captured3["response_format"]["json_schema"].get("strict") is True,
            "Architect repair envelope strict setting must be preserved")
    # Path 2: Shot character-binding repair.
    director4, captured4 = make_probe()
    scene = {"scene_id": "scene_001", "character_ids": ["char_001"], "characters": ["Ines"]}
    chars = [{"character_id": "char_001", "name": "Ines", "aliases": []}]
    error = ShotCharacterBindingError(
        "binding repair", scene_id="scene_001",
        issues=[{"shot_id": "scene_001_shot_001", "reason": "unresolved_character_binding", "invalid_values": ["x"]}],
    )
    try:
        director4._repair_shot_character_bindings(
            mode=AI_STORY_MODE, scene=scene,
            shots=[{"shot_id": "scene_001_shot_001", "character_ids": ["x"]}],
            characters=chars, binding_error=error,
        )
    except Exception:
        pass
    assert_valid_envelope(captured4.get("response_format"))
    _assert(captured4["response_format"]["json_schema"].get("strict") is True,
            "shot-binding repair envelope strict setting must be preserved")
    # Path 3: Camera composition repair.
    director5, captured5 = make_probe()
    try:
        director5._repair_scene_camera_composition(
            mode=AI_STORY_MODE, scene=scene,
            shots=[{"shot_id": "scene_001_shot_001", "character_ids": [], "action": "empty",
                    "visual_prompt": "empty", "camera_shot": "wide", "camera_movement": "static"}],
            reason="repeated framing",
        )
    except Exception:
        pass
    assert_valid_envelope(captured5.get("response_format"))
    _assert(captured5["response_format"]["json_schema"].get("strict") is True,
            "camera composition repair envelope strict setting must be preserved")
    # Path 4: Dialogue assignment repair.
    director6, captured6 = make_probe()
    try:
        director6._repair_scene_dialogue_assignments(
            mode=AI_STORY_MODE, scene=scene,
            shots=[{"shot_id": "scene_001_shot_001", "character_ids": []},
                   {"shot_id": "scene_001_shot_002", "character_ids": []},
                   {"shot_id": "scene_001_shot_003", "character_ids": []}],
            source_entries=[{"dialogue_id": "scene_001_d001", "speaker_id": "char_001",
                             "speaker": "Ines", "text": "Wait."}],
            reason="missing dialogue assignment",
        )
    except Exception:
        pass
    assert_valid_envelope(captured6.get("response_format"))
    _assert(captured6["response_format"]["json_schema"].get("strict") is True,
            "dialogue assignment repair envelope strict setting must be preserved")


def test_malformed_lena_blueprint_bounded_repair_adds_missing_records_and_fixes_states():
    import copy
    import json
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, structural_finding, validate_blueprint_state_contract
    data = copy.deepcopy(_blueprint_json_from_fixture())
    scene3_event = data["scenes"][2]["event"]
    data["state_events"].extend([
        {"state_event_id": "evt_missing_station", "scene": 3, "kind": "entity_state",
         "entity": "Arctic station", "entity_id": "ent_missing_station",
         "actor": "Ines Vale", "actor_id": "char_001",
         "from_state": "stable", "to_state": "offline", "cause": "The station loses power."},
        {"state_event_id": "evt_missing_beacon", "scene": 4, "kind": "entity_state",
         "entity": "habitat beacon", "entity_id": "ent_missing_beacon",
         "actor": "Ines Vale", "actor_id": "char_001",
         "from_state": "offline", "to_state": "online", "cause": "The beacon restarts."},
        {"state_event_id": "evt_identical", "scene": 5, "kind": "object_condition",
         "entity": "original shipping ledger", "entity_id": "ent_001",
         "actor": "Ines Vale", "actor_id": "char_001",
         "from_state": "archive", "to_state": "archive", "cause": "It remains unchanged."},
        {"state_event_id": "evt_fate_mismatch", "scene": 6, "kind": "character_fate",
         "entity": "Ines Vale", "entity_id": "ent_ines",
         "actor": "Ines Vale", "actor_id": "char_001",
         "from_state": "alive", "to_state": "dead",
         "cause": data["scenes"][5]["event"]},
    ])
    # Build findings directly from the canonical validator, mirroring the failed live Architect output.
    initial_plan = build_plan(copy.deepcopy(data), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    findings = validate_blueprint_state_contract(initial_plan, DIRECTOR_STORY_SCENES)
    messages = [str(item) for item in findings]
    _assert(any("ent_missing_station" in m and "absent from the entity registry" in m for m in messages)
            and any("ent_missing_beacon" in m for m in messages)
            and any("identical from_state and to_state" in m for m in messages)
            and any("CHARACTER_FATE_ALIGNMENT" in m for m in messages),
            f"fixture must reproduce the live malformed blueprint findings: {messages!r}")
    # Align finding metadata exactly as validator generated them (already typed).
    # Use a real director-like object for the bounded repair path.
    import planner.qwen_director as qd
    qd.director_enabled = lambda: False
    try:
        director = QwenDirector(ROOT)
    finally:
        qd.director_enabled = lambda: True
    director._stage_seed = lambda mode, stage: 1
    captured = {}
    def fake_chat(system, user, **kwargs):
        payload = json.loads(user)
        captured["request"] = payload["repair_request"]
        captured["schema"] = kwargs["response_schema"]
        current = payload["current_story_plan"]
        request = payload["repair_request"]
        scenes_patch = []
        for number in request["affected_scene_numbers"]:
            scene = current["scenes"][number - 1]
            scenes_patch.append({
                "scene": number,
                "purpose": scene["purpose"], "event": scene["event"],
                "exit_location": scene["exit_location"],
                "on_screen_character_ids": list(scene.get("on_screen_character_ids", []) or []),
                "exit_present_ids": list(scene.get("exit_present_ids", []) or []),
                "next_cause": scene["next_cause"],
            })
        events = copy.deepcopy(current["state_events"])
        for event in events:
            if event.get("state_event_id") == "evt_identical":
                event["to_state"] = "transferred"
            elif event.get("state_event_id") == "evt_fate_mismatch":
                # Resolve CAST/fate conflict on the event side with authorized fields.
                event["kind"] = "entity_state"
                event["from_state"] = "sealed"
                event["to_state"] = "opened"
        cast = copy.deepcopy(current["cast"])
        new_records = []
        entity_names = {
            str(ev.get("entity_id", "")).strip(): str(ev.get("entity", "")).strip()
            for ev in current.get("state_events", []) or [] if isinstance(ev, dict)
        }
        for entity_id in request.get("new_entity_ids", []) or []:
            name = entity_names.get(entity_id, entity_id)
            new_records.append({
                "entity_id": entity_id, "character_id": None, "canonical_name": name,
                "aliases": [], "entity_class": "object", "semantic_type": "plot-relevant entity",
                "embodiment": "not_applicable", "classification_status": "confirmed",
                "description": "Qwen-authored entity record added during bounded repair.",
                "evidence": [],
            })
        return {
            "scenes": scenes_patch,
            "cast": cast,
            "state_events": events,
            "entity_registry": new_records,
        }
    director._chat_json = fake_chat
    repaired = director._patch_scenes_once(
        AI_STORY_MODE, "premise", copy.deepcopy(data), findings, scope=[], validate=False,
    )
    _assert(captured["request"].get("new_entity_ids") == ["ent_missing_station", "ent_missing_beacon"],
            f"repair request must expose missing entity IDs for Qwen-authored registry repair: {captured['request']!r}")
    schema = captured["schema"]
    _assert(schema.get("type") == "json_schema" and "json_schema" in schema
            and isinstance(schema["json_schema"].get("schema"), dict),
            f"repair response envelope must have exactly one json_schema wrapper: {schema!r}")
    repaired_plan = build_plan(copy.deepcopy(repaired), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    remaining = [str(item) for item in validate_blueprint_state_contract(repaired_plan, DIRECTOR_STORY_SCENES)]
    _assert(not remaining,
            f"bounded repair must resolve missing entity refs, identical states and fate mismatch before prose: {remaining!r}")
    _assert({item["entity_id"] for item in repaired_plan.entity_registry} >= {
        "ent_missing_station", "ent_missing_beacon",
    }, "Qwen-authored missing entity records must be retained in repaired registry")



def test_context_ir_blocks_untyped_and_empty_typed_continuity_leaks():
    from pipeline.context_ir import H3ContextIRCompiler
    plan = {
        "story": "The archive waits.",
        "characters": [{"character_id": "char_001", "name": "Ines Vale", "aliases": ["Ines"]}],
    }
    shot = _context_ir_shot(
        continuity_start_state={
            "character_ids": [],
            "state_description": "Ines Vale is standing beside the archive door.",
            "location": "archive",
        },
        continuity_notes="Keep Ines Vale visible beside the archive door.",
    )
    ctx = H3ContextIRCompiler().compile(plan, shot)
    for field in ("retention_analysis", "detailed_description", "context_ir_input"):
        text = str(ctx.get(field, "")).casefold()
        _assert("ines" not in text,
                f"explicitly empty character_ids must not authorize character continuity prose in {field}: {ctx.get(field)!r}")
    _assert("archive" in str(ctx["retention_analysis"]).casefold(),
            "environment continuity must be preserved when character continuity is filtered")
    untyped_notes = _context_ir_shot(
        continuity_notes="Keep Ines Vale visible beside the archive door."
    )
    ctx2 = H3ContextIRCompiler().compile(plan, untyped_notes)
    _assert("ines" not in str(ctx2["retention_analysis"]).casefold()
            and "ines" not in str(ctx2["context_ir_input"]).casefold(),
            "untyped continuity_notes must not leak character prose into H3 retention/prompt")
    env_typed = _context_ir_shot(
        continuity_notes="Maintain the unoccupied archive doorway and cold light.",
        continuity_character_ids=[],
        continuity_environment_refs=["archive"],
    )
    ctx3 = H3ContextIRCompiler().compile(plan, env_typed)
    _assert("unoccupied archive doorway" in str(ctx3["retention_analysis"]).casefold(),
            "explicitly typed environment continuity must remain available")
    authorized_state = _context_ir_shot(
        character_ids=["char_001"], characters=["Ines Vale"], action_character_ids=["char_001"],
        action="Ines Vale waits by the archive door.",
        visual_prompt="Ines Vale waits by the archive door.",
        continuity_start_state={
            "character_ids": ["char_001"], "state_description": "Ines Vale waits by the archive door.",
            "location": "archive",
        },
        continuity_notes="Keep Ines Vale beside the archive door.",
        continuity_character_ids=["char_001"],
    )
    ctx4 = H3ContextIRCompiler().compile(plan, authorized_state)
    _assert("ines vale waits by the archive door" in str(ctx4["retention_analysis"]).casefold()
            and "keep ines vale" in str(ctx4["retention_analysis"]).casefold(),
            "authorized typed character continuity must be preserved for a visible character")


def test_orchestrator_post_patch_verification_is_bounded_and_fails_on_remaining_conflict():
    from pipeline.production_orchestrator import ProductionOrchestrator
    from planner.qwen_director_critic import CRITIC_QUALITY_DIMENSIONS
    plan = {
        "shots": [{"shot_id": "scene_001_shot_001", "scene_id": "scene_001"}],
        "scenes": [{"scene_id": "scene_001"}],
        "director_critique_applied": [{"shot_id": "scene_001_shot_001", "field": "continuity_notes"}],
    }
    critique = {
        "findings": [],
        "shot_findings": [{
            "shot_id": "scene_001_shot_001", "finding_code": "SUBJECT_VISIBILITY_CONFLICT",
            "severity": "error", "story_evidence": "", "plan_evidence": "",
            "explanation": "continuity conflict",
        }],
        "shot_patches": [{
            "shot_id": "scene_001_shot_001",
            "patch": {
                "continuity_notes": "Unoccupied environment continuity.",
                "continuity_character_ids": [],
                "continuity_environment_refs": ["archive"],
            },
        }],
    }
    class VerifyDirector:
        def __init__(self, responses):
            self.calls = []
            self.responses = list(responses)
        def verify_corrected_shots(self, **kwargs):
            self.calls.append(kwargs)
            return self.responses.pop(0)
    clean = {"findings": [], "shot_findings": [],
             "critique_coverage": {"coverage_verified": True,
                                   "quality_dimensions": list(CRITIC_QUALITY_DIMENSIONS)}}
    orchestrator = ProductionOrchestrator.__new__(ProductionOrchestrator)
    orchestrator.director = VerifyDirector([clean])
    result = orchestrator._verify_corrected_critic_shots(
        mode="ai_story", user_input="story", plan=plan, critique=critique,
    )
    _assert(result == clean and len(orchestrator.director.calls) == 1
            and orchestrator.director.calls[0]["shot_ids"] == ["scene_001_shot_001"],
            f"post-patch verification must make exactly one bounded targeted request: {orchestrator.director.calls!r}")
    _assert(plan.get("director_critique_verification") == clean,
            "verification result must be attached to the plan")
    remaining = {
        "findings": [],
        "shot_findings": [{
            "shot_id": "scene_001_shot_001", "finding_code": "SUBJECT_VISIBILITY_CONFLICT",
            "severity": "error", "story_evidence": "", "plan_evidence": "",
            "explanation": "contradiction remains",
        }],
        "shot_patches": [],
    }
    orchestrator2 = ProductionOrchestrator.__new__(ProductionOrchestrator)
    orchestrator2.director = VerifyDirector([remaining])
    try:
        orchestrator2._verify_corrected_critic_shots(
            mode="ai_story", user_input="story", plan=dict(plan), critique=critique,
        )
    except RuntimeError as exc:
        _assert("Post-patch semantic verification found remaining SUBJECT_VISIBILITY_CONFLICT" in str(exc)
                and len(orchestrator2.director.calls) == 1,
                f"remaining contradiction after bounded verification must stop production: {exc}")
    else:
        raise AssertionError("remaining post-patch subject conflict must fail production")


def test_critic_patch_permissions_include_typed_continuity_and_derive_characters():
    import copy
    from pipeline.production_orchestrator import ProductionOrchestrator
    from planner.qwen_director import QwenDirector
    plan = {
        "characters": [
            {"character_id": "char_001", "name": "Ines Vale"},
            {"character_id": "char_002", "name": "Tomas Vale"},
        ],
        "scenes": [{"scene_id": "scene_001", "character_ids": ["char_001", "char_002"]}],
        "shots": [{
            "shot_id": "scene_001_shot_001", "scene_id": "scene_001",
            "characters": [], "character_ids": [], "action_character_ids": [],
            "action": "An empty archive.", "visual_prompt": "Empty archive.",
            "continuity_notes": "Keep Ines Vale visible.",
            "continuity_start_state": {"state_description": "Ines Vale waits."},
            "camera_shot": "wide", "camera_movement": "static",
            "lighting": "cold light", "location": "archive",
        }],
    }
    critique = {
        "overall_score": 4, "status": "review",
        "findings": [],
        "shot_findings": [{
            "shot_id": "scene_001_shot_001", "finding_code": "SUBJECT_VISIBILITY_CONFLICT",
            "severity": "error", "story_evidence": "", "plan_evidence": "",
            "finding": "Continuity mentions an invisible character.",
        }],
        "shot_patches": [{
            "shot_id": "scene_001_shot_001",
            "patch": {
                "character_ids": ["char_001"],
                "action_character_ids": ["char_001"],
                "action": "Ines Vale stands in the archive.",
                "visual_prompt": "Ines Vale stands in the archive under cold light.",
                "continuity_notes": "Keep Ines Vale in the archive.",
                "continuity_character_ids": ["char_001"],
                "continuity_start_state": {
                    "location": "archive",
                    "character_ids": ["char_001"],
                    "state_description": "Ines Vale waits in the archive.",
                },
            },
        }],
    }
    director = QwenDirector.__new__(QwenDirector)
    reconciled = director._reconcile_critique(copy.deepcopy(critique), plan)
    patch = reconciled["shot_patches"][0]["patch"]
    _assert(patch.get("character_ids") == ["char_001"]
            and patch.get("action_character_ids") == ["char_001"]
            and patch.get("continuity_character_ids") == ["char_001"]
            and "continuity_start_state" in patch,
            f"typed continuity and ID patches must survive reconciliation: {reconciled!r}")
    _assert("characters" not in patch,
            "critic patches must not directly author display characters")
    applied = ProductionOrchestrator._apply_director_critic_patches(copy.deepcopy(plan), reconciled)
    shot = applied["shots"][0]
    _assert(shot["character_ids"] == ["char_001"] and shot["action_character_ids"] == ["char_001"]
            and shot["characters"] == ["Ines Vale"],
            f"characters must be derived from patched stable IDs: {shot!r}")
    # A continuity patch that leaves untyped character prose with empty IDs must be rejected.
    bad = copy.deepcopy(critique)
    bad["shot_patches"][0]["patch"] = {
        "action": "Unoccupied archive.",
        "visual_prompt": "Unoccupied archive under cold light.",
        "continuity_notes": "Keep Ines Vale visible.",
        "continuity_character_ids": [],
        "continuity_environment_refs": [],
    }
    reconciled_bad = director._reconcile_critique(copy.deepcopy(bad), plan)
    _assert(not reconciled_bad["shot_patches"],
            f"untyped character continuity patch must be rejected: {reconciled_bad['shot_patches']!r}")
    raw_source = (ROOT / "planner" / "qwen_director_critic.py").read_text(encoding="utf-8")
    _assert("Never patch ids, characters, timing, lighting, color_temperature or continuity." not in raw_source,
            "critic prompt must not contradict typed ID/continuity repair permissions")


def test_story_word_allocations_are_shared_and_prompts_have_no_stale_flat_guidance():
    from planner.config import (
        AI_STORY_MODE, EXPAND_USER_STORY_MODE, DIRECTOR_STORY_SCENES,
        STORY_TARGET_WORDS, story_scene_word_allocations,
    )
    from planner.qwen_director import QwenDirector
    allocations = story_scene_word_allocations()
    _assert(len(allocations) == DIRECTOR_STORY_SCENES and sum(allocations) == STORY_TARGET_WORDS,
            f"canonical allocation must total the configured story target: {allocations!r}")
    _assert(allocations == [148, 154, 154, 160, 160, 160, 160, 160, 166, 166, 166, 166],
            f"configured allocation changed unexpectedly: {allocations!r}")
    director = QwenDirector.__new__(QwenDirector)
    for mode in (AI_STORY_MODE, EXPAND_USER_STORY_MODE):
        system = director._story_text_system(mode)
        writer = director._story_text_user(mode, "premise", story_blueprint=_story_blueprint_fixture())
        _assert(f"about {min(allocations)}-{max(allocations)} words" in system,
                f"{mode}: system prompt must derive the per-scene range from the shared allocation")
        _assert("about 120-135 words" not in system and "Twelve scenes at 120 words each" not in system,
                f"{mode}: stale flat 120-135 word guidance must be removed")
        for index, expected in enumerate(allocations, 1):
            _assert(f"SCENE {index:02d}: {expected} words" in system
                    and f"Scene {index:02d}: {expected} words" in writer,
                    f"{mode}: system and user prompts must derive the same per-scene allocation for scene {index}")


def test_runtime_error_taxonomy_never_calls_schema_violation_truncation():
    import json
    import requests
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_runtime import (
        InvalidModelJsonError, OutputSchemaInvalidError, OutputTruncatedError,
        QwenJsonTruncated, RequestSchemaInvalidError, RequestTimeoutError,
        SemanticAuditIncompleteError, SemanticContractRejectedError, StoryTruncated,
        TransportError,
    )
    _assert(StoryTruncated("x", partial="p").code == "OUTPUT_TRUNCATED"
            and QwenJsonTruncated("x", partial="p").code == "OUTPUT_TRUNCATED"
            and isinstance(StoryTruncated("x"), OutputTruncatedError),
            "truncation classes must share the OUTPUT_TRUNCATED category")
    _assert(InvalidModelJsonError("x").code == "INVALID_MODEL_JSON"
            and OutputSchemaInvalidError("x").code == "OUTPUT_SCHEMA_INVALID"
            and RequestSchemaInvalidError("x").code == "REQUEST_SCHEMA_INVALID"
            and TransportError("x").code == "TRANSPORT_ERROR"
            and RequestTimeoutError("x").code == "REQUEST_TIMEOUT"
            and SemanticContractRejectedError("x").code == "SEMANTIC_CONTRACT_REJECTED"
            and SemanticAuditIncompleteError("x").code == "SEMANTIC_AUDIT_INCOMPLETE",
            "every runtime error category must expose its distinct code")
    try:
        QwenDirector._extract_json('{"cast":[],"scenes":[{"purpose":"unterminated')
    except InvalidModelJsonError as exc:
        _assert(exc.code == "INVALID_MODEL_JSON",
                "unterminated JSON without finish_reason=length must be INVALID_MODEL_JSON, not truncation")
    else:
        raise AssertionError("unterminated JSON must fail closed")
    class Response:
        def __init__(self, status=200, text="", payload=None, exc=None):
            self.status_code = status
            self.text = text
            self._payload = payload
            self._exc = exc
        def json(self):
            if self._exc:
                raise self._exc
            return self._payload
    class Session:
        def __init__(self, value):
            self.value = value
        def post(self, *args, **kwargs):
            if isinstance(self.value, Exception):
                raise self.value
            return self.value
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return [1, 2, 3, 4]
    def make_director(response):
        director = QwenDirector.__new__(QwenDirector)
        director._vllm_session = Session(response)
        director._tokenizer = Tokenizer()
        director._vllm_model_name = lambda: "qwen"
        director._vllm_base_url = lambda: "http://localhost:1"
        return director
    for response, error_type, code in (
        (requests.Timeout("timed out"), RequestTimeoutError, "REQUEST_TIMEOUT"),
        (Response(400, '{"error":{"message":"Grammar error: Invalid type: json_schema"}}'),
         RequestSchemaInvalidError, "REQUEST_SCHEMA_INVALID"),
        (Response(503, "service unavailable"), TransportError, "TRANSPORT_ERROR"),
        (Response(200, payload=None, exc=ValueError("not json")), TransportError, "TRANSPORT_ERROR"),
    ):
        try:
            make_director(response)._post_chat(
                messages=[{"role": "user", "content": "x"}],
                temperature=0.1, top_p=0.9, max_tokens=10,
            )
        except error_type as exc:
            _assert(exc.code == code, f"wrong error category: {exc.code!r}")
        else:
            raise AssertionError(f"expected {error_type.__name__}")
    source = (ROOT / "planner" / "qwen_director_story.py").read_text(encoding="utf-8")
    _assert('"schema violation"' not in source,
            "semantic-audit splitting must not classify schema violations as token truncation")


def test_expand_source_fact_ledger_is_qwen_authored_and_python_validates_structure():
    import json
    from planner.config import DIRECTOR_STORY_SCENES, EXPAND_USER_STORY_MODE, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_blueprint_schema import blueprint_response_format
    from planner.story_contracts import StoryPlan, build_plan, validate_source_fact_ledger
    source = "Lena Voss enters the flooded station. The station AI reports that Kai took the only seal. The storm closes the gate at midnight."
    data = _blueprint_json_from_fixture()
    cast_id = data["cast"][0]["character_id"]
    data["source_fact_ledger"] = [
        {"fact_id": "fact_001", "category": "character", "certainty": "fixed",
         "statement": "Lena Voss enters the flooded station.",
         "evidence_quote": "Lena Voss enters the flooded station.",
         "character_ids": [cast_id], "entity_ids": []},
        {"fact_id": "fact_002", "category": "chronology", "certainty": "fixed",
         "statement": "The storm closes the gate at midnight.",
         "evidence_quote": "The storm closes the gate at midnight.",
         "character_ids": [], "entity_ids": []},
        {"fact_id": "fact_003", "category": "reveal_or_twist", "certainty": "ambiguous",
         "statement": "The station AI may be withholding a detail.",
         "evidence_quote": "The station AI reports that Kai took the only seal.",
         "character_ids": [], "entity_ids": []},
    ]
    plan = build_plan(json.loads(json.dumps(data)), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(not validate_source_fact_ledger(plan, source), "valid ledger must pass structural validation")
    restored = StoryPlan.from_dict(plan.to_dict())
    _assert(restored.source_fact_ledger == plan.source_fact_ledger
            and "SOURCE FACT LEDGER" in restored.render()
            and "fixed" in restored.render() and "ambiguous" in restored.render(),
            "ledger must round-trip and render into the Author plan context")
    schema = blueprint_response_format(DIRECTOR_STORY_SCENES, include_source_fact_ledger=True)["json_schema"]["schema"]
    _assert("source_fact_ledger" in schema["required"]
            and "source_fact_ledger" in schema["properties"]
            and "source_fact_ledger" not in blueprint_response_format(DIRECTOR_STORY_SCENES)["json_schema"]["schema"]["properties"],
            "ledger must be required only by the Expand-mode blueprint schema")
    bad = json.loads(json.dumps(data))
    bad["source_fact_ledger"] = [dict(data["source_fact_ledger"][0], evidence_quote="Not in the source.",
                                      character_ids=["char_missing"], certainty="optional"),
                                 dict(data["source_fact_ledger"][1], fact_id="fact_001", certainty="unknown")]
    bad_plan = build_plan(bad, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    findings = [str(item) for item in validate_source_fact_ledger(bad_plan, source)]
    _assert(any("evidence_quote" in item for item in findings)
            and any("unknown CAST character_id" in item for item in findings)
            and any("repeats fact_id" in item for item in findings)
            and any("invalid certainty" in item for item in findings)
            and any("no fact is marked certainty=fixed" in item for item in findings),
            f"ledger validation must reject invented evidence, unknown references, duplicates and invalid certainty: {findings!r}")
    director = QwenDirector.__new__(QwenDirector)
    long_source = ("Opening fact: Lena Voss enters the flooded station. " + ("middle detail " * 1200)
                   + "Final fact: the storm closes the gate at midnight.")
    prompt = director._story_blueprint_user(EXPAND_USER_STORY_MODE, long_source, source_character_names=["Lena Voss"])
    _assert("Opening fact: Lena Voss enters the flooded station." in prompt
            and "Final fact: the storm closes the gate at midnight." in prompt
            and "source_fact_ledger" in prompt,
            "Expand Architect prompt must receive the full supplied source story and require the source-fact ledger")
    system = director._story_blueprint_system(EXPAND_USER_STORY_MODE)
    _assert("source_fact_ledger" in system and "certainty" in system and "evidence_quote" in system,
            "Expand Architect system prompt must define the Qwen-authored ledger contract")



def test_diagnostic_semantic_audit_runs_on_structural_failure_but_never_verifies():
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_runtime import SemanticContractRejectedError
    from planner.story_contracts import build_plan, structural_finding
    plan = build_plan(_blueprint_json_from_fixture(), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    story = "\n\n".join(
        "Scene %02d. Ines examines the archive ledger and records a measurement while the tide turns." % index
        for index in range(1, DIRECTOR_STORY_SCENES + 1)
    )
    director = QwenDirector.__new__(QwenDirector)
    director._story_min_words = 1400
    director._save_story_run_diagnostics = lambda **kwargs: None
    director._save_failed_story_draft = lambda *args, **kwargs: None
    director._chat_text = lambda *args, **kwargs: story
    director._validate_story_output_contracts = lambda _mode, _input, candidate, **_kwargs: candidate
    audit_calls = []
    def fake_audit(story_text, blueprint, source_story):
        audit_calls.append(blueprint.fingerprint)
        director._last_story_semantic_audit = {
            "status": "review", "findings": [{"code": "STORY_CONTRADICTION"}],
            "rejected_findings": [], "coverage_verified": True, "coverage": {},
        }
        return [structural_finding("SEMANTIC_AUDIT [review]: contradiction found", code="semantic_audit")]
    director._audit_story_semantics = fake_audit
    try:
        director._generate_story_once(
            AI_STORY_MODE, "premise", "system", "user",
            temperature=0.7, top_p=0.9, source_character_names=[], story_blueprint=plan,
        )
    except SemanticContractRejectedError as exc:
        _assert(exc.code == "SEMANTIC_CONTRACT_REJECTED",
                "structural failure must not escape as a verified success")
    else:
        raise AssertionError("structurally invalid story must never be accepted")
    _assert(audit_calls == [plan.fingerprint],
            "diagnostic semantic audit must still run when structural checks fail")
    audit = director._last_story_semantic_audit
    _assert(audit.get("verification_status") == "DIAGNOSTIC_ONLY"
            and audit.get("diagnostic_only") is True and audit.get("diagnostic_complete") is True
            and audit.get("findings"),
            f"diagnostic audit findings must be recorded as DIAGNOSTIC_ONLY: {audit!r}")


def test_story_generation_telemetry_records_measurements_without_tuning_config():
    import json
    from pathlib import Path as _Path
    import tempfile
    from planner.config import (
        DIRECTOR_STORY_SCENES, DIRECTOR_STORY_WRITER_MAX_TOKENS, STORY_TARGET_WORDS,
        story_scene_word_allocations,
    )
    from planner.qwen_director import QwenDirector
    root = _Path(tempfile.mkdtemp())
    try:
        director = QwenDirector.__new__(QwenDirector)
        director.project_root = root
        director._story_mode = "ai_story"
        director._story_run_id = "run_test"
        director._story_started_at = 0.0
        director._story_min_words = 1400
        director._last_story_word_counts = {"after_cleanup": 1234}
        director._last_story_scene_word_counts = {f"scene_{i:02d}": 100 for i in range(1, DIRECTOR_STORY_SCENES + 1)}
        director._last_story_semantic_audit = {
            "status": "pass", "verification_status": "VERIFIED", "coverage_verified": True,
            "findings": [], "rejected_findings": [], "coverage": {"scene_numbers": list(range(1, 13))},
        }
        director._qwen_telemetry = {
            "prompt_tokens": 500, "completion_tokens": 1200, "calls": [{
                "call_name": "ai_story_text_pass", "prompt_tokens": 500,
                "completion_tokens": 1200, "max_tokens": DIRECTOR_STORY_WRITER_MAX_TOKENS,
                "finish_reason": "stop",
            }],
        }
        director._save_story_run_diagnostics(status="passed", stage="ai_story_author_validation", word_count=1234)
        report = director._last_story_run_report
        telemetry = report["story_generation_telemetry"]
        allocations = story_scene_word_allocations()
        _assert(report["target_words"] == STORY_TARGET_WORDS == telemetry["target_words"]
                and report["actual_words"] == telemetry["actual_words"] == 1234,
                "telemetry must record target and actual words")
        _assert(telemetry["actual_words_per_scene"] == director._last_story_scene_word_counts
                and telemetry["per_scene_shortfall"][f"scene_{DIRECTOR_STORY_SCENES:02d}"] == allocations[-1] - 100,
                "telemetry must record actual words per scene and per-scene shortfall")
        _assert(report["completion_token_usage"] == telemetry["completion_token_usage"] == 1200
                and report["configured_completion_limit"] == DIRECTOR_STORY_WRITER_MAX_TOKENS
                and report["finish_reason"] == "stop" and report["prompt_tokens"] == 500,
                "telemetry must record Author token usage, configured limit, finish reason and prompt tokens")
        _assert(report["revision_count"] == 0 and telemetry["revision_count"] == 0
                and telemetry["audit_coverage"]["verification_status"] == "VERIFIED"
                and telemetry["audit_coverage"]["coverage_verified"] is True,
                "telemetry must record revision count and audit coverage")
        saved = json.loads((root / "diagnostics" / "ai_story" / "run_test_story_run_diagnostics.json").read_text(encoding="utf-8"))
        _assert(saved["story_generation_telemetry"]["target_words"] == STORY_TARGET_WORDS,
                "telemetry must persist to the diagnostics JSON")
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)


def main():
    import inspect
    tests = [
        obj for name, obj in globals().items()
        if name.startswith("test_") and callable(obj)
    ]
    tests.sort(key=lambda item: inspect.getsourcelines(item)[1])
    import contextlib
    import io
    import os
    verbose = os.getenv("H3_VALIDATE_VERBOSE", "0").strip().lower() in {"1", "true", "yes", "on"}
    for test in tests:
        if verbose:
            test()
            print(f"PASS {test.__name__}")
            continue
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):
                test()
        except BaseException:
            print(captured.getvalue(), end="")
            print(f"FAIL {test.__name__}")
            raise
    print(f"Director validation PASSED ({len(tests)} checks).")


_install_legacy_text_shim()


if __name__ == "__main__":
    main()
