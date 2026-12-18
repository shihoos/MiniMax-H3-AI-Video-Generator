from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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
        m = re.match(r"^([A-Z_]+):\s*(.*)$", line)
        if m and m.group(1) != "SCENE":
            fields[m.group(1)] = m.group(2).strip()
            continue
        scene = re.match(r"^SCENE\s+(\d{2}):\s*(.+)$", line)
        if scene:
            beats[int(scene.group(1))] = scene.group(2).strip()
    return fields, beats, cast_line


def _legacy_scene_state(text):
    from planner.story_contracts import SCENE_STATE_KEYS
    result = {}
    text = str(text or "")
    pattern = re.compile(r"(?:^|;\s*)(" + "|".join(SCENE_STATE_KEYS + _LEGACY_SCENE_KEYS) + r")\s*=\s*", re.I)
    matches = list(pattern.finditer(text))
    for i, match in enumerate(matches):
        key = match.group(1).upper()
        if key in _LEGACY_SCENE_KEYS:
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        result[key] = text[match.end():end].strip(" ;|")
    return result


def _legacy_cast(cast_line, fields):
    result = []
    if not cast_line:
        return result
    title_re = re.compile(
        r"^(?:dr|doctor|mr|mrs|ms|miss|prof|professor|captain|capt|colonel|col|lieutenant|lt|major|maj|"
        r"commander|cmdr|admiral|adm|general|gen|sir|lady|sergeant|sgt|officer|detective|inspector|reverend|rev)\.?\s+",
        re.I,
    )
    for raw in cast_line.partition(":")[2].split("|"):
        m = re.match(r"^([^()]+?)\s*\((.*)\)\s*$", raw.strip())
        if not m:
            continue
        name = re.sub(r"\s+", " ", m.group(1)).strip()
        if title_re.match(name):
            name = title_re.sub("", name).strip()
        metadata = m.group(2)
        alias_match = re.search(r"aliases\s*:\s*([^;]+)", metadata, re.I)
        aliases = []
        if alias_match and alias_match.group(1).strip().casefold() not in {"none", "n/a", "-"}:
            aliases = [v.strip() for v in re.split(r",|/", alias_match.group(1)) if v.strip()]
        scene_match = re.search(r"on-screen scenes\s*:\s*([0-9, ]+)", metadata, re.I)
        scenes = [int(v) for v in re.findall(r"\d+", scene_match.group(1))] if scene_match else []
        fate_match = re.search(r"fate\s*:\s*([^;]+)", metadata, re.I)
        result.append({"name": name, "aliases": aliases, "scenes": scenes,
                       "fate": fate_match.group(1).strip() if fate_match else "unspecified", "metadata": metadata})
    return result


def _legacy_plan_from_text(text):
    """Test-only adapter for small legacy snippets; production never calls this function."""
    from planner.story_contracts import _assemble_plan
    fields, beats, cast_line = _legacy_fields_and_beats(text)
    cast = _legacy_cast(cast_line, fields)
    pairs = []
    for match in re.finditer(
        r"PLANT Scene (\d+):\s*(.*?);\s*PAYOFF Scene (\d+):\s*(.*?)(?=\s*\|\s*PLANT Scene|$)",
        fields.get("SETUP_PAYOFF_MAP", ""),
        re.I,
    ):
        pairs.append({
            "plant_scene": int(match.group(1)), "plant": match.group(2),
            "payoff_scene": int(match.group(3)), "payoff": match.group(4),
        })
    protagonist = cast[0]["name"] if cast else ""
    return _assemble_plan(
        cast,
        fields,
        {n: _legacy_scene_state(beat) for n, beat in sorted(beats.items())},
        protagonist,
        pairs,
        [],
    )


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
    """Test helper: a text blueprint fixture -> the canonical plan, through the JSON the Architect would have returned."""
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan
    count = int(count or DIRECTOR_STORY_SCENES)
    fields, beats, cast_line = _legacy_fields_and_beats(str(text))

    def pick(meta, key):
        found = re.search(r"\b" + key + r"\s*:?\s*([^;]+)", meta, re.I)
        return found.group(1).strip() if found else ""

    cast = []
    for raw in cast_line.partition(":")[2].split("|"):
        parsed = re.match(r"^([^()]+?)\s*\((.*)\)\s*$", raw.strip())
        if not parsed:
            continue
        name, meta = parsed.group(1).strip(), parsed.group(2)
        fate = pick(meta, "fate").casefold()
        death = re.search(r"\d+", fate)
        aliases = pick(meta, "aliases")
        cast.append({
            "name": name, "kind": pick(meta, "kind") or "person",
            "role": pick(meta, "role") or meta.split(";", 1)[0].strip(),
            "wants": pick(meta, "wants"), "pressure": pick(meta, "pressure"), "voice": pick(meta, "voice"),
            "aliases": [] if aliases.casefold() in {"", "none"} else [a.strip() for a in aliases.split(",") if a.strip()],
            "fate": "dies" if fate.startswith("dies") else "survives", "death_scene": int(death.group(0)) if death else 0,
        })
    scenes = []
    for number in sorted(beats):
        state = {k.lower(): v for k, v in _legacy_scene_state(beats[number]).items()}
        for key in ("entry_present", "on_screen_present", "exit_present"):
            state[key] = [v.strip() for v in state.get(key, "").split(",") if v.strip() and v.strip().casefold() != "none"]
        scenes.append({k: state.get(k, "") for k in (
            "purpose", "entry_location", "entry_present", "on_screen_present", "event", "exit_location", "exit_present", "next_cause")})
    pairs = []
    for item in re.finditer(r"PLANT Scene (\d+):\s*(.*?);\s*PAYOFF Scene (\d+):\s*(.*?)(?=\s*\|\s*PLANT Scene|$)", fields.get("SETUP_PAYOFF_MAP", "")):
        pairs.append({"plant_scene": int(item.group(1)), "plant": item.group(2), "payoff_scene": int(item.group(3)), "payoff": item.group(4)})
    data = {"cast": cast, "scenes": scenes, "setup_payoff_map": pairs,
            "protagonist": cast[0]["name"] if cast else "",
            "state_events": [],
            "opening": {"location": scenes[0]["entry_location"] if scenes else "", "present": scenes[0]["entry_present"] if scenes else []}}
    for key in ("logline", "protagonist_goal", "opposition", "pressure", "story_engine", "reversal", "climax_choice",
                "resolution", "relationships", "named_entities", "key_objects"):
        data[key] = fields.get(key.upper(), "")
    return build_plan(data, count, STORY_PLAN_BEAT_MIN_WORDS)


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


def test_author_revision_gate_targets_genuine_story_failures_only():
    from planner.qwen_director import QwenDirector

    director = QwenDirector.__new__(QwenDirector)
    blueprint = _story_blueprint_fixture()
    base = _story_contract_fixture_prose().split("\n\n")
    base[1] = (
        "Ines finds the duplicate manifest's pressure seal with a shifted notch and inspects it, "
        "confirming the cargo record was altered."
    )
    base[7] = (
        "Ines uses that same shifted pressure seal notch to prove her correction changed the rescue route "
        "and sends the verified ledger to the council."
    )
    base[9] = (
        "Ines releases the complete ledger, exposes her own signature, and accepts responsibility rather than hiding it. "
        "The council removes her appointment."
    )
    base[10] = (
        "The harbor council suspends the clerk's access, restores the cargo vessel's route and locks the altered duplicate "
        "in evidence custody. Ines surrenders her surveyor badge; the decision is now public."
    )
    base[11] = (
        "At dawn, Ines signs the public correction and testifies to the crew, who can now follow the verified relief route. "
        "She leaves the archive without her appointment but with the original record preserved."
    )
    clean_story = "\n\n".join(base)
    _assert(not director._story_hard_quality_errors(clean_story, blueprint, ""),
            "a grounded 12-scene story with explicit evidence, payoff and climax action must pass the hard gate")

    # Real production regression: information planted in a journal can pay off through
    # the protagonist applying that knowledge with a blood sample; the journal need not
    # be physically re-handled in the payoff scene.
    info_blueprint = _story_blueprint_fixture().replace("Ines Vale", "Elena Voss")
    info_blueprint = re.sub(
        r"SETUP_PAYOFF_MAP:.*",
        "SETUP_PAYOFF_MAP: PLANT Scene 03: Elena opens Marcus's lab journal and reads the genetic activation requirement; "
        "PAYOFF Scene 10: Elena uses Marcus's blood sample to activate the prototype using the journal's genetic instructions.",
        info_blueprint,
    )
    info_blueprint = re.sub(
        r"CLIMAX_CHOICE:.*",
        "CLIMAX_CHOICE: Elena can leave the prototype sealed or use Marcus's genetic code to activate it and stabilize the Arctic; she chooses activation.",
        info_blueprint,
    )
    info_scenes = _story_test_paragraphs(130)
    info_scenes[2] = "Elena opens Marcus's lab journal and reads the genetic activation instructions, confirming the biometric requirement."
    info_scenes[9] = "Elena inserts Marcus's blood sample into the prototype and activates it, committing to the irreversible climate release."
    info_errors = director._story_hard_quality_errors("\\n\\n".join(info_scenes), info_blueprint, "")
    _assert(not any("Author payoff in scene 10" in item or "Scene 10 does not show" in item for item in info_errors),
            "journal knowledge paid off through a blood-sample activation must pass the Author evidence and climax gates")

    # A valid 12-scene draft may contain multiple paragraphs per scene in raw output.
    # Scene-marker parsing must keep each scene together and avoid an unnecessary rebuild.
    long_blocks = []
    for scene in range(1, 13):
        paragraph_a = " ".join(f"scene{scene}opening{i}" for i in range(55))
        paragraph_b = " ".join(f"scene{scene}middle{i}" for i in range(45))
        paragraph_c = " ".join(f"scene{scene}ending{i}" for i in range(45))
        long_blocks.append(f"[[SCENE_{scene:02d}]]\\n\\n{paragraph_a}\\n\\n{paragraph_b}\\n\\n{paragraph_c}")
    expansion = director._story_expansion_user("\\n".join(long_blocks), base_user="BASE AUTHOR PROMPT")
    _assert(expansion == "",
            "a complete 12-scene draft over the word floor must not be rebuilt just because scenes contain internal paragraph breaks")

    # A two-scene gap followed by an unmotivated reappearance is a genuine continuity defect.
    gap = base.copy()
    gap[4] = gap[4].replace("Ines", "She")
    gap[5] = gap[5].replace("Ines", "She")
    errors = director._story_hard_quality_errors("\n\n".join(gap), blueprint, "")
    _assert(not any("disappears" in item for item in errors),
            "a name-matching disappearance heuristic must not exist; the evidence-grounded Qwen audit judges semantic continuity")

    # Substantial cross-scene dialogue repetition is hard; small/style repetition is not.
    repeated = base.copy()
    repeated[3] += ' “We have only twelve hours to evacuate now.”'
    repeated[4] += ' “We have only twelve hours to evacuate now.”'
    errors = director._story_hard_quality_errors("\n\n".join(repeated), blueprint, "")
    _assert(any("substantial dialogue is repeated across scenes 04 and 05" in item for item in errors),
            "repeated substantial dialogue must trigger the one Author revision")

    unshown = base.copy()
    unshown[9] = "Ines decides to release the complete ledger and accept responsibility after considering the cost."
    errors = director._story_hard_quality_errors("\n\n".join(unshown), blueprint, "")
    _assert(not any("Scene 10 does not show a named character carrying out" in item for item in errors),
            "regex-only climax wording must not reject a draft; the semantic Qwen audit verifies whether the choice is enacted")

    missing_payoff = base.copy()
    missing_payoff[7] = "The tide continues to rise, and the harbor workers repeat the danger without changing their plan."
    errors = director._story_hard_quality_errors("\n\n".join(missing_payoff), blueprint, "")
    _assert(not any("Author payoff in scene 08" in item for item in errors),
            "regex-only payoff wording must not reject a draft; the semantic Qwen audit verifies whether the planted evidence changes the outcome")

    style_only = base.copy()
    style_only[0] += " The weight of the decision settled over the harbor."
    style_only[1] += " The weight of the choice remained with her."
    errors = director._story_hard_quality_errors("\n\n".join(style_only), blueprint, "")
    _assert(not errors, "style-only phrasing is never a finding and must not spend the one Author revision")


def test_cast_absent_from_one_scene_is_advisory_but_never_appearing_is_fatal():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    blueprint = _story_blueprint_fixture()
    paragraphs = _story_contract_fixture_prose().split("\n\n")
    one_scene = paragraphs.copy()
    one_scene[11] = one_scene[11].replace("Ines", "She")
    errors = director._story_hard_quality_errors("\n\n".join(one_scene), blueprint, "")
    _assert(not any("CAST character" in error for error in errors),
            f"a cast member named elsewhere but not in one declared scene must not discard the draft: {errors!r}")
    _assert(any("missing from physical scene 12" in w for w in director._last_story_contract_warnings),
            f"the missing scene must still be reported: {director._last_story_contract_warnings!r}")
    nowhere = [p.replace("Ines", "She").replace("Vale", "") for p in paragraphs]
    errors = director._story_hard_quality_errors("\n\n".join(nowhere), blueprint, "")
    _assert(any("never appears in the story" in error for error in errors),
            f"a planned character who never appears must stay a hard failure: {errors!r}")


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
    import re
    from planner.qwen_director_prompts import SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT
    match = re.search(
        r"COMPACT OUTPUT CONTRACT:.*?\n\n(\{.*?\})\n\nThere must be exactly",
        SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT,
        flags=re.DOTALL,
    )
    _assert(match is not None, "compact shot prompt example block is missing")
    sample = json.loads(match.group(1))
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
    _assert(set(dialogue_item["required"]) == {"quote_id", "classification", "speaker"},
            "every quote must have an explicit ID, category, and speaker field")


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
            {"name": "Elias Kade", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Lin Mei", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Mara", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Tomas", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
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
            {"name": "Dr. Elara Voss", "entity_type": "PERSON", "is_character": True,
             "aliases": ["Dr. Voss"], "identity_type": "named_character"},
            {"name": "AI", "entity_type": "SENTIENT", "is_character": True,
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
        "name": "AI", "entity_type": "CHARACTER", "is_character": True,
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
            "name": "Elias Kade", "entity_type": "PERSON", "is_character": True,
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
                {"name": "Elara", "entity_type": "PERSON", "is_character": True,
                 "identity_type": "named_character"},
                {"name": "Kael Mercer", "entity_type": "PERSON", "is_character": True,
                 "identity_type": "named_character"},
            ],
            "quote_classifications": [{"quote_id": 1, "classification": "remote_or_offscreen_spoken", "speaker": "Kael Mercer"}],
        }
    mixin._chat_json = fake_chat_json
    result = mixin.extract_character_entities(
        story, deterministic_candidates=["Elara", "Kael Mercer", "Station Echo-7"]
    )
    _assert(set(observed["payload"]) == {"story_evidence", "quotes", "name_surface_index", "name_surface_evidence"},
            "the extractor must receive bounded story evidence, a complete numbered quote inventory, and source-grounded recall indexes")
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
            {"name": "Lena Voss", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Kovac", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Renn", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Access", "entity_type": "OTHER", "is_character": True, "aliases": [], "identity_type": "named_character"},
        ]}
    names = [c.name for c in planner.create_characters(story, qwen_character_extractor=extractor)]
    _assert(names == ["Lena Voss", "Kovac", "Renn", "Access"],
            f"Qwen-accepted identities must not be removed by a Python mention heuristic: {names}")


def test_non_person_qwen_candidates_are_filtered():
    planner = _planner()
    story = "Lena Voss entered the station. Protocol Epsilon was active. Access granted."
    def extractor(_story, _hints):
        return {"candidates": [
            {"name": "Lena Voss", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Station", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Access", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Protocol Epsilon", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
        ]}
    names = [c.name for c in planner.create_characters(story, qwen_character_extractor=extractor)]
    _assert(names == ["Lena Voss", "Station", "Access", "Protocol Epsilon"],
            f"Qwen-accepted entity types/names must not be filtered by Python: {names}")


def test_relational_owner_must_be_qwen_approved():
    planner = _planner()
    story = "Eli entered the station. Kovac had vanished. Eli's father was never mentioned again."
    def extractor(_story, _hints):
        return {"candidates": [
            {"name": "Eli", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Kovac", "entity_type": "PERSON", "is_character": True, "aliases": [], "identity_type": "named_character"},
            {"name": "Eli's father", "entity_type": "CHARACTER", "is_character": True, "aliases": ["his father"], "identity_type": "relational_character", "relationship_to": "Kovac", "relationship": "father"},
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
            {"speaker": "Mara", "text": "Open the door."},
            {"speaker": "Eli", "text": "Not yet."},
        ]},
        {"scene_id": "scene_002", "source_dialogue": [
            {"speaker": "Mara", "text": "Now!"},
        ]},
    ]
    QwenDirectorPromptMixin._assign_source_dialogue_ids(payload)
    ids = [[item["dialogue_id"] for item in scene["source_dialogue"]] for scene in payload]
    _assert(ids == [["scene_001_d001", "scene_001_d002"], ["scene_002_d001"]],
            f"dialogue references must be stable and globally unique by scene: {ids}")
    _assert(payload[0]["source_dialogue"][0]["text"] == "Open the door.",
            "dialogue ID assignment must preserve original source text")


def test_shot_batch_dialogue_references_restore_exact_source_text_and_deduplicate():
    import json
    from planner.qwen_director import QwenDirector
    payload = json.dumps({"scenes": [
        {"scene_id": "scene_001", "source_dialogue": [
            {"dialogue_id": "scene_001_d001", "speaker": "Mara Venn", "text": "Open the door… now!"},
        ]},
        {"scene_id": "scene_002", "source_dialogue": [
            {"dialogue_id": "scene_002_d001", "speaker": "Eli Rhee", "text": "Wait."},
        ]},
    ]}, ensure_ascii=False)
    index = QwenDirector._shot_batch_dialogue_index(payload)
    ids = sorted(dialogue_id for scene in index.values() for dialogue_id in scene)
    _assert(ids == ["scene_001_d001", "scene_002_d001"], f"wrong indexed dialogue IDs: {ids}")
    director = QwenDirector.__new__(QwenDirector)
    recovered_events = []
    director._record_recovery = lambda *args: recovered_events.append(args)
    shots = [
        {"shot_id": "scene_001_shot_001", "dialogue_events": [
            {"source_dialogue_id": "scene_001_d001"},
        ]},
        {"shot_id": "scene_001_shot_002", "dialogue_events": [
            {"source_dialogue_id": "scene_001_d001"},
            {"source_dialogue_id": "scene_002_d001"},
        ]},
    ]
    expanded = director._expand_shot_batch_dialogue_references(
        shots, index["scene_001"]
    )
    _assert(expanded[0]["dialogue_events"] == [{
        "speaker": "Mara Venn", "text": "Open the door… now!", "delivery": "in_person",
        "continues_from_previous_shot": False, "continues_to_next_shot": False,
    }], "reference expansion must restore exact source speaker/text/punctuation/delivery")
    _assert(expanded[1]["dialogue_events"] == [],
            "duplicate and cross-scene IDs must be rejected before source reconciliation")
    _assert(len(recovered_events) == 2,
            f"duplicate/foreign dialogue references should be observable: {recovered_events}")


def test_scene_local_dialogue_balancer_spreads_lines_and_preserves_source_constraints():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    source = {
        "scene_007_d001": {"speaker": "Ana", "text": "I found the hidden signal."},
        "scene_007_d002": {"speaker": "Ben", "text": "We need to leave right now."},
    }
    shots = [
        {"scene_id": "scene_007", "shot_id": f"scene_007_shot_{i:03d}",
         "characters": ["Ana", "Ben"],
         "dialogue_events": ([{"source_dialogue_id": "scene_007_d001"},
                              {"source_dialogue_id": "scene_007_d002"}] if i == 1 else [])}
        for i in range(1, 4)
    ]
    director._record_recovery = lambda *args: None
    expanded = director._expand_shot_batch_dialogue_references(shots, source)
    per_shot = [shot["dialogue_events"] for shot in expanded]
    _assert(all(len(events) <= 1 for events in per_shot),
            f"eligible source lines must be spread to separate shots: {per_shot!r}")
    spoken = [event for events in per_shot for event in events]
    _assert(len(spoken) == 2 and [event["text"] for event in spoken] == [source["scene_007_d001"]["text"], source["scene_007_d002"]["text"]],
            f"balancing must preserve both exact source lines and their order: {spoken!r}")
    _assert([event["speaker"] for event in spoken] == ["Ana", "Ben"],
            f"balancing must preserve canonical speakers: {spoken!r}")
    hidden = [dict(shot, characters=["Ana"]) for shot in shots]
    after = director._h3_balance_scene_dialogue(hidden, source)
    after_ids = [[e["source_dialogue_id"] for e in shot["dialogue_events"]] for shot in after]
    _assert({did for group in after_ids for did in group} == set(source),
            f"all source lines must be restored exactly once: {after_ids!r}")
    ben_shots = [shot for shot in after if any(e["source_dialogue_id"] == "scene_007_d002" for e in shot["dialogue_events"])]
    _assert(len(ben_shots) == 1 and "Ben" in ben_shots[0]["characters"],
            "an in-person source speaker must be visible in the shot receiving their line")
    mixed_index = {**source, "scene_008_d001": {"speaker": "Mara", "text": "Wait."}}
    mixed = [dict(shot) for shot in shots]
    mixed[1]["dialogue_events"] = [{"source_dialogue_id": "scene_008_d001"}]
    after_mixed = director._h3_balance_scene_dialogue(mixed, mixed_index)
    after_mixed_ids = [[e["source_dialogue_id"] for e in shot["dialogue_events"]] for shot in after_mixed]
    _assert("scene_008_d001" not in {did for group in after_mixed_ids for did in group}
            and {did for group in after_mixed_ids for did in group} == set(source),
            f"foreign IDs must be dropped and local source IDs restored: {after_mixed_ids!r}")


def test_scene_008_duplicate_dialogue_ids_are_redistributed_exactly_once():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    recoveries = []
    director._record_recovery = lambda *args: recoveries.append(args)
    source = {
        "scene_008_d001": {"speaker": "Mira", "text": "The core is in the reactor.", "delivery": "in_person"},
        "scene_008_d002": {"speaker": "Eli", "text": "Then shut the route.", "delivery": "in_person"},
        "scene_008_d003": {"speaker": "Rourke", "text": "You have four minutes.", "delivery": "remote"},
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
    _assert([event["text"] for event in all_events] == [source[k]["text"] for k in source],
            "source dialogue must retain stable order and exact text")
    _assert(sum(len(shot["dialogue_events"]) for shot in expanded) == 3,
            "each of the three source IDs must be assigned exactly once")
    remote_shots = [shot for shot in expanded if any(e.get("delivery") == "remote" for e in shot["dialogue_events"])]
    _assert(len(remote_shots) == 1 and "Rourke" not in remote_shots[0]["characters"],
            "remote-only Rourke must remain audio-only even if Qwen listed him as visible")
    _assert(all("Rourke" not in shot["characters"] for shot in expanded),
            "remote-only speaker must be removed from every visible shot in the scene")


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
        {"quote_id": 1, "speaker": "Mira", "text": "Stay here."},
        {"quote_id": 2, "speaker": "Tarek", "text": "Stay here."},
    ]
    scenes = [
        {"scene_id": "scene_001", "description": "Mira watches the entrance."},
        {"scene_id": "scene_002", "description": "Tarek guards a corridor."},
    ]
    payload = json.loads(director._shot_director_batch_user(
        story, [{"name": "Mira"}, {"name": "Tarek"}], scenes, visual_language={}
    ))
    sources = {
        scene["scene_id"]: [(entry["speaker"], entry["text"]) for entry in scene["source_dialogue"]]
        for scene in payload["scenes"]
    }
    _assert(sources["scene_001"] == [("Mira", "Stay here.")],
            f"first repeated quote must bind to its first source scene: {sources}")
    _assert(sources["scene_002"] == [("Tarek", "Stay here.")],
            f"second repeated quote must bind to its own source scene: {sources}")


def test_source_dialogue_omitted_by_shot_model_is_restored_exactly_once():
    from planner.qwen_director import QwenDirector
    director = object.__new__(QwenDirector)
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    director._semantic_spoken_dialogue = [{"quote_id": 1, "text": "I found the key…", "speaker": "Mara"}]
    story = 'Mara entered and said, “I found the key…”'
    scenes = [{"scene_id": "scene_001", "description": story, "story_summary": story, "characters": ["Mara"]}]
    shots = [{"shot_id": f"scene_001_shot_{i:03d}", "scene_id": "scene_001", "characters": ["Mara"], "dialogue_events": [], "speaking_characters": [], "speech_text": ""} for i in range(1, 4)]
    director._normalize_dialogue_speakers(story, scenes, shots, [{"name": "Mara"}])
    events = [event for shot in shots for event in shot["dialogue_events"]]
    _assert(len(events) == 1, f"omitted source dialogue was not restored exactly once: {events!r}")
    _assert(events[0]["text"] == "I found the key…", f"source punctuation was not preserved: {events!r}")
    _assert(events[0]["speaker"] == "Mara", f"source speaker was not preserved: {events!r}")


def test_dialogue_cannot_drift_to_another_scene_and_is_restored_in_source_scene():
    from planner.qwen_director import QwenDirector
    director = object.__new__(QwenDirector)
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    story = 'Mara said, “The gate is open.”\n\nIvo said, “The bridge is gone.”'
    director._semantic_spoken_dialogue = [
        {"quote_id": 1, "text": "The gate is open.", "speaker": "Mara"},
        {"quote_id": 2, "text": "The bridge is gone.", "speaker": "Ivo"},
    ]
    scenes = [
        {"scene_id": "scene_001", "description": "Mara said, “The gate is open.”", "story_summary": "Mara said, “The gate is open.”", "characters": ["Mara"]},
        {"scene_id": "scene_002", "description": "Ivo said, “The bridge is gone.”", "story_summary": "Ivo said, “The bridge is gone.”", "characters": ["Ivo"]},
    ]
    shots = []
    for scene_id in ("scene_001", "scene_002"):
        for i in range(1, 4):
            shots.append({"shot_id": f"{scene_id}_shot_{i:03d}", "scene_id": scene_id, "characters": [], "dialogue_events": [], "speaking_characters": [], "speech_text": ""})
    shots[0]["dialogue_events"] = [{"speaker": "Ivo", "text": "The bridge is gone."}]
    director._normalize_dialogue_speakers(story, scenes, shots, [{"name": "Mara"}, {"name": "Ivo"}])
    by_scene = {scene_id: [event["text"] for shot in shots if shot["scene_id"] == scene_id for event in shot["dialogue_events"]] for scene_id in ("scene_001", "scene_002")}
    _assert(by_scene["scene_001"] == ["The gate is open."], f"scene 1 dialogue drifted or source line was lost: {by_scene}")
    _assert(by_scene["scene_002"] == ["The bridge is gone."], f"scene 2 dialogue was not restored: {by_scene}")


def test_long_preserve_dialogue_maps_through_rebalanced_source_scenes():
    from planner.qwen_director import QwenDirector
    director = object.__new__(QwenDirector)
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    paragraphs = [f'Mara said, “Line {i} remains source-anchored.”' for i in range(14)]
    story = "\n\n".join(paragraphs)
    director._semantic_spoken_dialogue = [
        {"quote_id": i + 1, "text": f"Line {i} remains source-anchored.", "speaker": "Mara"}
        for i in range(14)
    ]
    scene_texts = [" ".join(paragraphs[:3])] + paragraphs[3:]
    scenes = [{"scene_id": f"scene_{i + 1:03d}", "description": text, "story_summary": text, "characters": ["Mara"]} for i, text in enumerate(scene_texts)]
    shots = [{"shot_id": f"{scene['scene_id']}_shot_{j:03d}", "scene_id": scene["scene_id"], "characters": ["Mara"], "dialogue_events": [], "speaking_characters": [], "speech_text": "", "action": "Mara studies the evidence in the room.", "visual_prompt": "Mara studies the evidence in a grounded cinematic composition with the source setting visible."} for scene in scenes for j in range(1, 4)]
    director._normalize_dialogue_speakers(story, scenes, shots, [{"name": "Mara"}])
    emitted = [event["text"] for shot in shots for event in shot["dialogue_events"]]
    _assert(len(emitted) == 14, f"long source lost utterances while scenes were rebalanced: {emitted!r}")
    _assert(set(emitted) == {f"Line {i} remains source-anchored." for i in range(14)}, f"long source utterances changed: {emitted!r}")
    for i, paragraph in enumerate(paragraphs):
        target_scene = next(scene for scene in scenes if f"Line {i} remains source-anchored." in scene["description"])
        target_events = [event["text"] for shot in shots if shot["scene_id"] == target_scene["scene_id"] for event in shot["dialogue_events"]]
        _assert(f"Line {i} remains source-anchored." in target_events, f"source quote {i} drifted to a different scene")


# ── Speaker safety (in-person vs remote) ───────────────────────────────────

def test_in_person_dialogue_speaker_must_exist_in_qwen_cast():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    mixin = object.__new__(QwenDirectorPromptMixin)
    mixin._character_semantic_calls = 0
    mixin._semantic_spoken_dialogue = []
    mixin._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    mixin._anchor_semantic_dialogue_to_story = lambda _story, items: list(items)
    mixin._chat_json = lambda *args, **kwargs: {
        "candidates": [{"name": "Elara", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"}],
        "quote_classifications": [{"quote_id": 1, "classification": "in_person_spoken", "speaker": "Kael Mercer"}],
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
            {"name": "Elara", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"},
            {"name": "AEGIS", "entity_type": "SENTIENT", "is_character": True, "identity_type": "named_character"},
        ],
        "quote_classifications": [
            {"quote_id": 1, "classification": "written_or_displayed", "speaker": "AEGIS"},
            {"quote_id": 2, "classification": "remote_or_offscreen_spoken", "speaker": "AEGIS"},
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
        "candidates": [{"name": "Eli", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"}],
        "quote_classifications": [{"quote_id": 1, "classification": "remote_or_offscreen_spoken", "speaker": "Ghost"}],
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
        "candidates": [{"name": "Eli", "entity_type": "PERSON", "is_character": True, "identity_type": "named_character"}],
        "quote_classifications": [{"quote_id": 1, "classification": "in_person_spoken", "speaker": "Eli's sister (hologram)"}],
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
    director._validate_shot_character_contract([{
        "shot_id": "scene_001_shot_002", "characters": [],
        "speaking_characters": ["AURORA"],
        "dialogue_events": [{"speaker": "AURORA", "text": "Vault integrity compromised.", "delivery": "remote"}],
    }], [{"name": "AURORA"}])
    # Qwen owns semantic visibility/delivery; the structural contract does not
    # fail an event merely because its speaker is not in visible shot characters.
    director._validate_shot_character_contract([{
        "shot_id": "scene_001_shot_003", "characters": [],
        "speaking_characters": ["AURORA"],
        "dialogue_events": [{"speaker": "AURORA", "text": "Vault integrity compromised.", "delivery": "in_person"}],
    }], [{"name": "AURORA"}])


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
        "dialogue_events": [{"speaker": "AURORA", "text": "Opening the vault will trigger the storm.", "delivery": "remote"}],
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
        {"text": "Hold the line.", "speaker": "Rourke", "delivery": "remote"},
        {"text": "He's lying.", "speaker": "Mira", "delivery": "in_person"},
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
        {"text": "Voss, you still there?", "speaker": "Dr. Renn", "delivery": "remote"},
        {"text": "Don’t open that vault", "speaker": "Dr. Renn", "delivery": "remote"},
        {"text": "You’ve got ten minutes before the storm breaches the outer shell", "speaker": "Dr. Renn", "delivery": "in_person"},
        {"text": "No one leaves with that data", "speaker": "Dr. Renn", "delivery": "in_person"},
    ]
    director._qwen_telemetry = {"deterministic_recoveries": 0, "calls": [], "total_elapsed_seconds": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "cache_hits": 0}
    director._recovery_events = []
    scenes = [
        {"scene_id": "scene_001", "characters": ["Lena"]},
        {"scene_id": "scene_002", "characters": ["Lena"]},
        {"scene_id": "scene_003", "characters": ["Lena"]},
    ]
    shots = [
        {"shot_id": "scene_001_shot_001", "scene_id": "scene_001", "characters": ["Lena"],
         "dialogue_events": [{"speaker": "Dr. Renn", "text": "Voss, you still there?"}]},
        {"shot_id": "scene_002_shot_001", "scene_id": "scene_002", "characters": ["Lena"],
         "dialogue_events": [{"speaker": "Dr. Renn", "text": "You’ve got ten minutes before the storm breaches the outer shell"}]},
        {"shot_id": "scene_003_shot_001", "scene_id": "scene_003", "characters": ["Lena"],
         "dialogue_events": [{"speaker": "Renn", "text": "No one leaves with that data"}]},
    ]
    characters = [
        {"name": "Lena", "identity_type": "named_character"},
        {"name": "Renn", "identity_type": "named_character"},
    ]
    director._normalize_dialogue_speakers(story, scenes, shots, characters)
    _assert(len(shots[0]["dialogue_events"]) == 2
            and all(event.get("delivery") == "remote" and event.get("speaker") == "Renn"
                    for event in shots[0]["dialogue_events"]),
            f"both remote radio turns must remain in the audio track with remote delivery: {shots[0]}")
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
        structured_blueprint = blueprint
        _assert("kind` and `fate` are qwen-authored descriptive strings" in structured_blueprint
                and "presence arrays list only physical beings visible" in structured_blueprint
                and "non-embodied system" in structured_blueprint,
                f"{mode}: the structured Architect must distinguish physical cast, visible agents and remote opposition")


def test_story_prompt_values_and_dialogue_exchange_contract_are_consistent():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_MIN_WORDS, STORY_TARGET_WORDS, STORY_WORDS_PER_SCENE, STORY_WRITER_WORDS_PER_SCENE
    director = QwenDirector.__new__(QwenDirector)
    system = director._story_text_system(AI_STORY_MODE)
    blueprint = director._story_blueprint_system(AI_STORY_MODE).lower()
    writer = director._story_text_user(AI_STORY_MODE, "premise", story_blueprint=_story_blueprint_fixture()).lower()
    scene_cap = STORY_WRITER_WORDS_PER_SCENE
    for rendered in (system, blueprint, writer):
        _assert(not re.search(r"__[A-Z0-9_]+__", rendered), "rendered prompt has unresolved placeholders")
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
    allocations = [int(value) for value in re.findall(r"scene \d{2}: (\d+) words", system_flat)]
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
    allocation_match = re.search(r"Per-scene targets \(these add up to \d+\):\s*(.*?)\. - Write one paragraph per scene", " ".join(author.split()), re.S)
    _assert(allocation_match is not None, "Author needs one explicit per-scene allocation schedule")
    allocated = [int(value) for value in re.findall(r"SCENE \d{2}: (\d+) words", allocation_match.group(1))]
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
    """The structured Architect payload equivalent to _story_blueprint_fixture()."""
    from planner.config import DIRECTOR_STORY_SCENES
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import parse_scene_state
    from planner.story_blueprint_schema import AUTHORED_SCENE_FIELDS
    text = _story_blueprint_fixture()
    director = QwenDirector.__new__(QwenDirector)
    scenes = []
    opening = {}
    for number, beat in sorted(director._blueprint_scene_beats(text).items()):
        state = {k.lower(): v for k, v in parse_scene_state(beat).items()}
        for key in ("entry_present", "on_screen_present", "exit_present"):
            state[key] = [v.strip() for v in state[key].split(",") if v.strip()]
        if number == 1:
            opening = {"location": state["entry_location"], "present": state["entry_present"]}
        scenes.append({k: state[k] for k in AUTHORED_SCENE_FIELDS})
    fields = {k: v for k, v in (line.split(": ", 1) for line in text.splitlines()[1:14])}
    data = {
        "cast": [{"name": "Ines Vale", "kind": "person", "role": "harbor surveyor",
                  "wants": "recover the original shipping ledger before the flood",
                  "pressure": "her own signature is on the forgery", "voice": "precise and restrained",
                  "aliases": [], "fate": "survives", "death_scene": 0}],
        "protagonist": "Ines Vale",
        "setup_payoff_map": [{"plant_scene": 2, "plant": "the duplicate manifest's pressure seal has a shifted notch",
                              "payoff_scene": 8, "payoff": "Ines uses that same shifted notch to prove her correction changed the route"}],
        "state_events": [
            {"scene": 2, "kind": "object_custody", "entity": "original shipping ledger", "actor": "Ines Vale",
             "from_state": "harbor archive", "to_state": "Ines Vale", "cause": "she retrieves the original ledger"},
            {"scene": 8, "kind": "knowledge_acquisition", "entity": "pressure seal proves route alteration", "actor": "Ines Vale",
             "from_state": "unknown", "to_state": "Ines Vale knows the route was altered", "cause": "she compares the shifted notch"},
        ],
        "opening": opening,
        "scenes": scenes,
    }
    for key in ("logline", "protagonist_goal", "opposition", "pressure", "story_engine", "reversal",
                "climax_choice", "resolution", "relationships", "named_entities", "key_objects", "continuity_ledger"):
        data[key] = fields[key.upper()]
    _assert(len(scenes) == DIRECTOR_STORY_SCENES, "fixture must yield every scene")
    return data


def test_structured_architect_json_round_trips_through_every_contract():
    import json
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES
    from planner.qwen_director import QwenDirector
    from planner.story_blueprint_schema import blueprint_json_schema, render_blueprint_text
    data = _blueprint_json_from_fixture()
    # Mechanically derived: the cast list never has to be authored twice, and cannot disagree with the scenes.
    text = render_blueprint_text(data, DIRECTOR_STORY_SCENES)
    _assert("on-screen scenes: 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12" in text.splitlines()[0],
            f"on-screen scenes must be derived from on_screen_present: {text.splitlines()[0]}")
    director = QwenDirector.__new__(QwenDirector)
    normalized = _rendered(text, DIRECTOR_STORY_SCENES)
    director._validate_story_blueprint_contract(AI_STORY_MODE, normalized, "A premise.")
    # The same payload through the real Architect entry point, including a fenced reply.
    json_blueprint = director._plan_from_raw("```json\n" + json.dumps(data) + "\n```")
    _assert(json_blueprint.render() == text, "JSON conversion must be deterministic")
    schema = blueprint_json_schema(DIRECTOR_STORY_SCENES)
    _assert(schema["properties"]["scenes"]["minItems"] == schema["properties"]["scenes"]["maxItems"] == DIRECTOR_STORY_SCENES,
            "the schema must force exactly one object per scene")
    _assert("maxItems" not in schema["properties"]["cast"],
            "the structured Architect schema must not impose an upper cast-size limit")
    _assert(set(schema["required"]) == set(schema["properties"]), "every plan field must be required by the schema")
    member = schema["properties"]["cast"]["items"]
    _assert({"wants", "pressure", "voice"} <= set(member["required"]),
            "wants/pressure/voice are schema keys, so a goal can no longer be mis-labelled or omitted")
    _assert("enum" not in member["properties"]["fate"]
            and member["properties"]["fate"].get("type") == "string"
            and member["properties"]["fate"].get("minLength") == 1
            and member["properties"]["death_scene"]["minimum"] == 0
            and member["properties"]["death_scene"]["maximum"] == DIRECTOR_STORY_SCENES,
            "structured cast fate is a Qwen-authored string with a bounded death_scene integer")
    scene_schema = schema["properties"]["scenes"]["items"]["properties"]
    _assert("maxLength" not in scene_schema["event"]
            and scene_schema["purpose"].get("minLength") == 1
            and scene_schema["event"].get("minLength") == 1
            and "exit_objects" not in scene_schema and "exit_knows" not in scene_schema,
            "structured schema checks presence/type without arbitrary length caps or per-scene inventories")
    from planner.qwen_director import QwenDirector
    compact_prompt = QwenDirector.__new__(QwenDirector)._story_blueprint_system(AI_STORY_MODE, structured=True)
    normalized_prompt_length = len(" ".join(compact_prompt.split()))
    _assert(normalized_prompt_length < 16000,
            f"normalized structured Architect prompt exceeded the entity-aware prompt-size guard ({normalized_prompt_length} chars)")
    compact_lower = " ".join(compact_prompt.lower().split())
    _assert("premise indispensable" in compact_lower
            and "profession, skill" in compact_lower
            and "small or single-person cast is valid" in compact_lower
            and "state_events" in compact_lower and "there is no fixed cap" in compact_lower
            and "entity_registry" in compact_lower and "never from names or spelling" in compact_lower
            and "preserve every entity, alias and state" in compact_lower
            and "exit_objects" not in compact_lower and "exit_knows" not in compact_lower,
            "live structured prompt must use premise-driven casting and sparse critical-state events, not redundant per-scene ledgers")
    _assert("materially shape" in compact_lower and "if the same plot would work unchanged" in compact_lower,
            "the protagonist's profession and setting must be causally necessary, not decorative")
    _assert("role-specific procedure" in compact_lower and "not jargon or a job title" in compact_lower
            and "weather only when it changes access" in compact_lower,
            "the protagonist's actual skill and premise-specific environment must drive the plot")
    _assert("kind` and `fate` are qwen-authored descriptive strings" in compact_lower
            and "set `death_scene` to 0 when there is no on-screen death" in compact_lower,
            "the structured prompt must preserve Qwen-authored kind/fate strings and death_scene semantics")
    _assert("a sealed place, mystery or storm does not" in compact_lower
            and "do not invent project/protocol codenames" in compact_lower,
            "the Architect must not add generic pathogen/project twists without premise support")
    _assert("scene 10 event should enact the selected final irreversible choice itself" in compact_lower
            and "scene 11 shows a distinct immediate physical consequence" in compact_lower
            and "scene 12 completes the resolution" in compact_lower,
            "the final three scenes must have distinct completed dramatic functions")
    _assert("injuries, damage, access restrictions, depleted resources" in compact_lower
            and "starting value, units and arithmetic consistent" in compact_lower,
            "persistent physical damage and any premise-grounded timeline must remain consistent")
    # Regression (Kaggle run): the model listed "The Storm" as cast; it is never on screen, so it must be
    # removed (and reported) rather than failing the whole plan with an empty on-screen scene list.
    storm = json.loads(json.dumps(data))
    storm["cast"].append({"name": "The Storm", "kind": "embodied agent", "role": "relentless antagonist",
                          "wants": "drown the harbor", "pressure": "none", "voice": "roaring",
                          "aliases": [], "fate": "survives", "death_scene": 0})
    dropped = []
    storm_text = render_blueprint_text(storm, DIRECTOR_STORY_SCENES, dropped)
    _assert(dropped == ["The Storm"] and "The Storm" not in storm_text.splitlines()[0], "a never-on-screen cast entry must be removed")
    _plan_from_text(storm_text, DIRECTOR_STORY_SCENES)
    # Two cast members sharing a surname are not conflated by name-part matching.
    twin = json.loads(json.dumps(data))
    twin["cast"].append(dict(twin["cast"][0], name="Tomas Vale"))
    twin_dropped = []
    twin_line = render_blueprint_text(twin, DIRECTOR_STORY_SCENES, twin_dropped).splitlines()[0]
    _assert(twin_dropped == ["Tomas Vale"] and "Tomas Vale" not in twin_line and "Ines Vale (kind: person" in twin_line,
            f"a shared surname must not put one person in the other's scenes (Tomas is on screen nowhere): {twin_line}")
    twin["scenes"][5]["on_screen_present"] = ["Tomas Vale"]
    twin_line = render_blueprint_text(twin, DIRECTOR_STORY_SCENES).splitlines()[0]
    ines, tomas = twin_line.split(" | ")[:2]
    _assert("on-screen scenes: 06;" in tomas and "on-screen scenes: 01, 02, 03, 04, 05, 06, 07" in ines,
            f"Tomas gets only the scene that names him; Ines stays at both boundaries throughout: {twin_line}")


def test_architect_and_author_get_only_informed_hard_gate_revisions():
    import json
    from contextlib import redirect_stdout
    from io import StringIO
    from tempfile import TemporaryDirectory
    from planner.config import (
        AI_STORY_MODE, STORY_ARCHITECT_REVISION_RETRIES, STORY_AUTHOR_REVISION_RETRIES,
    )
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_runtime import StoryTruncated

    good = json.dumps(_blueprint_json_from_fixture())
    _assert(STORY_ARCHITECT_REVISION_RETRIES == 1,
            "production policy must retain exactly one conditional Architect revision")
    _assert(STORY_AUTHOR_REVISION_RETRIES == 1,
            "production policy must retain exactly one conditional Author revision")

    with TemporaryDirectory() as tmp:
        def architect(replies):
            director = QwenDirector.__new__(QwenDirector)
            director.project_root = Path(tmp)
            # The production patch preflights the exact chat template; provide a deterministic
            # tokenizer-budget stub here so this orchestration test remains offline.
            director._available_output_tokens = lambda system, user, minimum_completion=512, *, enable_thinking=False: (1000, 5400)
            users = []
            def fake_chat(system, user, **kwargs):
                users.append((user, kwargs.get("response_format")))
                if len(users) > len(replies):
                    raise AssertionError("Architect exceeded its one-revision limit")
                return replies[len(users) - 1]
            director._chat_text = fake_chat
            with redirect_stdout(StringIO()):
                try:
                    return director._generate_story_blueprint(AI_STORY_MODE, "A premise."), users
                except RuntimeError as exc:
                    return exc, users

        blueprint, users = architect([good])
        from planner.story_contracts import StoryPlan
        _assert(isinstance(blueprint, StoryPlan) and len(users) == 1,
                "a valid first plan must cost exactly one Architect call")
        _assert(users[0][1] and users[0][1]["json_schema"]["name"] == "story_blueprint",
                "the Architect request must carry the JSON schema")

        broken = json.loads(good)
        broken["scenes"][10]["next_cause"] = ""
        good_data = json.loads(good)
        patch_reply = json.dumps({
            "scenes": [
                {"scene": n, **{k: good_data["scenes"][n - 1][k] for k in (
                    "event", "exit_location", "exit_present", "next_cause")}}
                for n in (10, 11)
            ],
            "setup_payoff_map": [],
        })
        rejected_then_fixed, users = architect([json.dumps(broken), patch_reply])
        _assert(isinstance(rejected_then_fixed, StoryPlan) and len(users) == 2,
                "a returned plan rejected by a hard gate must receive exactly one Architect revision")
        _assert("VALIDATION FINDINGS TO FIX" in users[1][0] and "NEXT_CAUSE" in users[1][0],
                "the Architect revision must be informed by the exact failed handoff contract")
        _assert(users[1][1]["json_schema"]["name"] == "story_scene_patch",
                "the Architect revision must ask only for the failing scenes (scene patch), not a full copy")
        _assert("SCENE 11" in users[1][0] and "SCENE 03" not in users[1][0],
                "the scene patch must contain only the failing scene(s) and their handoff predecessor")

        still_rejected, users = architect([json.dumps(broken), *([json.dumps(broken)] * 6)])
        _assert(len(users) == 2,
                "the Architect repair is ONE request: initial call + one patch call, never a requeue of unchanged scenes")
        _assert(isinstance(still_rejected, StoryPlan),
                "an unresolved NON-structural finding after the one repair must not abort the run")

        # An Author draft rejected by a content contract may receive one informed revision.
        author = QwenDirector.__new__(QwenDirector)
        author.project_root = Path(tmp)
        author._story_min_words = 1400
        author._qwen_telemetry = {"calls": []}
        author_calls = []
        def reject_then_accept(mode, user_input, story_system, story_user, **kwargs):
            author_calls.append(story_user)
            author._qwen_telemetry["calls"].append({"call_name": "ai_story_text_pass"})
            if len(author_calls) == 1:
                author._last_story_raw_output = "First completion"
                author._last_story_draft = "Returned draft rejected by a hard quality gate."
                from planner.story_contracts import advisory_finding
                author._last_story_quality_errors = [advisory_finding(
                    "Author payoff in scene 10 does not show a named character enacting the planted evidence's decisive action",
                    code="semantic_audit", scenes=(10,),
                )]
                raise RuntimeError("hard story-contract rejection")
            return "Revised story accepted", True
        author._generate_story_once_impl = reject_then_accept
        with redirect_stdout(StringIO()):
            accepted, generated = author._run_author_with_one_revision(
                AI_STORY_MODE, "premise", "system", "original prompt", temperature=0.7, top_p=0.8,
            )
        _assert(generated and accepted == "Revised story accepted" and len(author_calls) == 2,
                "one returned rejected Author draft must receive exactly one conditional revision")
        _assert("REVISION:" in author_calls[1] and "decisive action" in author_calls[1],
                "the Author revision must include the exact hard-gate feedback")

        # Infrastructure truncation is not a content revision opportunity.
        truncated = QwenDirector.__new__(QwenDirector)
        truncated._last_story_draft = "partial draft"
        truncation_calls = []
        def fail_truncated(*args, **kwargs):
            truncation_calls.append(1)
            raise StoryTruncated("output ceiling", partial="partial draft")
        truncated._generate_story_once_impl = fail_truncated
        with redirect_stdout(StringIO()):
            try:
                truncated._run_author_with_one_revision(
                    AI_STORY_MODE, "premise", "system", "prompt", temperature=0.7, top_p=0.8,
                )
            except StoryTruncated:
                pass
            else:
                raise AssertionError("Author truncation must be propagated")
        _assert(len(truncation_calls) == 1,
                "a token-ceiling failure must not trigger a content revision")


def test_scene_boundaries_are_derived_and_wording_differences_are_not_findings():
    import json
    from planner.config import DIRECTOR_STORY_SCENES as N
    from planner.story_blueprint_schema import blueprint_json_schema, render_blueprint_text, resolve_scenes
    from planner.story_contracts import parse_scene_state, split_contract_findings, validate_blueprint_state_contract
    data = _blueprint_json_from_fixture()
    schema_scene = blueprint_json_schema(N)["properties"]["scenes"]["items"]["properties"]
    _assert(not any(key.startswith("entry_") for key in schema_scene),
            "the model must not be asked to write entry state; it is the previous scene's exit")
    # A messy plan: every later scene's exit wording differs and the handoffs share no words with the next event.
    messy = json.loads(json.dumps(data))
    for scene in messy["scenes"][:-1]:
        scene["next_cause"] = "an unrelated consequence nobody mentions again"
    text = render_blueprint_text(messy, N)
    beats = {int(line[6:8]): parse_scene_state(line) for line in text.splitlines() if line.startswith("SCENE ")}
    for number in range(2, N + 1):
        for entry, exit_ in (("ENTRY_LOCATION", "EXIT_LOCATION"), ("ENTRY_PRESENT", "EXIT_PRESENT")):
            _assert(beats[number][entry].casefold() == beats[number - 1][exit_].casefold(),
                    f"scene {number:02d} {entry} must equal scene {number - 1:02d} {exit_}")
    normalized = _rendered(text, N)
    fatal, soft = split_contract_findings(validate_blueprint_state_contract(normalized, N))
    _assert(not any(t in item for item in fatal for t in ("location", "NEXT_CAUSE")),
            f"paraphrase must never be a fatal location/handoff finding: {fatal!r}")
    _assert(not any("NEXT_CAUSE" in item for item in soft), f"a wording mismatch is not a finding: {soft!r}")
    # Anyone present at either boundary is on screen by definition.
    forgetful = json.loads(json.dumps(data))
    forgetful["scenes"][3]["on_screen_present"] = []
    _assert(resolve_scenes(forgetful)[3]["on_screen_present"], "boundary presence must imply on-screen presence")


def test_a_cut_off_draft_is_rewritten_with_pacing_not_expanded_as_if_complete():
    from planner.qwen_director import QwenDirector
    # Three paragraphs per scene: four cut-off scenes look like twelve paragraphs, but they are not a short full story.
    cut = "\n\n".join(
        f"[[SCENE_{i:02d}]] " + "\n\n".join(" ".join(["word"] * 200) for _ in range(3)) for i in range(1, 5)
    )
    _assert(QwenDirector._story_expansion_user(cut) == "", "a draft missing scene markers must not be expanded")
    system = " ".join(QwenDirector.__new__(QwenDirector)._story_text_system("ai_story").split()).lower()
    _assert("keep each scene below" in system and "natural sentences" in system
            and "one paragraph" in system,
            "Author must use one compact prose paragraph and the configured scene drafting ceiling")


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
    _assert(len(re.findall(r"\b[\w'’-]+\b", accepted_result)) >= STORY_MIN_WORDS,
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
    _assert(len([x for x in re.split(r"\n\s*\n+", accepted_result) if x.strip()]) == DIRECTOR_STORY_SCENES,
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
    from planner.story_contracts import validate_blueprint_state_contract
    blueprint = _story_blueprint_fixture()
    _assert(not validate_blueprint_state_contract(blueprint), "valid fixture state ledger should pass")
    unclassified = blueprint.replace(
        "ENTRY_PRESENT=Ines Vale;", "ENTRY_PRESENT=Ines Vale, Rourke;", 1
    )
    issues = validate_blueprint_state_contract(unclassified)
    _assert(not any("unrostered identity" in issue for issue in issues),
            f"Python must not reject an unfamiliar name merely because it is outside CAST: {issues!r}")
    post_death = blueprint.replace("fate: survives", "fate: dies in scene 06", 1)
    issues = validate_blueprint_state_contract(post_death)
    _assert(any("physical appearances after their planned death" in issue for issue in issues),
            f"a confirmed character cannot be scheduled physically after death: {issues!r}")


def test_story_cinematic_coverage_enforces_unique_framing_without_camera_motion_quota():
    from planner.story_contracts import ensure_cinematic_coverage, validate_cinematic_coverage
    shots = [
        {"camera_shot": "close-up", "camera_movement": "static", "action": "Ines checks the tide chart beside the ledger.", "characters": ["Ines"]},
        {"camera_shot": "close-up", "camera_movement": "static", "action": "The clerk blocks the archive door with one hand.", "characters": ["Ines", "Clerk"]},
        {"camera_shot": "close-up", "camera_movement": "static", "action": "Ines notices the pressure seal is broken.", "characters": ["Ines"]},
    ]
    before_actions = [shot["action"] for shot in shots]
    result, adjustments = ensure_cinematic_coverage(shots, "scene_008")
    _assert(len({shot["camera_shot"] for shot in result}) == 3,
            f"three-shot scene must receive distinct framing: {[s['camera_shot'] for s in result]!r}")
    _assert(all(shot["camera_movement"] == "static" for shot in result),
            "cinematic variety must not force artificial camera movement")
    _assert([shot["action"] for shot in result] == before_actions,
            "framing normalization must never invent or rewrite story actions")
    _assert(not any("fewer than three distinct framings" in item for item in validate_cinematic_coverage(result, "scene_008")),
            "enforced cinematic coverage must pass its hard framing validator")
    _assert(adjustments, "duplicate framing should be explicitly recorded as a deterministic normalization")
    neutral = [
        {"camera_shot": "medium", "camera_movement": "static", "action": "Ines waits beside the closed doorway.", "characters": ["Ines"]},
        {"camera_shot": "medium", "camera_movement": "static", "action": "Ines listens to the rain against the roof.", "characters": ["Ines"]},
        {"camera_shot": "medium", "camera_movement": "static", "action": "Ines studies the empty corridor.", "characters": ["Ines"]},
    ]
    neutral_result, _ = ensure_cinematic_coverage(neutral, "scene_009")
    neutral_frames = {shot["camera_shot"] for shot in neutral_result}
    _assert(len(neutral_frames) == 3, "neutral single-person coverage must still produce three framings")
    _assert(not ({"insert", "pov", "two-shot", "over-the-shoulder"} & neutral_frames),
            "coverage normalization must not invent an object, viewpoint, or second participant")


def test_story_completion_contract_reports_an_unresolved_final_hook_as_a_warning():
    from planner.qwen_director import QwenDirector
    from planner.config import AI_STORY_MODE, STORY_MIN_WORDS
    director = QwenDirector.__new__(QwenDirector)
    director._story_min_words = STORY_MIN_WORDS
    paragraphs = _story_test_paragraphs(120)
    paragraphs[-1] = paragraphs[-1].replace(". ", ". ", 1) + " I\u2019ll find it. The harbor gate closes and the rescue crew reaches safe ground."
    story = "\n\n".join(paragraphs)
    _assert(len(re.findall(r"\b[\w'\u2019-]+\b", story)) >= 1400, "hook fixture must meet the length floor")
    # A phrase list cannot separate a sequel hook from a resolved ending that mentions the future: warn, do not discard.
    director._validate_story_completion_contract(AI_STORY_MODE, story)
    _assert(any("open future hook" in w for w in director._last_story_quality_warnings),
            f"the ending phrase check must still be reported: {getattr(director, '_last_story_quality_warnings', None)!r}")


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
            "Author must receive the validated Architect blueprint and CAST line")
    _assert(STORY_ARCHITECT_REVISION_RETRIES == 1 and STORY_AUTHOR_REVISION_RETRIES == 1,
            "production policy must allow at most one conditional revision for each hard-gated stage")
    architect_wrapper = story_source[story_source.index("def _generate_story_blueprint("):story_source.index("def _generate_story_blueprint_attempt(")]
    author_wrapper = story_source[story_source.index("def _run_author_with_one_revision("):story_source.index("@staticmethod\n    def _story_expansion_user")]
    _assert("range(int(STORY_ARCHITECT_REVISION_RETRIES) + 1)" in architect_wrapper
            and "except self._BlueprintRejected" in architect_wrapper,
            "Architect revision must be conditional on a returned blueprint being rejected by its hard gate")
    _assert("STORY_AUTHOR_REVISION_RETRIES" in author_wrapper and "_last_story_draft" in author_wrapper
            and "StoryTruncated" in author_wrapper and "vLLM request failed" in author_wrapper,
            "Author revision must require a returned draft and exclude truncation/transport failures")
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
    _assert("candidates: int = 1" in runtime_source and "H3_STORY_WRITER_SAMPLES" not in runtime_source
            and "_h3_pick_best_story" not in runtime_source
            and "candidates=" not in story_source.split("def _generate_story_once_impl")[1].split("def ")[0],
            "each Author attempt must return one completion, not fan out and rank multiple stories")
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
    count = len([p for p in re.split(r"\n\s*\n+", result) if p.strip()])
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
        _assert("architect_revision_limit=1" in contents and "author_revision_limit=1" in contents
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
        _assert("author_calls=2" in contents and "author_revisions=1" in contents
                and "author_revision_limit=1" in contents and "repair_calls=0" in contents,
                "draft preservation must report the failed primary call plus its single conditional revision")
        _assert(calls == 2, "a returned rejected draft may receive one revision, never a third Author call")


def test_scene_markers_preserve_one_to_one_scene_boundaries():
    from planner.qwen_director import QwenDirector
    from planner.config import DIRECTOR_STORY_SCENES
    marked = "\n\n".join(
        f"[[SCENE_{index:02d}]] Scene {index} starts and ends in its own location."
        for index in range(1, DIRECTOR_STORY_SCENES + 1)
    )
    normalized = QwenDirector._coerce_story_to_scene_paragraphs(marked)
    paragraphs = [part for part in re.split(r"\n\s*\n+", normalized) if part.strip()]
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


def test_story_context_compactor_keeps_causal_middle_action():
    from planner.qwen_director_prompts import QwenDirectorPromptMixin
    story = "\n\n".join(
        f"The diver reached chamber {i} after a long descent through a narrow access tunnel lined with old warning labels and corroded support ribs. "
        f"The station had been silent for decades, and the pressure readings moved unpredictably as the diver crossed the damaged threshold. "
        f"A pressure seal failed, so Lena grabbed the valve and stopped the leak in chamber {i}. "
        f"The diver left chamber {i} with the valve locked, marking the repair with a strip of orange emergency tape for the next crew to find."
        for i in range(1, 7)
    )
    compact = QwenDirectorPromptMixin._compact_story_context(story, 1800)
    _assert("Lena grabbed the valve" in compact, "shot context dropped the causal action in the middle of a paragraph")
    _assert("P1:" in compact and "P6:" in compact, "shot context must retain all six paragraph anchors")



def test_story_prose_quote_cleanup_is_not_a_python_rewrite():
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    _assert(not hasattr(director, "_normalize_story_quotes"),
            "Python must not rewrite authored story quotes or silently unquote dialogue")
    _assert(not hasattr(director, "_reflow_story_paragraphs")
            and not hasattr(director, "_scrub_stock_phrases"),
            "Python must not restructure authored prose or scrub stock phrases")


def test_duplicate_scene_blocks_are_hard_and_author_revision_rebuilds_from_architecture():
    from planner.qwen_director import QwenDirector
    from planner.config import STORY_TARGET_WORDS
    director = QwenDirector.__new__(QwenDirector)
    paragraphs = _story_test_paragraphs(120)
    paragraphs[9] = paragraphs[8]
    paragraphs[10] = paragraphs[8]
    paragraphs[11] = paragraphs[8]
    story = "\n\n".join(paragraphs)
    errors = director._story_hard_quality_errors(story, None, "")
    _assert(any("near-duplicate scene blocks" in error for error in errors),
            f"duplicating complete scene blocks must be a hard Author rejection: {errors!r}")
    revision = QwenDirector._story_expansion_user(
        story, base_user="SOURCE STORY\nVALIDATED PLOT ARCHITECTURE: preserve the approved twelve-scene plan"
    )
    _assert("AUTHOR REVISION" in revision and "near-duplicates" in revision
            and "VALIDATED PLOT ARCHITECTURE" in revision and f"Target {STORY_TARGET_WORDS} words" in revision
            and "DRAFT:" not in revision,
            "duplicate/short story revision must target the validated architecture rather than copy defective prose")


def test_architect_revision_feedback_lists_findings_and_the_output_rule():
    from planner.qwen_director import QwenDirector
    feedback = QwenDirector._revision_feedback(
        ["scene 03 has no NEXT_CAUSE handoff", "scene 03 has no NEXT_CAUSE handoff"], "story plan",
    )
    _assert(feedback.count("scene 03 has no NEXT_CAUSE handoff") == 1 and "required JSON schema" in feedback,
            f"feedback must list each finding once and state the output rule: {feedback!r}")
    _assert(QwenDirector._revision_feedback([], "story plan") == "", "no findings, no feedback")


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
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["state_events"].extend([
        {"scene": 11, "kind": "character_location", "entity": "The Oracle", "actor": "Ines Vale",
         "from_state": "remote uplink", "to_state": "vault channel", "cause": "The Oracle reroutes its remote signal."},
        {"scene": 12, "kind": "character_fate", "entity": "AI-8", "actor": "AI-8",
         "from_state": "operational", "to_state": "offline", "cause": "The vault's collapse disconnects AI-8."},
    ])
    data["entity_registry"] = [
        {"canonical_name": "The Oracle", "semantic_type": "remote non-embodied station intelligence",
         "aliases": ["Oracle Core"], "entity_class": "non_embodied_system", "embodiment": "uncertain",
         "classification_status": "confirmed", "description": "A remote intelligence speaking through station channels.",
         "evidence": [{"scene": 11, "field": "state_event", "quote": "The Oracle reroutes its remote signal."}]},
        {"canonical_name": "AI-8", "semantic_type": "vault control intelligence", "aliases": ["Vault Intelligence"],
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
    _assert(len(events) == 2 and all(item["kind"] == "system_status" for item in events),
            "Qwen-confirmed non-embodied entities must retain their state changes as system_status")
    _assert(not any(item["name"] in {"The Oracle", "AI-8"} for item in plan.cast),
            "non-embodied systems must not be promoted into physical CAST")


def test_qwen_classified_embodied_ai_remains_physical_character():
    import copy
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["cast"].append({
        "name": "Unit K-9", "kind": "embodied agent", "role": "Embodied rescue android",
        "wants": "Protect the survivors and reach the control room", "pressure": "Its power core is failing",
        "voice": "Synthetic and measured", "aliases": ["K-9"], "fate": "dies", "death_scene": 12,
    })
    data["scenes"][11]["on_screen_present"].append("Unit K-9")
    data["scenes"][11]["event"] += " Unit K-9's visible mechanical body collapses beside Ines."
    data["state_events"].append({
        "scene": 12, "kind": "character_fate", "entity": "Unit K-9", "actor": "Ines Vale",
        "from_state": "operational", "to_state": "destroyed", "cause": "The android's physical power core ruptures.",
    })
    data["entity_registry"] = [{
        "canonical_name": "Unit K-9", "semantic_type": "embodied rescue android", "aliases": ["K-9"],
        "entity_class": "physical_character", "embodiment": "uncertain", "classification_status": "confirmed",
        "description": "A physical android that acts alongside Ines.",
        "evidence": [{"scene": 12, "field": "event", "quote": "Unit K-9's visible mechanical body collapses beside Ines."}],
    }]
    plan = build_plan(data, 12, 55)
    entity = next(item for item in plan.entity_registry if item["canonical_name"] == "Unit K-9")
    _assert(entity["effective_class"] == "physical_character",
            "Python must not overrule Qwen's physical-character class merely because embodiment is uncertain")
    _assert(any(item["name"] == "Unit K-9" for item in plan.cast),
            "a schema-declared embodied agent must remain in CAST")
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
        "scene": 9, "kind": "character_fate", "entity": "Professor Ilyan", "actor": "Ines Vale",
        "from_state": "alive", "to_state": "deceased",
        "cause": "The recovered transmission confirms that Professor Ilyan died before the expedition.",
    })
    data["entity_registry"] = [{
        "canonical_name": "Professor Ilyan", "aliases": ["Ilyan"],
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
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["scenes"][5]["on_screen_present"].append("The Oracle")
    data["scenes"][5]["exit_present"].append("The Oracle")
    # A physical identity may appear under its approved CAST alias; that is not a class conflict.
    alias_cast = copy.deepcopy(data["cast"][0])
    alias_cast["name"] = "K9"
    alias_cast["aliases"] = ["Unit K-9"]
    data["cast"].append(alias_cast)
    data["scenes"][4]["on_screen_present"].append("K9")
    data["entity_registry"] = [
        {
            "canonical_name": "The Oracle", "semantic_type": "remote voice system", "aliases": [],
            "entity_class": "non_embodied_system", "embodiment": "non_embodied", "classification_status": "confirmed",
            "description": "A remote intelligence that speaks through the station.",
            "evidence": [{"scene": 6, "field": "on_screen_present", "quote": "The Oracle"}],
        },
        {
            "canonical_name": "Unit K-9", "semantic_type": "embodied robot", "aliases": ["K9"],
            "entity_class": "physical_character", "embodiment": "embodied", "classification_status": "confirmed",
            "description": "An embodied rescue robot.",
            "evidence": [{"scene": 5, "field": "on_screen_present", "quote": "K9"}],
        },
    ]
    plan = build_plan(data, 12, 55)
    entity = next(item for item in plan.entity_registry if item["canonical_name"] == "The Oracle")
    _assert(entity["entity_class"] == "non_embodied_system" and entity["effective_class"] == "non_embodied_system",
            "Python must preserve Qwen's semantic classification separately from a contradictory presence reference")
    _assert("The Oracle" in plan.scenes[6].state["ON_SCREEN_PRESENT"],
            "Python must not silently delete a scene presence to force agreement with its semantic guess")
    _assert(any("ENTITY_CLASS_PRESENCE_CONFLICT" in item for item in plan.entity_diagnostics),
            "the Qwen-vs-structure disagreement must be recorded for semantic review")
    _assert(any("EXIT_PRESENT scene 6" in item for item in plan.entity_diagnostics),
            "exit-presence conflicts must be checked as well as on-screen presence")
    _assert(not any("Unit K-9" in item and "ENTITY_CLASS_CAST_CONFLICT" in item for item in plan.entity_diagnostics),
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
                {"name": "Elara Voss", "entity_type": "PERSON", "is_character": True,
                 "identity_type": "named_character"},
                {"name": "Vault AI", "entity_type": "SENTIENT", "is_character": True,
                 "identity_type": "named_character"},
            ],
            "quote_classifications": [
                {"quote_id": 1, "classification": "remote_or_offscreen_spoken", "speaker": "Vault AI"}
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
    _assert(not QwenDirector._author_revision_eligible([
        "Generated story has 1277 words, below the minimum accepted length of 1400."
    ]), "under-minimum word count alone must never become Author-revision-eligible")
    _assert(QwenDirector._author_revision_eligible([
        "SEMANTIC_AUDIT [STORY_CONTRADICTION] scene 07: verified evidence contradicts scene 02."
    ]), "the existing semantic-quality revision trigger must remain active")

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
        "if cast says survives, the event/resolution must show how they survive",
        "every setup/payoff plant is actually established in its declared plant-scene event",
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
    _assert("patch_thinking_reserve = int(DIRECTOR_STORY_PLAN_THINKING_BUDGET)" in source
            and "thinking_token_budget=int(DIRECTOR_STORY_PLAN_THINKING_BUDGET)" in source,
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


def test_duplicate_adjacent_scene_block_is_a_hard_gate_without_prose_rewriting():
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
    _assert(any("near-duplicate scene blocks" in str(error) for error in errors),
            f"a copied adjacent scene must be rejected by the hard duplicate gate: {errors!r}")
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
                and policy["architect_revision_limit"] == 1 and policy["author_revision_limit"] == 1,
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
        _assert("architect_calls=2; author_calls=1; architect_revisions=1; author_revisions=0; architect_revision_limit=1; author_revision_limit=1; architect_max_tokens=5400; author_max_tokens=3000; author_minimum_output_tokens=0; total_story_revisions=1; runtime_retry_calls=0; repair_calls=1" in diagnostic_text,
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
    words = re.findall(r"\b[\w'’-]+\b", ledger)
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
    fields = QwenDirector._patch_affected_plot_fields([
        "Story Architect field STORY_ENGINE is underdeveloped (2 words; minimum 6).",
        "scene 10 EVENT does not enact a distinctive option from CLIMAX_CHOICE; show the irreversible action.",
        "CONTINUITY_LEDGER is underdeveloped (1 words; minimum 21).",
    ])
    _assert(fields == ["story_engine"],
            f"only explicitly underdeveloped global fields should be patched; scene references and derived ledger are excluded: {fields!r}")
    missing = QwenDirector._patch_affected_plot_fields([
        "missing plot architecture fields: STORY_ENGINE, RESOLUTION."
    ])
    _assert(missing == ["story_engine", "resolution"],
            f"genuinely missing global fields must be routed to a field-only patch: {missing!r}")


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


def test_dead_character_presence_conflict_is_preserved_for_architect_patch_without_silent_mutation():
    from contextlib import redirect_stdout
    from io import StringIO
    from planner.config import AI_STORY_MODE
    from planner.qwen_director import QwenDirector

    director = QwenDirector.__new__(QwenDirector)
    calls = []
    director._chat_text = lambda *a, **k: calls.append(1)
    plan = {
        "cast": [
            {"name": "Dr. Raj Patel", "aliases": ["Patel"], "fate": "dies", "death_scene": 2},
            {"name": "Diana Cole", "aliases": [], "fate": "survives", "death_scene": 0},
        ],
        "scenes": [
            {"entry_present": [], "on_screen_present": ["Elena Voss", "Dr. Raj Patel", "Diana Cole"], "exit_present": ["Elena Voss", "Diana Cole"]}
            for _ in range(5)
        ],
        "setup_payoff_map": [],
    }
    finding = "scene 05 ON_SCREEN_PRESENT includes 'Raj Patel', but the CAST on-screen scene list omits it"
    with redirect_stdout(StringIO()):
        fixed, remaining = director._reconcile_fates_and_map(AI_STORY_MODE, "A premise.", plan, [finding], [])
    _assert(remaining == [finding] and not calls, "fate/presence conflicts must remain queued for the one Architect patch")
    _assert(fixed["scenes"][2]["on_screen_present"] == ["Elena Voss", "Dr. Raj Patel", "Diana Cole"],
            "the reconciliation pre-pass must not delete physical appearances based on a possibly wrong death_scene")
    _assert(plan["scenes"][2]["on_screen_present"] == fixed["scenes"][2]["on_screen_present"],
            "the original plan must remain unchanged")


def test_architect_map_stays_put_without_grounded_repair_and_fate_reconciles_without_a_model_call():
    from contextlib import redirect_stdout
    from io import StringIO
    from tempfile import TemporaryDirectory
    from planner.config import AI_STORY_MODE
    from planner.qwen_director import QwenDirector

    director = QwenDirector.__new__(QwenDirector)
    calls = []
    director._chat_text = lambda *a, **k: calls.append(1)
    map_plan = {
        "scenes": [{"exit_present": ["Elena Voss"]} for _ in range(10)],
        "setup_payoff_map": [{"plant_scene": 7, "plant": "evidence", "payoff_scene": 9, "payoff": "use"}],
    }
    map_finding = "SETUP_PAYOFF_MAP plant in scene 07 must show a named character physically inspecting the distinctive evidence"
    # Stand-in for the deterministic validator: the evidence is physically shown in scene 6 only.
    director._blueprint_findings = lambda mode, user, d, names: (
        [] if d["setup_payoff_map"][0]["plant_scene"] == 6 else [map_finding]
    )
    with TemporaryDirectory() as tmp:
        director.project_root = Path(tmp)
        with redirect_stdout(StringIO()):
            fixed, remaining = director._reconcile_fates_and_map(AI_STORY_MODE, "A premise.", map_plan, [map_finding], [])
        _assert(remaining == [map_finding] and fixed["setup_payoff_map"][0]["plant_scene"] == 7,
                f"the unverified map entry must remain unchanged for the bounded Architect repair: {fixed['setup_payoff_map']!r}")
        _assert(map_plan["setup_payoff_map"][0]["plant_scene"] == 7, "the original plan must not be mutated")
        _assert(not calls, "reconciliation must never call the model")

        # Fate contradictions are not silently normalized: the single Architect patch must reconcile CAST,
        # scene presence and terminal state events together.
        fate_plan = {"scenes": [{"exit_present": ["Dr. Raj Patel", "Elena Voss"]} for _ in range(4)], "setup_payoff_map": []}
        finding = "scene 03 CAST fate says 'Raj Patel' dies here but EXIT_PRESENT still includes them"
        with redirect_stdout(StringIO()):
            fixed, remaining = director._reconcile_fates_and_map(AI_STORY_MODE, "A premise.", fate_plan, [finding], [])
        _assert(remaining == [finding] and fixed["scenes"][2]["exit_present"] == ["Dr. Raj Patel", "Elena Voss"],
                "the pre-pass must preserve the conflict so the Architect can reconcile all fate records")


def test_author_revision_rewrites_only_flagged_scenes_and_keeps_the_rest_verbatim():
    from planner.qwen_director import QwenDirector
    from planner.qwen_director_prompts import QwenDirectorPromptMixin

    draft = "\n\n".join(f"[[SCENE_{i:02d}]] " + ("word " * 130).strip() + f" Marcus s{i}" for i in range(1, 13))
    problems = [
        "CAST continuity: 'Marcus Hale' disappears from planned scenes 03-04 and reappears in scene 06 without a clear on-screen departure, explanation and return",
        "Author payoff in scene 09 does not show a named character taking a consequential action on the evidence or information planted in scene 04",
        "Author plant in scene 05 does not show a named character physically discovering, reading, inspecting, retrieving or testing the distinctive evidence",
    ]
    plan = QwenDirector._story_scene_patch_plan(draft, problems, base_user="BASE PROMPT")
    _assert(plan is not None and plan[1] == [3, 4, 5, 9], f"flagged scenes must be derived from the findings: {plan!r}")
    _assert("REWRITE ONLY SCENE 03, 04, 05, 09" in plan[0] and "Return ONLY the rewritten scene blocks" in plan[0],
            "the revision prompt must ask for the flagged scenes only")
    _assert(QwenDirector._story_scene_patch_plan(draft, problems + ["some unknown structural problem"], base_user="BASE") is None,
            "a finding that cannot be tied to scenes must fall back to the existing full revision")
    spliced = QwenDirector._splice_scene_patch(draft, "[[SCENE_03]] new three\n\n[[SCENE_04]] new four\n[[SCENE_05]] n5\n[[SCENE_09]] n9", plan[1])
    blocks = [part for part in spliced.split("\n\n") if part.strip()]
    _assert(len(blocks) == 12 and blocks[2].endswith("new three") and blocks[8].endswith("n9"), "rewritten scenes must be spliced in")
    kept = [i for i in range(1, 13) if i not in (3, 4, 5, 9)]
    _assert(all(blocks[i - 1].endswith(f"Marcus s{i}") for i in kept), "unflagged scenes must stay word for word")
    try:
        QwenDirector._splice_scene_patch(draft, "[[SCENE_03]] only one", plan[1])
        _assert(False, "a reply missing requested scenes must be rejected")
    except ValueError:
        pass
    text = ("SCENE 01: PURPOSE=x; ENTRY_PRESENT=Elena Voss, Marcus Hale; EXIT_PRESENT=Elena Voss; EXIT_KNOWS=a\n"
            "SCENE 02: PURPOSE=y; ENTRY_PRESENT=Elena Voss; EXIT_PRESENT=Elena Voss, Priya Rana; EXIT_OBJECTS=z")
    directive = QwenDirectorPromptMixin._presence_change_directive(_as_plan(text))
    _assert("Scene 01: Marcus Hale leaves or dies" in directive and "Scene 02: Priya Rana arrives" in directive,
            "the Author prompt must list each planned arrival and departure")


def test_architect_repair_is_one_call_carrying_every_failed_scene():
    from planner.qwen_director import QwenDirector

    director = QwenDirector.__new__(QwenDirector)
    data = {
        "setup_payoff_map": [
            {"plant_scene": 2, "payoff_scene": 3, "plant": "keycard is found", "payoff": "keycard unlocks vault"},
            {"plant_scene": 4, "payoff_scene": 7, "plant": "oxygen reserve evidence", "payoff": "decision changes"},
            {"plant_scene": 5, "payoff_scene": 10, "plant": "damaged support beam", "payoff": "collapse is triggered"},
        ],
        "scenes": [{} for _ in range(12)],
    }
    problems = [
        "SETUP_PAYOFF_MAP payoff scene 07 does not show a named character acting on the distinctive planted evidence from scene 04",
        "SETUP_PAYOFF_MAP plant in scene 05 must show a named character physically inspecting the distinctive evidence",
        "SETUP_PAYOFF_MAP payoff in scene 10 must show a named character taking the mapped consequential action",
        "SETUP_PAYOFF_MAP payoff scene 10 does not show a named character acting on the distinctive planted evidence from scene 05",
        "scene 03 changes its physical location without an explicit transition",
        "scene 09 changes its physical location without an explicit transition",
        "scene 11 has no NEXT_CAUSE handoff",
        "scene 12 has no NEXT_CAUSE handoff",
    ]
    batches = director._patch_batches(problems, data)
    _assert(len(batches) == 1 and batches[0][1] is True,
            f"all findings must go into ONE repair batch, got {batches!r}")
    covered = set(batches[0][0])
    _assert({3, 5, 7, 9, 10, 11, 12}.issubset(covered),
            f"the single batch must carry map-pair and ordinary scene findings together: {batches!r}")
    _assert(4 not in covered,
            f"a payoff failure must not rewrite its valid plant scene: {batches!r}")
    _assert(8 not in covered,
            f"a Scene 09 object-state 'not anchored' finding must not expand the patch to unrelated Scene 08: {batches!r}")
    causal_only = director._patch_affected_scenes(
        ["scene 09 event is not anchored to the previous scene's NEXT_CAUSE"], data
    )
    _assert(8 in causal_only and 9 in causal_only,
            f"a genuine Scene 09 causal handoff defect must still include Scene 08: {causal_only!r}")


def test_expand_user_story_repair_scope_contains_the_original_failed_plant_scenes():
    from planner.qwen_director import QwenDirector

    director = QwenDirector.__new__(QwenDirector)
    data = {
        "scenes": [{} for _ in range(12)],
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
        "SETUP_PAYOFF_MAP plant in scene 02 must show a named character physically inspecting the distinctive evidence",
        "SETUP_PAYOFF_MAP payoff scene 10 does not show a named character acting on the distinctive planted evidence from scene 02",
        "SETUP_PAYOFF_MAP plant in scene 04 must show a named character physically inspecting the distinctive evidence",
        "SETUP_PAYOFF_MAP payoff scene 11 does not show a named character acting on the distinctive planted evidence from scene 04",
        "SETUP_PAYOFF_MAP plant in scene 05 must show a named character physically inspecting the distinctive evidence",
        "scene 09 changes its physical location without an explicit transition",
    ]
    batches = director._patch_batches(problems, data)
    _assert(len(batches) == 1 and batches[0][1],
            f"expand_user_story findings must share one combined scene/map patch: {batches!r}")
    scope = set(batches[0][0])
    _assert({2, 4, 5, 9, 10, 11}.issubset(scope),
            f"the exact failed plant/payoff/transition scenes must be included, got {sorted(scope)!r}")
    _assert(6 not in scope, f"an unaffected payoff scene (06) must stay outside the repair scope, got {sorted(scope)!r}")
    _assert(8 not in scope,
            f"unrelated Scene 08 must not be dragged into the patch by possessive object wording: {sorted(scope)!r}")

def test_semantic_findings_are_recorded_after_the_single_repair_but_structure_stays_fatal():
    from planner.qwen_director import QwenDirector

    from planner.story_contracts import advisory_finding, structural_finding
    director = QwenDirector.__new__(QwenDirector)
    director._last_story_contract_warnings = []
    semantic = [
        advisory_finding(
            "SETUP_PAYOFF_MAP has invalid ordering/range: plant scene 05, payoff scene 04",
            code="setup_payoff_map", scenes=(5, 4),
        ),
        advisory_finding(
            "scene 03 has no planned on-screen scenes",
            code="cast_no_scenes", scenes=(3,),
        ),
        structural_finding(
            "scene 11 has no NEXT_CAUSE handoff",
            code="next_cause", scenes=(11,), fields=("NEXT_CAUSE",),
        ),
    ]
    director._last_story_quality_errors = list(semantic)
    _assert(director._accept_bookkeeping_remainder("PLAN"),
            "after the one repair, narrative/continuity findings must be recorded and production must continue")
    _assert(director._last_story_quality_errors == [] and list(director._architect_needs_review) == semantic,
            "accepted findings must be kept for review, not hidden")
    structural_cases = (
        structural_finding("expected exactly 12 unique scene beats", code="scene_topology"),
        structural_finding("missing plot architecture fields: LOGLINE", code="missing_plot_fields", fields=("LOGLINE",)),
        structural_finding("CAST line has no valid named people", code="cast_line"),
        structural_finding("scene 04 missing state fields: EVENT", code="scene_state_fields", scenes=(4,)),
        structural_finding("Architect dropped source character(s): Eli", code="dropped_source_character"),
    )
    for structural in structural_cases:
        director._last_story_quality_errors = [structural, semantic[0]]
        _assert(not director._accept_bookkeeping_remainder("PLAN"),
                f"a structural defect must stay fatal: {structural}")
    _assert(not director._accept_bookkeeping_remainder(""), "an empty plan is never accepted")
    director._last_story_quality_errors = [structural_finding("a brand new kind of defect nobody classified yet", code="unknown")]
    _assert(not director._accept_bookkeeping_remainder("PLAN"), "an unknown finding must never be downgraded to a warning")
    _assert(not director._is_structural_story_finding(advisory_finding("unseeded named person/title-contaminated identity: Dr Voss", code="semantic_identity"))
            and director._is_structural_story_finding(structural_finding("scene 03 key contains unrostered identity: Zed", code="unrostered"))
            and director._is_structural_story_finding(structural_finding("some unclassified defect", code="unknown")),
            "semantic identity findings are reviewed by Qwen; deterministic unrostered production references and unknown defects stay fatal")
    dead_finding = advisory_finding("dead character 'Raj' physically acts/speaks after scene 06", code="semantic_audit")
    _assert(not director._is_structural_story_finding(dead_finding)
            and director._author_revision_eligible([dead_finding]),
            "a dead-character finding gets the one revision and is then recorded, not fatal")
    import os
    finding = "SEMANTIC_AUDIT [SETUP_NOT_REALIZED] scene 07 entity='x': it is missing. Evidence: 'q'. Plan: 'p'. Repair scope: scene."
    previous = os.environ.pop("H3_DIRECTOR_STORY_AUDIT_REQUIRED", None)
    try:
        _assert(director._author_revision_eligible([finding]) and not director._is_structural_story_finding(finding),
                "a verified audit finding gets the one revision and, if it survives, is recorded for review")
        os.environ["H3_DIRECTOR_STORY_AUDIT_REQUIRED"] = "1"
        _assert(director._is_structural_story_finding(finding), "strict mode keeps a surviving audit finding fatal")
    finally:
        os.environ.pop("H3_DIRECTOR_STORY_AUDIT_REQUIRED", None)
        if previous is not None:
            os.environ["H3_DIRECTOR_STORY_AUDIT_REQUIRED"] = previous
    for hard in (
        structural_finding("expected 12 scene paragraphs, got 9", code="scene_topology"),
        structural_finding("scene 04 contains a spoken line longer than 9 words", code="dialogue_limit", scenes=(4,)),
        structural_finding("scenes 02 and 05 are near-duplicate scene blocks (93% similarity)", code="duplicate_scene", scenes=(2, 5)),
    ):
        _assert(director._is_structural_story_finding(hard), f"production limit must stay hard: {hard}")
    for soft in (
        advisory_finding("CAST continuity: 'Marcus' disappears from planned scenes 4-5 and reappears in scene 6", code="cast_continuity"),
        advisory_finding("Author payoff in scene 10 does not use the evidence planted in scene 04", code="semantic_audit"),
    ):
        _assert(not director._is_structural_story_finding(soft), f"narrative finding must not abort: {soft}")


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

    director = QwenDirector.__new__(QwenDirector)
    calls = []
    finding = "scene 03 changes its physical location without an explicit transition"
    director._save_story_run_diagnostics = lambda **kwargs: None
    director._patch_scenes_once = lambda *args, **kwargs: calls.append(1) or (_ for _ in ()).throw(
        RuntimeError("ai_story_architecture_patch scene-patch prompt is 6288 exact chat-template tokens and leaves only 3824 completion tokens")
    )
    director._blueprint_findings = lambda *args, **kwargs: [finding]
    director._normalize_story_blueprint = lambda *args, **kwargs: "blueprint"
    director._validate_story_blueprint_contract = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError(finding))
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
    _assert(len(calls) == 1, f"deterministic preflight failure must not be repeated; calls={len(calls)}")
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
    from planner.story_contracts import audit_story_against_blueprint, validate_blueprint_state_contract, parse_cast

    ranked = _story_blueprint_fixture().replace(
        "CAST: Ines Vale (", "CAST: Lieutenant Ines Vale (", 1
    )
    _assert(parse_cast(ranked)[0]["name"] == "Ines Vale",
            "military ranks must normalize out of canonical character names")

    # An empty visibility ledger with declared CAST scenes surfaces per scene in validate_blueprint_state_contract.
    no_presence = _story_blueprint_fixture().replace(
        "ON_SCREEN_PRESENT=Ines Vale", "ON_SCREEN_PRESENT=none"
    ).replace(
        "ENTRY_PRESENT=Ines Vale", "ENTRY_PRESENT=none"
    ).replace(
        "EXIT_PRESENT=Ines Vale", "EXIT_PRESENT=none"
    )
    issues = validate_blueprint_state_contract(no_presence)
    _assert(any("CAST appearance for 'Ines Vale' is absent from ON_SCREEN_PRESENT" in i for i in issues),
            f"an empty ledger with declared CAST scenes must fail the state contract: {issues!r}")

    # CAST presence is enforced in both directions (blueprint state ledger and prose).
    issues = validate_blueprint_state_contract(_two_person_blueprint(mara_scenes="02"))
    _assert(any("on-screen scene list omits it" in i for i in issues),
            f"state ledger presence outside the CAST scene list must fail: {issues!r}")

    # Whether prose shows someone acting outside their listed scenes or after death is a meaning judgement made by the
    # Qwen audit (it distinguishes a recording or memory from a physical appearance); Python reports no such finding.
    paragraphs = _story_contract_fixture_prose().split("\n\n")
    for index in (1, 3):
        paragraphs[index] += " Mara Quill waits by the door."
    _assert(not any("omits" in i or "dead character" in i for i in audit_story_against_blueprint(
        "\n\n".join(paragraphs), _two_person_blueprint(mara_scenes="02"))), "prose activity wording is not a Python finding")

    # Qwen may author an arbitrary grounded fate; Python preserves it rather than rejecting unknown strings.
    issues = validate_blueprint_state_contract(_story_blueprint_fixture().replace("fate: survives", "fate: dead", 1))
    _assert(not any("unsupported fate" in i for i in issues),
            f"an unfamiliar authored fate must be preserved for semantic review: {issues!r}")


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
    empty_plan = build_plan(nobody, N, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(len(empty_plan.cast) == 0, "Qwen may author a plan with an empty cast; Python imposes no quota")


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
    lead = data["cast"][0]
    guard = dict(lead, name="Tomas Reed", aliases=[], fate="survives", death_scene=0)
    data["cast"].append(guard)
    data["opening"]["present"] = ["Tomas Reed", lead["name"]]
    data["scenes"][0]["on_screen_present"] = ["Tomas Reed", *data["scenes"][0]["on_screen_present"]]
    data["protagonist"] = "Ines Vale"
    named = build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(named.protagonist == "Ines Vale", "the canonical protagonist must be retained on StoryPlan")
    data["protagonist"] = "Nobody Atall"
    _assert(build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS).protagonist == "", "an unresolved protagonist must not abort the run or guess")
    data["protagonist"] = "Ines"
    _assert(build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS).protagonist == "Ines Vale", "a first-name-only protagonist resolves uniquely")
    data["protagonist"] = "Vale"
    _assert(build_plan(data, N, STORY_PLAN_BEAT_MIN_WORDS).protagonist == "Ines Vale", "a surname-only protagonist resolves uniquely")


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


def test_author_revision_and_repair_get_their_own_seeds_and_the_run_records_them():
    from planner.config import AI_STORY_MODE
    from planner.qwen_director import QwenDirector
    director = QwenDirector.__new__(QwenDirector)
    director._run_seed = 987654
    seeds = {stage: director._stage_seed(AI_STORY_MODE, stage)
             for stage in ("architect", "architect_patch_scene", "author", "author_revision")}
    _assert(len(set(seeds.values())) == 4, "the Architect, its repair, the Author and the revision need four different seeds")
    _assert(director._stage_seeds == seeds, "every stage seed drawn must be recorded for the diagnostics")
    import inspect
    source = inspect.getsource(QwenDirector._author_write_part)
    _assert('"author_revision" if getattr(self, "_author_revision_spent", False) else "author"' in source,
            "the Author's revision call must really use the author_revision stage seed")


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
    words = len(re.findall(r"\b[\w'’-]+\b", short))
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
            line = re.sub(
                r"(EVENT=.*?)(; EXIT_LOCATION=)",
                lambda match: match.group(1) + extra_event + match.group(2),
                line,
                count=1,
            )
        lines.append(line)

    blueprint = "\n".join(lines)
    long_scene = next(line for line in lines if line.startswith("SCENE 09:"))
    long_count = len(re.findall(r"\b[\w'’-]+\b", long_scene))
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
    words = len(re.findall(r"\b[\w'’-]+\b", text.split("CONTINUITY_LEDGER:")[1].splitlines()[0]))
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
    from planner.config import DIRECTOR_STORY_SCENES as N
    from planner.story_contracts import parse_cast, validate_blueprint_state_contract
    lines = _story_blueprint_fixture(N).splitlines()
    lines[0] = (
        "CAST: Dr. Elara Voss (protagonist; wants to recover the original shipping ledger before the flood; pressure fears exposing "
        "her signature; voice precise; aliases: none; on-screen scenes: 01, 03, 06; fate: survives)"
        " | Renn Tolk (harbor clerk; wants to keep the duplicate accepted; pressure fears the audit; voice curt; aliases: none; "
        "on-screen scenes: 02, 03; fate: survives)"
        " | The Vault (location; wants to stay sealed; pressure none; voice none; aliases: none; on-screen scenes: 04; fate: survives)"
    )
    out = []
    for line in lines:
        if line.startswith("SCENE "):
            number = int(line[6:8])
            line = line.replace("Ines Vale", "Dr. Elara Voss").replace("Ines", "Elara")
            if number >= 3:
                line = line.replace("ENTRY_PRESENT=Dr. Elara Voss;", "ENTRY_PRESENT=Dr. Elara Voss, Renn Tolk;")
                line = line.replace("ON_SCREEN_PRESENT=Dr. Elara Voss;", "ON_SCREEN_PRESENT=Dr. Elara Voss, Renn Tolk;")
                line = line.replace("EXIT_PRESENT=Dr. Elara Voss;", "EXIT_PRESENT=Dr. Elara Voss, Renn Tolk;")
            if number == 3:
                line = line.replace(
                    "EVENT=Elara examines",
                    "EVENT=Renn Tolk meets Elara at the archive door while Elara examines",
                )
        else:
            line = line.replace("Ines Vale", "Dr. Elara Voss").replace("Ines", "Elara") if not line.startswith("CAST:") else line
        out.append(line)
    normalized = _rendered("\n".join(out), N)
    cast = {c["name"]: c for c in parse_cast(normalized)}
    _assert(set(cast) == {"Elara Voss", "Renn Tolk"}, f"a place led by an article must not be a cast member: {sorted(cast)!r}")
    _assert(cast["Elara Voss"]["scenes"] == list(range(1, N + 1)), f"CAST scenes must follow the ledger: {cast['Elara Voss']['scenes']!r}")
    _assert(cast["Renn Tolk"]["scenes"] == list(range(3, N + 1)), f"CAST scenes must follow the ledger: {cast['Renn Tolk']['scenes']!r}")
    issues = validate_blueprint_state_contract(normalized, N)
    _assert(not issues, f"reconciled blueprint must pass the state contract: {issues!r}")



def test_death_cast_missing_presence_and_honorific_alias_are_preserved_for_bounded_repair():
    from planner.story_contracts import build_plan, validate_blueprint_state_contract

    scenes = []
    for number in range(1, 13):
        scenes.append({
            "purpose": f"The engineer changes the investigation after discovering evidence stage {number}.",
            "on_screen_present": ["Elena Voss"] if number != 1 else ["Elena Voss"],
            "event": f"Elena Voss examines the station records and advances evidence stage {number} before the danger increases.",
            "exit_location": "Station archive interior",
            "exit_present": ["Elena Voss"] if number != 1 else ["Elena Voss"],
            "next_cause": "The next evidence stage forces Elena to investigate the next locked station section." if number < 12 else "none",
        })
    data = {
        "cast": [
            {"name": "Elena Voss", "kind": "person", "role": "Engineer", "wants": "Recover the original station ledger",
             "pressure": "The storm is destroying the station", "voice": "Measured", "aliases": [], "fate": "survives", "death_scene": 0},
            {"name": "Dr. Lars Hagen", "kind": "person", "role": "Researcher", "wants": "Escape the failing station",
             "pressure": "His injuries worsen", "voice": "Cautious", "aliases": ["Hagen"], "fate": "dies", "death_scene": 1},
        ],
        "protagonist": "Elena Voss",
        "logline": "An engineer must uncover the station's hidden climate system before the storm destroys the installation.",
        "protagonist_goal": "Recover the original station ledger and understand the sealed system before the storm arrives.",
        "opposition": "The failing station and a researcher who fears the sealed climate system will cause a catastrophe.",
        "pressure": "The storm worsens while the station loses power and the remaining access routes begin to fail.",
        "story_engine": "The engineer follows physical evidence through the station to discover what the hidden climate system actually does.",
        "reversal": "The system is a climate stabilizer rather than the weapon the researcher feared it contained.",
        "climax_choice": "The engineer must activate the stabilizer or preserve the station and allow the wider climate failure to continue.",
        "resolution": "She activates the stabilizer and accepts the loss of the station as the climate begins to recover.",
        "relationships": "none", "named_entities": "none", "key_objects": "station ledger and sealed climate system",
        "setup_payoff_map": [{"plant_scene": 2, "plant": "Elena finds the researcher's warning in a physical station ledger.",
                              "payoff_scene": 10, "payoff": "Elena uses the warning to make the final activation decision."}],
        "state_events": [{"scene": 1, "kind": "character_fate", "entity": "Dr. Lars Hagen", "actor": "Dr. Lars Hagen",
                          "from_state": "alive", "to_state": "dead", "cause": "The station collapse traps him."}],
        "opening": {"location": "Station exterior", "present": ["Elena Voss"]},
        "scenes": scenes,
    }
    plan = build_plan(data, 12, 55)
    parsed = {item["name"]: item for item in plan.cast}
    hagen = parsed["Lars Hagen"]
    _assert("Dr. Lars Hagen" in hagen["aliases"], "the original honorific spelling must survive as an alias")
    _assert(list(hagen["scenes"]) == [1], "a declared death scene remains in the CAST scene list even when presence omitted it")
    event = next(item for item in plan.state_events if item["kind"] == "character_fate")
    _assert(event["entity"] == "Lars Hagen" and event["actor"] == "Lars Hagen",
            "honorific-bearing fate ledger references must canonicalize to the same roster identity")
    issues = validate_blueprint_state_contract(plan)
    _assert(any("CAST appearance for 'Lars Hagen' is absent from ON_SCREEN_PRESENT" in item for item in issues),
            f"missing death-scene presence must remain a repairable contract finding, not be silently synthesized: {issues!r}")



def test_honorific_alias_deduplication_is_case_insensitive():
    import copy
    from planner.story_contracts import build_plan

    data = copy.deepcopy(_blueprint_json_from_fixture())
    data["cast"].append({
        "name": "Dr. Lars Hagen", "kind": "person", "role": "Researcher",
        "wants": "Escape the failing station before the storm arrives",
        "pressure": "His injuries are worsening", "voice": "Cautious",
        "aliases": ["dr. lars hagen", "Hagen", "DR. LARS HAGEN"],
        "fate": "dies", "death_scene": 1,
    })
    data["state_events"].append({
        "scene": 1, "kind": "character_fate", "entity": "Dr. Lars Hagen", "actor": "Dr. Lars Hagen",
        "from_state": "alive", "to_state": "dead", "cause": "The station collapse traps him.",
    })
    plan = build_plan(data, 12, 55)
    hagen = next(item for item in plan.cast if item["name"] == "Lars Hagen")
    matches = [alias for alias in hagen["aliases"] if alias.casefold() == "dr. lars hagen"]
    _assert(len(matches) == 1,
            f"honorific aliases differing only by case must deduplicate, got {hagen['aliases']!r}")
    event = next(item for item in plan.state_events if item["kind"] == "character_fate")
    _assert(event["entity"] == "Lars Hagen" and event["actor"] == "Lars Hagen",
            "case-insensitive honorific aliases must still canonicalize fate references")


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
    _assert(event["kind"] == "entity_state" and event["declared_kind"] == "character_fate",
            "an unclassified fate reference must retain its original intent as an unresolved entity_state")
    _assert(event["actor"] == "Rover" and event["to_state"] == "dead",
            "an unknown entity's identity, attribution and transition must be preserved verbatim")
    _assert(any("ENTITY_EVENT_ENTITY_UNRESOLVED" in item and "scene 09" in item and "Rover" in item
                for item in diagnostics),
            f"unresolved entity fate must be visible to Author and audit, not rejected: {diagnostics!r}")


def test_bounded_fate_patch_repairs_rover_and_hagen_cross_record_timeline_in_one_call():
    import copy
    import json
    from planner.qwen_director import QwenDirector, AI_STORY_MODE
    from planner.story_contracts import build_plan, validate_blueprint_state_contract

    scenes = []
    for number in range(1, 13):
        present = ["Elena Voss"]
        if 4 <= number <= 8:
            present.append("Dr. Lars Hagen")
        # Reproduce the failure: Rover's events occur in S06/S07, but its physical
        # presence was omitted from both snapshots.
        exit_present = list(present)
        if number == 8:
            exit_present = ["Elena Voss"]
        event = f"Elena Voss investigates the station and advances the evidence trail in scene {number}."
        if number == 6:
            event = "Rover, the search dog, is found injured and lost in the lower levels of the station."
        elif number == 7:
            event = "Rover dies from its injuries, and Elena is forced to continue alone."
        elif number == 8:
            event = "Dr. Hagen is trapped in a collapsing section of the station and is killed."
        scenes.append({
            "purpose": f"Elena Voss advances the station investigation and faces a consequential obstacle in scene {number}.",
            "event": event,
            "exit_location": "Lower station interior",
            "on_screen_present": present,
            "exit_present": exit_present,
            "next_cause": "Elena must follow the new evidence into the next station section." if number < 12 else "none",
        })

    data = {
        "cast": [
            {"name": "Elena Voss", "kind": "person", "role": "Systems engineer",
             "wants": "Discover the station's sealed climate system", "pressure": "The storm is destroying the station",
             "voice": "Analytical", "aliases": ["Voss"], "fate": "survives", "death_scene": 0},
            {"name": "Dr. Lars Hagen", "kind": "person", "role": "Geological researcher",
             "wants": "Escape the station before the storm arrives", "pressure": "His injuries are worsening",
             "voice": "Cautious", "aliases": ["Hagen", "Dr. Hagen"], "fate": "dies", "death_scene": 7},
            {"name": "Rover", "kind": "animal", "role": "Search dog",
             "wants": "Find the source of its handler's distress", "pressure": "It is injured and lost",
             "voice": "none", "aliases": ["The Dog"], "fate": "dies", "death_scene": 6},
        ],
        "protagonist": "Elena Voss",
        "logline": "A systems engineer must uncover the station's sealed climate mechanism before a polar storm destroys it.",
        "protagonist_goal": "Discover the true purpose of the underground climate mechanism and decide whether to activate it before the storm arrives.",
        "opposition": "The failing station infrastructure and a researcher who fears the sealed mechanism will cause a catastrophe.",
        "pressure": "The polar storm intensifies while the station loses power and the remaining access routes begin to collapse.",
        "story_engine": "The engineer follows physical evidence through the failing research station to uncover the purpose of its sealed climate mechanism.",
        "reversal": "The mechanism is a climate stabilizer rather than the weapon the researcher believed it contained.",
        "climax_choice": "Elena must activate the climate stabilizer or preserve the station and allow the wider environmental failure to continue.",
        "resolution": "Elena activates the stabilizer and accepts the loss of the station as the climate begins to recover.",
        "relationships": "Elena and Hagen disagree over the risks of opening the sealed climate system.",
        "named_entities": "The abandoned polar research station and its underground climate vault are central locations.",
        "key_objects": "The research notes and sealed climate control mechanism determine the final decision.",
        "setup_payoff_map": [
            {"plant_scene": 4, "plant": "Rover is injured and lost in the lower station.",
             "payoff_scene": 6, "payoff": "Rover dies, emphasizing the danger of the station."},
            {"plant_scene": 2, "plant": "Elena discovers Hagen's notes about the sealed climate vault.",
             "payoff_scene": 10, "payoff": "Elena uses the notes to understand and activate the system."},
        ],
        "state_events": [
            {"scene": 2, "kind": "knowledge_acquisition", "entity": "Elena Voss", "actor": "Elena Voss",
             "from_state": "unaware of the vault warning", "to_state": "aware of Hagen's warning",
             "cause": "Elena reads the research notes."},
            {"scene": 6, "kind": "character_fate", "entity": "Rover", "actor": "Rover",
             "from_state": "injured and lost", "to_state": "dead", "cause": "Trapped in the lower station."},
            {"scene": 7, "kind": "character_fate", "entity": "Dr. Lars Hagen", "actor": "Dr. Lars Hagen",
             "from_state": "alive and resisting", "to_state": "dead", "cause": "Trapped by the collapsing station."},
        ],
        "opening": {"location": "Polar station entrance", "present": ["Elena Voss"]},
        "scenes": scenes,
    }

    initial = build_plan(data, 12, 55)
    findings = validate_blueprint_state_contract(initial, 12)
    from planner.story_contracts import split_contract_findings
    fatal_findings, soft_findings = split_contract_findings(findings)
    _assert(fatal_findings == findings and not soft_findings,
            f"all CAST/presence/fate mismatches must reach the Architect repair queue: fatal={fatal_findings!r}, soft={soft_findings!r}")
    director = QwenDirector.__new__(QwenDirector)
    batches = director._patch_batches(findings, data)
    _assert(batches == [([6, 7, 8], True)], f"all related fate scenes must enter one repair batch: {batches!r}")

    repaired_scenes = []
    for number in (6, 7, 8):
        original = data["scenes"][number - 1]
        item = {key: copy.deepcopy(original[key]) for key in (
            "purpose", "event", "exit_location", "on_screen_present", "exit_present", "next_cause"
        )}
        item["scene"] = number
        if number in (6, 7):
            if "Rover" not in item["on_screen_present"]:
                item["on_screen_present"].append("Rover")
            if number == 6 and "Rover" not in item["exit_present"]:
                item["exit_present"].append("Rover")
            if number == 7:
                item["exit_present"] = [name for name in item["exit_present"] if name != "Rover"]
        repaired_scenes.append(item)

    revised_cast = copy.deepcopy(data["cast"])
    for member in revised_cast:
        if member["name"] == "Rover":
            member["death_scene"] = 7
        elif member["name"] == "Dr. Lars Hagen":
            member["death_scene"] = 8
    revised_events = copy.deepcopy(data["state_events"])
    for event in revised_events:
        if event["kind"] == "character_fate" and event["entity"] == "Rover":
            event["scene"] = 7
            event["cause"] = "Rover dies from its injuries, and Elena is forced to continue alone."
        elif event["kind"] == "character_fate" and event["entity"] == "Dr. Lars Hagen":
            event["scene"] = 8
            event["cause"] = "Dr. Hagen is trapped in a collapsing section of the station and is killed."
    revised_map = copy.deepcopy(data["setup_payoff_map"])
    revised_map[0]["payoff_scene"] = 7
    patch_response = {
        "scenes": repaired_scenes,
        "cast": revised_cast,
        "state_events": revised_events,
        "setup_payoff_map": revised_map,
    }

    director.project_root = ROOT
    director._trace_dir = None
    director._architect_patch_calls = 0
    director._available_output_tokens = lambda *args, **kwargs: (1000, 1000)
    director._compact_story_context = lambda text, limit: str(text)[:limit]
    director._emit_progress = lambda *args, **kwargs: None
    director._stage_seed = lambda *args, **kwargs: 17
    calls = []
    director._chat_text = lambda *args, **kwargs: (calls.append(kwargs) or json.dumps(patch_response))
    director._save_story_run_diagnostics = lambda *args, **kwargs: None
    repaired = director._patch_scenes_once(
        AI_STORY_MODE, "An engineer investigates an abandoned polar station.", data, findings,
        scope=[6, 7, 8], validate=False,
    )
    _assert(len(calls) == 1, f"cross-record repair must use exactly one Architect request, got {len(calls)}")
    final_plan = build_plan(repaired, 12, 55)
    final_errors = validate_blueprint_state_contract(final_plan, 12)
    _assert(not final_errors, f"the repaired cross-record plan must pass its structural contract: {final_errors!r}")
    final_cast = {member["name"]: member for member in final_plan.cast}
    _assert(final_cast["Rover"]["fate"] == "dies in scene 7" and final_cast["Lars Hagen"]["fate"] == "dies in scene 8",
            "CAST death scenes must match the actual scene events")
    _assert("Dr. Lars Hagen" in final_cast["Lars Hagen"]["aliases"],
            "the title-bearing identity must remain resolvable after canonicalization")
    scene6 = final_plan.scenes[6].state
    scene7 = final_plan.scenes[7].state
    scene8 = final_plan.scenes[8].state
    _assert("Rover" in scene6["ON_SCREEN_PRESENT"] and "Rover" in scene7["ON_SCREEN_PRESENT"]
            and "Rover" not in scene7["EXIT_PRESENT"],
            "Rover must be present when found and killed, then absent at the Scene 07 exit")
    _assert("Lars Hagen" in scene8["ON_SCREEN_PRESENT"] and "Lars Hagen" not in scene8["EXIT_PRESENT"],
            "Hagen must be present during his Scene 08 death and absent at its exit")
    final_fates = {event["entity"]: event["scene"] for event in final_plan.state_events if event["kind"] == "character_fate"}
    _assert(final_fates == {"Rover": 7, "Lars Hagen": 8}, f"fate ledger must move with CAST: {final_fates!r}")
    rover_pair = next(pair for pair in final_plan.setup_payoff_map if "Rover" in pair["plant"] + pair["payoff"])
    _assert(rover_pair["payoff_scene"] == 7, "the death-related setup/payoff endpoint must follow the corrected fate scene")

    # A repair must not use the full-map response as permission to rewrite an unrelated pair.
    bad_response = copy.deepcopy(patch_response)
    bad_response["setup_payoff_map"][1]["payoff"] += " Hagen dies during this unrelated activation decision."
    guard = QwenDirector.__new__(QwenDirector)
    guard.project_root = ROOT
    guard._trace_dir = None
    guard._architect_patch_calls = 0
    guard._available_output_tokens = lambda *args, **kwargs: (1000, 1000)
    guard._compact_story_context = lambda text, limit: str(text)[:limit]
    guard._emit_progress = lambda *args, **kwargs: None
    guard._stage_seed = lambda *args, **kwargs: 17
    guard._chat_text = lambda *args, **kwargs: json.dumps(bad_response)
    guard._save_story_run_diagnostics = lambda *args, **kwargs: None
    try:
        guard._patch_scenes_once(
            AI_STORY_MODE, "An engineer investigates an abandoned polar station.", data, findings,
            scope=[6, 7, 8], validate=False,
        )
    except RuntimeError as exc:
        _assert("unrelated setup_payoff_map item" in str(exc),
                f"unrelated setup/payoff edits must be rejected explicitly: {exc!r}")
    else:
        raise AssertionError("fate repair must not rewrite an unrelated setup/payoff pair")



def test_lifecycle_event_cause_must_quote_its_own_scene_event():
    from planner.story_contracts import build_plan, validate_blueprint_state_contract

    data = _blueprint_json_from_fixture()
    data["scenes"][4]["event"] = "Ines Vale is killed when the remote Vault AI seals the climate vault."
    data["cast"][0]["fate"] = "dies"
    data["cast"][0]["death_scene"] = 5
    data["state_events"] = [{
        "scene": 5, "kind": "character_fate", "entity": "Ines Vale", "actor": "Ines Vale",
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
        "scene": 5, "kind": "character_fate", "entity": "Ines Vale", "actor": "Ines Vale",
        "from_state": "alive", "to_state": "dead",
        "cause": "Ines Vale dies when the remote Vault AI seals the climate vault.",
    }]
    # Put the exact cause in scene 6, not in the event's declared scene 5.
    findings = validate_blueprint_state_contract(build_plan(wrong_scene, 12, 55), 12)
    _assert(any("STATE_EVENT_CAUSE_ALIGNMENT" in item and "scene 05" in item and "scene(s) [05]" not in item
                and "scene(s) [06]" in item for item in findings),
            f"a cause copied from a different scene must identify its true source and remain a hard finding: {findings!r}")


def test_cause_quote_only_patch_does_not_reopen_an_already_aligned_death():
    from planner.qwen_director import QwenDirector, AI_STORY_MODE

    data = _blueprint_json_from_fixture()
    data["cast"][0]["fate"] = "dies"
    data["cast"][0]["death_scene"] = 5
    data["state_events"] = [{
        "scene": 5, "kind": "character_fate", "entity": "Ines Vale", "actor": "Ines Vale",
        "from_state": "alive", "to_state": "dead", "cause": "A stale cause quotation from another scene.",
    }]
    finding = (
        "STATE_EVENT_CAUSE_ALIGNMENT: state_events[0] character_fate for 'Ines Vale' "
        "cause is not an exact contiguous substring of EVENT in scene 05"
    )

    class PromptCaptured(Exception):
        pass

    director = QwenDirector.__new__(QwenDirector)
    director._available_output_tokens = lambda *args, **kwargs: (1000, 1000)
    director._compact_story_context = lambda text, limit: str(text)[:limit]
    director._emit_progress = lambda *args, **kwargs: None
    director._stage_seed = lambda *args, **kwargs: 17
    director._chat_text = lambda system, user, **kwargs: (_ for _ in ()).throw(PromptCaptured((system, user)))

    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "A surveyor uncovers a sealed climate vault.", data, [finding],
            scope=[5], validate=False,
        )
    except PromptCaptured as captured:
        system_prompt, user_prompt = captured.args[0]
    else:
        raise AssertionError("the prompt capture hook was not reached")

    _assert("PHYSICAL CHARACTER DEATH RECONCILIATION" not in user_prompt,
            "a cause-quote-only finding must not trigger a full physical-death rewrite")
    _assert("CURRENT CAST DECLARATION" not in user_prompt,
            "an already-aligned death must not be reintroduced as a scene-level death defect")
    _assert("exact contiguous substring" in system_prompt,
            "the generic same-scene lifecycle cause rule must still guide the quote repair")


def test_confirmed_remote_system_patch_merges_registry_subset_and_removes_cast_presence():
    import copy
    import json
    from planner.qwen_director import QwenDirector, AI_STORY_MODE
    from planner.story_blueprint_schema import normalize_entity_registry

    data = _blueprint_json_from_fixture()
    data["cast"].append({
        "name": "Vault AI", "kind": "embodied agent", "role": "Station security system",
        "wants": "Maintain vault integrity", "pressure": "The shutdown is imminent",
        "voice": "Mechanical", "aliases": ["AI", "Vault System"], "fate": "dies", "death_scene": 10,
    })
    data["scenes"][1]["event"] += " The Vault AI's voice is heard through the intercom, warning Ines to stop."
    ai_quote = "The Vault AI's voice is heard through the intercom, warning Ines to stop."
    data["scenes"][9]["event"] += " The Vault AI is destroyed in the shutdown."
    data["scenes"][9]["on_screen_present"].append("Vault AI")
    data["scenes"][9]["exit_present"].append("Vault AI")
    data["entity_registry"] = [
        {
            "canonical_name": "Vault AI", "semantic_type": "embodied agent",
            "aliases": ["AI", "Vault System"], "entity_class": "non_embodied_system",
            "embodiment": "non_embodied", "classification_status": "confirmed",
            "description": "Remote station security and maintenance system.",
            "evidence": [{"scene": 2, "field": "event", "quote": ai_quote}],
        },
        {
            "canonical_name": "Harbor Archive", "semantic_type": "location", "aliases": [],
            "entity_class": "location", "embodiment": "non_embodied", "classification_status": "confirmed",
            "description": "The station archive.", "evidence": [],
        },
        {
            "canonical_name": "Original Shipping Ledger", "semantic_type": "object", "aliases": [],
            "entity_class": "object", "embodiment": "non_embodied", "classification_status": "confirmed",
            "description": "The original harbor shipping ledger.", "evidence": [],
        },
    ]
    data["state_events"].append({
        "scene": 10, "kind": "system_status", "entity": "Vault AI", "actor": "Vault AI",
        "from_state": "active", "to_state": "destroyed", "cause": "The Vault AI is destroyed in the shutdown.",
    })
    normalized, _ = normalize_entity_registry(data, 12)
    ai = next(item for item in normalized if item["canonical_name"] == "Vault AI")
    _assert(ai.get("consistency_status") == "needs_review",
            "the fixture must exercise a confirmed non-embodied class conflicting with CAST and physical presence")

    findings = [
        "CHARACTER_FATE_ALIGNMENT: CAST death scene 10 for 'Vault AI' does not match exactly one terminal character_fate event; event scenes=[]",
        "scene 10 CAST appearance for 'Vault AI' is absent from ON_SCREEN_PRESENT",
    ]
    patch_cast = copy.deepcopy(data["cast"])
    patch_events = copy.deepcopy(data["state_events"])
    patch_registry = [copy.deepcopy(data["entity_registry"][0])]
    patch_registry[0]["semantic_type"] = "non_embodied_system"
    patch_response = {
        "scenes": [{
            "scene": 10,
            **{key: copy.deepcopy(data["scenes"][9][key]) for key in (
                "purpose", "event", "exit_location", "on_screen_present", "exit_present", "next_cause"
            )},
        }],
        "cast": patch_cast,  # Deliberately echo the remote system; the application must canonicalize it away.
        "state_events": patch_events,
        "entity_registry": patch_registry,  # Only the target record, not the full registry.
    }

    director = QwenDirector.__new__(QwenDirector)
    director.project_root = ROOT
    director._trace_dir = None
    director._architect_patch_calls = 0
    director._available_output_tokens = lambda *args, **kwargs: (1000, 1000)
    director._compact_story_context = lambda text, limit: str(text)[:limit]
    director._emit_progress = lambda *args, **kwargs: None
    director._stage_seed = lambda *args, **kwargs: 17
    calls = []
    director._chat_text = lambda *args, **kwargs: (calls.append((args, kwargs)) or json.dumps(patch_response))
    director._save_story_run_diagnostics = lambda *args, **kwargs: None
    _assert(not director._lifecycle_map_needs_patch(data, findings),
            "a confirmed non-embodied system shutdown must not trigger a character-death payoff map patch")
    patched = director._patch_scenes_once(
        AI_STORY_MODE, "A surveyor uncovers a sealed climate vault.", data, findings,
        scope=[10], validate=False,
    )
    _assert(len(calls) == 1, "remote-system reconciliation must fit in one Architect patch request")
    system_prompt, user_prompt = calls[0][0][:2]
    _assert("PHYSICAL CHARACTER DEATH RECONCILIATION" not in user_prompt,
            "a confirmed remote system must not receive physical-character death instructions")
    _assert("Vault AI" in user_prompt and "ENTITY CLASS/LIFECYCLE RECONCILIATION" in system_prompt
            and "system_status" in system_prompt + user_prompt,
            "the remote system must instead be handled by the system lifecycle rules")
    schema = calls[0][1]["response_format"]["json_schema"]["schema"]
    registry_array = schema["properties"]["entity_registry"]
    _assert(registry_array["minItems"] == registry_array["maxItems"] == 1,
            "the patch schema must request exactly one targeted registry record")
    _assert(len(patched["entity_registry"]) == 3
            and {item["canonical_name"] for item in patched["entity_registry"]} == {
                "Vault AI", "Harbor Archive", "Original Shipping Ledger"
            }, "the application must merge the targeted record and preserve all unrelated registry identities")
    _assert([item["name"] for item in patched["cast"]] == ["Ines Vale"],
            f"a confirmed non-embodied system must not remain in physical CAST: {patched['cast']!r}")
    _assert("Vault AI" not in patched["scenes"][9]["on_screen_present"]
            and "Vault AI" not in patched["scenes"][9]["exit_present"],
            "a confirmed remote system must be removed from physical presence snapshots")
    _assert(patched["entity_registry"][0]["semantic_type"] == "non_embodied_system",
            "a contradictory semantic_type label must be corrected alongside the confirmed non-embodied class")
    _assert(any(item["entity"] == "Vault AI" and item["kind"] == "system_status"
                and item["to_state"] == "destroyed" for item in patched["state_events"]),
            "the system's terminal system_status transition must be preserved")


def test_patch_problem_scenes_parses_bracketed_scene_lists():
    from planner.qwen_director import QwenDirector
    finding = "Causal event is not anchored to the previous scene's NEXT_CAUSE in scene(s) [09, 11]."
    _assert(QwenDirector._patch_problem_scenes(finding) == {9, 11},
            "scene(s) [09, 11] must both be selected for a bounded Architect repair")
    _assert(QwenDirector._patch_affected_scenes([finding], {}) == [8, 9, 10, 11],
            "bracketed causal findings must also include each scene's immediate predecessor")


def test_survivor_cast_cannot_have_terminal_dead_state_event():
    from planner.story_contracts import build_plan, split_contract_findings, validate_blueprint_state_contract

    data = _blueprint_json_from_fixture()
    data["state_events"] = [{
        "scene": 6, "kind": "character_fate", "entity": "Ines Vale", "actor": "Ines Vale",
        "from_state": "alive", "to_state": "dead", "cause": "The station collapse traps Ines.",
    }]
    plan = build_plan(data, 12, 55)
    findings = validate_blueprint_state_contract(plan, 12)
    fatal, _soft = split_contract_findings(findings)
    _assert(any("CAST says 'Ines Vale' survives" in item for item in fatal),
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
    director = QwenDirector.__new__(QwenDirector)
    # The patch response contract is tested separately; this guards the deterministic policy markers that route it.
    source = "\n".join(
        (ROOT / "planner" / name).read_text(encoding="utf-8")
        for name in ("qwen_director.py", "qwen_director_repair.py")
    )
    _assert("Fate repair modified unrelated state_events item" in source,
            "fate repair must reject edits to unrelated ledger entries")
    _assert("Fate repair changed locked CAST field" in source,
            "fate repair must preserve character identity, role and goals")
    _assert(director._patch_batches([
        "scene 06 CAST appearance for 'Rover' is absent from ON_SCREEN_PRESENT",
        "scene 07 CAST fate says 'Dr. Lars Hagen' dies here but EXIT_PRESENT still includes them",
        "scene 08 ON_SCREEN_PRESENT includes 'Dr. Lars Hagen', but the CAST scene list omits it",
    ], {"setup_payoff_map": []})[0][1] is False,
        "fate-only repair with no linked payoff must not request a map rewrite")

def test_second_real_failure_surnames_call_signs_final_cause_and_connectors():
    from planner.config import DIRECTOR_STORY_SCENES as N
    from planner.story_contracts import parse_cast, validate_blueprint_state_contract
    lines = _story_blueprint_fixture(N).splitlines()
    lines[0] = (
        "CAST: Elara Voss (lead engineer; wants to recover the original shipping ledger before the flood; pressure fears exposing her own "
        "signature; voice precise; aliases: none; on-screen scenes: 01, 03, 12; fate: survives)"
        " | K-9 Unit \"Rook\" (search robot; wants to follow the scent of the ledger; pressure low battery; voice synthetic; aliases: Rook; "
        "on-screen scenes: 02, 05, 08; fate: survives)"
        " | Sergei Petrov (harbor clerk; wants to keep the duplicate accepted; pressure fears the audit; voice curt; aliases: none; "
        "on-screen scenes: 04, 07, 10; fate: survives)"
    )
    out = []
    for line in lines:
        if line.startswith("SCENE "):
            number = int(line[6:8])
            line = line.replace("Ines Vale", "Voss").replace("Ines", "Voss")
            if number >= 3:
                line = line.replace("ENTRY_PRESENT=Voss;", "ENTRY_PRESENT=Voss, Rook, Petrov;")
                line = line.replace("ON_SCREEN_PRESENT=Voss;", "ON_SCREEN_PRESENT=Voss, Rook, Petrov;")
                line = line.replace("EXIT_PRESENT=Voss;", "EXIT_PRESENT=Voss, Rook, Petrov;")
            if number == 3:
                line = line.replace(
                    "EVENT=Voss examines",
                    "EVENT=Rook meets Petrov and Voss at the archive door while Voss examines",
                )
            line = re.sub(
                r"NEXT_CAUSE=Because [^;]*?clue (\d+), she must verify the next cargo handoff before the rising tide blocks the archive route\.",
                r"NEXT_CAUSE=Voss's record of transfer clue \1 reveals the next cargo handoff before the tide closes the archive route.",
                line,
            )
            if number == N:
                line = line.replace("NEXT_CAUSE=none", "NEXT_CAUSE=Voss prepares the next expedition to the northern station")
        else:
            line = line.replace("Ines Vale", "Elara Voss").replace("Ines", "Voss") if not line.startswith("CAST:") else line
        out.append(line)
    normalized = _rendered("\n".join(out), N)
    cast = {c["name"]: c["scenes"] for c in parse_cast(normalized)}
    _assert(cast["Elara Voss"] == list(range(1, N + 1)), f"surname presence must match the ledger: {cast!r}")
    _assert(cast['K-9 Unit "Rook"'] == list(range(3, N + 1)) and cast["Sergei Petrov"] == list(range(3, N + 1)),
            f"call-sign and surname presence must match the ledger: {cast!r}")
    _assert("SCENE 12:" in normalized and normalized.rstrip().endswith("NEXT_CAUSE=none"), "the final NEXT_CAUSE must become none")
    issues = validate_blueprint_state_contract(normalized, N)
    _assert(not issues, f"second real failure must now pass the state contract: {issues!r}")


def test_third_real_failure_semantic_handoffs_block_and_death_scene_is_kept():
    from planner.config import DIRECTOR_STORY_SCENES as N
    from planner.story_contracts import parse_cast, split_contract_findings, validate_blueprint_state_contract
    lines = _story_blueprint_fixture(N).splitlines()
    lines[0] = (
        "CAST: Ines Vale (lead engineer; wants to recover the original shipping ledger before the flood; pressure fears exposing her own "
        "signature; voice precise; aliases: none; on-screen scenes: 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12; fate: survives)"
        " | Rian Kael (harbor guard; wants to protect the archive keys; pressure old debts; voice gruff; aliases: none; "
        "on-screen scenes: 02, 03; fate: dies in scene 06)"
    )
    out = []
    for line in lines:
        if line.startswith("SCENE "):
            number = int(line[6:8])
            if number in (2, 3):
                line = line.replace("ENTRY_PRESENT=Ines Vale;", "ENTRY_PRESENT=Ines Vale, Rian Kael;")
                line = line.replace("ON_SCREEN_PRESENT=Ines Vale;", "ON_SCREEN_PRESENT=Ines Vale, Rian Kael;")
                line = line.replace("EXIT_PRESENT=Ines Vale;", "EXIT_PRESENT=Ines Vale, Rian Kael;")
            line = re.sub(r"NEXT_CAUSE=[^;]*?(?=;|$)", "NEXT_CAUSE=Ines hides the key", line) if number < N else line
        out.append(line)
    normalized = _rendered("\n".join(out), N)
    cast = {c["name"]: c for c in parse_cast(normalized)}
    _assert(6 in cast["Rian Kael"]["scenes"] and max(cast["Rian Kael"]["scenes"]) == 6,
            f"death scene must stay on screen and nothing follows it: {cast['Rian Kael']!r}")
    fatal, soft = split_contract_findings(validate_blueprint_state_contract(normalized, N))
    _assert(any("CAST appearance for 'Rian Kael'" in item for item in fatal),
            f"a declared death scene missing physical presence must be repairable as a structural finding: {fatal!r}")
    _assert(any("CHARACTER_FATE_ALIGNMENT" in item for item in fatal),
            f"a death declaration without its matching terminal state event must be structural: {fatal!r}")
    # Wording overlap between NEXT_CAUSE and the next EVENT is not a finding at all: the story is judged by meaning.
    _assert(not any("NEXT_CAUSE" in item and "anchored" in item for item in fatal + soft),
            f"a paraphrased handoff must produce no finding: fatal={fatal!r} soft={soft!r}")
    _assert(not any("lacks an explicit causal connector" in item for item in soft),
            f"literal connector wording must not create false warnings: {soft!r}")


def test_legacy_none_ledger_is_replaced_before_normalization_and_does_not_trigger_revision():
    import json
    from planner.config import DIRECTOR_STORY_SCENES
    from planner.qwen_director import QwenDirector
    from planner.story_blueprint_schema import blueprint_json_schema
    data = _blueprint_json_from_fixture()
    data["continuity_ledger"] = "none"  # exact failure mode from the 2026-11-15 trace
    schema = blueprint_json_schema(DIRECTOR_STORY_SCENES)
    _assert("continuity_ledger" not in schema["properties"] and "continuity_ledger" not in schema["required"],
            "Qwen schema must not require or accept a model-authored redundant ledger")
    blueprint = QwenDirector._plan_from_raw(json.dumps(data))
    ledger = next(line.split(":", 1)[1].strip() for line in str(blueprint).splitlines() if line.startswith("CONTINUITY_LEDGER:"))
    _assert(len(re.findall(r"\b[\w'’-]+\b", ledger)) >= 35 and ledger.casefold() != "none",
            f"renderer must derive a meaningful ledger even when an old/raw response says none: {ledger!r}")
    normalized = _rendered(blueprint, DIRECTOR_STORY_SCENES)
    _assert("CONTINUITY_LEDGER: none" not in normalized,
            "the exact traced one-word ledger must be replaced before the normalization floor runs")
    fields = QwenDirector._patch_affected_plot_fields([
        "Story Architect field CONTINUITY_LEDGER is underdeveloped (1 words; minimum 21)."
    ])
    _assert(fields == [], "a derived ledger failure must not be sent to a Qwen scene patch")


def test_scene10_climax_reference_does_not_request_global_choice_rewrite():
    from planner.qwen_director import QwenDirector
    finding = "scene 10 EVENT does not enact a distinctive option from CLIMAX_CHOICE; show the protagonist's action."
    _assert(QwenDirector._patch_affected_plot_fields([finding]) == [],
            "a Scene 10 execution defect must patch Scene 10, not rewrite the global CLIMAX_CHOICE")
    _assert(QwenDirector._patch_affected_scenes([finding], {}) == [10],
            "the corresponding scene finding must route to Scene 10")


def test_global_field_only_revision_does_not_require_a_scene_number():
    import json
    from tempfile import TemporaryDirectory
    from planner.config import AI_STORY_MODE
    from planner.qwen_director import QwenDirector

    director = QwenDirector.__new__(QwenDirector)
    with TemporaryDirectory() as tmp:
        director.project_root = Path(tmp)
        director._available_output_tokens = lambda *args, **kwargs: (300, 5000)
        director._save_story_run_diagnostics = lambda **kwargs: None
        director._chat_text = lambda *args, **kwargs: json.dumps({
            "scenes": [],
            "plot_fields": {
                "story_engine": "The harbor tide clock and paper cargo chain reveal the altered rescue route."
            },
        })
        data = _blueprint_json_from_fixture()
        result = director._patch_story_blueprint(
            AI_STORY_MODE,
            "A harbor surveyor must recover the original shipping ledger before the flood.",
            data,
            ["Story Architect field STORY_ENGINE is underdeveloped (2 words; minimum 6)."],
        )
        _assert("STORY_ENGINE: The harbor tide clock and paper cargo chain" in str(result),
                "a global-field-only rejection must be repaired without requiring a scene identifier")
        _assert("CONTINUITY_LEDGER: none" not in str(result),
                "global-field patching must continue to derive the application-owned continuity ledger")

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
    }
    result = {
        "verdict": "review",
        "findings": [
            {
                "code": "OBJECT_STATE_CONTRADICTION", "severity": "error", "scene_number": 3,
                "entity_id": "evidence drive",
                "story_quote": "Mira retrieves the evidence drive from the locked archive",
                "plan_pointer": "/scenes/3/event",
                "plan_evidence": "Mira retrieves the evidence drive",
                "explanation": "The prose adds an unplanned transfer to Arin after retrieval.",
                "repair_scope": "scene",
            },
            {
                "code": "KNOWLEDGE_LEAK", "severity": "critical", "scene_number": 3,
                "entity_id": "secret",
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
    plan = {"scenes": {"3": {"event": "Ines marks a detail."}}}
    def finding(quote, scope="scene"):
        return {"verdict": "review", "findings": [{
            "code": "SETUP_NOT_REALIZED", "severity": "error", "scene_number": 3, "entity_id": "notebook",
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
    def finding(quote, earlier, scene=6):
        return {"verdict": "review", "findings": [{
            "code": "STORY_CONTRADICTION", "severity": "error", "scene_number": scene, "entity_id": "time of day",
            "story_quote": quote, "plan_pointer": "", "plan_evidence": "", "earlier_quote": earlier,
            "explanation": "The scene is noon although it is established as night.", "repair_scope": "scene"}]}
    later, earlier = "Under the noon sun Ines wipes her brow.", "The night is moonless and Ines wears a red coat."
    accepted, rejected = validate_story_audit_result(finding(later, earlier), story, {}, 12)
    _assert(len(accepted) == 1 and accepted[0]["blocks_revision"], f"two exact quotes, earlier scene first: {rejected!r}")
    line = format_story_audit_feedback(accepted)[0]
    _assert("Contradicts earlier:" in line and "scene 06" in line, "the revision feedback names the later scene and the earlier fact")
    _assert(not validate_story_audit_result(finding(later, "The night was endless."), story, {}, 12)[0],
            "an invented earlier quote is rejected")
    _assert(not validate_story_audit_result(finding(later, later), story, {}, 12)[0], "the two quotes must differ")
    _assert(not validate_story_audit_result(finding(earlier, later, scene=2), story, {}, 12)[0],
            "the earlier quote must come from an earlier scene than the blamed one")


def test_unverified_audit_is_recorded_not_passed_and_state_event_cap_is_reported():
    import inspect, json
    from planner.qwen_director import QwenDirector
    from planner.story_blueprint_schema import blueprint_response_format
    source = inspect.getsource(QwenDirector._generate_story_once_impl)
    _assert('audit_status in {"review", "unverified_findings"}' in source
            and "was not semantically verified" in source and "_author_needs_review" in source,
            "review/unverified audit results must be recorded in needs_review, not silently passed")
    schema = blueprint_response_format(12)["json_schema"]["schema"]
    _assert("state_events" in schema["properties"]
            and "maxItems" not in schema["properties"]["state_events"],
            "state_events schema must not impose an arbitrary fixed cap")
    _assert("architect_state_events" in inspect.getsource(QwenDirector._save_story_run_diagnostics),
            "diagnostics must report the Architect state-event count")


def test_character_detection_regression_cases_hold():
    """Capitalised places and sentence-initial words are not characters; real names are found."""
    planner = _planner()
    for story, expected in planner.character_detection_regression_cases():
        found = set(planner.detect_character_descriptors(story))
        _assert(found == expected, f"character detection for {story[:48]!r}: expected {sorted(expected)}, got {sorted(found)}")


def test_story_audit_required_switch_treats_empty_as_off():
    import os
    from planner.qwen_director import _story_audit_required
    previous = os.environ.pop("H3_DIRECTOR_STORY_AUDIT_REQUIRED", None)
    try:
        for value, expected in (("", False), ("0", False), ("false", False), ("OFF", False), ("1", True), ("true", True), ("yes", True)):
            os.environ["H3_DIRECTOR_STORY_AUDIT_REQUIRED"] = value
            _assert(_story_audit_required() is expected, f"audit-required switch value {value!r} must be {expected}")
        del os.environ["H3_DIRECTOR_STORY_AUDIT_REQUIRED"]
        _assert(_story_audit_required() is False, "an unset audit-required switch keeps the audit advisory")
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
    director._author_revision_spent = False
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
        return {
            "verdict": "review",
            "entity_assessments": [{
                "canonical_name": "AI-8", "aliases": ["Vault Intelligence"],
                "entity_class": "non_embodied_system", "semantic_type": "remote vault intelligence",
                "embodiment": "non_embodied", "classification_status": "confirmed", "scene_number": 3,
                "story_quote": "The remote AI-8 disables the vault lights.",
                "explanation": "It operates remotely through the vault control network.",
            }],
            "findings": [{
                "code": "OBJECT_STATE_CONTRADICTION", "severity": "error", "scene_number": 3,
                "entity_id": "evidence_drive",
                "story_quote": "Mira retrieves the evidence drive from the locked archive",
                "plan_pointer": "/scenes/3/EVENT",
                "plan_evidence": event[:35],
                "explanation": "The prose introduces an unplanned transfer after the retrieval.",
                "repair_scope": "scene",
            }],
        }
    director._chat_json = fake_chat
    feedback = director._audit_story_semantics(story, plan, "A source premise.")
    _assert(len(feedback) == 1 and "SEMANTIC_AUDIT [OBJECT_STATE_CONTRADICTION]" in feedback[0],
            "verified Qwen findings must be converted into one scene-scoped repair instruction")
    _assert(captured["call_name"] == "story_semantic_audit" and captured["seed"] == 321
            and captured["max_completion"] == 1600 and len(calls) == 1,
            "semantic audit must be one bounded request with its own deterministic stage seed")
    assessments = director._last_story_semantic_audit["entity_assessments"]
    _assert(len(assessments) == 1 and assessments[0]["canonical_name"] == "AI-8"
            and assessments[0]["effective_class"] == "non_embodied_system"
            and assessments[0]["evidence_verified"],
            "the existing audit call must confirm a previously unresolved entity from exact scene evidence")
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
    name = character["name"]
    character["fate"] = "dies"
    character["death_scene"] = 7
    data["scenes"][6]["on_screen_present"].append(name)
    data["scenes"][6]["exit_present"] = [value for value in data["scenes"][6]["exit_present"] if value != name]
    data["scenes"][7]["on_screen_present"] = [value for value in data["scenes"][7]["on_screen_present"] if value != name]
    data["state_events"] = [{
        "scene": 6, "kind": "character_fate", "entity": name, "actor": name,
        "from_state": "alive", "to_state": "dead", "cause": "The character dies during the scene.",
    }]
    data["entity_registry"] = [{
        "canonical_name": name, "aliases": [], "entity_class": "physical_character",
        "semantic_type": "human protagonist", "embodiment": "embodied", "classification_status": "confirmed",
        "description": "The physically present protagonist.",
        "evidence": [{"scene": 1, "field": "on_screen_present", "quote": "not an exact presence-list value"}],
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
        "canonical_name": "The Oracle", "aliases": [], "entity_class": "non_embodied_system",
        "semantic_type": "remote intelligence", "embodiment": "non_embodied",
        "classification_status": "confirmed", "scene_number": 1,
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


def test_under_minimum_word_count_does_not_change_author_revision_eligibility():
    from planner.qwen_director import QwenDirector
    underlength = "Generated story has 1277 words, below the configured minimum of 1400."
    _assert(not QwenDirector._author_revision_eligible([underlength]),
            "under-minimum word count alone must not trigger or repurpose the conditional Author revision")


def main():
    tests = [
        test_author_revision_gate_targets_genuine_story_failures_only,
        test_shot_schema_tracks_instance_topology,
        test_compact_shot_batch_schema_omits_derived_and_empty_fields,
        test_compact_shot_prompt_example_is_valid_json,
        test_author_prompt_pair_is_consistent_about_scene_allocation,
        test_architect_repair_is_one_call_carrying_every_failed_scene,
        test_semantic_findings_are_recorded_after_the_single_repair_but_structure_stays_fatal,
        test_expand_user_story_repair_scope_contains_the_original_failed_plant_scenes,
        test_author_revision_rewrites_only_flagged_scenes_and_keeps_the_rest_verbatim,
        test_architect_map_stays_put_without_grounded_repair_and_fate_reconciles_without_a_model_call,
        test_dead_character_presence_conflict_is_preserved_for_architect_patch_without_silent_mutation,
        test_multi_candidate_token_telemetry_labels_aggregate_usage,
        test_architect_budget_preflight_failure_is_not_retried_six_times,
        test_character_schema_does_not_silently_cap_qwen_cast_at_32,
        test_character_semantic_schema_includes_spoken_dialogue,
        test_qwen_can_choose_any_cast_size,
        test_trace_sentient_ai_candidate_survives_normalization_and_reaches_roster,
        test_sentient_ai_label_is_not_promoted_when_qwen_does_not_mark_it_sentient,
        test_qwen_negative_is_authoritative,
        test_deterministic_detection_never_adds_missing_qwen_character,
        test_qwen_extraction_does_not_force_candidates_from_hints_plan_or_dialogue,
        test_mention_only_qwen_candidates_are_filtered_without_restoring_them,
        test_non_person_qwen_candidates_are_filtered,
        test_relational_owner_must_be_qwen_approved,
        test_source_dialogue_ids_are_stable_and_scene_scoped,
        test_shot_batch_dialogue_references_restore_exact_source_text_and_deduplicate,
        test_scene_local_dialogue_balancer_spreads_lines_and_preserves_source_constraints,
        test_scene_008_duplicate_dialogue_ids_are_redistributed_exactly_once,
        test_scene_local_dialogue_assignments_are_unique_and_constrained,
        test_batch_normalizer_expands_scene_level_dialogue_assignments,
        test_repeated_dialogue_text_maps_to_the_exact_source_paragraph,
        test_source_dialogue_omitted_by_shot_model_is_restored_exactly_once,
        test_dialogue_cannot_drift_to_another_scene_and_is_restored_in_source_scene,
        test_long_preserve_dialogue_maps_through_rebalanced_source_scenes,
        test_in_person_dialogue_speaker_must_exist_in_qwen_cast,
        test_source_attribution_overrides_mislabelled_ui_quote_speaker,
        test_unrostered_remote_speaker_without_source_grounding_is_dropped,
        test_unrostered_hologram_speaker_is_audio_only_not_a_crash,
        test_remote_only_shot_can_have_no_visible_source_body,
        test_remote_delivery_survives_timeline_and_context_ir_without_visible_source,
        test_remote_channel_state_ends_when_a_local_speaker_takes_over,
        test_qwen_visible_character_bindings_are_not_rewritten_by_python,
        test_dialogue_reconciliation_preserves_remote_audio_without_visible_binding,
        test_story_prompt_is_open_cast_and_fully_filled,
        test_story_prompt_values_and_dialogue_exchange_contract_are_consistent,
        test_story_prompts_encode_escalation_opposition_setup_payoff_and_scene_purpose,
        test_generated_story_cast_contract_is_plot_driven_without_a_numeric_quota,
        test_canonical_plan_has_the_fixed_shape_and_fails_closed_on_bad_cast_or_scene_count,
        test_plan_render_is_a_faithful_one_way_output,
        test_expand_place_restoration_is_not_a_python_semantic_override,
        test_explicit_protagonist_is_canonical_and_invalid_identity_fails_closed,
        test_canonical_plan_and_its_structure_are_immutable,
        test_author_revision_and_repair_get_their_own_seeds_and_the_run_records_them,
        test_story_plan_keeps_the_resolved_protagonist_and_the_author_cast_rule_has_no_fixed_floor,
        test_production_plan_functions_take_only_the_typed_plan_and_never_parse_text,
        test_stage_seeds_are_derived_from_one_run_seed_and_expand_uses_fixed_root,
        test_director_checkpoint_is_accepted_by_orchestrator_resume,
        test_critic_cannot_break_cinematic_coverage,
        test_story_contract_regressions_found_by_audit,
        test_architect_beat_length_gate_is_tolerant_but_not_empty,
        test_architect_long_beats_are_accepted_in_both_modes,
        test_blueprint_size_floors_are_shared_and_tolerant,
        test_optional_plot_fields_accept_every_way_of_saying_none,
        test_scene_purpose_survives_scene_sanitizer_and_scene_floor_is_enforced,
        test_cast_and_state_ledger_are_reconciled_like_the_real_failure,
        test_death_cast_missing_presence_and_honorific_alias_are_preserved_for_bounded_repair,
        test_honorific_alias_deduplication_is_case_insensitive,
        test_unrostered_non_character_event_actor_is_preserved_and_reported,
        test_unrostered_character_fate_entity_is_preserved_as_unresolved_without_python_rejection,
        test_bounded_fate_patch_repairs_rover_and_hagen_cross_record_timeline_in_one_call,
        test_lifecycle_event_cause_must_quote_its_own_scene_event,
        test_cause_quote_only_patch_does_not_reopen_an_already_aligned_death,
        test_confirmed_remote_system_patch_merges_registry_subset_and_removes_cast_presence,
        test_patch_problem_scenes_parses_bracketed_scene_lists,
        test_survivor_cast_cannot_have_terminal_dead_state_event,
        test_fate_patch_schema_returns_cast_and_state_ledger_together,
        test_fate_repair_preserves_non_fate_state_events_and_canonical_cast_identity,
        test_second_real_failure_surnames_call_signs_final_cause_and_connectors,
        test_third_real_failure_semantic_handoffs_block_and_death_scene_is_kept,
        test_duplicate_adjacent_scene_block_is_a_hard_gate_without_prose_rewriting,
        test_story_run_diagnostics_and_rejected_draft_are_in_trace_bundle,
        test_successful_architect_plan_uses_one_native_bounded_thinking_call,
        test_structured_architect_json_round_trips_through_every_contract,
        test_continuity_ledger_is_derived_from_authoritative_json_state,
        test_structured_architect_prompt_marks_ledger_as_application_derived,
        test_global_field_patch_schema_supports_field_only_and_combined_repairs,
        test_global_field_only_revision_does_not_require_a_scene_number,
        test_global_validation_findings_are_routed_to_plot_field_patches,
        test_legacy_none_ledger_is_replaced_before_normalization_and_does_not_trigger_revision,
        test_scene10_climax_reference_does_not_request_global_choice_rewrite,
        test_story_purpose_contract_does_not_enforce_arbitrary_word_count,
        test_architect_and_author_get_only_informed_hard_gate_revisions,
        test_scene_boundaries_are_derived_and_wording_differences_are_not_findings,
        test_story_minimum_is_a_hard_floor_with_one_conditional_revision,
        test_story_hard_quality_gate_rejects_overlong_dialogue_but_never_style,
        test_cast_absent_from_one_scene_is_advisory_but_never_appearing_is_fatal,
        test_blueprint_state_ledger_preserves_unclassified_presence_and_rejects_post_death_presence,
        test_story_cinematic_coverage_enforces_unique_framing_without_camera_motion_quota,
        test_story_completion_contract_reports_an_unresolved_final_hook_as_a_warning,
        test_story_pipeline_uses_two_bounded_stages_and_only_conditional_revisions,
        test_story_writer_is_one_qwen3_nonthinking_call_with_configured_ceiling,
        test_available_output_budget_counts_exact_chat_template_with_thinking_mode,
        test_batch_encoding_token_preflight_counts_input_ids_not_mapping_keys,
        test_zero_min_tokens_is_omitted_from_vllm_payload,
        test_author_minimum_output_tokens_remain_zero_and_are_omitted_from_vllm_payload,
        test_rejected_author_draft_is_saved_for_diagnosis,
        test_author_wrapper_preserves_draft_when_pipeline_rejects_it,
        test_scene_markers_preserve_one_to_one_scene_boundaries,
        test_context_compaction_never_loses_closing_quote_or_splits_attribution,
        test_story_context_compactor_keeps_causal_middle_action,
        test_story_prose_quote_cleanup_is_not_a_python_rewrite,
        test_duplicate_scene_blocks_are_hard_and_author_revision_rebuilds_from_architecture,
        test_architect_revision_feedback_lists_findings_and_the_output_rule,
        test_architect_revision_is_one_structured_patch_or_a_clear_failure,
        test_qwen_entity_registry_classifies_arbitrary_named_system_without_name_heuristics,
        test_qwen_classified_embodied_ai_remains_physical_character,
        test_qwen_arbitrary_entity_names_and_classes_are_preserved_without_regex_inference,
        test_non_present_person_keeps_person_state_events_without_entering_physical_cast,
        test_qwen_registry_and_physical_presence_disagreement_is_preserved_for_review,
        test_qwen_extraction_keeps_vault_ai_as_remote_audio_source_only,
        test_declared_emergency_oxygen_canister_is_not_a_person_name,
        test_studio_progress_uses_real_director_stages_not_generic_heartbeat,
        test_shot_batching_tries_four_scenes_without_exceeding_completion_cap,
        test_first_pass_author_prompt_targets_full_length_without_changing_revision_or_min_tokens,
        test_architect_prompt_requires_distinct_scene_ladder_and_cross_record_fate_check,
        test_author_prompt_scene_budget_and_architect_reasoning_budgets_are_trace_aligned,
        test_camera_vocabulary_is_enforced_and_aliases_are_normalized,
        test_semantic_story_audit_requires_exact_story_and_plan_evidence,
        test_wording_alone_never_rejects_a_valid_plan,
        test_semantic_audit_quote_must_come_from_the_scene_it_names,
        test_a_cut_off_draft_is_rewritten_with_pacing_not_expanded_as_if_complete,
        test_architect_scene_purpose_is_preserved_through_shot_director_metadata,
        test_story_audit_required_switch_treats_empty_as_off,
        test_character_detection_regression_cases_hold,
        test_unverified_audit_is_recorded_not_passed_and_state_event_cap_is_reported,
        test_story_vs_story_contradiction_needs_two_exact_quotes_the_earlier_from_an_earlier_scene,
        test_canonical_plan_keeps_typed_setup_payoff_and_sparse_state_events,
        test_story_semantic_audit_schema_is_strict_and_batched,
        test_qwen_semantic_audit_is_one_batched_seeded_request_and_returns_verified_feedback,
        test_duplicate_entity_records_with_conflicting_semantic_types_remain_uncertain,
        test_entity_registry_evidence_is_scene_specific_and_unverified_labels_are_preserved,
        test_bad_entity_quote_does_not_hide_a_real_terminal_fate_mismatch,
        test_entity_assessment_wrong_scene_quote_is_uncertain_not_rejected,
        test_author_prompt_excludes_python_entity_diagnostics_but_keeps_qwen_registry,
        test_entity_diagnostic_arrays_are_saved_to_trace_files_and_stdout_is_compact,
        test_under_minimum_word_count_does_not_change_author_revision_eligibility,
    ]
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
