#!/usr/bin/env python3
"""Validate the simplified three-mode production JSON architecture."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner.config import (
    DIRECTOR_OVERVIEW_MAX_TOKENS,
    DIRECTOR_SHOT_BATCH_MAX_TOKENS,
    GROQ_CONVERSION_MAX_COMPLETION_TOKENS,
    GROQ_STORY_MAX_TOKENS,
    H3_FPS,
    H3_FRAMES_PER_SHOT,
)
from planner.production_compiler import compile_production_plan
from planner.production_schema import (
    PRODUCTION_SCENE_COUNT,
    PRODUCTION_SHOT_COUNT,
    PRODUCTION_SHOTS_PER_SCENE,
    ProductionPlan,
    parse_production_json,
    production_json_schema,
)
from planner.story_director import StoryDirector


def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


def _schema_has_key(node, key):
    if isinstance(node, dict):
        return key in node or any(_schema_has_key(v, key) for v in node.values())
    if isinstance(node, list):
        return any(_schema_has_key(v, key) for v in node)
    return False


def _fixture():
    characters = [{
        "character_id": "char_001", "name": "Mara", "aliases": [], "description": "A courier.",
        "role": "Protagonist", "appearance": {}, "clothing": {}, "distinctive_features": [],
        "continuity_rules": [],
    }]
    scenes = [{
        "scene_id": f"scene_{n:03d}", "scene_number": n, "location": "depot",
        "time_of_day": "night", "description": f"Mara crosses the depot in scene {n}.",
        "character_ids": ["char_001"], "continuity_notes": "", "atmosphere": "",
        "mood": "tense", "environment_details": [], "key_props": [],
    } for n in range(1, PRODUCTION_SCENE_COUNT + 1)]
    shots = []
    for scene_number in range(1, PRODUCTION_SCENE_COUNT + 1):
        for shot_number in range(1, PRODUCTION_SHOTS_PER_SCENE + 1):
            shots.append({
                "shot_id": f"scene_{scene_number:03d}_shot_{shot_number:03d}",
                "scene_id": f"scene_{scene_number:03d}", "shot_number": shot_number,
                "character_ids": ["char_001"], "action_character_ids": ["char_001"],
                "action": f"Mara crosses depot marker {scene_number}-{shot_number}.",
                "camera_shot": ("wide", "medium", "close-up")[shot_number - 1],
                "camera_angle": "eye level", "camera_movement": "static",
                "lens_and_depth_of_field": "normal lens", "composition_notes": "clear",
                "lighting": "cold light", "color_temperature": "cool", "mood": "tense",
                "visual_prompt": f"Mara at depot marker {scene_number}-{shot_number} under cold light.",
                "background_description": "Rain-streaked depot wall and industrial lamps.",
                "overall_soundscape": "Rainfall, distant machinery and footsteps.",
                "non_diegetic_music": "None.",
                "dialogue_events": [], "continuity_notes": "",
                "continuity_start_state": {"state_description": f"Mara begins shot {shot_number} at marker {shot_number - 1}."},
                "continuity_end_state": {"state_description": f"Mara ends shot {shot_number} at marker {shot_number}."},
                "duration_seconds": H3_FRAMES_PER_SHOT / H3_FPS, "location": "depot",
            })
    return {"title": "Depot", "story": "Mara crosses a storm-lit depot.", "characters": characters,
            "scenes": scenes, "shots": shots}


def _director_overview_fixture():
    """Return the deliberately compact intermediate response expected from Qwen."""
    base = _fixture()
    characters = [{
        "character_id": item["character_id"],
        "name": item["name"],
        "aliases": item["aliases"],
        "role": item["role"],
        "description": item["description"],
        "personality": "determined",
        "appearance_summary": "Short dark hair; weathered face.",
        "clothing_summary": "Dark courier jacket.",
        "distinctive_features": [],
        "continuity_rules": [],
    } for item in base["characters"]]
    scenes = [{
        "scene_id": item["scene_id"],
        "scene_number": item["scene_number"],
        "location": item["location"],
        "time_of_day": item["time_of_day"],
        "weather": "rain",
        "description": item["description"],
        "character_ids": item["character_ids"],
        "continuity_notes": item["continuity_notes"],
        "atmosphere": "rain on metal roofing",
        "mood": item["mood"],
        "environment_details": [],
        "key_props": [],
        "source_beats": [
            f"Mara enters the depot in scene {item['scene_number']}.",
            f"Mara crosses the depot marker in scene {item['scene_number']}.",
        ],
        "dialogue_quotes": [],
        "source_paragraphs": ["P1"],
    } for item in base["scenes"]]
    return {"title": "Depot", "characters": characters, "scenes": scenes}


def _director_shots_for_scenes(scene_ids):
    base = _fixture()
    selected = [shot for shot in base["shots"] if shot["scene_id"] in set(scene_ids)]
    fields = (
        "shot_id", "scene_id", "shot_number", "character_ids", "action_character_ids",
        "action", "visual_prompt", "background_description", "overall_soundscape", "non_diegetic_music",
        "camera_shot", "camera_angle", "camera_movement", "lens_and_depth_of_field", "lighting", "mood",
        "dialogue_events", "continuity_notes",
    )
    result = [{key: shot[key] for key in fields} for shot in selected]
    for draft, shot in zip(result, selected):
        draft["start_state"] = shot["continuity_start_state"]["state_description"]
        draft["end_state"] = shot["continuity_end_state"]["state_description"]
        draft["source_paragraphs"] = ["P1"]
    return result


def _distribute_paragraph_ids(paragraph_ids, count):
    if not paragraph_ids:
        return [[] for _ in range(count)]
    if len(paragraph_ids) >= count:
        result = []
        for index in range(count):
            start = (index * len(paragraph_ids)) // count
            end = ((index + 1) * len(paragraph_ids)) // count
            result.append(paragraph_ids[start:end])
        return result
    return [
        [paragraph_ids[(index * len(paragraph_ids)) // count]]
        for index in range(count)
    ]


class FakeDirectorBackend:
    # Optional hints StoryDirector reads from a backend; declared so tests can override them.
    scenes_per_shot_batch: int = 0
    supports_parallel_batches: bool = True

    def __init__(self):
        self.calls = []
        self.schemas = []
        self.users = []
        self.budgets = []

    def _chat_json(self, system, user, **kwargs):
        self.calls.append(kwargs.get("call_name", ""))
        self.schemas.append(kwargs.get("response_schema"))
        self.users.append(user)
        self.budgets.append(kwargs.get("max_completion"))
        payload = json.loads(user)
        if kwargs.get("call_name") == "story_director_overview":
            fixture = _director_overview_fixture()
            import re as _re
            paragraph_ids = _re.findall(r"\[(P\d+)\]", str(payload.get("story", "")))
            if paragraph_ids:
                chunks = _distribute_paragraph_ids(paragraph_ids, len(fixture["scenes"]))
                for scene, chunk in zip(fixture["scenes"], chunks):
                    scene["source_paragraphs"] = chunk
            return fixture
        requested = {scene["scene_id"] for scene in payload["scenes"]}
        shots = _director_shots_for_scenes(requested)
        scene_paragraphs = {
            scene["scene_id"]: scene.get("source_paragraphs", ["P1"])
            for scene in payload["scenes"]
        }
        for shot in shots:
            shot["source_paragraphs"] = scene_paragraphs.get(shot["scene_id"], ["P1"])
        return {"shots": shots}


def test_production_schema_is_shared_and_provider_compatible():
    schema = production_json_schema()
    _assert(_schema_has_key(schema, "characters") and _schema_has_key(schema, "shots"),
            "production schema must define characters, scenes and shots")
    _assert(not _schema_has_key(schema, "uniqueItems"),
            "vLLM-compatible production schema must not contain uniqueItems")
    plan = ProductionPlan.model_validate(_fixture())
    _assert(len(plan.scenes) == PRODUCTION_SCENE_COUNT and len(plan.shots) == PRODUCTION_SHOT_COUNT,
            "production topology must match configs/runtime_versions.yaml")
    parsed = parse_production_json(json.dumps(_fixture()))
    _assert(parsed.title == "Depot", "pasted production JSON must parse through the same schema")


def test_qwen_client_availability_property():
    from tempfile import TemporaryDirectory
    from unittest import mock
    from planner import qwen_director_runtime
    from planner.qwen_director_runtime import LocalQwenClient

    # Bypass __init__: this test must not resolve/download a checkpoint or start vLLM.
    client = object.__new__(LocalQwenClient)
    with TemporaryDirectory(prefix="h3_qwen_available_") as model_dir:
        client._model_path = Path(model_dir)
        with mock.patch.object(qwen_director_runtime, "director_enabled", return_value=True):
            _assert(client.available, "enabled Qwen with an existing checkpoint directory must be available")
        with mock.patch.object(qwen_director_runtime, "director_enabled", return_value=False):
            _assert(not client.available, "disabled local Qwen must not be available")
        client._model_path = Path(model_dir) / "missing-checkpoint"
        with mock.patch.object(qwen_director_runtime, "director_enabled", return_value=True):
            _assert(not client.available, "missing checkpoint directory must not be available")
    client._model_path = None
    with mock.patch.object(qwen_director_runtime, "director_enabled", return_value=True):
        _assert(not client.available, "an unset checkpoint path must not be available")



def test_qwen_vllm_runtime_helpers_are_implemented():
    from unittest import mock
    from planner import qwen_director_runtime
    from planner.config import DIRECTOR_MODEL_PATH
    from planner.qwen_director_runtime import LocalQwenClient, QwenDirectorRuntimeMixin

    # The concrete runtime class must inherit every helper that load(), health
    # checks and chat-completion calls invoke. This catches missing methods
    # before an expensive GPU/vLLM startup is attempted.
    _assert(isinstance(getattr(LocalQwenClient, "available", None), property),
            "LocalQwenClient is missing its computed available property")
    for method_name in ("_vllm_model_name", "_vllm_base_url"):
        descriptor = getattr(QwenDirectorRuntimeMixin, method_name, None)
        _assert(callable(descriptor), f"QwenDirectorRuntimeMixin is missing {method_name}")
    client = object.__new__(LocalQwenClient)
    client._model_path = DIRECTOR_MODEL_PATH

    with mock.patch.dict("os.environ", {"H3_DIRECTOR_VLLM_MODEL_NAME": ""}, clear=False):
        with mock.patch.object(qwen_director_runtime, "DIRECTOR_VLLM_HOST", "127.0.0.1"):
            with mock.patch.object(qwen_director_runtime, "DIRECTOR_VLLM_PORT", 8123):
                _assert(client._vllm_model_name() == DIRECTOR_MODEL_PATH.name,
                        "default served model name must match the checkpoint directory")
                _assert(client._vllm_base_url() == "http://127.0.0.1:8123/v1",
                        "default vLLM URL must use the configured host and port")

    with mock.patch.dict("os.environ", {
        "H3_DIRECTOR_VLLM_MODEL_NAME": "director-custom-id",
        "H3_DIRECTOR_VLLM_BASE_URL": "http://127.0.0.1:8124/",
    }, clear=False):
        _assert(client._vllm_model_name() == "director-custom-id",
                "explicit served model name override must be honored")
        _assert(client._vllm_base_url() == "http://127.0.0.1:8124/v1",
                "base URL override without /v1 must be normalized")


def test_story_director_keeps_provider_output_unedited():
    """No Python policing: a line outside the quotes and an off-screen actor both survive as written."""
    long_line = "Run, the guards are coming! " * 3

    class Backend(FakeDirectorBackend):
        def _chat_json(self, system, user, **kwargs):
            result = super()._chat_json(system, user, **kwargs)
            if kwargs.get("call_name") == "story_director_shots_1":
                shot = result["shots"][0]
                shot["character_ids"] = []
                shot["action"] = "x" * 400
                shot["dialogue_events"] = [{"speaker_id": "char_001", "text": long_line.strip()}]
                shot["end_state"] = "Mara holds the parcel by the gate."
            return result

    plan = StoryDirector(backend=Backend()).convert_story("Mara crosses a storm-lit depot.")
    shot = plan.shots[0]
    _assert(shot.dialogue_events[0].text == long_line.strip(), "dialogue must not be dropped or rewritten")
    _assert(shot.action_character_ids == ["char_001"] and shot.character_ids == ["char_001"],
            "physical action actors must be normalized into the visible roster")
    _assert(len(shot.action) == 400, "long provider text must not be truncated or rejected")
    _assert(shot.continuity_end_state == {"state_description": "Mara holds the parcel by the gate."},
            "the end state must reach the plan")



def test_author_brief_is_never_dropped_for_long_story():
    story = "S" * 12602
    brief = "Exactly two characters; SOL is voice-only; Mara is 31."
    payload = StoryDirector._overview_payload(story, brief)
    _assert(story in payload["story"] and payload["story"].startswith("[P1] "),
            "overview must preserve the complete numbered story")
    _assert(payload["author_brief"] == brief, "long stories must not cause the author brief to be dropped")
    from planner.story_director import ShotDraft
    incomplete = {
        "shot_id": "shot_001", "scene_id": "scene_001", "shot_number": 1,
        "camera_shot": "wide", "camera_movement": "static", "lens_and_depth_of_field": "35mm",
        "lighting": "storm light", "mood": "tense", "camera_angle": "eye level",
    }
    try:
        ShotDraft.model_validate(incomplete)
    except Exception:
        pass
    else:
        raise AssertionError("ShotDraft accepted missing mandatory creative fields")

def test_groq_uses_small_sequential_shot_batches():
    backend = FakeDirectorBackend()
    test_batch_size = min(2, PRODUCTION_SCENE_COUNT)  # Deliberate fixture override; not a production setting.
    backend.scenes_per_shot_batch = test_batch_size
    backend.supports_parallel_batches = False
    plan = StoryDirector(backend=backend).convert_story("Mara crosses a storm-lit depot.")
    expected_batch_count = (PRODUCTION_SCENE_COUNT + test_batch_size - 1) // test_batch_size
    expected_calls = ["story_director_overview"] + [
        f"story_director_shots_{n}" for n in range(1, expected_batch_count + 1)
    ]
    _assert(backend.calls == expected_calls, f"unexpected calls: {backend.calls!r}")
    _assert(len(plan.shots) == PRODUCTION_SHOT_COUNT, "small sequential batches must cover every configured shot")


def test_qwen_conversion_uses_configured_batches_and_no_repair_agent():
    backend = FakeDirectorBackend()
    plan = StoryDirector(backend=backend).convert_story("Mara crosses a storm-lit depot.")
    expected_batches = StoryDirector.BATCHES
    # Shot batches may run concurrently, so compare them in batch order rather than arrival order.
    batches = sorted(zip(backend.calls[1:], backend.users[1:]))
    backend.calls[1:] = [name for name, _user in batches]
    backend.users[1:] = [user for _name, user in batches]
    expected_calls = [f"story_director_shots_{index}" for index in range(1, len(expected_batches) + 1)]
    _assert(len(backend.calls) == len(expected_calls) + 1
            and backend.calls[0] == "story_director_overview"
            and backend.calls[1:] == expected_calls,
            f"unexpected conversion calls: {backend.calls!r}")
    _assert(all(not _schema_has_key(schema, "uniqueItems") for schema in backend.schemas),
            "conversion response schemas must be vLLM compatible")
    _assert(len(plan.scenes) == PRODUCTION_SCENE_COUNT and len(plan.shots) == PRODUCTION_SHOT_COUNT,
            "conversion must maintain the runtime-configured production topology")
    overview_payload = json.loads(backend.users[0])
    _assert(set(overview_payload) == {"story"}, "the original story must be supplied once to the structural overview call")
    for index, raw_user in enumerate(backend.users[1:]):
        batch_payload = json.loads(raw_user)
        _assert("story" not in batch_payload, "shot batches must not repeat the complete original story")
        expected_scene_count = len(expected_batches[index])
        _assert(len(batch_payload["scenes"]) == expected_scene_count,
                "each shot call must contain the scenes assigned to its configured batch")
        _assert(all(1 <= len(scene["source_beats"]) <= 3 for scene in batch_payload["scenes"]),
                "each shot batch must preserve grounded source beats")
    _assert(backend.budgets == [DIRECTOR_OVERVIEW_MAX_TOKENS]
            + [DIRECTOR_SHOT_BATCH_MAX_TOKENS] * len(expected_batches),
            "each Director stage must receive its completion cap from runtime_versions.yaml")


def test_production_compiler_produces_runtime_plan():
    plan = compile_production_plan(_fixture())
    _assert(len(plan["characters"]) == 1 and len(plan["scenes"]) == PRODUCTION_SCENE_COUNT
            and len(plan["shots"]) == PRODUCTION_SHOT_COUNT,
            "compiler must preserve the production plan topology")
    _assert(plan["shots"][0]["characters"] == ["Mara"]
            and plan["shots"][0]["action_character_ids"] == ["char_001"],
            "compiler must attach runtime character names without changing stable IDs")
    _assert(plan["shots"][0]["frames_per_shot"] > 0 and plan["shots"][0]["h3_effective_duration_seconds"] > 0,
            "compiler must provide H3 timing defaults")
    _assert(plan["shots"][0]["order"] == 1 and plan["scenes"][0]["order"] == 1,
            "compiler must map shot_number/scene_number to runtime order")
    _assert(plan["shots"][0]["camera_angle"] == "eye level",
            "compiler must preserve camera_angle through runtime binding")
    _assert(plan["shots"][0]["duration_seconds"] > 0,
            "compiler must provide a runtime duration")


def test_runtime_contracts_accept_action_subset_and_remote_dialogue():
    data = _fixture()
    data["shots"][0]["action_character_ids"] = []
    data["shots"][0]["dialogue_events"] = [{
        "speaker_id": "narrator", "speaker": "Narrator", "text": "The storm closes in.",
        "delivery": "voice_over",
    }]
    plan = ProductionPlan.model_validate(data)
    runtime = compile_production_plan(plan)
    _assert(runtime["shots"][0]["action_character_ids"] == [], "empty action subset must survive compilation")
    _assert(runtime["shots"][0]["dialogue_events"][0]["speaker_id"] == "narrator",
            "remote/narrator dialogue identity must survive compilation")
    _assert(runtime["shots"][0]["dialogue_events"][0]["delivery"] == "voice_over",
            "extended dialogue delivery types must survive compilation")


def test_imported_json_is_normalized_and_environment_shots_stay_empty():
    data = _fixture()
    for shot in data["shots"]:
        if shot["scene_id"] == "scene_001" and shot["shot_number"] == 1:
            shot["character_ids"] = []
            shot["action_character_ids"] = []
    data["scenes"] = list(reversed(data["scenes"]))
    data["shots"] = list(reversed(data["shots"]))
    plan = ProductionPlan.model_validate(data)
    runtime = compile_production_plan(plan)
    assert [scene["scene_number"] for scene in runtime["scenes"]] == list(range(1, PRODUCTION_SCENE_COUNT + 1))
    assert [shot["order"] for shot in runtime["shots"][:3]] == [1, 2, 3]
    assert runtime["shots"][0]["character_ids"] == []
    assert runtime["shots"][0]["action_character_ids"] == []


def test_schema_rejects_inconsistent_character_membership_and_empty_direction():
    data = _fixture()
    data["scenes"][0]["character_ids"] = []
    try:
        ProductionPlan.model_validate(data)
    except Exception:
        pass
    else:
        raise AssertionError("shot visible characters must be present in the scene roster")
    data = _fixture()
    data["shots"][0]["character_ids"] = ["nobody"]
    try:
        ProductionPlan.model_validate(data)
    except Exception:
        pass
    else:
        raise AssertionError("an unknown character id must be rejected")
    data = _fixture()
    data["shots"][0]["action"] = ""
    data["shots"][0]["visual_prompt"] = ""
    try:
        ProductionPlan.model_validate(data)
    except Exception:
        pass
    else:
        raise AssertionError("empty shot direction must be rejected")


def _finalize(data, mode="imported_json"):
    import shutil
    import tempfile
    from pipeline.production_manifest import ProductionManifest
    from pipeline.production_orchestrator import ProductionOrchestrator
    from pipeline.reference_manager import ReferenceManager
    from pipeline.runtime_diagnostics import RuntimeDiagnostics
    temp = tempfile.TemporaryDirectory(prefix="h3_story_mode_test_")
    root = Path(temp.name)
    for directory in ("configs", "planner", "pipeline", "execution", "schemas", "scheduler", "workflows"):
        shutil.copytree(
            ROOT / directory,
            root / directory,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    orchestrator = ProductionOrchestrator()
    orchestrator.project_root = root
    orchestrator.references = ReferenceManager(root)
    orchestrator.runtime_diagnostics = RuntimeDiagnostics(root)
    orchestrator.manifest = ProductionManifest(root)
    plan = orchestrator.create_production_plan_from_json(
        data, production_id="", input_mode=mode, workflow_mode="auto", profile="turbo")
    plan["_test_tempdir"] = temp
    return plan


def _expect_fail(data, label):
    try:
        ProductionPlan.model_validate(data)
    except Exception:
        return
    raise AssertionError(label)


def test_end_to_end_order_delivery_and_required_fields():
    import random
    data = _fixture()
    random.Random(7).shuffle(data["shots"])
    random.Random(8).shuffle(data["scenes"])
    data["shots"][0]["dialogue_events"] = [{"speaker_id": "narrator", "text": "Night fell.", "delivery": "voice_over"}]
    plan = _finalize(data)
    shots = plan["shots"]
    get = lambda s, k: s[k] if isinstance(s, dict) else getattr(s, k)
    ids = [get(s, "shot_id") for s in shots]
    _assert(ids == sorted(ids), "final shots must be globally ordered")
    by_order = [get(s, "shot_id") for s in sorted(shots, key=lambda s: get(s, "order"))]
    _assert(by_order == ids, "ProductionRunner sorts by order alone; order must be global")
    for s in shots:
        for e in get(s, "dialogue_events") or []:
            d = e["delivery"] if isinstance(e, dict) else e.delivery
            _assert("." not in str(d), f"delivery leaked enum repr: {d!r}")


def test_truncated_director_replies_are_retried_smaller():
    from unittest import mock
    from planner.story_director import StoryDirector

    class Truncated(RuntimeError):
        code = "OUTPUT_TRUNCATED"

    calls: list[str] = []

    def reply(self, backend, system, user, schema, name, **kwargs):
        calls.append(name)
        if name in ("story_director_overview", "story_director_shots_2"):
            raise Truncated(name)
        body = json.loads(user)
        if "overview" in name:
            ids = re.findall(r"\[(P\d+)\]", body["story"])
            return {"title": "t", "characters": [{"character_id": "c1", "name": "Mara"}], "scenes": [
                {"scene_id": f"s{i + 1}", "scene_number": i + 1, "character_ids": ["c1"],
                 "source_paragraphs": ids[i * len(ids) // 6:(i + 1) * len(ids) // 6]} for i in range(6)
            ]}
        return {"shots": [
            {"shot_id": f"{scene['scene_id']}_{n}", "scene_id": scene["scene_id"], "shot_number": n,
             "character_ids": ["c1"], "action": "a", "visual_prompt": "v"}
            for scene in body["scenes"] for n in (1, 2, 3)
        ]}

    story = "\n\n".join(f"Mara opens door number {i}." for i in range(1, 25))
    with mock.patch.object(StoryDirector, "_call_json", reply), \
            mock.patch.object(StoryDirector, "_write_raw_responses", lambda *a: None):
        plan = StoryDirector(backend=object()).convert_story(story)
    _assert(len(plan.shots) == 36, "the split requests must still produce 36 shots")
    for name in ("story_director_overview_1", "story_director_overview_2",
                 "story_director_shots_2a", "story_director_shots_2b"):
        _assert(name in calls, f"missing smaller request {name}")


def test_authored_shot_fields_survive_to_the_reviewed_plan():
    data = _fixture()
    shot = data["shots"][0]
    shot["source_paragraphs"] = []
    shot["continuity_props_start"] = ["lamp:lit"]
    shot["state_changes"] = [{"entity": "char_001", "state": "tired", "source_paragraph": ""}]
    plan = _finalize(data)
    kept = next(item for item in plan["shots"] if item["shot_id"] == shot["shot_id"])
    for key in ("shot_number", "continuity_props_start", "state_changes"):
        _assert(kept.get(key) == shot[key], f"the finalized plan must keep {key}")


def test_schema_rejects_missing_creative_fields_only():
    data = _fixture()
    data["shots"][3]["visual_prompt"] = ""
    _expect_fail(data, "a shot without a visual_prompt must be rejected")
    data = _fixture()
    data["shots"][0]["dialogue_events"] = [{"speaker_id": "ghost", "text": "Hi.", "delivery": "in_person"}]
    ProductionPlan.model_validate(data)  # who may speak is the provider's decision, not a gate


def test_qwen_resolves_names_and_unions_scene_cast_and_unloads():
    import copy
    base = _fixture()
    unloaded = []

    class Backend:
        _vllm_session = object()
        def unload(self): unloaded.append(1)
        def _chat_json(self, system, user, **kw):
            payload = json.loads(user)
            if kw["call_name"].endswith("overview"):
                d = copy.deepcopy(_director_overview_fixture())
                import re as _re
                paragraph_ids = _re.findall(r"\[(P\d+)\]", str(payload.get("story", "")))
                chunks = _distribute_paragraph_ids(paragraph_ids, len(d["scenes"]))
                for index, sc in enumerate(d["scenes"]):
                    sc["character_ids"] = ["Mara"]  # name instead of id
                    if paragraph_ids:
                        sc["source_paragraphs"] = chunks[index]
                return {"title": "T", "characters": d["characters"], "scenes": d["scenes"]}
            out = []
            for sc in payload["scenes"]:
                for n in (1, 2, 3):
                    shot = copy.deepcopy(next(x for x in base["shots"] if x["shot_id"] == f"{sc['scene_id']}_shot_{n:03d}"))
                    shot["character_ids"] = ["Mara"]
                    shot["action_character_ids"] = ["Mara"]
                    draft = {k: shot[k] for k in ("shot_id","scene_id","shot_number","character_ids","action_character_ids","action","visual_prompt","background_description","overall_soundscape","non_diegetic_music","camera_shot","camera_angle","camera_movement","lens_and_depth_of_field","lighting","mood","dialogue_events","continuity_notes")}
                    draft["start_state"] = shot["continuity_start_state"]["state_description"]
                    draft["end_state"] = shot["continuity_end_state"]["state_description"]
                    draft["source_paragraphs"] = sc.get("source_paragraphs", ["P1"])
                    out.append(draft)
            return {"shots": out}

    plan = StoryDirector(backend=Backend()).convert_story("Mara crosses a depot. " * 20)
    _assert(len(plan.shots) == PRODUCTION_SHOT_COUNT and plan.shots[0].character_ids == ["char_001"],
            "names must resolve to ids across the configured production topology")
    _assert(unloaded, "local backend must be unloaded after conversion")


def test_groq_flow_uses_story_budget_and_does_not_return_api_key():
    from unittest import mock
    from planner.groq_provider import GroqProvider
    calls = []

    def fake_post(self, messages, **kw):
        calls.append(kw.get("max_completion_tokens"))
        return "story " * 1500

    secret = "SECRET-KEY-123"
    with mock.patch.object(GroqProvider, "_post", fake_post):
        provider = GroqProvider(api_key=secret)
        story = provider.generate_story("a thriller")
    _assert(calls == [GROQ_STORY_MAX_TOKENS], "story generation must use the Groq story token budget exactly once")
    # The key is intentionally held in memory by the provider, but must not be
    # returned as story content or included in user-facing result payloads.
    _assert(secret not in json.dumps({"story": story}), "API key leaked into generated story output")


def test_groq_api_uses_current_token_parameter_and_scoped_schema_fallback():
    from types import SimpleNamespace
    from unittest import mock
    from planner.groq_provider import GroqProvider, GroqAPIError
    provider = GroqProvider(api_key="test-key")
    ok = SimpleNamespace(
        status_code=200,
        text="",
        json=lambda: {"choices": [{"finish_reason": "stop", "message": {"content": "OK"}}]},
    )
    with mock.patch("planner.groq_provider.requests.post", return_value=ok) as post:
        result = provider._post([{"role": "user", "content": "ping"}],
                                max_completion_tokens=GROQ_CONVERSION_MAX_COMPLETION_TOKENS)
    _assert(result == "OK", "Groq test request should parse a successful response")
    payload = post.call_args.kwargs["json"]
    _assert(payload["max_completion_tokens"] == GROQ_CONVERSION_MAX_COMPLETION_TOKENS
            and "max_tokens" not in payload,
            "Groq must use the current max_completion_tokens API parameter")

    schema_unsupported = SimpleNamespace(
        status_code=400,
        text='{"error":"json_schema response_format is not supported for this model"}',
        json=lambda: {},
    )
    json_ok = SimpleNamespace(
        status_code=200,
        text="",
        json=lambda: {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}]},
    )
    with mock.patch(
        "planner.groq_provider.requests.post", side_effect=[schema_unsupported, json_ok]
    ) as post:
        result = provider._chat_json("system", "user", response_schema={"type": "object"})
    _assert(result == {"ok": True}, "unsupported schema should be eligible for JSON-object fallback")
    _assert(post.call_count == 2, "unsupported JSON Schema should make exactly one JSON-object fallback")
    first_payload = post.call_args_list[0].kwargs["json"]
    _assert(first_payload["response_format"]["type"] == "json_schema", "primary request must use native JSON Schema mode")
    _assert('"type":"object"' not in first_payload["messages"][0]["content"],
            "native JSON Schema must not be duplicated in the system prompt")
    fallback_payload = post.call_args.kwargs["json"]
    _assert('"type":"object"' in fallback_payload["messages"][0]["content"],
            "JSON-object fallback must retain the schema instruction in the prompt")
    _assert(fallback_payload["response_format"] == {"type": "json_object"},
            "fallback must use JSON-object mode")
    _assert(fallback_payload["max_completion_tokens"] == GROQ_CONVERSION_MAX_COMPLETION_TOKENS,
            "Groq conversion without an explicit stage cap must use its configured fallback budget")

    # The shared StoryDirector supplies a different explicit cap for the overview
    # and each shot batch. Groq must honor that value on both the primary schema
    # request and the JSON-object fallback path.
    with mock.patch("planner.groq_provider.requests.post", return_value=json_ok) as post:
        provider._chat_json("system", "user", response_schema={"type": "object"},
                            max_completion=DIRECTOR_OVERVIEW_MAX_TOKENS)
    _assert(post.call_args.kwargs["json"]["max_completion_tokens"] == DIRECTOR_OVERVIEW_MAX_TOKENS,
            "Groq StoryDirector conversion must honor the per-stage completion cap")

    with mock.patch(
        "planner.groq_provider.requests.post", side_effect=[schema_unsupported, json_ok]
    ) as post:
        provider._chat_json("system", "user", response_schema={"type": "object"},
                            max_completion=DIRECTOR_SHOT_BATCH_MAX_TOKENS)
    _assert(post.call_count == 2, "unsupported schema should make exactly one JSON-object fallback")
    _assert(post.call_args.kwargs["json"]["max_completion_tokens"] == DIRECTOR_SHOT_BATCH_MAX_TOKENS,
            "Groq JSON-object fallback must preserve the explicit stage completion cap")

    unrelated_bad_request = SimpleNamespace(
        status_code=400,
        text='{"error":"invalid temperature parameter"}',
        json=lambda: {},
    )
    with mock.patch("planner.groq_provider.requests.post", return_value=unrelated_bad_request) as post:
        try:
            provider._chat_json("system", "user", response_schema={"type": "object"})
        except GroqAPIError as exc:
            _assert(exc.status_code == 400, "unrelated HTTP 400 must remain visible")
        else:
            raise AssertionError("unrelated HTTP 400 must not be hidden by JSON fallback")
    _assert(post.call_count == 1, "unrelated HTTP 400 must not trigger a second request")

    # A transient TPM 429 must retry the exact same completion budget and body.
    rate_limited = SimpleNamespace(
        status_code=429,
        text=(f"Rate limit reached on tokens per minute (TPM): Limit {GROQ_CONVERSION_MAX_COMPLETION_TOKENS * 2:,}, "
              f"Used {GROQ_CONVERSION_MAX_COMPLETION_TOKENS * 2 - 1:,}, Requested "
              f"{GROQ_CONVERSION_MAX_COMPLETION_TOKENS:,}."),
        headers={"retry-after": "0"},
    )
    with mock.patch(
        "planner.groq_provider.requests.post", side_effect=[rate_limited, ok]
    ) as post, mock.patch("planner.groq_provider.time.sleep"):
        result = provider._post([{"role": "user", "content": "ping"}],
                                max_completion_tokens=GROQ_CONVERSION_MAX_COMPLETION_TOKENS)
    _assert(result == "OK" and post.call_count == 2, "transient TPM limit should retry after reset")
    first_payload, second_payload = [call.kwargs["json"] for call in post.call_args_list]
    _assert(first_payload == second_payload, "TPM retry must preserve the exact request and completion budget")
    _assert(second_payload["max_completion_tokens"] == GROQ_CONVERSION_MAX_COMPLETION_TOKENS,
            "TPM handling must never lower the runtime-configured max_completion_tokens")


def test_examples_match_the_canonical_schema():
    schema = json.loads((ROOT / "examples" / "production_plan.schema.json").read_text(encoding="utf-8"))
    _assert(schema == production_json_schema(), "examples/production_plan.schema.json is stale; regenerate it from the model")
    parse_production_json((ROOT / "examples" / "production_plan.example.json").read_text(encoding="utf-8"))
    request = json.loads((ROOT / "examples" / "user_story_request.json").read_text(encoding="utf-8"))
    _assert(request["input_mode"] in {"local_qwen", "groq", "imported_json"}, "example request has an invalid input_mode")

def test_source_paragraph_grounding_and_validation_gaps():
    from pipeline.production_orchestrator import ProductionOrchestrator

    story = "\n\n".join(f"Story paragraph {i} text." for i in range(1, 5))
    characters = [
        {"character_id": "c1", "name": "Mara", "embodiment": "physical"},
        {"character_id": "c2", "name": "SOL", "embodiment": "voice_only"},
    ]

    def plan_for(scene_paragraphs, shot_paragraphs, key_props=None, shot_start_props=None, scene_cast=None):
        scenes = []
        shots = []
        for index, paragraphs in enumerate(scene_paragraphs, start=1):
            scene_id = f"s{index}"
            scenes.append({
                "scene_id": scene_id,
                "scene_number": index,
                "character_ids": (scene_cast or {}).get(scene_id, ["c1"]),
                "key_props": (key_props or {}).get(scene_id, []),
                "source_paragraphs": paragraphs,
            })
            shots.append({
                "shot_id": f"{scene_id}_shot1",
                "scene_id": scene_id,
                "order": index,
                "character_ids": {"s1": ["c1"]}.get(scene_id, ["c1"]),
                "source_paragraphs": (shot_paragraphs or {}).get(scene_id, paragraphs),
                "continuity_props_start": (shot_start_props or {}).get(scene_id, []),
                "continuity_props_end": (shot_start_props or {}).get(scene_id, []),
            })
        return {
            "input_mode": "groq",
            "story": story,
            "characters": characters,
            "scenes": scenes,
            "shots": shots,
        }

    codes = lambda result: {finding.get("code") for finding in result.get("findings", [])}

    reversed_plan = plan_for([["P1"], ["P3"], ["P2", "P4"]], {})
    _assert("chronology_conflict" in codes(ProductionOrchestrator._semantic_review(reversed_plan)),
            "reversed source paragraph order must fail chronology review")

    missing_plan = plan_for([["P1"], ["P2"], ["P3"]], {})
    _assert("unmapped_source_paragraphs" in codes(ProductionOrchestrator._semantic_review(missing_plan)),
            "unassigned story paragraphs must fail coverage review")

    shot_missing_plan = plan_for([["P1", "P2"]], {"s1": ["P1"]})
    _assert("missing_source_paragraph" in codes(ProductionOrchestrator._semantic_review(shot_missing_plan)),
            "scene paragraphs not covered by shots must fail coverage review")

    mug_plan = plan_for([["P1", "P2"]], {}, key_props={"s1": ["detector"]},
                        shot_start_props={"s1": ["mug:in_hand"]})
    _assert("prop_not_in_source" in codes(ProductionOrchestrator._semantic_review(mug_plan)),
            "a prop absent from the source passages must fail prop review")

    cast_plan = plan_for([["P1"]], {}, scene_cast={"s1": ["c2"]})
    cast_plan["shots"][0]["character_ids"] = ["c1"]
    _assert("scene_cast_mismatch" in codes(ProductionOrchestrator._semantic_review(cast_plan)),
            "shot visible characters missing from scene cast must fail review")

    empty_plan = plan_for([[], [], []], {})
    _assert("missing_source_paragraph_mapping" in codes(ProductionOrchestrator._semantic_review(empty_plan)),
            "generated plans with no paragraph mapping must fail review")

    transition_plan = plan_for([["P1"], ["P2"]], {}, key_props={"s1": ["mug"], "s2": ["mug"]},
                               shot_start_props={"s1": ["mug:left_on_console"], "s2": []})
    transition_plan["shots"][0]["continuity_props_end"] = ["mug:left_on_console"]
    transition_plan["shots"][1]["continuity_props_start"] = []
    transition_plan["shots"][1]["continuity_props_end"] = ["mug:in_hand"]
    _assert("prop_transition_missing_start_state" in codes(
        ProductionOrchestrator._semantic_review(transition_plan)),
        "prop changing without a matching start state must fail review")

    left_behind_plan = plan_for([["P1"], ["P2"], ["P3"], ["P4"]], {},
                                key_props={"s1": ["mug"]})
    left_behind_plan["shots"][0]["continuity_props_start"] = ["mug:on_console"]
    left_behind_plan["shots"][0]["continuity_props_end"] = ["mug:left_on_console"]
    left_behind_plan["shots"][1]["continuity_props_start"] = []
    left_behind_plan["shots"][1]["continuity_props_end"] = []
    _assert(ProductionOrchestrator._semantic_review(left_behind_plan)["status"] == "pass",
            "a prop left behind and no longer required must not fail review")

    twelve_paragraph_story = "\n\n".join(f"Paragraph {i}." for i in range(1, 13))

    class BadMappingBackend:
        scenes_per_shot_batch = 0
        supports_parallel_batches = True
        def __init__(self):
            self.calls = []
        def _chat_json(self, system, user, **kwargs):
            self.calls.append(kwargs.get("call_name", ""))
            if kwargs.get("call_name") == "story_director_overview":
                return _director_overview_fixture()
            raise AssertionError("shot generation must not be called after invalid overview")

    backend = BadMappingBackend()
    try:
        StoryDirector(backend=backend).convert_story(twelve_paragraph_story)
    except ValueError as exc:
        _assert("paragraph" in str(exc).lower(), "invalid overview must report paragraph mapping")
    else:
        raise AssertionError("overview without full paragraph mapping must fail before shot batches")
    _assert(backend.calls == ["story_director_overview"],
            "invalid overview must stop before any shot-generation call")
    short_story = "Mara enters the depot. She crosses the marker. The storm rises."
    short_plan = StoryDirector(backend=FakeDirectorBackend()).convert_story(short_story)
    _assert(len(short_plan.shots) == PRODUCTION_SHOT_COUNT,
            "short stories with fewer paragraphs must still convert using shared paragraph mapping")

    three_scene_plan = plan_for([["P1"], ["P2"], ["P3"], ["P4"]], {},
                                key_props={"s1": ["mug"], "s3": ["mug"]})
    three_scene_plan["shots"][0]["continuity_props_end"] = ["mug:left_on_console"]
    three_scene_plan["shots"][2]["continuity_props_end"] = ["mug:in_hand"]
    _assert("prop_transition_missing_start_state" in codes(
        ProductionOrchestrator._semantic_review(three_scene_plan)),
        "a prop that reappears with a changed state after a gap must fail review")

    allowed_change_plan = plan_for([["P1"], ["P2"], ["P3"], ["P4"]], {},
                                   key_props={"s1": ["mug"], "s3": ["mug"]})
    allowed_change_plan["shots"][0]["continuity_props_end"] = ["mug:left_on_console"]
    allowed_change_plan["shots"][2]["continuity_props_start"] = ["mug:left_on_console"]
    allowed_change_plan["shots"][2]["continuity_props_end"] = ["mug:in_hand"]
    _assert(ProductionOrchestrator._semantic_review(allowed_change_plan)["status"] == "pass",
            "a state change with a matching start state must be allowed")

    out_of_range_plan = plan_for([["P999"], ["P2"], ["P3"], ["P4"]], {})
    _assert("source_paragraph_out_of_range" in codes(
        ProductionOrchestrator._semantic_review(out_of_range_plan)),
        "paragraph IDs outside the story passage range must fail review")

    p0_plan = plan_for([["P0"], ["P2"], ["P3"], ["P4"]], {})
    _assert("source_paragraph_out_of_range" in codes(
        ProductionOrchestrator._semantic_review(p0_plan)),
        "P0 must be rejected as an out-of-range source paragraph")

    schema_data = _fixture()
    schema_data["scenes"][0]["source_paragraphs"] = ["P0"]
    try:
        ProductionPlan.model_validate(schema_data)
    except Exception:
        pass
    else:
        raise AssertionError("schema must reject P0 source paragraph ids")

    alias_plan = plan_for([["P1"], ["P2"], ["P3"], ["P4"]], {},
                          key_props={"s1": ["mug"], "s2": ["mug"]})
    alias_plan["shots"][0]["continuity_props_end"] = ["coffee mug:left_on_console"]
    alias_plan["shots"][1]["continuity_props_start"] = ["mug:left_on_console"]
    alias_plan["shots"][1]["continuity_props_end"] = ["mug:left_on_console"]
    _assert(ProductionOrchestrator._semantic_review(alias_plan)["status"] == "pass",
            "common prop aliases such as coffee mug and mug must share continuity")

    from planner.story_director import split_sentences
    sentence_samples = (
        ("Dr. Mara enters. Mr. Hale waits. At 3 p.m. the alarm rings.",
         ["Dr. Mara enters.", "Mr. Hale waits.", "At 3 p.m. the alarm rings."]),
        ("Value is 3.14 today. Done.",
         ["Value is 3.14 today.", "Done."]),
        ("J. R. Smith arrives. He waits.",
         ["J. R. Smith arrives.", "He waits."]),
        ("The U.S. Navy waits. Done.",
         ["The U.S. Navy waits.", "Done."]),
    )
    for sample, expected in sentence_samples:
        _assert(split_sentences(sample) == expected,
                f"sentence splitter must keep abbreviations intact: {sample!r}")


def test_groq_sequential_continuity_handoff():
    from planner.groq_provider import GroqProvider
    _assert(GroqProvider.supports_sequential_continuity is True
            and GroqProvider.supports_parallel_batches is False,
            "Groq must be marked as a sequential backend with continuity handoff")

    class HandoffBackend(FakeDirectorBackend):
        scenes_per_shot_batch = 2
        supports_parallel_batches = False
        supports_sequential_continuity = True

        def __init__(self):
            super().__init__()
            self.batch_payloads = []

        def _chat_json(self, system, user, **kwargs):
            payload = json.loads(user)
            result = super()._chat_json(system, user, **kwargs)
            if kwargs.get("call_name") != "story_director_overview":
                self.batch_payloads.append(payload)
                index = len(self.batch_payloads)
                shots = result["shots"]
                if index == 1:
                    shots[-1]["props_start"] = []
                    shots[-1]["props_end"] = ["mug:left_on_console", "detector:in_hand"]
                    shots[-1]["end_state"] = "Mara leaves the mug on the console and holds the detector."
                elif index == 2:
                    shots[-1]["props_end"] = ["detector:in_hand"]
                    shots[-1]["end_state"] = "Mara enters the tunnel holding the detector."
            return result

    story = "\n\n".join(f"Paragraph {i}." for i in range(1, 13))
    backend = HandoffBackend()
    StoryDirector(backend=backend).convert_story(story)
    _assert(len(backend.batch_payloads) == 6, "six Groq batches must be produced")
    _assert("continuity_from_previous_batch" not in backend.batch_payloads[0],
            "first batch must not receive a handoff")
    handoff2 = backend.batch_payloads[1].get("continuity_from_previous_batch")
    _assert(isinstance(handoff2, dict)
            and "leaves the mug" in str(handoff2.get("end_state", ""))
            and "mug:left_on_console" in (handoff2.get("prop_states") or [])
            and "detector:in_hand" in (handoff2.get("prop_states") or []),
            "second batch must receive the previous batch's real end state and prop states")
    handoff3 = backend.batch_payloads[2].get("continuity_from_previous_batch")
    _assert(isinstance(handoff3, dict)
            and "enters the tunnel" in str(handoff3.get("end_state", ""))
            and "mug:left_on_console" in (handoff3.get("prop_states") or []),
            "later handoff must retain last-known prop state even when the prior batch omitted it")


def main():
    tests = [test_production_schema_is_shared_and_provider_compatible,
             test_qwen_client_availability_property,
             test_qwen_vllm_runtime_helpers_are_implemented,
             test_qwen_conversion_uses_configured_batches_and_no_repair_agent,
             test_story_director_keeps_provider_output_unedited,
             test_author_brief_is_never_dropped_for_long_story,
             test_groq_uses_small_sequential_shot_batches,
             test_production_compiler_produces_runtime_plan,
             test_runtime_contracts_accept_action_subset_and_remote_dialogue,
             test_imported_json_is_normalized_and_environment_shots_stay_empty,
             test_schema_rejects_inconsistent_character_membership_and_empty_direction,
             test_end_to_end_order_delivery_and_required_fields,
             test_authored_shot_fields_survive_to_the_reviewed_plan,
             test_truncated_director_replies_are_retried_smaller,
             test_schema_rejects_missing_creative_fields_only,
             test_qwen_resolves_names_and_unions_scene_cast_and_unloads,
             test_examples_match_the_canonical_schema,
             test_groq_flow_uses_story_budget_and_does_not_return_api_key,
             test_groq_api_uses_current_token_parameter_and_scoped_schema_fallback,
             test_source_paragraph_grounding_and_validation_gaps,
             test_groq_sequential_continuity_handoff]
    for test in tests:
        test()
    print(f"Story mode validation PASSED ({len(tests)} checks).")


if __name__ == "__main__":
    main()
