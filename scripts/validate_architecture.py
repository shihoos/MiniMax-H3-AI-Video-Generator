#!/usr/bin/env python3
"""Validation for the typed Python/Pydantic/Jinja2/tooling architecture additions."""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


def test_pydantic_blueprint_schema_and_model_validation():
    import validate_director as vd
    from pydantic import ValidationError
    from planner.story_blueprint_schema import blueprint_json_schema, blueprint_response_format, parse_blueprint_json
    from planner.story_models import ArchitectBlueprintModel
    from planner.qwen_director_runtime import OutputSchemaInvalidError
    schema = blueprint_json_schema(12)
    _assert(set(schema["required"]) == set(schema["properties"]), "Pydantic-generated schema must require every field")
    _assert(schema["properties"]["scenes"]["minItems"] == 12 and schema["properties"]["scenes"]["maxItems"] == 12,
            "Pydantic-generated schema must preserve exact scene bounds")
    _assert(schema["properties"]["cast"]["items"]["properties"]["embodiment"]["enum"],
            "Pydantic enum must generate schema enum")
    _assert("source_fact_ledger" not in schema["properties"],
            "AI schema must not ask for Expand ledger")
    expand_schema = blueprint_response_format(12, include_source_fact_ledger=True)["json_schema"]["schema"]
    _assert("source_fact_ledger" in expand_schema["required"],
            "Expand schema must require the ledger from the Pydantic model")
    fixture = vd._blueprint_json_from_fixture()
    model = ArchitectBlueprintModel.model_validate(fixture)
    _assert(len(model.scenes) == 12 and len(model.cast) == len(fixture["cast"]),
            "Pydantic model must validate the canonical blueprint fixture")
    broken = copy.deepcopy(fixture)
    broken["unexpected_field"] = True
    try:
        ArchitectBlueprintModel.model_validate(broken)
    except ValidationError:
        pass
    else:
        raise AssertionError("Pydantic model must reject extra fields")
    broken2 = copy.deepcopy(fixture)
    del broken2["scenes"][0]["event"]
    try:
        parse_blueprint_json(json.dumps(broken2))
    except OutputSchemaInvalidError:
        pass
    else:
        raise AssertionError("parse_blueprint_json must surface typed output schema errors")
    try:
        parse_blueprint_json("{not-json")
    except Exception as exc:
        _assert(getattr(exc, "code", "") == "INVALID_MODEL_JSON", f"malformed JSON must remain INVALID_MODEL_JSON: {exc}")
    else:
        raise AssertionError("malformed JSON must fail")


def test_typed_scene_ids_and_canonical_plan_index():
    import validate_director as vd
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, parse_scene_state_typed
    plan = build_plan(vd._blueprint_json_from_fixture(), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    record = plan.scenes[1]
    _assert(isinstance(record.on_screen_character_ids, tuple) and record.on_screen_character_ids,
            "SceneRecord must expose typed character ID tuples")
    _assert("none" not in {str(v).casefold() for v in record.on_screen_character_ids},
            "typed presence must not contain none sentinels")
    typed = parse_scene_state_typed(record)
    _assert(typed["ON_SCREEN_CHARACTER_IDS"] == record.on_screen_character_ids
            and isinstance(typed["EVENT"], str)
            and "ON_SCREEN_PRESENT" not in typed and "ENTRY_PRESENT" not in typed
            and "EXIT_PRESENT" not in typed and "none" not in {
                str(v).casefold() for value in typed.values() if isinstance(value, tuple) for v in value
            },
            "typed scene-state adapter must expose typed IDs without legacy comma/none keys")
    canonical = plan.canonical_model()
    derived = canonical.derived_on_screen_scenes()
    _assert(derived == plan.derived_on_screen_scenes(),
            "derived scene reverse index must match between canonical and legacy views")
    cid = plan.cast[0]["character_id"]
    _assert(cid in derived and derived[cid] == sorted(derived[cid]),
            f"derived on-screen scenes must be a sorted reverse index for {cid!r}: {derived!r}")
    from dataclasses import fields as dataclass_fields
    _assert("entry_present_ids" in {item.name for item in dataclass_fields(type(record))}
            and "state" not in {item.name for item in dataclass_fields(type(record))},
            "SceneRecord must store typed ID collections internally, with state only as an adapter")
    crate = vd._blueprint_json_from_fixture()
    crate["cast"][0]["on_screen_scenes"] = [12]
    crate["cast"][0]["appearances"] = [{"scene": 12, "context": "physical"}]
    canonical_plan = build_plan(crate, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS).canonical_model()
    listed = canonical_plan.cast[0].on_screen_scenes
    _assert(listed == canonical_plan.derived_on_screen_scenes()[cid],
            "canonical CAST on_screen_scenes must be derived from scene-level presence, not authored duplicate")


def test_finding_enum_rules_and_deduplicated_histogram():
    import validate_director as vd
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.findings import Finding, FindingCode, FindingSeverity, build_finding_histogram
    from planner.story_contracts import build_plan, structural_finding
    from planner.contract_rules import run_story_contract_rules
    finding = structural_finding("handoff", code="next_cause")
    _assert(isinstance(finding.code, FindingCode) and finding.code == "next_cause",
            "legacy finding code must coerce to FindingCode")
    plan = build_plan(vd._blueprint_json_from_fixture(), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(run_story_contract_rules(plan) == [], "valid fixture must pass deterministic rules")
    data = plan.to_dict()
    data["cast"].append(dict(data["cast"][0]))
    data["scenes"]["1"]["ON_SCREEN_PRESENT"] = "char_missing"
    data["scenes"]["2"]["ENTRY_PRESENT"] = "char_missing"
    rules = run_story_contract_rules(data)
    codes = {str(item.code) for item in rules}
    _assert(FindingCode.DUPLICATE_CHARACTER_ID.value in codes and FindingCode.UNKNOWN_CHARACTER_REFERENCE.value in codes,
            f"rule registry must report duplicate and unknown IDs: {codes!r}")
    duplicate = Finding(code=FindingCode.CAST_IDENTITY, message="same", stage="stage_a")
    histogram = build_finding_histogram([duplicate, duplicate, Finding(code=FindingCode.CAST_IDENTITY, message="same", stage="stage_b")])
    _assert(histogram["unique_finding_count"] == 1 and histogram["occurrence_count"] == 3
            and histogram["duplicate_occurrence_count"] == 2
            and histogram["by_stage_occurrences"] == {"stage_a": 2, "stage_b": 1},
            f"histogram must distinguish unique findings and stage occurrences: {histogram!r}")


def test_repair_schema_uses_dynamic_allowed_id_enums():
    from planner.qwen_director import QwenDirector
    schema = QwenDirector._patch_response_format(
        [1], include_character_state=True,
        allowed_character_ids=["char_001", "char_002"],
        allowed_actor_ids=["char_001", "ent_001"],
        allowed_entity_ids=["ent_001"],
    )["json_schema"]["schema"]
    scene_props = schema["properties"]["scenes"]["items"]["properties"]
    _assert(scene_props["on_screen_character_ids"]["items"].get("enum") == ["char_001", "char_002"]
            and scene_props["exit_present_ids"]["items"].get("enum") == ["char_001", "char_002"],
            "scene repair presence arrays must use allowed CAST ID enums")
    _assert(schema["properties"]["cast"]["items"]["properties"]["character_id"].get("enum") == ["char_001", "char_002"],
            "CAST repair must use allowed character_id enum")
    event_props = schema["properties"]["state_events"]["items"]["properties"]
    _assert(event_props["entity_id"].get("enum") == ["ent_001"]
            and set(event_props["actor_id"].get("enum")) == {"", "char_001", "ent_001"},
            "state-event repair IDs must use allowed registry/actor enums")


def test_prompt_templates_use_jinja_strict_undefined_and_hashes():
    from jinja2 import UndefinedError
    from planner.prompt_templates import (
        list_prompt_templates, prompt_template_hash, render_prompt_template,
    )
    from planner.qwen_director_prompts import SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT
    names = list_prompt_templates()
    for expected in ("author_system.j2", "author_length_contract.j2", "architect_system.j2", "shot_director_system.j2"):
        _assert(expected in names, f"missing prompt template: {expected}")
    _assert("__SHOTS_PER_SCENE__" in SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT,
            "shot template default must preserve legacy placeholder until batch rendering")
    from planner.prompt_templates import AUTHOR_LENGTH_TEMPLATE_FIXTURE
    rendered = render_prompt_template(
        "author_length_contract.j2", **AUTHOR_LENGTH_TEMPLATE_FIXTURE,
    )
    _assert("SCENE 01: 100 words" in rendered and "100-100" in rendered,
            "author length template must render dynamic allocation variables")
    try:
        render_prompt_template("author_length_contract.j2", n=12)
    except UndefinedError:
        pass
    else:
        raise AssertionError("Jinja StrictUndefined must reject missing template variables")
    first = prompt_template_hash("author_system.j2", source_rule="rule", length_contract=rendered)
    second = prompt_template_hash("author_system.j2", source_rule="rule", length_contract=rendered)
    _assert(first == second and len(first) == 64, "prompt template hash must be deterministic SHA-256")
    from planner.prompt_templates import GOLDEN_PROMPT_TEMPLATE_HASHES
    _assert(prompt_template_hash(
        "author_length_contract.j2", **AUTHOR_LENGTH_TEMPLATE_FIXTURE,
    ) == GOLDEN_PROMPT_TEMPLATE_HASHES["author_length_contract.j2"],
        "golden prompt hash changed; update intentionally with prompt review")
    _assert(prompt_template_hash("shot_director_system.j2") == GOLDEN_PROMPT_TEMPLATE_HASHES["shot_director_system.j2"],
            "golden Shot Director prompt hash changed")


def test_pydantic_settings_and_runtime_config_validation():
    from pydantic import ValidationError
    from planner.settings import (
        VLMSettings, load_runtime_config, validate_runtime_config,
    )
    config = load_runtime_config()
    _assert(config.director.story_contract.target_words == 1920
            and config.director.story_contract.minimum_words == 1400,
            "Pydantic runtime config must preserve story targets")
    vlm = VLMSettings(
        h3_vlm_enabled=True,
        h3_vlm_endpoint="http://127.0.0.1:8001/v1",
        h3_vlm_model="test-vlm",
        h3_vlm_api_key="not-for-logs-secret",
        h3_vlm_timeout_seconds=120,
    )
    public = vlm.public_dict()
    _assert(public["available"] and public["timeout_seconds"] == 120
            and public["api_key_configured"] is True
            and "not-for-logs-secret" not in json.dumps(public),
            f"settings public view must not expose API keys: {public!r}")
    raw = {"director": {"context": 1, "story_max_tokens": 1, "tensor_parallel_size": 1,
                        "story_contract": {"scene_count": 0, "shots_per_scene": 1,
                                           "words_per_scene": 1, "target_words": 1, "minimum_words": 1,
                                           "writer_words_per_scene": 1, "accept_min_words": 1}}}
    try:
        validate_runtime_config(raw)
    except ValidationError:
        pass
    else:
        raise AssertionError("invalid runtime YAML must fail Pydantic model validation")


def test_media_process_wrapper_validates_args_timeouts_and_failures():
    from execution.media_process import (
        MediaProcessError, MediaProcessTimeoutError, _command_list,
        ffprobe_json, run_media_command,
    )
    try:
        _command_list("ffmpeg", "-i input.mp4")
    except TypeError:
        pass
    else:
        raise AssertionError("media wrapper must reject string shell interpolation")
    ok = run_media_command(sys.executable, ["-c", "print('media-ok')"], timeout=10)
    _assert(ok.returncode == 0 and "media-ok" in ok.stdout, "media wrapper must capture stdout")
    try:
        run_media_command(sys.executable, ["-c", "import time; time.sleep(0.2)"], timeout=0.02)
    except MediaProcessTimeoutError:
        pass
    else:
        raise AssertionError("media wrapper must classify timeouts")
    try:
        run_media_command(sys.executable, ["-c", "import sys; sys.exit(3)"], timeout=10)
    except MediaProcessError as exc:
        _assert("rc=3" in str(exc), "media wrapper must surface return code and stderr")
    else:
        raise AssertionError("media wrapper must reject nonzero exit")
    try:
        ffprobe_json(ROOT / "definitely-missing-media-file.mp4")
    except MediaProcessError:
        pass
    else:
        raise AssertionError("ffprobe_json must fail on missing files")


def test_dialogue_feasibility_preflight_fails_before_mutation():
    from pipeline.dialogue_timeline import DialogueFeasibilityError, DialogueTimeline
    timeline = DialogueTimeline(characters=[{"character_id": "char_001", "name": "Ines Vale", "aliases": []}])
    shot = {
        "shot_id": "scene_001_shot_001",
        "duration_seconds": 5.2,
        "dialogue_events": [{
            "speaker_id": "char_001", "speaker": "Ines Vale", "text": "Hold the line.",
            "expected_duration_seconds": 15.5, "delivery": "in_person",
        }],
    }
    original = copy.deepcopy(shot)
    try:
        timeline.schedule_shot(shot)
    except DialogueFeasibilityError as exc:
        _assert(exc.required_seconds > exc.maximum_seconds
                and "minimum_required_seconds=" in str(exc)
                and "maximum_h3_seconds=" in str(exc),
                f"feasibility error must report exact constraint: {exc}")
    else:
        raise AssertionError("infeasible dialogue must fail before scheduling")
    _assert(shot == original, "feasibility failure must not mutate duration or timing fields")
    legal = copy.deepcopy(original)
    legal["dialogue_events"][0]["expected_duration_seconds"] = 2.0
    events = timeline.schedule_shot(legal)
    _assert(events and legal["duration_seconds"] >= 5.2, "legal dialogue must schedule normally")


def test_bootstrap_prebuilt_wheel_and_torch_wheelhouse_validation():
    spec = importlib.util.spec_from_file_location("h3_bootstrap_arch_test", ROOT / "kaggle/bootstrap.py")
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    runtime = {
        "sage_attention": {
            "revision": "9f1c9a29be73abc3e92a56649bb24ce4278aea47",
            "version": "2.1.1-sm75.4",
        },
        "pytorch": {
            "version": "2.15.0", "cuda": "cu132",
            "torchvision_version": "0.29.2+cu132", "torchaudio_version": "2.11.1+cu132",
        },
    }
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wheel = root / f"sageattention-2.1.1-sm75.4-{py_tag}-{py_tag}-linux_x86_64.whl"
        wheel.write_bytes(b"test-wheel-content")
        manifest = {
            "schema": 1,
            "sage_revision": runtime["sage_attention"]["revision"],
            "sage_version": runtime["sage_attention"]["version"],
            "torch_version": "2.15.0+cu132",
            "torch_cuda": "cu132",
            "python_tag": py_tag,
            "platform": "linux_x86_64",
            "gpu_arch": "sm75",
            "patch_recipe": bootstrap.SAGE_PREBUILT_PATCH_RECIPE,
            "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            "patched_kernel_sha256": "a" * 64,
            "patched_setup_sha256": "b" * 64,
        }
        _assert(not bootstrap._validate_sage_prebuilt_manifest(runtime, manifest, wheel),
                "valid prebuilt Sage manifest must pass")
        bad = dict(manifest, sage_revision="0" * 40)
        _assert(bootstrap._validate_sage_prebuilt_manifest(runtime, bad, wheel),
                "wrong Sage revision must reject prebuilt wheel")
        bad_hash = dict(manifest, wheel_sha256="0" * 64)
        _assert(bootstrap._validate_sage_prebuilt_manifest(runtime, bad_hash, wheel),
                "wrong wheel hash must reject prebuilt wheel")
        wheelhouse = root / "wheelhouse"
        wheelhouse.mkdir()
        import zipfile
        files = {}
        def make_wheel(name: str) -> None:
            p = wheelhouse / name
            with zipfile.ZipFile(p, "w") as archive:
                archive.writestr(
                    f"{name.split('-')[0]}-1.dist-info/METADATA",
                    "Metadata-Version: 2.1\nName: " + name.split("-")[0] + "\nVersion: 1\n",
                )
            files[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        for name in ("torch-2.15.0+cu132-cp312-cp312-linux_x86_64.whl",
                     "torchvision-0.29.2+cu132-cp312-cp312-linux_x86_64.whl",
                     "torchaudio-2.11.1+cu132-cp312-cp312-linux_x86_64.whl",
                     "filelock-3.20.0-py3-none-any.whl"):
            make_wheel(name)
        requires = ["torch", "torchvision", "torchaudio", "filelock"]
        (wheelhouse / "torch_wheelhouse_manifest.json").write_text(json.dumps({
            "schema": 1, "torch_version": "2.15.0", "torch_cuda": "cu132",
            "requires": requires, "files": files,
        }), encoding="utf-8")
        runtime["pytorch"]["wheelhouse_dir"] = str(wheelhouse)
        _assert(bootstrap._torch_wheelhouse_manifest_issues(runtime, wheelhouse) == [],
                "valid wheelhouse manifest must pass")
        args = bootstrap._torch_wheelhouse_args(runtime)
        _assert(args[:2] == ["--no-index", "--find-links"] and str(wheelhouse) in args,
                f"complete wheelhouse closure must yield offline args: {args!r}")
        incomplete = dict(files)
        incomplete.pop("filelock-3.20.0-py3-none-any.whl")
        (wheelhouse / "torch_wheelhouse_manifest.json").write_text(json.dumps({
            "schema": 1, "torch_version": "2.15.0", "torch_cuda": "cu132",
            "requires": requires, "files": incomplete,
        }), encoding="utf-8")
        _assert(bootstrap._torch_wheelhouse_manifest_issues(runtime, wheelhouse),
                "incomplete required dependency closure must be rejected")
        files["torch-2.15.0+cu132-cp312-cp312-linux_x86_64.whl"] = "0" * 64
        (wheelhouse / "torch_wheelhouse_manifest.json").write_text(json.dumps({
            "schema": 1, "torch_version": "2.15.0", "torch_cuda": "cu132",
            "requires": requires, "files": files,
        }), encoding="utf-8")
        _assert(bootstrap._torch_wheelhouse_manifest_issues(runtime, wheelhouse),
                "tampered wheelhouse hash must be rejected")


def test_python_contract_rule_registry_is_enforced_and_no_rust_runtime_exists():
    import validate_director as vd
    from pydantic import ValidationError
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.contract_rules import run_story_contract_rules
    from planner.findings import Finding, FindingCode
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    from planner.story_models import canonical_plan_candidate, canonical_plan_from_story_plan, RepairPatchModel
    plan = build_plan(vd._blueprint_json_from_fixture(), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(not (ROOT / "rust").exists() and not (ROOT / "planner" / "rust_contract_core.py").exists(),
            "Rust runtime bridge/crate must be removed from this Python-only version")
    _assert("H3_RUST_CONTRACT" not in (ROOT / ".env.example").read_text(encoding="utf-8"),
            "Rust bridge environment controls must be removed")
    _assert(run_story_contract_rules(plan) == [], "Python deterministic rules must pass valid fixture")
    _assert(isinstance(Finding(code=FindingCode.CAST_IDENTITY, message="typed"), Finding),
            "Finding must accept typed FindingCode")
    try:
        Finding(code="not_a_real_finding_code", message="x")
    except ValidationError:
        pass
    else:
        raise AssertionError("Finding.code must reject unknown strings")
    import planner.contract_rules as rules_module
    original = rules_module.run_story_contract_rules
    marker = Finding(
        code=FindingCode.CAST_IDENTITY, message="python rule enforcement marker",
        characters=("char_001",), fields=("identity",), stage="test_rule",
    )
    try:
        rules_module.run_story_contract_rules = lambda payload: [marker]
        findings = [str(item) for item in validate_blueprint_state_contract(plan, DIRECTOR_STORY_SCENES)]
        _assert(any("python rule enforcement marker" in item for item in findings),
                f"Python rule registry findings must be enforced in story validation: {findings!r}")
    finally:
        rules_module.run_story_contract_rules = original
    candidate, errors = canonical_plan_candidate(plan)
    _assert(candidate is not None and errors == [], "valid plan must produce canonical model")
    broken = plan.to_dict()
    broken["scenes"]["1"]["ON_SCREEN_PRESENT"] = "char_001"
    delayed = broken["cast"][0]
    delayed["death_scene"] = 12
    delayed["fate_status"] = "dead"
    # Use a truly invalid canonical payload to ensure no model_construct fallback.
    invalid = plan.to_dict()
    invalid["cast"][0].pop("character_id", None)
    invalid_plan = type(plan).from_dict(plan.to_dict())
    object.__setattr__(invalid_plan, "cast", (invalid["cast"][0],))
    invalid_candidate, invalid_errors = canonical_plan_candidate(invalid_plan)
    _assert(invalid_candidate is None and invalid_errors,
            "invalid plan must not silently become a CanonicalStoryPlanModel")
    try:
        canonical_plan_from_story_plan(invalid_plan)
    except ValidationError:
        pass
    else:
        raise AssertionError("canonical_plan_from_story_plan must validate strictly without model_construct")
    RepairPatchModel.model_validate({"scenes": [{"event": "typed scene patch"}]})
    try:
        RepairPatchModel.model_validate({"scenes": [{"on_screen_character_ids": "not-a-list"}]})
    except ValidationError:
        pass
    else:
        raise AssertionError("RepairPatchModel must deeply validate nested record fields")


def test_sqlite_job_events_are_transactional_and_plans_remain_json():
    from pipeline.job_queue import ProductionJobQueue
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        queue = ProductionJobQueue(root / "jobs.sqlite3")
        plan_path = root / "plan.json"
        plan_path.write_text(json.dumps({"production_id": "p1"}), encoding="utf-8")
        job_id = queue.submit("p1", plan_path)
        claimed = queue.claim_next(lease_seconds=60)
        _assert(claimed and claimed["job_id"] == job_id, "job queue must claim submitted job")
        queue.complete(job_id, {"final_video": "out.mp4"}, worker_token=claimed["worker_token"])
        events = [row["event"] for row in queue.list_events(job_id)]
        _assert(events == ["submitted", "claimed", "completed"],
                f"SQLite control-plane must record lifecycle events: {events!r}")
        _assert(queue.get(job_id)["status"] == "completed", "job status must remain authoritative in SQLite")
        _assert(plan_path.is_file() and json.loads(plan_path.read_text(encoding="utf-8"))["production_id"] == "p1",
                "immutable plan JSON snapshot must remain outside SQLite")


def test_scene_event_id_reference_is_validated_when_authored():
    import validate_director as vd
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.story_contracts import build_plan, validate_blueprint_state_contract
    data = copy.deepcopy(vd._blueprint_json_from_fixture())
    data["state_events"][0]["scene_event_id"] = f"scene_{int(data['state_events'][0]['scene']):02d}_event"
    plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    _assert(not any("scene_event_id" in str(item) for item in validate_blueprint_state_contract(plan, 12)),
            "matching scene_event_id must validate")
    data["state_events"][0]["scene_event_id"] = "scene_99_event"
    bad_plan = build_plan(data, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    findings = [str(item) for item in validate_blueprint_state_contract(bad_plan, 12)]
    _assert(any("scene_event_id" in item and "scene_99_event" in item for item in findings),
            f"wrong scene_event_id must fail closed: {findings!r}")
    # Multi-transition scene: multiple state events may reference the same authoritative
    # per-scene causal event ID; the contract is one authoritative scene EVENT.
    multi = copy.deepcopy(vd._blueprint_json_from_fixture())
    first = copy.deepcopy(multi["state_events"][0])
    first["state_event_id"] = "evt_multi_a"
    first["scene_event_id"] = f"scene_{int(first['scene']):02d}_event"
    second = copy.deepcopy(first)
    second["state_event_id"] = "evt_multi_b"
    second["kind"] = "entity_state"
    second["from_state"] = "unverified"
    second["to_state"] = "verified"
    multi["state_events"] = [first, second]
    multi_plan = build_plan(multi, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    multi_findings = [str(item) for item in validate_blueprint_state_contract(multi_plan, 12)]
    _assert(not any("scene_event_id" in item for item in multi_findings),
            f"multiple transitions in one scene may share its authoritative scene event ID: {multi_findings!r}")


def test_dotenv_project_file_loads_for_vlm_and_director_settings():
    from planner.settings import get_director_env_settings, get_vlm_settings
    env_path = ROOT / ".env"
    original_bytes = env_path.read_bytes() if env_path.is_file() else None
    keys = (
        "H3_VLM_ENABLED", "H3_VLM_ENDPOINT", "H3_VLM_MODEL", "H3_VLM_API_KEY",
        "H3_DIRECTOR_MODEL_PATH",
    )
    saved_env = {key: os.environ.pop(key, None) for key in keys}
    try:
        env_path.write_text(
            "\n".join((
                "H3_VLM_ENABLED=1",
                "H3_VLM_ENDPOINT=http://127.0.0.1:8001/v1",
                "H3_VLM_MODEL=dotenv-test-model",
                "H3_VLM_API_KEY=test-dotenv-secret-value",
                "H3_DIRECTOR_MODEL_PATH=/tmp/dotenv-director-model",
            )) + "\n",
            encoding="utf-8",
        )
        vlm = get_vlm_settings()
        director = get_director_env_settings()
        _assert(vlm.h3_vlm_endpoint == "http://127.0.0.1:8001/v1"
                and vlm.h3_vlm_model == "dotenv-test-model"
                and director.h3_director_model_path == "/tmp/dotenv-director-model",
                "project-root .env values must load into VLM and Director settings")
        public = vlm.public_dict()
        _assert(public["api_key_configured"] is True
                and "test-dotenv-secret-value" not in json.dumps(public),
                "VLM public settings must not expose the .env API key")
        child_env = dict(os.environ)
        for key in keys:
            child_env.pop(key, None)
        probe = subprocess.run(
            [
                sys.executable, "-c",
                "import os; from planner.config import DIRECTOR_MODEL_PATH; "
                "from planner.settings import get_vlm_settings; "
                "v = get_vlm_settings(); "
                "print(os.getenv('H3_VLM_ENDPOINT', ''), '|', v.h3_vlm_endpoint, '|', "
                "os.getenv('H3_VLM_MODEL', ''), '|', v.h3_vlm_model, '|', "
                "os.getenv('H3_DIRECTOR_MODEL_PATH', ''), '|', str(DIRECTOR_MODEL_PATH))",
            ],
            cwd=str(ROOT), env=child_env, capture_output=True, text=True, check=False,
        )
        fields = [item.strip() for item in (probe.stdout or "").strip().split("|")]
        _assert(probe.returncode == 0 and len(fields) == 6
                and fields[0] == fields[1] == "http://127.0.0.1:8001/v1"
                and fields[2] == fields[3] == "dotenv-test-model"
                and fields[4] == fields[5] == "/tmp/dotenv-director-model",
                f"subprocess os.getenv and Pydantic Settings must agree on .env values: rc={probe.returncode} "
                f"stdout={probe.stdout!r} stderr={probe.stderr!r}")
        from kaggle.env import parse_env_file
        fallback_values = parse_env_file(env_path)
        _assert(fallback_values.get("H3_VLM_MODEL") == "dotenv-test-model"
                and fallback_values.get("H3_DIRECTOR_MODEL_PATH") == "/tmp/dotenv-director-model",
                "dependency-tolerant .env parser must load the same values")
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if original_bytes is None:
            env_path.unlink(missing_ok=True)
        else:
            env_path.write_bytes(original_bytes)


def test_qa_exceptions_always_produce_explicit_quality_gate_decisions():
    from pipeline.quality_gate import ProductionQualityGate
    from pipeline.visual_feedback import VisualFeedbackEngine
    from execution.production_runner import ProductionRunner
    class GoodObserver:
        def observe_video_tail(self, video_path, frame_path):
            return {"sha256": "x"}
    class BadObserver:
        def observe_video_tail(self, video_path, frame_path):
            raise RuntimeError("observer exploded")
    class GoodVLM:
        available = False
        configuration_warning = "VLM endpoint not configured"
        def score_frames(self, *args, **kwargs):
            raise AssertionError("not called")
    class FailingVLM:
        available = True
        configuration_warning = ""
        def score_frames(self, *args, **kwargs):
            raise RuntimeError("VLM request exploded")
    class FailingGate:
        def evaluate(self, *args, **kwargs):
            raise RuntimeError("gate exploded")
    observer_failed = VisualFeedbackEngine(BadObserver(), GoodVLM(), ProductionQualityGate()).analyze("v.mp4", "f.png")
    _assert(observer_failed["quality_gate"]["status"] == "review"
            and observer_failed["quality_gate"]["recommended_action"] == "review"
            and observer_failed["quality_gate"]["decision_reason"] == "qa_evidence_unavailable",
            f"observer exception must produce explicit review quality gate: {observer_failed!r}")
    vlm_failed = VisualFeedbackEngine(GoodObserver(), FailingVLM(), ProductionQualityGate()).analyze("v.mp4", "f.png")
    _assert(vlm_failed.get("vlm_request_failed") is True
            and vlm_failed["quality_gate"]["status"] == "review"
            and vlm_failed["quality_gate"]["decision_reason"] == "vlm_request_failed",
            f"VLM request exception must produce explicit review quality gate: {vlm_failed!r}")
    gate_failed = VisualFeedbackEngine(GoodObserver(), GoodVLM(), FailingGate()).analyze("v.mp4", "f.png")
    _assert(gate_failed["quality_gate"]["status"] == "review"
            and gate_failed["quality_gate"]["recommended_action"] == "review"
            and "Quality gate exception" in gate_failed["quality_gate"]["error"],
            f"quality-gate exception must produce explicit review decision: {gate_failed!r}")
    from planner.settings import VLMSettings
    malformed = VLMSettings(
        h3_vlm_enabled=True, h3_vlm_endpoint="not-a-valid-url", h3_vlm_model="test-model",
    )
    _assert(malformed.available is False and malformed.public_dict()["endpoint_valid"] is False,
            "malformed VLM endpoint must not report available")
    bad_port = VLMSettings(
        h3_vlm_enabled=True, h3_vlm_endpoint="http://127.0.0.1:not-a-port", h3_vlm_model="test-model",
    )
    _assert(bad_port.available is False and bad_port.public_dict()["endpoint_valid"] is False,
            "invalid VLM endpoint port must not report available")
    bad_host = VLMSettings(
        h3_vlm_enabled=True, h3_vlm_endpoint="http://not a host", h3_vlm_model="test-model",
    )
    _assert(bad_host.available is False and bad_host.public_dict()["endpoint_valid"] is False,
            "invalid VLM hostname must not report available")
    import pipeline.vlm_analyzer as vlm_module
    saved_env = {key: os.environ.get(key) for key in ("H3_VLM_ENABLED", "H3_VLM_ENDPOINT", "H3_VLM_MODEL")}
    try:
        os.environ["H3_VLM_ENABLED"] = "1"
        os.environ["H3_VLM_ENDPOINT"] = "not-a-valid-url"
        os.environ["H3_VLM_MODEL"] = "test-model"
        _assert(vlm_module.VLMAnalyzer().available is False,
                "VLMAnalyzer must require a valid HTTP(S) endpoint")
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    optional = ProductionQualityGate(semantic_required=False).evaluate(
        {"observed_state": {"sha256": "x"}, "vision_warning": "VLM endpoint not configured"},
        technical_ok=True,
    )
    _assert(optional["status"] == "accept" and optional["evidence_level"] == "technical_only"
            and optional["decision_reason"] == "technical_only_vlm_unavailable_optional_policy",
            f"optional unavailable VLM policy must be explicit technical-only: {optional!r}")
    required = ProductionQualityGate(semantic_required=True).evaluate(
        {"observed_state": {"sha256": "x"}, "vision_warning": "VLM endpoint not configured"},
        technical_ok=True,
    )
    _assert(required["status"] == "review" and required["decision_reason"] == "vlm_unavailable",
            f"required unavailable VLM must fail to review: {required!r}")
    runner = ProductionRunner.__new__(ProductionRunner)
    runner.vlm_qa_required = True
    class UnavailableVLM:
        available = False
    runner.vlm_analyzer = UnavailableVLM()
    try:
        runner._validate_vlm_qa_policy_preflight()
    except RuntimeError as exc:
        _assert("VLM visual QA is required" in str(exc), f"required VLM preflight must fail clearly: {exc}")
    else:
        raise AssertionError("required missing VLM must fail preflight")
    runner.vlm_qa_required = False
    runner._validate_vlm_qa_policy_preflight()


def test_direct_checkpoint_loading_default_and_recovery_telemetry_categories():
    import planner.qwen_director_runtime as runtime_module
    from planner.qwen_director import QwenDirector
    previous_stage = os.environ.pop("H3_DIRECTOR_STAGE_LOCAL", None)
    try:
        _assert(runtime_module._stage_mode() == "auto",
                "checkpoint staging must default to auto (stage once on network-backed Kaggle input)")
        os.environ["H3_DIRECTOR_STAGE_LOCAL"] = "0"
        _assert(runtime_module._stage_mode() == "off", "explicit direct loading must remain supported")
        os.environ["H3_DIRECTOR_STAGE_LOCAL"] = "1"
        _assert(runtime_module._stage_mode() == "on", "forced staging must be supported")
    finally:
        if previous_stage is None:
            os.environ.pop("H3_DIRECTOR_STAGE_LOCAL", None)
        else:
            os.environ["H3_DIRECTOR_STAGE_LOCAL"] = previous_stage
    director = QwenDirector.__new__(QwenDirector)
    director._qwen_telemetry = {
        "calls": [], "total_elapsed_seconds": 0.0, "prompt_tokens": 0,
        "completion_tokens": 0, "retries": 0, "cache_hits": 0,
        "deterministic_recoveries": 0,
    }
    director._record_recovery("dialogue_assignment_repair_requested", "scene=s1")
    director._record_recovery("shot_batch_context_budget_fallback", "deterministic")
    director._record_recovery("cinematic_coverage_warning", "warning")
    for index in range(60):
        director._record_recovery("shot_field_sanitization_incomplete", f"item-{index}")
    telemetry = director._qwen_telemetry
    _assert(telemetry["deterministic_fallbacks"] == 1
            and telemetry["qwen_repair_events"] == 1
            and telemetry["recovery_warnings"] == 61
            and telemetry["deterministic_recoveries"] == 1,
            f"recovery telemetry must separate deterministic, Qwen repair and warning events: {telemetry!r}")
    _assert(len(telemetry["recovery_events"]) == 50
            and len(telemetry["recovery_events"][-1]["detail"]) <= 300,
            "recovery event details must remain bounded")


def test_no_per_scene_qwen_missing_shot_recovery():
    source = (ROOT / "planner" / "qwen_director_shots.py").read_text(encoding="utf-8")
    _assert("def _recover_missing_scene_shots" not in source
            and "missing_shot_recovery" not in source
            and "per_scene_qwen_recovery_enabled" in source,
            "one-batch shot architecture must not contain per-scene Qwen missing-shot recovery")
    _assert((ROOT / "README.md").read_text(encoding="utf-8").strip() == "# MiniMax H3 Ref2VA",
            "README.md must remain the original stub")


def test_bounded_architect_repair_regressions():
    import validate_director as vd
    from planner.config import AI_STORY_MODE, DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.qwen_director import QwenDirector
    from planner.story_contracts import build_plan, structural_finding, validate_blueprint_state_contract
    data = vd._blueprint_json_from_fixture()
    director = QwenDirector.__new__(QwenDirector)
    director._stage_seed = lambda *args: 1
    # Stable event ID means CAST/event repair; no scene rewrite from death_scene.
    director._qwen_telemetry = {"calls": []}
    fate = structural_finding(
        "fate event", code="character_fate", scenes=(9,),
        characters=("char_001",), event_ids=("evt_fate",), fields=("death_scene",),
    )
    cast_data = copy.deepcopy(data)
    cast_data["cast"][0]["death_scene"] = 9
    cast_data["cast"][0]["fate_status"] = "dead"
    _assert(director._patch_affected_scenes([fate], cast_data) == [],
            "stable-event fate findings must not request a death-scene rewrite")
    # Targeted event response must merge without touching unrelated events.
    first = copy.deepcopy(data["state_events"][0])
    target_id = str(first["state_event_id"])
    original_events = copy.deepcopy(data["state_events"])
    react = copy.deepcopy(first)
    react["to_state"] = "reactivated"
    director._chat_json = lambda system, user, **kwargs: {"scenes": [], "state_events": [react]}
    updated = director._patch_scenes_once(
        AI_STORY_MODE, "premise", data,
        [structural_finding("targeted event", code="state_event", scenes=(int(first.get("scene", 1)),),
                            event_ids=(target_id,), fields=("to_state",))],
        scope=[], validate=False,
    )
    _assert(len(updated["state_events"]) == len(original_events)
            and any(event.get("state_event_id") == target_id and event.get("to_state") == "reactivated"
                    for event in updated["state_events"])
            and all(event == original for event, original in zip(updated["state_events"], original_events)
                    if event.get("state_event_id") != target_id),
            "targeted event repair must preserve every unrelated state event without KeyError")
    # Missing CAST->registry link repair must be reachable and preserve Qwen-authored linkage.
    unlinked = copy.deepcopy(data)
    unlinked["entity_registry"][0]["character_id"] = None
    unlinked_plan = build_plan(copy.deepcopy(unlinked), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    link_findings = [f for f in validate_blueprint_state_contract(unlinked_plan, DIRECTOR_STORY_SCENES)
                     if "ENTITY_REGISTRY_CAST_LINK_MISSING" in str(f)]
    _assert(link_findings, "fixture must expose the missing CAST-to-entity link")
    linked_record = copy.deepcopy(data["entity_registry"][0])
    linked_record["character_id"] = "char_001"
    director._chat_json = lambda system, user, **kwargs: {
        "scenes": [], "entity_registry": [linked_record],
    }
    repaired = director._patch_scenes_once(
        AI_STORY_MODE, "premise", unlinked, link_findings, scope=[], validate=False,
    )
    _assert(any(item.get("character_id") == "char_001" for item in repaired["entity_registry"]),
            "missing CAST/entity links must be repairable through a typed registry update")
    # Duplicate scene numbers are rejected even before mapping.
    director._chat_json = lambda system, user, **kwargs: {
        "scenes": [{"scene": 1}, {"scene": 1}],
    }
    try:
        director._patch_scenes_once(
            AI_STORY_MODE, "premise", data,
            [structural_finding("scene 01", code="scene_state_fields", scenes=(1,), fields=("EVENT",))],
            scope=[1], validate=False,
        )
    except RuntimeError as exc:
        _assert("duplicate scene number" in str(exc), f"duplicate scene number must fail explicitly: {exc}")
    else:
        raise AssertionError("duplicate scene numbers must be rejected")
    # vLLM 0.35.0 rejects uniqueItems in its grammar; verify every repair-mode schema.
    schema_variants = [
        {},
        {"include_character_state": True, "allowed_character_ids": ["char_001"],
         "allowed_actor_ids": ["char_001", "ent_001"], "allowed_entity_ids": ["ent_001"]},
        {"include_setup_payoff_map": True},
        {"include_entity_registry": True, "target_entity_ids": ["ent_001"]},
        {"include_source_fact_ledger": True},
        {"include_entity_registry": True, "cast_link_character_ids": ["char_001"]},
    ]
    for kwargs in schema_variants:
        schema = QwenDirector._patch_response_format([1, 2], **kwargs)["json_schema"]["schema"]
        _assert("uniqueItems" not in json.dumps(schema),
                f"repair schema for pinned vLLM must not contain uniqueItems: {kwargs!r}")
    # Unexpected and omitted scene coverage stay fail-closed; exact coverage is accepted.
    def scene_repair_response(numbers):
        return {"scenes": [{"scene": number} for number in numbers]}
    for fake_numbers, expected_error in (
        ((2,), "unrequested scene"),
        ((), "omitted requested scene"),
    ):
        director._chat_json = lambda system, user, numbers=fake_numbers, **kwargs: scene_repair_response(numbers)
        try:
            director._patch_scenes_once(
                AI_STORY_MODE, "premise", data,
                [structural_finding("scene 01", code="scene_state_fields", scenes=(1,), fields=("EVENT",))],
                scope=[1], validate=False,
            )
        except RuntimeError as exc:
            _assert(expected_error in str(exc), f"wrong repair coverage failure: {exc}")
        else:
            raise AssertionError(f"repair coverage {fake_numbers!r} must fail closed")
    director._chat_json = lambda system, user, **kwargs: scene_repair_response((1,))
    accepted = director._patch_scenes_once(
        AI_STORY_MODE, "premise", data,
        [structural_finding("scene 01", code="scene_state_fields", scenes=(1,), fields=("EVENT",))],
        scope=[1], validate=False,
    )
    _assert(accepted["scenes"][0]["event"] == data["scenes"][0]["event"],
            "exact requested scene coverage must be accepted without changing omitted fields")


def main():
    tests = [
        obj for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    import contextlib
    import io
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
    print(f"Architecture validation PASSED ({len(tests)} checks).")


if __name__ == "__main__":
    main()
