#!/usr/bin/env python3
"""Validation for the typed Pydantic/Jinja2/Rust/tooling architecture additions."""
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
            and isinstance(typed["EVENT"], str),
            "typed scene-state adapter must preserve IDs without comma strings")
    canonical = plan.canonical_model()
    derived = canonical.derived_on_screen_scenes()
    _assert(derived == plan.derived_on_screen_scenes(),
            "derived scene reverse index must match between canonical and legacy views")
    cid = plan.cast[0]["character_id"]
    _assert(cid in derived and derived[cid] == sorted(derived[cid]),
            f"derived on-screen scenes must be a sorted reverse index for {cid!r}: {derived!r}")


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
    rendered = render_prompt_template(
        "author_length_contract.j2", n=12, minimum=1400, target=1920, scene_cap=190,
        scene_allocation="SCENE 01: 148 words", allocation_min=148, allocation_max=166,
    )
    _assert("SCENE 01: 148 words" in rendered and "148-166" in rendered,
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
        "author_length_contract.j2", n=12, minimum=1400, target=1920, scene_cap=190,
        scene_allocation="alloc", allocation_min=148, allocation_max=166,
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
        files = {}
        for name in ("torch-2.15.0+cu132-cp312-cp312-linux_x86_64.whl",
                     "torchvision-0.29.2+cu132-cp312-cp312-linux_x86_64.whl",
                     "torchaudio-2.11.1+cu132-cp312-cp312-linux_x86_64.whl"):
            p = wheelhouse / name
            p.write_bytes(name.encode())
            files[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        (wheelhouse / "torch_wheelhouse_manifest.json").write_text(json.dumps({
            "schema": 1, "torch_version": "2.15.0", "torch_cuda": "cu132", "files": files,
        }), encoding="utf-8")
        runtime["pytorch"]["wheelhouse_dir"] = str(wheelhouse)
        _assert(bootstrap._torch_wheelhouse_manifest_issues(runtime, wheelhouse) == [],
                "valid wheelhouse manifest must pass")
        args = bootstrap._torch_wheelhouse_args(runtime)
        _assert(args[:2] == ["--no-index", "--find-links"] and str(wheelhouse) in args,
                f"complete wheelhouse must yield offline args: {args!r}")
        files["torch-2.15.0+cu132-cp312-cp312-linux_x86_64.whl"] = "0" * 64
        (wheelhouse / "torch_wheelhouse_manifest.json").write_text(json.dumps({
            "schema": 1, "torch_version": "2.15.0", "torch_cuda": "cu132", "files": files,
        }), encoding="utf-8")
        _assert(bootstrap._torch_wheelhouse_manifest_issues(runtime, wheelhouse),
                "tampered wheelhouse hash must be rejected")


def test_rust_contract_core_bridge_and_source_artifact():
    import validate_director as vd
    from planner.config import DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS
    from planner.contract_rules import run_story_contract_rules
    from planner.story_contracts import build_plan
    import planner.rust_contract_core as rust_bridge
    crate = ROOT / "rust" / "story_contract_core"
    _assert((crate / "Cargo.toml").is_file() and (crate / "src" / "main.rs").is_file(),
            "Rust deterministic contract crate must exist")
    plan = build_plan(vd._blueprint_json_from_fixture(), DIRECTOR_STORY_SCENES, STORY_PLAN_BEAT_MIN_WORDS)
    previous_bin = os.environ.get("H3_RUST_CONTRACT_BIN")
    previous_required = os.environ.get("H3_RUST_CONTRACT_REQUIRED")
    try:
        os.environ["H3_RUST_CONTRACT_BIN"] = str(ROOT / "missing-rust-binary")
        os.environ["H3_RUST_CONTRACT_REQUIRED"] = "0"
        rust_bridge.find_rust_contract_binary.cache_clear()
        result = rust_bridge.validate_story_contract(plan)
        _assert(result["backend"] == "python_fallback" and result["rust_available"] is False
                and result["findings"] == [],
                f"missing Rust binary must fall back to Python rules: {result!r}")
        _assert(len(run_story_contract_rules(plan)) == 0, "Python fallback rule registry must run")
        os.environ["H3_RUST_CONTRACT_REQUIRED"] = "1"
        try:
            rust_bridge.validate_story_contract(plan)
        except RuntimeError as exc:
            _assert("Rust story_contract_core binary is unavailable" in str(exc),
                    f"required Rust backend must fail closed: {exc}")
        else:
            raise AssertionError("required missing Rust core must fail closed")
    finally:
        if previous_bin is None:
            os.environ.pop("H3_RUST_CONTRACT_BIN", None)
        else:
            os.environ["H3_RUST_CONTRACT_BIN"] = previous_bin
        if previous_required is None:
            os.environ.pop("H3_RUST_CONTRACT_REQUIRED", None)
        else:
            os.environ["H3_RUST_CONTRACT_REQUIRED"] = previous_required
        rust_bridge.find_rust_contract_binary.cache_clear()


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
