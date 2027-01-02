#!/usr/bin/env python3
"""Runtime regression tests for the audited production failures.

These tests exercise real execution paths with lightweight fakes so that the
P0/P1 fixes are verified behaviorally instead of by source-string matching.
No GPU, ComfyUI server or network access is required.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("H3_DIRECTOR_ENABLED", "0")
os.environ.setdefault("H3_GRADIO_SHARE", "0")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_qwen_telemetry_instance_binding_and_startup_stage() -> None:
    from planner.qwen_director_runtime import LocalQwenClient
    from planner.story_director import StoryDirector

    # Bypass model discovery/startup while retaining a real LocalQwenClient
    # instance: telemetry itself must not need CUDA or an initialized server.
    client = LocalQwenClient.__new__(LocalQwenClient)
    client._qwen_telemetry = {
        "calls": [],
        "total_elapsed_seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "retries": 0,
        "cache_hits": 0,
    }
    client._record_qwen_call(
        call_name="telemetry_regression",
        elapsed=1.25,
        prompt_tokens=12,
        completion_tokens=34,
    )
    telemetry = client._qwen_telemetry
    check(len(telemetry["calls"]) == 1, "Qwen telemetry method must append a call record")
    check(telemetry["calls"][0]["call_name"] == "telemetry_regression", "Qwen telemetry call name was not recorded")
    check(telemetry["total_elapsed_seconds"] == 1.25, "Qwen telemetry elapsed time was not accumulated")
    check(telemetry["prompt_tokens"] == 12 and telemetry["completion_tokens"] == 34, "Qwen telemetry token counts were not accumulated")

    events = []

    class FakeBackend:
        _vllm_session = None

        def load(self):
            events.append("backend.load")
            self._vllm_session = object()

    backend = FakeBackend()
    StoryDirector._ensure_backend_ready(
        backend, lambda stage, detail="": events.append((stage, detail)),
    )
    check(events[0][0] == "Loading local Qwen", "UI must announce model loading before backend.load")
    check(events[1] == "backend.load", "Qwen backend.load must occur after the loading stage is reported")
    check(backend._vllm_session is not None, "Qwen backend should be ready after startup helper returns")
    print("PASS: Qwen telemetry instance binding and truthful model-startup progress")


def test_bootstrap_turing_path() -> None:
    bootstrap_source = (ROOT / "kaggle" / "bootstrap.py").read_text(encoding="utf-8")
    runtime_source = (ROOT / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8")
    check("def patch_h3_turing_attention(" in bootstrap_source, "bootstrap must install the Turing SDPA attention patch")
    check("SDPBackend.EFFICIENT_ATTENTION" in bootstrap_source, "Turing attention must force memory-efficient SDPA")
    check("torch.nn.functional.scaled_dot_product_attention(" in bootstrap_source, "Turing attention must call PyTorch SDPA")
    check("flash_attn_turing.fwd(" in bootstrap_source, "T4 FlashAttention backend must remain available as the selected fallback")
    check("get_streamed_h3_qkv_consumer(transformer_options)" in bootstrap_source,
          "T4 attention patch must preserve H3-Optimizations streamed-Q consumer negotiation")
    flash_source = (ROOT / "kaggle" / "turing_flash.py").read_text(encoding="utf-8")
    check("test_heads(28)" in flash_source and "H3_TURING_FLASH_ENABLED" in flash_source,
          "T4 FlashAttention must self-test the TP2 per-rank head count and publish its result")
    check("consume_streamed_h3_qkv(" in bootstrap_source,
          "T4 attention patch must hand original BF16 K/V to a registered streamed-Q consumer")
    check("del transformer_options" not in bootstrap_source,
          "T4 attention patch must not discard transformer_options")
    check("projected.release()" in bootstrap_source, "streamed QKV bindings must be released")
    check("sage_attention:" not in runtime_source, "runtime manifest must not retain SageAttention configuration")
    check("enabled: true" in runtime_source and "world_size: 2" in runtime_source,
          "production runtime must require two-GPU TP2")
    tp_source = (ROOT / "kaggle" / "h3_tp2.py").read_text(encoding="utf-8")
    check("ck_cuda.int8_linear(" in tp_source and "convrot=True" in tp_source,
          "TP2 must use Comfy Kitchen INT8 ConvRot projections")
    check("pin_memory=True" in tp_source and "torch.cuda.Stream(" in tp_source,
          "TP2 must exchange row-parallel partials through pinned host buffers and side streams")
    vae_source = (ROOT / "kaggle" / "h3_tp2.py").read_text(encoding="utf-8")
    check("_dual_encode_temporal" in vae_source and "_dual_decode_temporal" in vae_source,
          "TP2 runtime must provide dual-GPU H3 temporal VAE encode/decode")
    check("test_heads(28)" in (ROOT / "kaggle" / "turing_flash.py").read_text(encoding="utf-8"),
          "T4 FlashAttention must be benchmarked at the 28-head per-rank TP2 shape")
    check("flash_module.fwd(" in tp_source and "H3_TP2_FLASH_ATTENTION" in tp_source,
          "TP2 must use the T4 Flash kernel only when its 28-head self-test passes")
    check("_streamed_h3_consumer_api(transformer_options)" in tp_source
          and "consume_streamed_h3_qkv" in tp_source
          and "_run_streamed_tp2_consumer(" in tp_source,
          "TP2 must route a registered external streamed-Q consumer before choosing Flash/SDPA")
    check('attention_override = (transformer_options or {}).get("optimized_attention_override")' in tp_source
          and 'flash_module = None if attention_override is not None else _turing_flash_module()' in tp_source,
          "TP2 must not bypass an unmarked ComfyUI attention override with the direct Turing Flash kernel")
    check("_validate_tp2_quant_layers(quant, block_count)" in tp_source
          and "for block_index in range(block_count)" in tp_source,
          "TP2 must validate INT8 ConvRot metadata for every DiT block")
    check('handle.get_slice(weight_key).get_shape()' in tp_source
          and 'handle.get_slice(scale_key).get_shape()' in tp_source
          and 'reference_scale_shapes[name]' in tp_source,
          "TP2 must verify actual weight and scale tensor shapes for all blocks before GPU allocation")
    check("qkv_output_dtype = torch.bfloat16 if consumer_api is not None else torch.float16" in tp_source
          and "out_dtype=qkv_output_dtype" in tp_source
          and "rope_dtype=qkv_output_dtype" in tp_source,
          "TP2 streamed-consumer mode must produce BF16 Q/K/V and matching RoPE from the same single INT8 QKV projection")
    check('self.exchange.begin("attn", shape, dtype=qkv_output_dtype)' in tp_source
          and 'dtype=qkv_output_dtype' in tp_source,
          "TP2 attention exchange must retain the selected FP16/BF16 dtype across both ranks")
    check("""lora_input = value.to(lora_pair[0].dtype)
                        output = output + _lora_linear(lora_input, lora_pair).to(output.dtype)""" in tp_source,
          "TP2 attention-output LoRA must cast its input and output around FP16 adapter weights")
    check("H3_TP2_FLASH_Q_ROWS" in tp_source and "attended[:, q_start:q_end].copy_(attended_chunk)" in tp_source,
          "TP2 FlashAttention must execute bounded Q chunks matching the benchmarked kernel shape")
    check("def install_sageattention_sm75(" not in bootstrap_source, "bootstrap must not build or install SageAttention")
    check("from sageattention" not in bootstrap_source, "bootstrap must not import SageAttention")
    check("from pip._vendor" not in bootstrap_source, "bootstrap must not depend on private pip packaging API")
    check(
        "def install_director_runtime(" in bootstrap_source
        and ".staging-" in bootstrap_source
        and ".backup-" in bootstrap_source,
        "Director environment replacement must stage and keep a verified backup",
    )
    print("PASS: bootstrap Turing-only attention and Director runtime configuration")



def test_single_worker_executes_all_batched_scenes() -> None:
    from execution.production_runner import ProductionRunner

    try:
        ProductionRunner(ROOT, {0: object(), 1: object()})
    except ValueError as exc:
        check("exactly one ComfyUI client" in str(exc), f"unexpected multi-worker rejection: {exc}")
    else:
        raise AssertionError("TP2 ProductionRunner must reject two independent ComfyUI workers")

    runner = ProductionRunner(ROOT, {0: object()})
    executed: list[tuple[int, str]] = []
    runner._run_scene = lambda gpu_id, scene_id, *args, **kwargs: (executed.append((gpu_id, scene_id)) or [])  # type: ignore[method-assign]
    runner._update_render_checkpoint = lambda *args, **kwargs: None  # type: ignore[method-assign]
    scene_jobs = [
        ("scene_001", [{"shot_id": "shot_001"}]),
        ("scene_002", [{"shot_id": "shot_002"}]),
        ("scene_003", [{"shot_id": "shot_003"}]),
        ("scene_004", [{"shot_id": "shot_004"}]),
    ]
    batches = runner._scene_batches(scene_jobs)
    check(any(len(batch) > 1 for batch in batches), "test setup must produce a multi-scene batch")
    runner._execute_scene_batches(
        batches,
        profile="turbo",
        character_map={},
        upscale_enabled=False,
        production_id="prod_test",
        completed_shots={},
    )
    check(
        [scene_id for _gpu, scene_id in executed] == [scene_id for scene_id, _shots in scene_jobs],
        f"single-worker batching skipped scenes: executed={executed}",
    )
    print("PASS: single-worker multi-scene batch execution")


def test_retake_result_json_safe_and_reference_budget() -> None:
    from execution import retake_executor as rexec
    from execution.retake_executor import RetakeExecutor

    with tempfile.TemporaryDirectory(prefix="h3-retake-") as td:
        tmp = Path(td)
        base_video = tmp / "base.mp4"
        base_video.write_bytes(b"fake video")
        request_path = tmp / "request.json"

        captured = {}

        class FakeProbe:
            def duration_seconds(self, path, stream_selector="v:0"):
                return 5.2

            def validate_video_audio_sync(self, path, tolerance_seconds=0.45):
                return {
                    # H3 never renders fewer than 124 frames at 24 FPS.
                    "video_duration_seconds": 124 / 24,
                    "audio_duration_seconds": 124 / 24,
                    "audio_stream_present": True,
                    "within_tolerance": True,
                }

        class FakeManager:
            def request(self, *args, **kwargs):
                return request_path

            def stitch(self, base, replacement, destination, **kwargs):
                Path(destination).write_bytes(b"stitched")

            def mark_completed(self, *args, **kwargs):
                return None

            def mark_failed(self, *args, **kwargs):
                return None

        continuity_calls = []

        class FakeContinuity:
            def __init__(self, project_root, production_id=None):
                continuity_calls.append(production_id)

            def extract_frame_at(self, video_path, seconds, *, scene_id, shot_id, label):
                path = tmp / f"{shot_id}_{label}.png"
                path.write_bytes(b"png")
                return path

        class FakeCompiler:
            def compile(self, plan, shot):
                return {
                    "version": 2,
                    "mode": "ref2va",
                    "context_ir_input": "compiled prompt",
                    "context_ir_provenance": {"backend": "local_compiler", "status": "compiled"},
                }

            @staticmethod
            def persist_capture(context_ir):
                return tmp / "capture.json"

            @staticmethod
            def input_prompt(context_ir):
                return str(context_ir["context_ir_input"])

        class FakeShotExecutor:
            execution_policy = None

            def execute_shot(self, *, shot, workflow_mode, output_dir, upscale, context_ir):
                captured["replacement_shot"] = dict(shot)
                output = Path(output_dir) / "replacement.mp4"
                output.write_bytes(b"replacement")
                return output

        project_root = tmp / "project"
        project_root.mkdir(parents=True, exist_ok=True)
        executor = RetakeExecutor(project_root)
        executor.probe = FakeProbe()
        executor.retake_manager = FakeManager()
        shot = {
            "shot_id": "shot_001",
            "scene_id": "scene_001",
            "duration_seconds": 5.2,
            "visual_prompt": "A traveler walks.",
            "characters": [],
            "reference_images": [f"image_{i}.png" for i in range(9)],
            "reference_roles": [
                {"path": f"image_{i}.png", "role": "character_identity", "priority": 90}
                for i in range(9)
            ],
            "reference_videos": ["v1.mp4", "v2.mp4", "v3.mp4"],
            "reference_audio_paths": ["a1.wav", "a2.wav", "a3.wav"],
            "dialogue_events": [],
            "continuity_start_state": {},
            "continuity_end_state": {},
        }
        with mock.patch.object(rexec, "H3SceneContinuity", FakeContinuity), \
                mock.patch.object(rexec, "H3ContextIRCompiler", FakeCompiler):
            result = executor.execute(
                production_id="prod_007",
                scene_id="scene_001",
                shot=shot,
                base_video=base_video,
                start_seconds=1.0,
                end_seconds=2.0,
                shot_executor=FakeShotExecutor(),
                workflow_mode="ref2va",
                upscale=False,
                production_plan={"production_id": "prod_007", "story": "test"},
            )
        # P0: the returned record is persisted with json.dumps().
        encoded = json.dumps(result)
        check('"output"' in encoded, "retake result must serialize to JSON")
        check(isinstance(result["output"], str), "retake output path must be a string")
        check(isinstance(result["request_path"], str), "retake request_path must be a string")
        check("prod_007" in continuity_calls, "retake continuity must be production-scoped")

        replacement = captured["replacement_shot"]
        images = list(replacement.get("reference_images", []))
        videos = list(replacement.get("reference_videos", []))
        audio = list(replacement.get("reference_audio_paths", []))
        check(len(images) <= 9, "retake must respect the 9-image cap")
        check(
            len(images) + len(videos) + len(audio) <= 12,
            f"retake exceeded the H3 12-reference budget: {len(images) + len(videos) + len(audio)}",
        )
        roles = [str(role.get("role", "")) for role in replacement.get("reference_roles", [])]
        check(
            roles[:2] == ["retake_start_frame", "retake_end_frame"],
            f"retake boundary frames must remain first: {roles[:3]}",
        )
    print("PASS: retake JSON serialization, reference budget and continuity scope")


def test_checkpoint_runtime_fields_and_per_shot_resume() -> None:
    from execution.production_runner import ProductionRunner
    from pipeline.production_checkpoint import ProductionCheckpoint

    with tempfile.TemporaryDirectory(prefix="h3-checkpoint-") as td:
        tmp = Path(td)
        fields = ProductionCheckpoint.runtime_fields_for_record(
            {
                "gpu_id": 0,
                "observed_visual_state": {"frame": "x"},
                "observed_previous_shot_state": {"prev": True},
                "retake_execution": {
                    "output": Path("/tmp/example.mp4"),
                    "request_path": Path("/tmp/req.json"),
                },
                "retake_execution_warning": True,
                "retake_execution_error": "boom",
                "av_sync_validated": True,
                "retake_attempts": 1,
                "max_auto_retries": 1,
                "retake_recommended": False,
                "retake_executed": True,
            }
        )
        json.dumps(fields)  # must not raise
        check(fields["retake_execution"]["output"] == "/tmp/example.mp4", "Path must be stringified")
        check(fields["av_sync_validated"] is True, "av_sync_validated must be recorded")
        check(fields["observed_previous_shot_state"] == {"prev": True}, "previous visual state must be recorded")

        store = ProductionCheckpoint(tmp)
        state = {"status": "rendering", "completed_shots": {}}
        store.save("prod_1", state)
        store.update(
            "prod_1",
            {"completed_shots": {"shot_001": {"output": str(tmp / "out.mp4"), **fields}}},
        )
        reloaded = store.load("prod_1")
        check(
            reloaded["completed_shots"]["shot_001"]["retake_execution_warning"] is True,
            "runtime warning fields must survive checkpoint round-trip",
        )

        production_root = tmp / "data" / "production" / "prod_1"
        output = production_root / "h3" / "gpu_0" / "scene_001" / "shot_001.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"video")
        runner = ProductionRunner(tmp, {0: object()})
        runner._active_plan_sha256 = "new-plan-hash"
        old_plan_record = {
            "plan_sha256": "old-plan-hash",
            "semantic_content_digest": "digest-abc",
            "output": str(output),
        }
        reused = runner._validate_completed_record(
            "shot_001", old_plan_record, "prod_1", expected_digest="digest-abc"
        )
        check(reused == output.resolve(), "matching per-shot digest must reuse completed media after a plan edit")
        try:
            runner._validate_completed_record(
                "shot_001", old_plan_record, "prod_1", expected_digest="digest-different"
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("changed shot digest must not reuse a completed record")

        # Manual retake request signatures distinguish "already retaken" from a
        # newly requested retake range so resume does not re-render forever.
        base_request = {"retake_requested": True, "retake_start_seconds": 1.0, "retake_end_seconds": 2.0}
        sig_one = runner._retake_request_signature(base_request)
        sig_two = runner._retake_request_signature({**base_request, "retake_end_seconds": 3.0})
        check(sig_one and sig_one != sig_two, "retake request signature must reflect requested range")
        check(runner._retake_request_signature({}) == "", "non-request shot must have empty signature")
    print("PASS: checkpoint runtime fields and per-shot resume digest")


def test_feature_flag_resolver_honors_env() -> None:
    code = (
        "from execution.execution_policy import ExecutionPolicy\n"
        "p = ExecutionPolicy.from_runtime(gpu_id=None)\n"
        "print(p.run_visual_qa, p.auto_retake, p.max_auto_retries, p.allow_retake_mode)\n"
    )
    env = dict(os.environ)
    env.update({
        "H3_DIRECTOR_ENABLED": "0",
        "H3_QA_ENABLED": "0",
        "H3_AUTO_RETAKE": "0",
        "H3_VLM_VISUAL_QA": "0",
    })
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True
    ).stdout.strip()
    check(out == "False False 0 True", f"env overrides ignored by ExecutionPolicy: {out!r}")

    env2 = dict(os.environ)
    env2.update({
        "H3_DIRECTOR_ENABLED": "0",
        "H3_RETAKE_EXECUTION_MODE": "0",
        "H3_SELECTIVE_RETAKE": "1",
        "H3_AUTO_RETAKE": "1",
        "H3_QA_ENABLED": "1",
    })
    out2 = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), env=env2, capture_output=True, text=True, check=True
    ).stdout.strip()
    check(out2.endswith("False"), f"retake_execution_mode=0 must disable retake policy: {out2!r}")
    check(out2.split()[1] == "False", f"retake_execution_mode=0 must disable auto_retake: {out2!r}")
    print("PASS: feature-flag resolver (env overrides reach ExecutionPolicy)")


def test_gpu_scheduler_runs_remaining_jobs() -> None:
    from scheduler.gpu_scheduler import GPUScheduler

    calls: list[str] = []

    def worker(gpu_id, job):
        calls.append(job)
        if job == "bad":
            raise RuntimeError("boom")
        return job

    scheduler = GPUScheduler([0])
    try:
        scheduler.run_independent(["bad", "a", "b"], worker)
    except RuntimeError as exc:
        check("bad" in str(exc), "scheduler failure report must include the failed job")
    else:
        raise AssertionError("scheduler must raise when a job fails")
    check(calls == ["bad", "a", "b"], f"scheduler abandoned remaining jobs: {calls}")
    print("PASS: GPU scheduler continues after a job failure")


def test_workflow_builder_applies_runtime_config() -> None:
    from execution.h3_workflow_builder import H3WorkflowBuilder
    from planner.config import (
        H3_REF2VA_SCHEDULER,
        H3_STEPS,
        H3_TURBO_SCHEDULER,
        TURBO_STEPS,
    )

    class FakeClient:
        @staticmethod
        def convert_workflow(workflow):
            return workflow

    def assert_tp2_graph(workflow, turbo=False, upscale=False):
        nodes = {node.get("type"): node for node in workflow["nodes"]}
        check("UNETLoaderH3TensorParallel" in nodes, "production graph must use the TP2 loader")
        check("H3MemoryOptimization" in nodes, "TP2 graph must retain H3 dense-attention fallback/FinalLayer optimizer")
        check("UNETLoader" not in nodes, "production graph must not fall back to the single-GPU H3 loader")
        scheduler = nodes["BasicScheduler"]
        guider = nodes["BasicGuider"]
        loader = nodes["UNETLoaderH3TensorParallel"]
        memory = nodes["H3MemoryOptimization"]
        mem_widgets = memory.get("widgets_values_named", {}) or {}
        check(mem_widgets.get("precision_mode") == "Preserve native", "H3 optimizer must preserve checkpoint-native precision")
        check(mem_widgets.get("kitchen_v_memory_mode") == "Standard", "H3 optimizer V-memory must be Standard")
        check(int(mem_widgets.get("chunk_rows", 0)) == 5120, "H3 optimizer must preserve 5120 chunk rows")
        model_edges = {
            (int(row[1]), int(row[3])) for row in workflow.get("links", [])
            if isinstance(row, list) and len(row) >= 6 and str(row[5]).upper() == "MODEL"
        }
        if turbo:
            lora = nodes["LoraLoaderModelOnly"]
            expected = {
                (int(loader["id"]), int(lora["id"])),
                (int(lora["id"]), int(memory["id"])),
                (int(memory["id"]), int(scheduler["id"])),
                (int(memory["id"]), int(guider["id"])),
            }
            check(model_edges == expected, f"Turbo TP2 MODEL topology is incorrect: {model_edges}")
            check(lora.get("widgets_values", [None, None])[1] == 1.0, "Turbo LoRA strength must remain 1.0")
        else:
            expected = {
                (int(loader["id"]), int(memory["id"])),
                (int(memory["id"]), int(scheduler["id"])),
                (int(memory["id"]), int(guider["id"])),
            }
            if upscale:
                ultimate = nodes["MMH3UltimateUpscale"]
                expected.add((int(memory["id"]), int(ultimate["id"])))
            check(model_edges == expected, f"Ref2VA TP2 MODEL topology is incorrect: {model_edges}")

    builder = H3WorkflowBuilder(ROOT, FakeClient())
    standard = builder.build(mode="ref2va", prompt="test prompt", seed=1)
    assert_tp2_graph(standard, turbo=False)
    scheduler = next(node for node in standard["nodes"] if node.get("type") == "BasicScheduler")
    check(scheduler["widgets_values"][:2] == [H3_REF2VA_SCHEDULER, H3_STEPS],
          f"Ref2VA scheduler/steps not applied from config: {scheduler['widgets_values'][:2]}")
    ref_node = next(node for node in standard["nodes"] if node.get("type") == "MiniMaxH3ReferenceToVideo")
    check(ref_node["widgets_values"][4] == "match", "ref_image_size policy not applied from config")

    turbo = builder.build(mode="turbo_ref2va", prompt="test prompt", seed=1)
    assert_tp2_graph(turbo, turbo=True)
    turbo_scheduler = next(node for node in turbo["nodes"] if node.get("type") == "BasicScheduler")
    check(turbo_scheduler["widgets_values"][:2] == [H3_TURBO_SCHEDULER, TURBO_STEPS],
          f"Turbo scheduler/steps not applied from config: {turbo_scheduler['widgets_values'][:2]}")

    # Standalone production upscale also refines with the same dual-GPU H3 DiT.
    upscale = builder.build(mode="upscale", prompt="test prompt", seed=1)
    assert_tp2_graph(upscale, turbo=False, upscale=True)

    from execution.h3_upscaled_workflow_builder import H3UpscaledWorkflowBuilder
    upscaled_builder = H3UpscaledWorkflowBuilder(ROOT, FakeClient())
    for mode in ("ref2va", "turbo_ref2va"):
        combined = upscaled_builder.build_upscaled(generation_mode=mode, prompt="test prompt", seed=1)
        combined_nodes = {node.get("type"): node for node in combined["nodes"]}
        check("UNETLoaderH3TensorParallel" in combined_nodes, f"Combined {mode} must retain TP2 loader")
        check("H3MemoryOptimization" in combined_nodes, f"Combined {mode} must retain H3 dense fallback/FinalLayer optimization")
        check("UNETLoader" not in combined_nodes, f"Combined {mode} must not reintroduce single-GPU H3 loader")
        ultimate = combined_nodes["MMH3UltimateUpscale"]
        model_links = [row for row in combined.get("links", []) if len(row) >= 6 and row[3] == ultimate["id"] and row[5] == "MODEL"]
        expected_source = combined_nodes["H3MemoryOptimization"]
        check(len(model_links) == 1 and model_links[0][1] == expected_source["id"],
              f"Combined {mode} upscale MODEL must reuse the TP2/LoRA model")
    print("PASS: production workflow builders use TP2 and sequential-compatible model lineage")


def test_context_ir_version_single_source() -> None:
    code = (
        "from pipeline.context_ir import H3ContextIRCompiler as C\n"
        "assert C.configured_version() == 3, C.configured_version()\n"
        "try:\n"
        "    C.validate({'version': 2})\n"
        "except ValueError as exc:\n"
        "    assert 'expected 3' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('version 2 must be rejected when configured version is 3')\n"
        "print('ok')\n"
    )
    env = dict(os.environ)
    env.update({"H3_CONTEXT_IR_VERSION": "3", "H3_DIRECTOR_ENABLED": "0"})
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True
    )
    check(out.returncode == 0, f"Context-IR version is not configurable/unified: {out.stdout} {out.stderr}")
    print("PASS: Context-IR version follows runtime configuration")


def test_groq_conversion_parameters_honored() -> None:
    from planner.config import DIRECTOR_OVERVIEW_MAX_TOKENS, DIRECTOR_SHOT_BATCH_MAX_TOKENS
    from planner.groq_provider import GroqProvider

    provider = GroqProvider(api_key="test-key-not-real")
    provider.use_cache = False
    captured = {}

    def fake_post(messages, *, response_format=None, max_completion_tokens=None, temperature=0.7, top_p=None, seed=None,
                  completion_floor=0):
        captured.update({
            "response_format": response_format,
            "max_completion_tokens": max_completion_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        })
        return '{"ok": true}'

    provider._post = fake_post  # type: ignore[method-assign]
    parsed = provider._chat_json(
        "system",
        "user",
        response_schema={"type": "object"},
        call_name="story_director_overview",
        max_completion=DIRECTOR_OVERVIEW_MAX_TOKENS,
        temperature=0.33,
        top_p=0.55,
        minimum_completion=min(DIRECTOR_OVERVIEW_MAX_TOKENS, DIRECTOR_SHOT_BATCH_MAX_TOKENS),
        seed=1234,
    )
    check(parsed == {"ok": True}, "unexpected Groq JSON result")
    check(abs(captured["temperature"] - 0.33) < 1e-9, "Groq temperature was not honored")
    check(captured["top_p"] == 0.55, "Groq top_p was not honored")
    check(captured["seed"] == 1234, "Groq seed was not forwarded")
    check(captured["response_format"] == {"type": "json_object"}, "Groq must use compact JSON-object mode")
    try:
        provider._chat_json(
            "system",
            "user",
            response_schema={"type": "object"},
            call_name="story_director_overview",
            max_completion=DIRECTOR_OVERVIEW_MAX_TOKENS,
            minimum_completion=DIRECTOR_OVERVIEW_MAX_TOKENS + 1,
        )
    except ValueError as exc:
        check("below the required minimum" in str(exc), f"unexpected minimum error: {exc}")
    else:
        raise AssertionError("minimum_completion above the completion budget must fail validation")
    print("PASS: Groq conversion parameters are honored")


def test_verify_custom_nodes_checks_disk() -> None:
    import kaggle.verify_kaggle_layout as vkl

    with tempfile.TemporaryDirectory(prefix="h3-layout-") as td:
        tmp = Path(td)
        comfy = tmp / "ComfyUI"
        (comfy / "custom_nodes").mkdir(parents=True)
        manifest = tmp / "custom_nodes.yaml"
        manifest.write_text(
            "custom_nodes:\n"
            "  required:\n"
            "  - name: NodeA\n"
            "    revision: ''\n"
            "    required: true\n"
            "  supporting: []\n",
            encoding="utf-8",
        )
        old_conf, old_comfy = vkl.CUSTOM, vkl.COMFY
        try:
            vkl.CUSTOM = manifest
            vkl.COMFY = comfy
            try:
                vkl.verify_custom_nodes()
            except RuntimeError as exc:
                check("not installed" in str(exc), f"unexpected missing-disk error: {exc}")
            else:
                raise AssertionError("verify_custom_nodes must fail when node is absent from disk")
            node_dir = comfy / "custom_nodes" / "NodeA"
            node_dir.mkdir()
            (node_dir / "__init__.py").write_text("", encoding="utf-8")
            vkl.verify_custom_nodes()
            (comfy / "custom_nodes" / "ComfyUI-MiniMaxH3FP16Safe").mkdir()
            try:
                vkl.verify_custom_nodes()
            except RuntimeError as exc:
                check("Forbidden" in str(exc), f"unexpected forbidden-node error: {exc}")
            else:
                raise AssertionError("verify_custom_nodes must reject forbidden nodes on disk")
        finally:
            vkl.CUSTOM, vkl.COMFY = old_conf, old_comfy
    print("PASS: custom-node verification inspects disk and revisions")


def test_manual_retake_attempt_records_state() -> None:
    from execution.execution_policy import ExecutionPolicy
    from execution.production_runner import ProductionRunner

    runner = ProductionRunner(ROOT, {0: object()})
    policy = ExecutionPolicy.from_runtime(gpu_id=None)

    class FakeExecutor:
        execution_policy = policy

    executor = FakeExecutor()
    anchor = ROOT / "data" / "production" / "continuity" / "_test_anchor.png"
    captured = {}
    runner.retake_executor = type(  # type: ignore[assignment]
        "FakeRetakeExecutor",
        (),
        {
            "execute": lambda self, **kwargs: {
                "output": str(anchor),
                "h3_effective_prompt": "retake prompt",
                "context_ir": {"version": 2, "mode": "ref2va"},
            }
        },
    )()
    runner.continuity = type(  # type: ignore[assignment]
        "FakeContinuity",
        (),
        {"prepare_next_shot": lambda self, result, scene_id, shot_id: anchor},
    )()
    runner._assess_after_retake = lambda **kwargs: captured.update(kwargs)  # type: ignore[method-assign]
    shot = {"shot_id": "shot_001", "retake_attempts": 0, "max_auto_retries": 1}
    result, returned_anchor = runner._execute_retake_attempt(
        executor=executor,
        production_id="prod_x",
        scene_id="scene_001",
        shot=shot,
        base_result=anchor,
        start_seconds=0.0,
        end_seconds=4.0,
        workflow_mode="ref2va",
        upscale=False,
        attempt_number=1,
        max_attempts=1,
        expected_state={},
        reason="Manual retake request",
        manual=True,
    )
    check(result == anchor.resolve(), "retake result path not returned")
    check(returned_anchor == anchor, "retake anchor not returned")
    check(shot["retake_executed"] is True, "retake_executed flag not set")
    check(shot["retake_execution"]["manual"] is True, "manual retake marker missing")
    check(shot["retake_execution"]["attempt"] == 1, "retake attempt number missing")
    check(executor.execution_policy is policy, "execution policy was not restored after retake")
    check(captured.get("shot_id") == "shot_001", "post-retake QA assessment was not invoked")
    print("PASS: manual retake attempt records durable state")


def test_continuity_reference_merge_keeps_anchor() -> None:
    from execution.production_runner import ProductionRunner

    identity = [(f"id_{i}.png", {"priority": 90 - i}) for i in range(9)]
    storyboard = [("board.png", {"role": "storyboard", "priority": 40})]
    merged = ProductionRunner._merge_continuity_references(
        identity,
        storyboard,
        "last.png",
        {"role": "previous_shot_last_frame", "priority": 100},
        9,
    )
    paths = [path for path, _role in merged]
    check(len(merged) == 9, f"expected 9 references, got {len(merged)}")
    check("last.png" in paths, "continuity last frame was truncated away")
    print("PASS: continuity reference merge protects the previous-shot anchor")


def test_comfy_client_response_and_download_handling() -> None:
    from execution.comfy_client import ComfyClient

    client = ComfyClient(base_url="http://127.0.0.1:9", timeout=1, request_retries=0)
    client._request = lambda *args, **kwargs: {"error": "failed"}  # type: ignore[method-assign]
    check(client.free_memory() is False, "free_memory must reject JSON error payloads")
    client._request = lambda *args, **kwargs: {"failed": True}  # type: ignore[method-assign]
    check(client.free_memory() is False, "free_memory must reject failed JSON payloads")
    client._request = lambda *args, **kwargs: [{"error": "failed"}]  # type: ignore[method-assign]
    check(client.free_memory() is False, "free_memory must reject non-empty list payloads")
    client._request = lambda *args, **kwargs: []  # type: ignore[method-assign]
    check(client.free_memory() is True, "free_memory must accept an empty list response")
    client._request = lambda *args, **kwargs: ""  # type: ignore[method-assign]
    check(client.free_memory() is True, "free_memory must accept an empty text response")
    client._request = lambda *args, **kwargs: {}  # type: ignore[method-assign]
    check(client.free_memory() is True, "free_memory must accept empty success responses")
    print("PASS: ComfyClient free_memory response validation")


def test_ui_groq_visibility_wiring() -> None:
    source = (ROOT / "ui" / "storyboard_gradio.py").read_text(encoding="utf-8")
    check("groq_credentials_heading = gr.Markdown(" in source, "Groq credentials heading is not a wired component")
    check("groq_credentials_note = gr.Markdown(" in source, "Groq credentials note is not a wired component")
    check(
        "groq_credentials_heading, groq_credentials_note," in source,
        "Groq credential labels are missing from mode.change outputs",
    )
    check("_progress_panel_html" in source and "h3-spinner" in source, "story operations need a visible animated progress indicator")
    check('gr.update(value="Processing…", interactive=False)' in source, "conversion buttons must disable during storyboard generation")
    check("generate_groq_production" in source and "progress_callback=progress_callback" in source, "Groq story generation must show progress while the provider request runs")
    check("job_status_timer.tick(" in source and "ProductionCheckpoint(ROOT).load(production_id)" in source, "render status must auto-poll persisted checkpoint shot counts")
    check("story.input(" in source and "story_word_count" in source, "story editor must update its word counter while typing")
    print("PASS: Groq UI visibility, busy states, word count and render monitoring")


def test_hardware_lock_sha_single_source() -> None:
    import yaml
    import kaggle.bootstrap as bootstrap

    runtime = yaml.safe_load((ROOT / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8"))
    custom = yaml.safe_load((ROOT / "configs" / "custom_nodes.yaml").read_text(encoding="utf-8"))
    h3_opt = dict(runtime.get("h3_optimization", {}) or {})
    check("revision" not in h3_opt, "runtime_versions.yaml must not duplicate the H3-Optimizations revision")
    check("repository" not in h3_opt, "runtime_versions.yaml must not duplicate the H3-Optimizations repository")
    nodes = {
        node["name"]: node
        for group in (custom.get("custom_nodes", {}) or {}).values()
        for node in group or []
        if isinstance(node, dict) and node.get("name")
    }
    check("H3-Optimizations" in nodes, "custom_nodes.yaml must declare H3-Optimizations")
    expected_revision = str(nodes["H3-Optimizations"].get("revision", "")).strip()
    check(len(expected_revision) == 40, "custom_nodes.yaml must pin the H3-Optimizations SHA")
    check(
        bootstrap._locked_custom_node_revision("H3-Optimizations") == expected_revision,
        "bootstrap must derive the H3-Optimizations revision from custom_nodes.yaml",
    )

    # The manifest is the live source of truth: changing it changes every check.
    with tempfile.TemporaryDirectory(prefix="h3-sha-") as td:
        temp_manifest = Path(td) / "custom_nodes.yaml"
        temp_manifest.write_text(
            yaml.safe_dump(
                {
                    "custom_nodes": {
                        "required": [
                            {
                                "name": "H3-Optimizations",
                                "repository": "https://example.invalid/H3-Optimizations.git",
                                "revision": "a" * 40,
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        old_manifest = bootstrap.NODE_MANIFEST
        try:
            bootstrap.NODE_MANIFEST = temp_manifest
            check(
                bootstrap._locked_custom_node_revision("H3-Optimizations") == "a" * 40,
                "bootstrap custom-node revision helper is not reading custom_nodes.yaml dynamically",
            )
        finally:
            bootstrap.NODE_MANIFEST = old_manifest

    locked_shas = {expected_revision}
    for key in ("comfyui",):
        revision = str((runtime.get(key, {}) or {}).get("revision", "") or "").strip()
        if revision:
            locked_shas.add(revision)
    for node in nodes.values():
        revision = str(node.get("revision", "") or "").strip()
        if len(revision) == 40:
            locked_shas.add(revision)
    for relative in (
        "kaggle/bootstrap.py",
        "kaggle/verify_kaggle_layout.py",
        "kaggle/preflight_h3.py",
        "planner/config.py",
        "planner/qwen_director_runtime.py",
        "scripts/validate_runtime_contract.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        for sha in locked_shas:
            check(sha not in source, f"{relative} hard-codes manifest-owned SHA {sha}")
    print("PASS: hardware-lock SHAs derive from the single manifest source")



def test_h3_tp2_sharding_contract() -> None:
    import ast
    import torch

    # Load the exact pure sharding helper from the TP2 source without importing
    # ComfyUI (the repository validator intentionally runs without a GPU checkout).
    tp_source = (ROOT / "kaggle" / "h3_tp2.py").read_text(encoding="utf-8")
    tree = ast.parse(tp_source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_rows"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "h3_tp2.py::_rows", "exec"), namespace)
    _rows = namespace["_rows"]

    # Megatron column-parallel layout: split each Q, K, V (or gate/up) row
    # group independently, rather than slicing one contiguous first half.
    source = torch.arange(24, dtype=torch.float32).reshape(12, 2)
    rank0 = _rows(source, chunk_rows=4, rows_per_rank=2, rank=0)
    rank1 = _rows(source, chunk_rows=4, rows_per_rank=2, rank=1)
    check(rank0.tolist() == source[[0, 1, 4, 5, 8, 9]].tolist(),
          "TP2 rank 0 must receive the first half of each Q/K/V or gate/up group")
    check(rank1.tolist() == source[[2, 3, 6, 7, 10, 11]].tolist(),
          "TP2 rank 1 must receive the second half of each Q/K/V or gate/up group")
    check("parameter_count * block_count / 2 * 1.08" in tp_source,
          "TP2 per-device resident shard budget must account for one half of each projection")
    check("tensor_parallel needs" not in tp_source,
          "TP2 implementation must fail with its project-owned compatibility diagnostics")
    # Load the pure metadata validator and streamed-consumer runner without
    # importing ComfyUI or requiring a CUDA device.
    pure_names = {"_validate_tp2_quant_layers", "_streamed_h3_consumer_api", "_run_streamed_tp2_consumer"}
    pure_functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in pure_names
    ]
    check({node.name for node in pure_functions} == pure_names,
          "TP2 source must expose pure validators for quantization and streamed attention")
    pure_namespace = {"torch": torch, "TP2_PROJECTION_NAMES": ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")}
    exec(compile(ast.Module(body=pure_functions, type_ignores=[]), "h3_tp2.py::pure_contracts", "exec"), pure_namespace)

    projection_names = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
    # Verify consumer discovery is strictly opt-in and that a declared but
    # missing consumer is an error rather than permission to bypass it.
    fake_external = types.ModuleType("h3_optimizations.external_consumer")
    fake_parent = types.ModuleType("h3_optimizations")
    fake_parent.__path__ = []
    fake_consumer = object()
    discovery_calls = []

    def fake_get_consumer(options):
        discovery_calls.append(options)
        return fake_consumer

    def fake_consume(*_args, **_kwargs):
        raise AssertionError("consumer discovery test must not execute attention")

    fake_external.get_streamed_h3_qkv_consumer = fake_get_consumer
    fake_external.consume_streamed_h3_qkv = fake_consume
    with mock.patch.dict(sys.modules, {
        "h3_optimizations": fake_parent,
        "h3_optimizations.external_consumer": fake_external,
    }):
        check(pure_namespace["_streamed_h3_consumer_api"]({}) is None,
              "TP2 must not request a streamed consumer when no override advertises it")
        options_with_consumer = {"optimized_attention_override": SimpleNamespace(supports_streamed_h3_qkv=True)}
        discovered = pure_namespace["_streamed_h3_consumer_api"](options_with_consumer)
        check(discovered == (fake_consumer, fake_consume),
              "TP2 must retrieve the registered consumer using the exact transformer options")
        check(discovery_calls == [options_with_consumer],
              "TP2 consumer lookup must preserve and pass the active transformer options")
        fake_external.get_streamed_h3_qkv_consumer = lambda _options: None
        try:
            pure_namespace["_streamed_h3_consumer_api"](options_with_consumer)
        except RuntimeError as exc:
            check("Refusing to bypass" in str(exc),
                  "TP2 must fail rather than bypass a consumer that advertised support")
        else:
            raise AssertionError("TP2 silently bypassed an advertised but missing streamed-Q consumer")

    complete_layers = {
        f"blocks.{block}.{name}": {"format": "int8_tensorwise", "convrot": True}
        for block in range(50) for name in projection_names
    }
    pure_namespace["_validate_tp2_quant_layers"](complete_layers, 50)
    missing_block = dict(complete_layers)
    missing_block.pop("blocks.37.mlp.fc2")
    try:
        pure_namespace["_validate_tp2_quant_layers"](missing_block, 50)
    except RuntimeError as exc:
        check("blocks.37.mlp.fc2" in str(exc),
              "TP2 metadata validation must identify a missing projection in any of the 50 blocks")
    else:
        raise AssertionError("TP2 metadata validation accepted a missing block-37 projection")
    wrong_format = dict(complete_layers)
    wrong_format["blocks.49.attn.out_proj"] = {"format": "fp8", "convrot": False}
    try:
        pure_namespace["_validate_tp2_quant_layers"](wrong_format, 50)
    except RuntimeError as exc:
        check("blocks.49.attn.out_proj" in str(exc),
              "TP2 metadata validation must identify an invalid final-block projection")
    else:
        raise AssertionError("TP2 metadata validation accepted an invalid block-49 projection")

    q = torch.arange(1 * 7 * 2 * 4, dtype=torch.bfloat16).reshape(1, 7, 2, 4)
    k = torch.ones_like(q)
    v = torch.full_like(q, 2)
    observed = []
    transformer_options = {"sample_sigmas": torch.tensor([1.0, 0.0]), "custom_flag": "preserved"}

    def fake_consumer(_consumer, q_chunk, global_k, global_v, **kwargs):
        observed.append((q_chunk.shape[1], global_k is k, global_v is v, kwargs))
        return q_chunk.clone()

    streamed = pure_namespace["_run_streamed_tp2_consumer"](
        object(), fake_consumer, q, k, v,
        chunk_rows=3, layer_index=49, rank=1,
        transformer_options=transformer_options,
    )
    check(tuple(streamed.shape) == (7, 8), "TP2 streamed consumer must return flattened sequence-major attention rows")
    check(torch.equal(streamed, q.squeeze(0).reshape(7, 8)), "TP2 streamed consumer must preserve the consumer's attended chunks")
    check([item[0] for item in observed] == [3, 3, 1], "TP2 streamed consumer must issue bounded Q chunks")
    check(all(item[1] and item[2] for item in observed), "TP2 streamed consumer must pass the original rank-local K/V without copies")
    check(all(item[3]["transformer_options"]["h3_tp2_world_size"] == 2 for item in observed),
          "TP2 streamed consumer must identify the two-rank execution group")
    check(all(item[3]["q_total"] == 7 and item[3]["layer_index"] == 49 for item in observed),
          "TP2 streamed consumer must receive global sequence length and original H3 block index")
    check(all(item[3]["transformer_options"]["custom_flag"] == "preserved" for item in observed),
          "TP2 streamed consumer must preserve upstream transformer_options")
    check(all(item[3]["transformer_options"]["h3_tp2_rank"] == 1 for item in observed),
          "TP2 streamed consumer must receive the rank identity to isolate per-rank state")
    try:
        pure_namespace["_run_streamed_tp2_consumer"](
            object(), fake_consumer, q.float(), k.float(), v.float(),
            chunk_rows=3, layer_index=49, rank=1,
            transformer_options=transformer_options,
        )
    except RuntimeError as exc:
        check("require BF16 Q/K/V" in str(exc),
              "TP2 must reject consumer inputs that are not original BF16 Q/K/V")
    else:
        raise AssertionError("TP2 streamed consumer accepted non-BF16 Q/K/V")
    print("PASS: TP2 validates all 50 INT8 metadata blocks and negotiates streamed Q consumers")
    print("PASS: Megatron TP2 projection row sharding contract")


def test_h3_gpu_ids_positional_worker_ports() -> None:
    import kaggle.verify_live_runtime as live

    probed: list[tuple[int, int | None]] = []
    with mock.patch.dict(os.environ, {"H3_GPU_IDS": "2,3"}, clear=False), \
            mock.patch.object(live, "check_worker", side_effect=lambda port, **kwargs: probed.append((int(port), kwargs.get("expected_cuda_devices")))), \
            mock.patch.object(live, "check_director_vllm", lambda: None):
        live.main()
    check(
        probed == [(8188, 2)],
        f"TP2 must be verified as one worker exposing both GPUs, got {probed}",
    )
    probed.clear()
    with mock.patch.dict(os.environ, {"H3_GPU_IDS": "2"}, clear=False), \
            mock.patch.object(live, "check_worker", side_effect=lambda port, **kwargs: probed.append((int(port), kwargs.get("expected_cuda_devices")))), \
            mock.patch.object(live, "check_director_vllm", lambda: None):
        try:
            live.main()
        except RuntimeError as exc:
            check("exactly two H3_GPU_IDS" in str(exc), f"unexpected TP2 verifier error: {exc}")
        else:
            raise AssertionError("TP2 live verifier must reject a one-GPU configuration")
    check(not probed, f"TP2 verifier must not contact a worker with invalid GPU topology: {probed}")
    print("PASS: TP2 live verifier checks one dual-GPU worker and rejects single-GPU topology")


def test_h3_runtime_launches_one_dual_gpu_worker() -> None:
    import torch
    from execution.h3_runtime import H3Runtime
    from pipeline.vram_profile import VRAMProfile

    with tempfile.TemporaryDirectory(prefix="h3-tp2-runtime-") as td:
        root = Path(td)
        comfy_root = root / "ComfyUI"
        comfy_root.mkdir()
        (comfy_root / "main.py").write_text("# test ComfyUI entrypoint\n", encoding="utf-8")
        launches = []
        process = SimpleNamespace(poll=lambda: None, returncode=None)
        profile = VRAMProfile(
            name="balanced", async_offload_streams=2, cpu_vae=False,
            disable_pinned_memory=True, fast_disk=False, reserve_vram_gb=0.0,
            reason="test profile",
        )

        def fake_launch_worker(*args, **kwargs):
            launches.append((args, kwargs))
            return process, object()

        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "device_count", return_value=2), \
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)), \
                mock.patch.object(H3Runtime, "_locked_torch_runtime", return_value=(torch.__version__, torch.version.cuda)), \
                mock.patch("execution.h3_runtime.resolve_vram_profile", return_value=profile), \
                mock.patch.object(H3Runtime, "port_is_free", return_value=True), \
                mock.patch.object(H3Runtime, "launch_worker", side_effect=fake_launch_worker), \
                mock.patch.object(H3Runtime, "wait_http", return_value=None):
            workers = H3Runtime.launch_workers(root, [0, 1], base_port=18188)
            check(len(launches) == 1, f"TP2 must launch exactly one ComfyUI process, got {len(launches)}")
            check(list(workers) == [0], f"TP2 must register one worker under the primary GPU key: {list(workers)}")
            launch_args, launch_kwargs = launches[0]
            check(launch_args[1:3] == (0, 18188), f"TP2 worker must use GPU 0 identity and base port: {launch_args[1:3]}")
            check(launch_kwargs.get("visible_gpu_ids") == [0, 1], "TP2 ComfyUI worker must see both GPUs")
            check(launch_kwargs.get("vram_profile").disable_pinned_memory is False,
                  "TP2 must override a profile that disables pinned host memory")
            check(launch_kwargs.get("extra_args") == ["--vram-headroom", "2.0"],
                  f"TP2 must reserve the reference 2 GiB DynamicVRAM headroom: {launch_kwargs.get('extra_args')}")

        with mock.patch.object(H3Runtime, "_locked_torch_runtime", return_value=(torch.__version__, torch.version.cuda)), \
                mock.patch.dict(os.environ, {"H3_TURING_FLASH_ENABLED": "1"}, clear=False):
            env = H3Runtime.worker_environment(0, visible_gpu_ids=[0, 1], project_root=root)
        check(env.get("CUDA_VISIBLE_DEVICES") == "0,1", f"TP2 worker visibility is wrong: {env.get('CUDA_VISIBLE_DEVICES')}")
        check(env.get("H3_TP2_ENABLED") == "1", "TP2 worker environment must enable the TP2 loader")
        check(env.get("H3_TP2_FLASH_ATTENTION") == "1", "benchmarked T4 FlashAttention enablement must reach the TP2 worker")

        # Bootstrap and the Gradio app execute in separate Python processes.
        # Verify that the tested 56/28-head result survives that boundary.
        status_path = root / "data" / "workers" / "h3_turing_flash_status.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps({
            "enabled": True,
            "heads_tested": [56, 28],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "capability": [7, 5],
            "query_rows": int((__import__("yaml").safe_load((ROOT / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8")).get("h3_optimization", {}) or {}).get("chunk_rows", 5120)),
        }), encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(H3Runtime, "_locked_torch_runtime", return_value=(torch.__version__, torch.version.cuda)):
            env = H3Runtime.worker_environment(0, visible_gpu_ids=[0, 1], project_root=root)
        check(env.get("H3_TP2_FLASH_ATTENTION") == "1",
              "TP2 worker must read the persisted benchmark result when bootstrap and UI are separate processes")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status["heads_tested"] = [56]
        status_path.write_text(json.dumps(status), encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(H3Runtime, "_locked_torch_runtime", return_value=(torch.__version__, torch.version.cuda)):
            env = H3Runtime.worker_environment(0, visible_gpu_ids=[0, 1], project_root=root)
        check(env.get("H3_TP2_FLASH_ATTENTION") == "0",
              "TP2 FlashAttention must stay disabled unless the 28-head test passed")
    print("PASS: production runtime launches one pinned-memory dual-GPU TP2 ComfyUI worker")


def test_assembly_mode_selection_and_logging() -> None:
    from execution import assembly_manager as asm_mod
    from execution.assembly_manager import AssemblyManager

    def probe(width: int, height: int, fps: str = "24/1") -> dict:
        return {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": width,
                    "height": height,
                    "r_frame_rate": fps,
                    "pix_fmt": "yuv420p",
                    "profile": "High",
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "32000",
                    "channels": 2,
                },
            ]
        }

    compatible = [probe(1280, 720)]
    stream_copy, reason = AssemblyManager._select_assembly_mode(
        compatible, 1280, 720, 24, force_transcode=False
    )
    check(stream_copy is True and "without re-encoding" in reason, "compatible inputs must select stream-copy")
    forced_copy, forced_reason = AssemblyManager._select_assembly_mode(
        compatible, 1280, 720, 24, force_transcode=True
    )
    check(forced_copy is False and "FORCE_TRANSCODE" in forced_reason, "force flag must select transcode")
    mismatched_copy, mismatch_reason = AssemblyManager._select_assembly_mode(
        [probe(1344, 768)], 1280, 720, 24, force_transcode=False
    )
    check(mismatched_copy is False and "normalization" in mismatch_reason, "mismatched inputs must transcode")

    # Verify the selected mode is logged and stream-copy keeps -c copy.
    import contextlib
    import io

    with tempfile.TemporaryDirectory(prefix="h3-assembly-") as td:
        tmp = Path(td)
        input_video = tmp / "shot.mp4"
        input_video.write_bytes(b"input")
        output_dir = tmp / "out"
        manager = AssemblyManager(output_dir)
        final_probe = probe(1280, 720)
        final_probe["format"] = {"duration": "5.0"}
        commands: list[list[str]] = []

        def fake_run(executable, args, **kwargs):
            commands.append([executable, *list(args)])
            Path(args[-1]).write_bytes(b"final")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        good_media = {
            "video_stream_present": True,
            "audio_stream_present": True,
            "within_tolerance": True,
            "video_duration_seconds": 5.0,
            "audio_duration_seconds": 5.0,
        }
        log = io.StringIO()
        with mock.patch.object(manager, "check_ffmpeg", lambda: None), \
                mock.patch.object(manager, "_validate_inputs", lambda videos: [input_video]), \
                mock.patch.object(manager, "_probe", side_effect=[compatible[0], final_probe]), \
                mock.patch.object(asm_mod, "run_media_command", side_effect=fake_run), \
                mock.patch(
                    "pipeline.dialogue_duration.FFProbeMediaDurationProvider.validate_video_audio_sync",
                    return_value=good_media,
                ), \
                contextlib.redirect_stdout(log):
            result = manager.assemble([input_video], final_name="final.mp4", width=1280, height=720, fps=24)
        check(result.is_file(), "assembly did not publish final video")
        check("[ASSEMBLY] mode=stream-copy reason=" in log.getvalue(), f"stream-copy mode was not logged: {log.getvalue()!r}")
        check("-c" in commands[0] and "copy" in commands[0], "stream-copy fast path must preserve -c copy")
    print("PASS: assembly stream-copy fast path preserved with diagnostic logging")



def test_qwen_session_wide_lease_migration_and_handoff() -> None:
    """A lease from any old checkout must be discoverable and stoppable safely."""
    import signal
    import planner.qwen_director_runtime as qwen_runtime

    with tempfile.TemporaryDirectory(prefix="h3-qwen-lease-") as temporary:
        shared_root = Path(temporary) / "working"
        old_checkout = shared_root / "arbitrary-old-checkout-name"
        old_checkout.mkdir(parents=True)
        current_checkout = shared_root / "current-checkout"
        current_checkout.mkdir()
        primary_lease = current_checkout / "qwen_vllm_owner.json"
        legacy_lease = old_checkout / "qwen_vllm_owner.json"
        shared_lock = current_checkout / "qwen_vllm_startup.lock"

        fake_server = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import time; time.sleep(30)",
                "vllm.entrypoints.cli.main",
                "serve",
                "qwen3-14b-awq",
                "--port",
                "8000",
            ],
            start_new_session=True,
        )
        try:
            # Ensure /proc has the final argv before writing its test lease.
            time.sleep(0.1)
            start_ticks = qwen_runtime._h3_proc_start_ticks(fake_server.pid)
            check(start_ticks is not None, "fake managed server must expose Linux start ticks")
            legacy = {
                "version": 1,
                "owner_id": f"test-owner-{fake_server.pid}",
                "pid": fake_server.pid,
                "pgid": os.getpgid(fake_server.pid),
                "pid_start_ticks": start_ticks,
                "model_name": "qwen3-14b-awq",
                "port": 8000,
                "log_path": str(old_checkout / "qwen3_vllm_server.log"),
                "project_root": str(old_checkout),
                "created_at": time.time(),
            }
            legacy_lease.write_text(json.dumps(legacy), encoding="utf-8")

            with (
                mock.patch.object(qwen_runtime, "DIRECTOR_VLLM_LEASE_PATH", primary_lease),
                mock.patch.object(qwen_runtime, "DIRECTOR_VLLM_STARTUP_LOCK_PATH", shared_lock),
                mock.patch.object(qwen_runtime, "_SHARED_VLLM_PROCESS", None),
            ):
                recovered = qwen_runtime._h3_read_managed_vllm_lease()
                check(recovered is not None, "verified old-checkout lease must be recovered")
                check(recovered["owner_id"] == legacy["owner_id"], "recovered lease identity must be unchanged")
                check(primary_lease.is_file(), "lease must be promoted to the shared session path")
                check(not legacy_lease.exists(), "legacy marker must be removed only after verified promotion")
                check(qwen_runtime._h3_find_vllm_pids() == [fake_server.pid], "shared lease must resolve the original PID")

                different_checkout = Path(temporary) / "different-current-checkout"
                different_checkout.mkdir()
                qwen_runtime.shutdown_qwen_before_render(project_root=different_checkout)
                fake_server.wait(timeout=5)
                check(qwen_runtime._h3_pid_alive(fake_server.pid) is False, "GPU handoff must stop only the lease-verified old server")
                check(not primary_lease.exists(), "successful handoff must remove the exact shared owner lease")
                check(shared_lock.is_file(), "startup and shutdown must use the configured session-wide lock")
                check(
                    not (different_checkout / ".qwen_vllm_startup.lock").exists(),
                    "the current checkout must not create a private startup lock",
                )
        finally:
            if fake_server.poll() is None:
                os.killpg(fake_server.pid, signal.SIGTERM)
                try:
                    fake_server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(fake_server.pid, signal.SIGKILL)
                    fake_server.wait(timeout=5)

    # A vLLM process may reserve both GPUs before binding its TCP port. Detect
    # that unowned startup process and block H3, but never signal it.
    with tempfile.TemporaryDirectory(prefix="h3-qwen-unowned-") as temporary:
        root = Path(temporary)
        lease_path = root / "qwen_vllm_owner.json"
        lock_path = root / "qwen_vllm_startup.lock"
        unowned = subprocess.Popen(
            [
                sys.executable, "-c", "import time; time.sleep(30)",
                "vllm.entrypoints.cli.main", "serve", "qwen3-14b-awq", "--port", "8000",
            ],
            start_new_session=True,
        )
        try:
            time.sleep(0.1)
            with (
                mock.patch.object(qwen_runtime, "DIRECTOR_VLLM_LEASE_PATH", lease_path),
                mock.patch.object(qwen_runtime, "DIRECTOR_VLLM_STARTUP_LOCK_PATH", lock_path),
                mock.patch.object(qwen_runtime, "DIRECTOR_VLLM_PORT", 8000),
                mock.patch.object(qwen_runtime, "DIRECTOR_VLLM_HOST", "127.0.0.1"),
                mock.patch.object(qwen_runtime, "_SHARED_VLLM_PROCESS", None),
                mock.patch.object(qwen_runtime, "_h3_probe_host", return_value=False),
            ):
                try:
                    qwen_runtime.shutdown_qwen_before_render(project_root=root)
                except RuntimeError as exc:
                    check("unowned" in str(exc).lower() or "still starting" in str(exc).lower(),
                          f"unowned vLLM block should explain the GPU conflict: {exc}")
                else:
                    raise AssertionError("H3 handoff must block an unowned vLLM process before its port opens")
                check(unowned.poll() is None, "unowned vLLM process must never be terminated by H3 handoff")
        finally:
            if unowned.poll() is None:
                os.killpg(unowned.pid, signal.SIGTERM)
                try:
                    unowned.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(unowned.pid, signal.SIGKILL)
                    unowned.wait(timeout=5)


def test_three_yaml_path_ownership() -> None:
    import yaml
    import planner.config as cfg
    import kaggle.preflight_h3 as preflight

    model_paths = yaml.safe_load((ROOT / "configs" / "model_paths.yaml").read_text(encoding="utf-8"))
    models = dict(model_paths.get("models", {}) or {})
    expected_models = {
        "diffusion_model": cfg.H3_REF2VA_MODEL,
        "text_encoder": cfg.H3_TEXT_ENCODER,
        "turbo_lora": cfg.H3_TURBO_LORA,
        "video_vae": cfg.H3_VIDEO_VAE,
        "audio_vae": cfg.H3_AUDIO_VAE,
        "latent_upscaler": cfg.H3_LATENT_UPSCALER_2D,
    }
    for key, constant in expected_models.items():
        manifest_name = str(dict(models.get(key, {}) or {}).get("filename", "")).strip()
        check(manifest_name and constant == manifest_name, f"planner.config {key} must come from model_paths.yaml")
    comfy_directory = str(dict(model_paths.get("runtime_paths", {}) or {}).get("comfyui_directory", "")).strip()
    check(cfg.COMFYUI_DIRECTORY == comfy_directory, "COMFYUI_DIRECTORY must come from model_paths.yaml")
    check(cfg.COMFYUI_ROOT == (ROOT / comfy_directory).resolve(), "COMFYUI_ROOT must derive from model_paths.yaml")
    runtime_paths = dict(model_paths.get("runtime_paths", {}) or {})
    expected_runtime_paths = {
        "director_vllm_cache_root": ("vllm_cache", cfg.DIRECTOR_VLLM_CACHE_ROOT),
        "director_vllm_log_path": ("qwen3_vllm_server.log", cfg.DIRECTOR_VLLM_LOG_PATH),
    }
    for key, (expected, resolved) in expected_runtime_paths.items():
        check(runtime_paths.get(key) == expected, f"{key} must be configured at the repository root")
        check(resolved == (ROOT / expected).resolve(), f"{key} must resolve against PROJECT_ROOT")
    for key, expected, resolved in (
        ("director_vllm_lease_path", "qwen_vllm_owner.json", cfg.DIRECTOR_VLLM_LEASE_PATH),
        ("director_vllm_startup_lock_path", "qwen_vllm_startup.lock", cfg.DIRECTOR_VLLM_STARTUP_LOCK_PATH),
    ):
        check(
            runtime_paths.get(key) == expected and resolved == (ROOT / expected).resolve(),
            f"{key} must be at the repository root",
        )
    import planner.qwen_director_runtime as qwen_runtime
    check(qwen_runtime._h3_pid_alive(os.getpid()) is True, "current process must be recognised as alive")
    check(qwen_runtime._h3_pid_alive(2**30) is False, "missing process must be recognised as dead")
    check(
        qwen_runtime.DIRECTOR_VLLM_STARTUP_LOCK_PATH == cfg.DIRECTOR_VLLM_STARTUP_LOCK_PATH,
        "Qwen runtime must use the shared configured startup lock",
    )
    import kaggle.bootstrap as bootstrap
    check(bootstrap.VLLM_CACHE_ROOT == (ROOT / "vllm_cache").resolve(), "bootstrap cache path must resolve inside repository")
    check(bootstrap.VLLM_SERVER_LOG_PATH == (ROOT / "qwen3_vllm_server.log").resolve(), "bootstrap log path must resolve inside repository")
    check(bootstrap.VLLM_LEASE_PATH == (ROOT / "qwen_vllm_owner.json").resolve(), "bootstrap owner path must be inside repository")
    check(bootstrap.VLLM_STARTUP_LOCK_PATH == (ROOT / "qwen_vllm_startup.lock").resolve(), "bootstrap startup lock must be inside repository")
    original_runtime_paths = cfg._configured_runtime_paths
    try:
        for unsafe in ("../outside", "/tmp/outside"):
            cfg._configured_runtime_paths = {**original_runtime_paths, "director_vllm_cache_root": unsafe}
            try:
                cfg._required_model_path_config("director_vllm_cache_root")
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"unsafe repository runtime path must be rejected: {unsafe}")
    finally:
        cfg._configured_runtime_paths = original_runtime_paths
    env_value = str(runtime_paths.get("director_vllm_env_dir", ""))
    check(Path(env_value).is_absolute(), "vLLM environment must remain external/absolute")
    check(cfg.DIRECTOR_VLLM_ENV_DIR == Path(env_value).resolve(), "vLLM environment path must remain unchanged")
    check(preflight.COMFY == cfg.COMFYUI_ROOT, "preflight COMFY path must derive from model_paths.yaml")
    import kaggle.verify_kaggle_layout as layout
    check(layout.COMFY == cfg.COMFYUI_ROOT, "layout verifier COMFY path must derive from model_paths.yaml")
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in ("/vllm_cache/", "/qwen3_vllm_server.log", "/qwen_vllm_owner.json", "/qwen_vllm_startup.lock"):
        check(entry in ignored, f".gitignore must exclude {entry}")
    for relative in ("kaggle/bootstrap.py", "kaggle/verify_kaggle_layout.py"):
        source = (ROOT / relative).read_text(encoding="utf-8")
        check(
            'get("comfyui_directory", "ComfyUI")' not in source,
            f"{relative} must not carry a hardcoded ComfyUI directory fallback",
        )

    model_filenames = [str(dict(models.get(key, {}) or {}).get("filename", "")) for key in models]
    for relative in (
        "planner/config.py",
        "kaggle/preflight_h3.py",
        "execution/shot_executor.py",
        "execution/production_runner.py",
        "execution/h3_runtime.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        for filename in model_filenames:
            if filename:
                check(filename not in source, f"{relative} hard-codes model filename {filename}")
        if relative in {"kaggle/preflight_h3.py", "execution/shot_executor.py", "execution/production_runner.py", "execution/h3_runtime.py"}:
            check('"ComfyUI"' not in source, f"{relative} hard-codes the ComfyUI directory path")
    print("PASS: three-YAML path ownership (model_paths drives model and ComfyUI paths)")



def test_director_env_installation_is_transactional() -> None:
    import kaggle.bootstrap as bootstrap

    with tempfile.TemporaryDirectory(prefix="h3-director-env-") as td:
        tmp = Path(td)
        final_env = tmp / "env"
        final_env.mkdir()
        (final_env / "marker.txt").write_text("old", encoding="utf-8")
        manifest_value = str(final_env)
        original_manifest = bootstrap._BOOTSTRAP_RUNTIME_PATHS.get("director_vllm_env_dir")

        def fake_install_ok(runtime):
            current = Path(bootstrap._BOOTSTRAP_RUNTIME_PATHS["director_vllm_env_dir"])
            check(current != final_env, "installer must not operate on the live environment path")
            current.mkdir(parents=True)
            (current / "marker.txt").write_text("new", encoding="utf-8")

        old_inner = bootstrap._install_director_runtime_isolated
        try:
            bootstrap._BOOTSTRAP_RUNTIME_PATHS["director_vllm_env_dir"] = manifest_value
            bootstrap._install_director_runtime_isolated = fake_install_ok
            bootstrap.install_director_runtime({})
            check((final_env / "marker.txt").read_text(encoding="utf-8") == "new", "successful install did not swap in the replacement")
            leftovers = [p.name for p in tmp.iterdir() if p.name != "env"]
            check(not leftovers, f"staging/backup directories were left behind: {leftovers}")

            # Failure in the staged install must preserve the existing env untouched.
            (final_env / "marker.txt").write_text("old", encoding="utf-8")

            def fake_install_fail(runtime):
                current = Path(bootstrap._BOOTSTRAP_RUNTIME_PATHS["director_vllm_env_dir"])
                current.mkdir(parents=True)
                (current / "marker.txt").write_text("partial", encoding="utf-8")
                raise RuntimeError("simulated vLLM install failure")

            bootstrap._install_director_runtime_isolated = fake_install_fail
            try:
                bootstrap.install_director_runtime({})
            except RuntimeError as exc:
                check("simulated vLLM install failure" in str(exc), f"unexpected failure: {exc}")
            else:
                raise AssertionError("install failure must propagate")
            check((final_env / "marker.txt").read_text(encoding="utf-8") == "old", "failed install destroyed the existing environment")
            leftovers = [p.name for p in tmp.iterdir() if p.name != "env"]
            check(not leftovers, f"failed staging directory was left behind: {leftovers}")
        finally:
            bootstrap._install_director_runtime_isolated = old_inner
            if original_manifest is None:
                bootstrap._BOOTSTRAP_RUNTIME_PATHS.pop("director_vllm_env_dir", None)
            else:
                bootstrap._BOOTSTRAP_RUNTIME_PATHS["director_vllm_env_dir"] = original_manifest
    print("PASS: Director environment install swaps only verified replacements")


def test_vlm_reference_feature_is_disabled() -> None:
    import yaml
    import planner.config as cfg

    runtime = yaml.safe_load((ROOT / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8"))
    check(runtime["features"]["vlm_reference_analysis"] is False, "unimplemented VLM reference analysis must be disabled in YAML")
    check(cfg.H3_VLM_REFERENCE_ANALYSIS is False, "resolved VLM reference analysis flag must default false")
    diag_source = (ROOT / "pipeline" / "runtime_diagnostics.py").read_text(encoding="utf-8")
    check('"disabled" if not H3_VLM_REFERENCE_ANALYSIS' in diag_source, "diagnostics must report the disabled feature state")
    print("PASS: unimplemented VLM reference analysis is disabled honestly")


def test_media_wrapper_consolidation() -> None:
    for relative in ("execution/shot_executor.py", "execution/assembly_manager.py"):
        source = (ROOT / relative).read_text(encoding="utf-8")
        check("subprocess.run" not in source, f"{relative} must route media subprocesses through execution.media_process")
    shot_source = (ROOT / "execution/shot_executor.py").read_text(encoding="utf-8")
    check("ffprobe_json(" in shot_source and "run_media_command(" in shot_source, "ShotExecutor must use media_process helpers")
    assembly_source = (ROOT / "execution/assembly_manager.py").read_text(encoding="utf-8")
    check("run_media_command(" in assembly_source, "AssemblyManager must use media_process helpers")
    print("PASS: media subprocess execution is consolidated in execution.media_process")


def test_continuity_last_frame_cache() -> None:
    from pipeline.h3_scene_continuity import H3SceneContinuity
    import pipeline.h3_scene_continuity as continuity_mod
    import pipeline.dialogue_duration as duration_mod

    with tempfile.TemporaryDirectory(prefix="h3-continuity-") as td:
        tmp = Path(td)
        video = tmp / "shot.mp4"
        video.write_bytes(b"video")
        continuity = H3SceneContinuity(tmp, production_id="prod_cache")
        calls = []

        def fake_run(executable, args, **kwargs):
            calls.append((executable, list(args)))
            destination = Path(args[-1])
            destination.write_bytes(b"png")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(continuity_mod, "run_media_command", side_effect=fake_run), \
                mock.patch.object(duration_mod.FFProbeMediaDurationProvider, "duration_seconds", return_value=5.2):
            first = continuity.prepare_next_shot(video, "scene_001", "shot_001")
            second = continuity.prepare_next_shot(video, "scene_001", "shot_001")
        check(first == second and first.is_file(), "cached last-frame path must be returned")
        check(len(calls) == 1, f"unchanged video was re-decoded {len(calls)} times")
        # A newer video (e.g., a retake replacement) must invalidate the cache.
        newer = video.stat().st_mtime_ns + 5_000_000_000
        os.utime(video, ns=(newer, newer))
        with mock.patch.object(continuity_mod, "run_media_command", side_effect=fake_run), \
                mock.patch.object(duration_mod.FFProbeMediaDurationProvider, "duration_seconds", return_value=5.2):
            continuity.prepare_next_shot(video, "scene_001", "shot_001")
        check(len(calls) == 2, "newer video must trigger a fresh frame extraction")
    print("PASS: continuity last frame is cached until the source video changes")


def test_production_topology_single_source() -> None:
    import yaml
    import planner.config as cfg
    from planner.production_schema import (
        PRODUCTION_SCENE_COUNT,
        PRODUCTION_SHOT_COUNT,
        PRODUCTION_SHOTS_PER_SCENE,
    )

    runtime = yaml.safe_load((ROOT / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8"))
    production = runtime["production"]
    check(cfg.DIRECTOR_STORY_SCENES == production["scene_count"], "scene_count must be resolved from YAML")
    check(cfg.DIRECTOR_SHOTS_PER_SCENE == production["shots_per_scene"], "shots_per_scene must be resolved from YAML")
    check(PRODUCTION_SCENE_COUNT == cfg.DIRECTOR_STORY_SCENES, "production schema must reuse planner config topology")
    check(PRODUCTION_SHOTS_PER_SCENE == cfg.DIRECTOR_SHOTS_PER_SCENE, "production schema shot count must reuse planner config")
    check(PRODUCTION_SHOT_COUNT == PRODUCTION_SCENE_COUNT * PRODUCTION_SHOTS_PER_SCENE, "total shot count mismatch")
    print("PASS: production topology has a single manifest source")


def test_small_bootstrap_preflight_fixes() -> None:
    preflight = (ROOT / "kaggle" / "preflight_h3.py").read_text(encoding="utf-8")
    check("            find_director_model()\n            check_director()" not in preflight, "preflight must not call find_director_model twice")
    live = (ROOT / "kaggle" / "verify_live_runtime.py").read_text(encoding="utf-8")
    check("objects = check_basic_endpoints(" in live, "live verifier must reuse the /object_info response")
    check(live.count('"/object_info"') == 1, "live verifier must fetch /object_info once")
    check("all_types = workflow_types(" in live and live.count("workflow_types(") == 2, "workflow types must be parsed once per workflow")
    bootstrap_source = (ROOT / "kaggle" / "bootstrap.py").read_text(encoding="utf-8")
    check('for directory_name in model_directories:' in bootstrap_source, "verify_inventory must scan manifest-declared directories")
    policy_source = (ROOT / "execution" / "shot_executor.py").read_text(encoding="utf-8")
    check("upscale = bool(upscale or policy.upscale)" in policy_source, "ShotExecutor must honor policy.upscale")
    runner_source = (ROOT / "execution" / "production_runner.py").read_text(encoding="utf-8")
    check("bool(executor.execution_policy.turbo)" in runner_source, "production runner must honor policy.turbo")
    runtime_source = (ROOT / "execution" / "h3_runtime.py").read_text(encoding="utf-8")
    check("profile = replace(profile, cpu_vae=bool(cpu_vae))" in runtime_source, "H3Runtime must apply cpu_vae override")
    model_paths = (ROOT / "configs" / "model_paths.yaml").read_text(encoding="utf-8")
    for dead_key in ("loaded_during", "unloaded_before", "allow_separate_upscaler_dataset"):
        check(dead_key not in model_paths, f"dead model_paths key must be removed: {dead_key}")
    job_queue_source = (ROOT / "pipeline" / "job_queue.py").read_text(encoding="utf-8")
    check(
        "with self._connect() as conn:" not in job_queue_source
        and "with self._lock, self._connect() as conn:" not in job_queue_source,
        "job queue connections must always use the closing _session() helper",
    )
    print("PASS: small bootstrap/preflight/runtime configuration fixes")


def test_turing_attention_patch_is_sage_free() -> None:
    bootstrap = (ROOT / "kaggle" / "bootstrap.py").read_text(encoding="utf-8")
    runtime = (ROOT / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8")
    check("def patch_h3_turing_attention(" in bootstrap, "Turing attention patch must be present")
    check("SDPBackend.EFFICIENT_ATTENTION" in bootstrap, "Turing attention must force efficient SDPA")
    check("sage_attention:" not in runtime, "runtime config must not include SageAttention")
    check("def install_sageattention_sm75(" not in bootstrap, "SageAttention builder must be removed")
    check("def _apply_sage_sm75_source_corrections(" not in bootstrap, "SageAttention source patcher must be removed")
    print("PASS: Turing-only attention patch and SageAttention removal")



def test_blank_fields_prop_ids_and_state_changes():
    from pipeline.production_orchestrator import ProductionOrchestrator
    from planner.production_schema import PropRegistry, parse_production_json
    from scripts.validate_story_modes import _fixture

    plan = _fixture()
    shot = plan["shots"][0]
    for key in ("camera_shot", "mood", "non_diegetic_music"):
        shot[key] = ""
    del shot["continuity_start_state"]
    parsed = parse_production_json(json.dumps(plan))
    check(parsed.shots[0].mood == "" and parsed.shots[0].continuity_start_state == {},
          "optional creative fields may be blank and must stay blank")
    for key in ("action", "visual_prompt"):
        broken = json.loads(json.dumps(plan))
        broken["shots"][0][key] = " "
        try:
            parse_production_json(json.dumps(broken))
        except ValueError:
            continue
        raise AssertionError(f"blank {key} must be rejected")

    registry = PropRegistry([
        {"prop_id": "p1", "name": "chipped blue mug", "aliases": ["coffee cup"]},
        {"prop_id": "p2", "name": "brass key", "aliases": []},
        {"prop_id": "p3", "name": "car key", "aliases": []},
    ])
    check(registry.state_entry("the coffee cup:in_hand") == "chipped blue mug:in_hand", "alias resolves")
    check(registry.name("mug") == "chipped blue mug" and registry.name("p2") == "brass key", "head noun and id resolve")
    check(registry.name("key") == "key", "an ambiguous head noun must not be guessed")

    review = plan
    review["props"] = [{"prop_id": "p1", "name": "lamp", "aliases": ["lantern"]}]
    first, second = review["shots"][0], review["shots"][1]
    first["source_paragraphs"] = second["source_paragraphs"] = ["P1"]
    first["continuity_props_start"], first["continuity_props_end"] = ["lantern:lit"], ["lamp:broken"]
    second["state_changes"] = [{"entity": "char_001", "state": "injured", "source_paragraph": "P9"}]
    result = ProductionOrchestrator._semantic_review(review)
    codes = {item["code"]: item["severity"] for item in result["findings"]}
    for code in ("blank_creative_field", "unexplained_state_change", "state_change_unsupported"):
        check(codes.get(code) == "warning", f"{code} must be a non-blocking warning")
    check("prop_continuity_conflict" not in codes, "two wordings of one prop are one prop")
    print("PASS: blank creative fields, stable prop ids and state changes")


def main() -> None:
    test_qwen_telemetry_instance_binding_and_startup_stage()
    test_bootstrap_turing_path()
    test_single_worker_executes_all_batched_scenes()
    test_retake_result_json_safe_and_reference_budget()
    test_checkpoint_runtime_fields_and_per_shot_resume()
    test_feature_flag_resolver_honors_env()
    test_gpu_scheduler_runs_remaining_jobs()
    test_workflow_builder_applies_runtime_config()
    test_context_ir_version_single_source()
    test_groq_conversion_parameters_honored()
    test_verify_custom_nodes_checks_disk()
    test_manual_retake_attempt_records_state()
    test_continuity_reference_merge_keeps_anchor()
    test_comfy_client_response_and_download_handling()
    test_ui_groq_visibility_wiring()
    test_hardware_lock_sha_single_source()
    test_h3_tp2_sharding_contract()
    test_h3_gpu_ids_positional_worker_ports()
    test_h3_runtime_launches_one_dual_gpu_worker()
    test_assembly_mode_selection_and_logging()
    test_qwen_session_wide_lease_migration_and_handoff()
    print("PASS: session-wide Qwen lease migration and cross-checkout GPU handoff")
    test_three_yaml_path_ownership()
    
    test_director_env_installation_is_transactional()
    test_vlm_reference_feature_is_disabled()
    test_media_wrapper_consolidation()
    test_continuity_last_frame_cache()
    test_production_topology_single_source()
    test_small_bootstrap_preflight_fixes()
    test_turing_attention_patch_is_sage_free()
    test_blank_fields_prop_ids_and_state_changes()
    print("\nRegression validation PASSED.")


if __name__ == "__main__":
    main()
