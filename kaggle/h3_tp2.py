"""Single-module MiniMax H3 dual-T4 TP2 runtime for ComfyUI.

Contains the Megatron-style tensor-parallel DiT loader, dual-GPU temporal VAE,
T4 precision adaptations, and ComfyUI custom-node registration. The TP2
algorithm is adapted from MrKK4/ComfyUI-MultiGPU-Kaggle (GPL-3.0):
https://github.com/MrKK4/ComfyUI-MultiGPU-Kaggle

Modified and adapted for the MiniMax H3 project on 2027-01-02.

QKV/FC1 projections are column-parallel; attention-output/FC2 projections
are row-parallel. Partial residual updates are exchanged in chunks through
pinned host memory because the Kaggle dual-T4 topology has no CUDA P2P/NVLink.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

import comfy.cli_args
import comfy.model_management
import comfy.model_prefetch
import comfy.patcher_extension
import comfy.quant_ops
import comfy.rmsnorm
import comfy.sd
import comfy.weight_adapter
import comfy.model_patcher
import comfy.utils
import comfy_kitchen.backends.cuda as ck_cuda
import folder_paths
import nodes
import comfy.ldm.minimax.model as h3
import comfy.ldm.minimax.vae as h3_vae
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention


# ---------------------------------------------------------------------------
# Megatron-style TP2 DiT loader and execution
# ---------------------------------------------------------------------------
log = logging.getLogger("H3TP2")
SCALE = 64.0
HEAD_DIM = 128
DEVICES = (torch.device("cuda:0"), torch.device("cuda:1"))
CHUNKS = max(1, int(os.environ.get("MMH3_TP_CHUNKS", "4")))
QKV_PREFETCH = os.environ.get("MMH3_TP_QKV_PREFETCH", "1") != "0"
SIDE_STREAMS = os.environ.get("MMH3_TP_SIDE_STREAMS", "1") != "0"
_INSTANCES: dict[str, "H3TensorParallel"] = {}
_SHARD_CACHE: dict[str, list[list[dict]]] = {}
PROFILE_FLAG = Path(os.environ.get("H3_TP_PROFILE_FLAG", "tp_profile.request"))
_TURING_FLASH_MODULE = None
_TURING_FLASH_IMPORT_ATTEMPTED = False
_TURING_FLASH_LOGGED = False
_STREAMED_CONSUMER_LOGGED = False


def _turing_flash_module():
    global _TURING_FLASH_MODULE, _TURING_FLASH_IMPORT_ATTEMPTED
    if os.getenv("H3_TP2_FLASH_ATTENTION", "0") != "1":
        return None
    if not _TURING_FLASH_IMPORT_ATTEMPTED:
        _TURING_FLASH_IMPORT_ATTEMPTED = True
        try:
            import flash_attn_turing
            _TURING_FLASH_MODULE = flash_attn_turing
        except ImportError as exc:
            log.warning("[H3 TP2] FlashAttention Turing was marked usable but could not import: %s", exc)
    return _TURING_FLASH_MODULE


def _record(device: torch.device, stream=None):
    event = torch.cuda.Event()
    event.record(stream if stream is not None else torch.cuda.current_stream(device))
    return event


class _ChunkedExchange:
    """Exchange row-parallel partial sums through pinned host memory."""
    def __init__(self):
        self.copy_streams = None
        self.buffers = {}

    def _buffer(self, phase, shape, dtype=torch.float16):
        if self.copy_streams is None:
            self.copy_streams = [
                torch.cuda.Stream(device=d) if SIDE_STREAMS else torch.cuda.current_stream(d)
                for d in DEVICES
            ]
        key = (phase, tuple(shape), dtype)
        if key not in self.buffers:
            self.buffers[key] = {
                "host": [torch.empty(shape, dtype=dtype, pin_memory=True) for _ in DEVICES],
                "read": [None, None],
                "recv": None,
                "alloc": None,
            }
        return self.buffers[key]

    def begin(self, phase, shape, dtype=torch.float16):
        buf = self._buffer(phase, shape, dtype)
        buf["recv"] = [torch.empty(shape, dtype=dtype, device=d) for d in DEVICES]
        buf["alloc"] = [_record(d) for d in DEVICES]

    def send(self, phase, shape, bounds, parts):
        a, b = bounds
        buf = self._buffer(phase, shape, parts[0].dtype)
        events = []
        for rank, dev in enumerate(DEVICES):
            stream = self.copy_streams[rank]
            stream.wait_event(_record(dev))
            if a == 0 and buf["read"][1 - rank] is not None:
                stream.wait_event(buf["read"][1 - rank])
            with torch.cuda.device(dev), torch.cuda.stream(stream):
                buf["host"][rank][a:b].copy_(parts[rank], non_blocking=True)
            events.append(_record(dev, stream))
        return events

    def recv(self, phase, shape, bounds, sent, dtype=torch.float16):
        a, b = bounds
        buf = self._buffer(phase, shape, dtype)
        outputs = []
        for rank, dev in enumerate(DEVICES):
            stream = self.copy_streams[rank]
            stream.wait_event(sent[1 - rank])
            if a == 0:
                stream.wait_event(buf["alloc"][rank])
            dst = buf["recv"][rank][a:b]
            with torch.cuda.device(dev), torch.cuda.stream(stream):
                dst.copy_(buf["host"][1 - rank][a:b], non_blocking=True)
            done = _record(dev, stream)
            if b == shape[0]:
                buf["read"][rank] = done
                buf["recv"][rank] = None
            torch.cuda.current_stream(dev).wait_event(done)
            outputs.append(dst)
        return outputs

    def clear(self):
        for dev in DEVICES:
            torch.cuda.synchronize(dev)
        self.buffers.clear()


def _per_rank(fn):
    result = []
    for rank, device in enumerate(DEVICES):
        with torch.cuda.device(device):
            result.append(fn(rank))
    return result


def _rows(tensor, chunk_rows, rows_per_rank, rank):
    if tensor.shape[0] % chunk_rows:
        raise RuntimeError("H3 ConvRot projection rows are not divisible by the sharding axis.")
    return torch.cat([
        tensor[i * chunk_rows + rank * rows_per_rank:i * chunk_rows + (rank + 1) * rows_per_rank]
        for i in range(tensor.shape[0] // chunk_rows)
    ], dim=0)


TP2_PROJECTION_NAMES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")


def _validate_tp2_quant_layers(quant_layers, block_count: int) -> None:
    """Fail closed unless every H3 block has all four required INT8 ConvRot projections."""
    if not isinstance(quant_layers, dict):
        raise RuntimeError("TP2 checkpoint quantization metadata 'layers' must be an object.")
    if block_count <= 0:
        raise RuntimeError(f"TP2 requires a positive DiT block count; got {block_count}.")
    for block_index in range(block_count):
        for projection_name in TP2_PROJECTION_NAMES:
            layer_name = f"blocks.{block_index}.{projection_name}"
            config = quant_layers.get(layer_name)
            if not isinstance(config, dict):
                raise RuntimeError(
                    "TP2 checkpoint is missing per-block quantization metadata for "
                    f"{layer_name}."
                )
            if config.get("format") != "int8_tensorwise" or config.get("convrot") is not True:
                raise RuntimeError(
                    "TP2 requires int8_tensorwise ConvRot on every DiT projection; "
                    f"{layer_name} metadata is {config!r}."
                )


def _streamed_h3_consumer_api(transformer_options):
    """Return the registered H3 streamed-Q consumer API, or None when unregistered."""
    override = (transformer_options or {}).get("optimized_attention_override")
    if getattr(override, "supports_streamed_h3_qkv", False) is not True:
        return None
    try:
        from h3_optimizations.external_consumer import (
            consume_streamed_h3_qkv,
            get_streamed_h3_qkv_consumer,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "An attention override registered the streamed-H3 consumer contract, "
            "but the pinned H3-Optimizations consumer API is unavailable. "
            "Refusing to bypass the registered consumer."
        ) from exc
    consumer = get_streamed_h3_qkv_consumer(transformer_options)
    if consumer is None:
        raise RuntimeError(
            "An attention override advertises streamed-H3 QKV support, but no "
            "consumer was returned. Refusing to bypass the registered consumer."
        )
    return consumer, consume_streamed_h3_qkv


def _run_streamed_tp2_consumer(
    consumer,
    consume,
    q,
    k,
    v,
    *,
    chunk_rows: int,
    layer_index: int,
    rank: int,
    transformer_options,
):
    """Run a registered consumer over bounded Q slabs and rank-local BF16 K/V.

    In consumer mode, the same single INT8 ConvRot QKV projection is asked to
    emit BF16 directly. K and V are passed to the consumer without casting,
    scaling, re-projecting, or materializing a second full-size copy. The public
    H3-Optimizations contract specifies HND layout and matching output shape.
    """
    if any(tensor.dtype != torch.bfloat16 for tensor in (q, k, v)):
        raise RuntimeError(
            "TP2 streamed H3 consumers require BF16 Q/K/V; refusing to cast or "
            "re-project the original K/V tensors."
        )
    if q.device != k.device or q.device != v.device:
        raise RuntimeError("TP2 streamed H3 Q/K/V must reside on the same rank-local device.")
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4:
        raise RuntimeError("TP2 streamed H3 Q/K/V must share the same HND shape.")
    sequence = int(q.shape[1])
    chunk_rows = max(1, int(chunk_rows))
    output = torch.empty_like(q)
    consumer_options = dict(transformer_options or {})
    consumer_options["h3_tp2_rank"] = int(rank)
    consumer_options["h3_tp2_world_size"] = 2
    for q_start in range(0, sequence, chunk_rows):
        q_end = min(q_start + chunk_rows, sequence)
        q_chunk = q[:, q_start:q_end].contiguous()
        attended = consume(
            consumer,
            q_chunk,
            k,
            v,
            q_start=q_start,
            q_total=sequence,
            layer_index=int(layer_index),
            transformer_options=consumer_options,
        )
        if attended.dtype != q.dtype:
            raise RuntimeError(
                "Streamed H3 consumer returned %s for TP2 %s Q; "
                "the consumer must preserve the attention dtype."
                % (attended.dtype, q.dtype)
            )
        output[:, q_start:q_end].copy_(attended)
        del q_chunk, attended
    return output.squeeze(0).reshape(sequence, -1)


def _load_shards(checkpoint_path: str, block_count: int):
    checkpoint_path = str(Path(checkpoint_path).resolve())
    if checkpoint_path in _SHARD_CACHE:
        return _SHARD_CACHE[checkpoint_path]
    with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        try:
            quant = json.loads(metadata["_quantization_metadata"])["layers"]
        except Exception as exc:
            raise RuntimeError("TP2 requires checkpoint _quantization_metadata.layers.") from exc
        projection_names = TP2_PROJECTION_NAMES
        _validate_tp2_quant_layers(quant, block_count)

        # Check every block's checkpoint tensors before allocating either GPU.
        # This prevents a partially quantized checkpoint from passing because
        # blocks.0 happened to have the expected format.
        reference_shapes = {}
        reference_scale_shapes = {}
        for block_index in range(block_count):
            for name in projection_names:
                weight_key = f"blocks.{block_index}.{name}.weight"
                scale_key = f"blocks.{block_index}.{name}.weight_scale"
                try:
                    weight_shape = tuple(handle.get_slice(weight_key).get_shape())
                    scale_shape = tuple(handle.get_slice(scale_key).get_shape())
                except Exception as exc:
                    raise RuntimeError(
                        f"TP2 checkpoint is missing the required weight/scale tensors "
                        f"for blocks.{block_index}.{name}."
                    ) from exc
                if len(weight_shape) != 2:
                    raise RuntimeError(
                        f"TP2 projection {weight_key} has invalid weight/scale shapes: "
                        f"weight={weight_shape}, scale={scale_shape}."
                    )
                if name in reference_shapes:
                    if weight_shape != reference_shapes[name] or scale_shape != reference_scale_shapes[name]:
                        raise RuntimeError(
                            f"TP2 projection tensor shapes differ at blocks.{block_index}.{name}: "
                            f"weight={weight_shape} (expected {reference_shapes[name]}), "
                            f"scale={scale_shape} (expected {reference_scale_shapes[name]})."
                        )
                else:
                    reference_shapes[name] = weight_shape
                    reference_scale_shapes[name] = scale_shape

        # Estimate the full resident sharded weight set plus workspace headroom.
        parameter_count = sum(math.prod(reference_shapes[name]) for name in projection_names)
        # Each rank owns one half of the projection axes. Reserve per-GPU
        # shard size, not the two-GPU aggregate (the reference implementation
        # uses the same divide-by-two estimate).
        shard_bytes = int(parameter_count * block_count / 2 * 1.08)
        for dev in DEVICES:
            comfy.model_management.free_memory(shard_bytes + (2 << 30), dev)

        shards = [[], []]
        for block_index in range(block_count):
            prefix = f"blocks.{block_index}."
            get = lambda name: handle.get_tensor(prefix + name)
            qkv, qkv_scale = get("attn.qkv_proj.weight"), get("attn.qkv_proj.weight_scale")
            out, out_scale = get("attn.out_proj.weight"), get("attn.out_proj.weight_scale")
            fc1, fc1_scale = get("mlp.fc1.weight"), get("mlp.fc1.weight_scale")
            fc2, fc2_scale = get("mlp.fc2.weight"), get("mlp.fc2.weight_scale")
            norm1, norm2 = get("norm1.weight").float(), get("norm2.weight").float()
            q_norm, k_norm = get("attn.q_norm.weight"), get("attn.k_norm.weight")
            inner, ffn = qkv.shape[0] // 3, fc1.shape[0] // 2
            if inner % 2 or ffn % 2 or (inner // 2) % 256 or (ffn // 2) % 256:
                raise RuntimeError(
                    f"TP2 ConvRot shard boundaries are invalid for block {block_index}: "
                    f"inner={inner}, ffn={ffn}."
                )
            for rank, dev in enumerate(DEVICES):
                half_inner, half_ffn = inner // 2, ffn // 2
                shards[rank].append({
                    "heads": half_inner // HEAD_DIM,
                    "inner": half_inner,
                    "qkv": (_rows(qkv, inner, half_inner, rank).to(dev),
                            _rows(qkv_scale, inner, half_inner, rank).to(dev)),
                    "out": (out[:, rank * half_inner:(rank + 1) * half_inner].contiguous().to(dev), out_scale.to(dev)),
                    "fc1": (_rows(fc1, ffn, half_ffn, rank).to(dev),
                            _rows(fc1_scale, ffn, half_ffn, rank).to(dev)),
                    "fc2": (fc2[:, rank * half_ffn:(rank + 1) * half_ffn].contiguous().to(dev), fc2_scale.to(dev)),
                    "norm1": norm1.to(dev), "norm2": norm2.to(dev),
                    "q_norm": q_norm.to(dev), "k_norm": k_norm.to(dev),
                })
            if block_index % 10 == 0:
                log.info("[H3 TP2] sharded %d/%d transformer blocks", block_index + 1, block_count)
    _SHARD_CACHE[checkpoint_path] = shards
    log.info("[H3 TP2] resident INT8 ConvRot shards ready on cuda:0 and cuda:1")
    return shards


def _int8_linear(x, pair, *, activation=None, out_dtype=None):
    return ck_cuda.int8_linear(
        x,
        pair[0],
        pair[1],
        convrot=True,
        convrot_groupsize=256,
        input_act=activation,
        out_dtype=out_dtype,
    )


def _lora_linear(x, pair):
    return torch.nn.functional.linear(torch.nn.functional.linear(x, pair[0]), pair[1])


def _lora_factors(entries):
    downs, ups = [], []
    for strength, adapter, strength_model, offset, function in entries:
        weights = adapter.weights if isinstance(adapter, comfy.weight_adapter.LoRAAdapter) else None
        if (
            weights is None or strength_model != 1.0 or offset is not None or function is not None
            or weights[3] is not None or weights[4] is not None
        ):
            raise RuntimeError(
                "H3 TP2 accepts plain LoRA only; this Turbo LoRA contains an unsupported adapter type, "
                "offset, mid/DoRA/LoHa/LoKr path, or model-strength override."
            )
        down = weights[1].flatten(1).float()
        up = weights[0].flatten(1).float()
        alpha = float(weights[2]) / down.shape[0] if weights[2] is not None else 1.0
        downs.append(down * (float(strength) * alpha))
        ups.append(up)
    return torch.cat(downs, dim=0), torch.cat(ups, dim=1)


def _shard_lora(name, down, up, rank):
    if name == "attn.qkv_proj":
        inner = up.shape[0] // 3
        return down, _rows(up, inner, inner // 2, rank)
    if name == "mlp.fc1":
        ffn = up.shape[0] // 2
        return down, _rows(up, ffn, ffn // 2, rank)
    half = down.shape[1] // 2
    return down[:, rank * half:(rank + 1) * half], up


def _chunk_segments(segments, start, end):
    rows = []
    for seg_start, seg_end, row in segments:
        lo, hi = max(seg_start, start), min(seg_end, end)
        if lo < hi:
            rows.append((lo - start, hi - start, row[lo - seg_start:hi - seg_start]
                         if torch.is_tensor(row) and row.dim() else row))
    return rows


class H3TensorParallel:
    def __init__(self, checkpoint_path: str, diffusion_model):
        self.path = str(Path(checkpoint_path).resolve())
        self.blocks = diffusion_model.blocks
        self.shards = None
        self.exchange = _ChunkedExchange()
        block = self.blocks[0]
        self.norm_eps = block.norm1.eps
        self.mlp_norm_eps = block.norm2.eps
        self.qk_norm_eps = block.attn.q_norm.eps
        self.lora = None
        self.lora_signature = None
        self.prefetch_oom_tokens = float("inf")
        self.sampling = False
        self.forward_index = 0
        self.progress_bar = None
        self.progress_node_id = None
        self.checked = os.environ.get("MMH3_TP_CHECK", "0") != "1"

    def set_lora(self, patches):
        entries, unsupported = {}, []
        allowed = {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"}
        for key, value in (patches or {}).items():
            parts = str(key).split(".")
            if len(parts) < 5 or parts[:2] != ["diffusion_model", "blocks"]:
                continue
            name = ".".join(parts[3:-1])
            if name in allowed and parts[-1] == "weight":
                entries[(int(parts[2]), name)] = value
            elif name.startswith("adaln_proj"):
                # These small projection weights stay on ComfyUI's model patch path.
                continue
            else:
                unsupported.append(str(key))
        if unsupported:
            raise RuntimeError(
                "TP2 cannot safely apply these block-level model patches: "
                + ", ".join(unsupported[:8])
            )
        signature = tuple(sorted((key, tuple((id(item[1]), item[0]) for item in value))
                                 for key, value in entries.items()))
        if signature == self.lora_signature:
            return
        self.lora = None
        if entries:
            self.lora = [[{} for _ in self.blocks] for _ in DEVICES]
            for (block_index, name), value in entries.items():
                if block_index < 0 or block_index >= len(self.blocks):
                    raise RuntimeError(f"Turbo LoRA references invalid H3 block {block_index}.")
                down, up = _lora_factors(value)
                for rank, dev in enumerate(DEVICES):
                    d, u = _shard_lora(name, down, up, rank)
                    self.lora[rank][block_index][name] = (
                        d.to(dev, torch.float16).contiguous(), u.to(dev, torch.float16).contiguous()
                    )
        self.lora_signature = signature
        log.info("[H3 TP2] validated and installed %d sharded Turbo LoRA projection groups", len(entries))

    def _block_lora(self, index):
        return ({}, {}) if self.lora is None else (self.lora[0][index], self.lora[1][index])

    def _qkv(self, x, shard, shift, scale, segments, lora, *, out_dtype=torch.float16):
        hidden = h3._mod_scale_shift(
            comfy.rmsnorm.rms_norm(x, shard["norm1"], self.norm_eps), shift, scale, segments
        ).to(torch.float16)
        # Keep the T4 FP16 activation path. When a streamed consumer is
        # registered, ask the same INT8 projection to emit BF16 directly so
        # its K/V arrive in the consumer's established BF16 representation.
        result = _int8_linear(hidden, shard["qkv"], out_dtype=out_dtype)
        if "attn.qkv_proj" in lora:
            result = result + _lora_linear(hidden, lora["attn.qkv_proj"]).to(result.dtype)
        return result

    def _attention(
        self,
        qkv,
        block,
        shard,
        rope,
        transformer_options,
        *,
        layer_index: int,
        rank: int,
        consumer_api=None,
    ):
        global _TURING_FLASH_MODULE, _TURING_FLASH_LOGGED
        seq, heads = qkv.shape[0], shard["heads"]
        q, k, v = qkv.split(shard["inner"], dim=-1)
        q = q.view(1, seq, heads, HEAD_DIM)
        k = k.view(1, seq, heads, HEAD_DIM)
        v = v.view(1, seq, heads, HEAD_DIM)
        if rope is not None:
            comfy.quant_ops.ck.rms_rope_split_half_(
                q, k, rope, shard["q_norm"], shard["k_norm"],
                epsilon=self.qk_norm_eps, rot_dim=rope.shape[-3] * 2,
            )
        else:
            q = block.attn.q_norm(q[0]).unsqueeze(0)
            k = block.attn.k_norm(k[0]).unsqueeze(0)

        # A registered external streamed-Q consumer takes precedence over the
        # local Turing Flash / SDPA paths. Each TP rank owns all sequence rows
        # for its own head shard, so it sends bounded Q slabs with full local K/V.
        if consumer_api is not None:
            global _STREAMED_CONSUMER_LOGGED
            consumer, consume = consumer_api
            if not _STREAMED_CONSUMER_LOGGED:
                log.info(
                    "[H3 TP2 ATTENTION] backend=external-streamed-qkv-consumer "
                    "rank_heads=%d q_rows=%d dtype=%s; K/V passed without conversion",
                    heads,
                    max(1, int(os.environ.get("H3_TP2_FLASH_Q_ROWS", "5120"))),
                    q.dtype,
                )
                _STREAMED_CONSUMER_LOGGED = True
            return _run_streamed_tp2_consumer(
                consumer,
                consume,
                q,
                k,
                v,
                chunk_rows=max(1, int(os.environ.get("H3_TP2_FLASH_Q_ROWS", "5120"))),
                layer_index=layer_index,
                rank=rank,
                transformer_options=transformer_options,
            )

        # Respect an ordinary ComfyUI attention override too. Only use the
        # direct Turing kernel when no external override/consumer owns attention.
        attention_override = (transformer_options or {}).get("optimized_attention_override")
        flash_module = None if attention_override is not None else _turing_flash_module()
        if flash_module is not None:
            # TP2 has 28 heads per rank. The bootstrap benchmarks this exact
            # head count with bounded Q chunks and full K/V. Keep production Q
            # chunks at the same bound so the tested kernel shape is the one
            # executed here and the temporary output remains bounded.
            q_rows = max(1, int(os.environ.get("H3_TP2_FLASH_Q_ROWS", "5120")))
            try:
                k_hnd, v_hnd = k.contiguous(), v.contiguous()
                attended = torch.empty(
                    (1, seq, heads, HEAD_DIM), dtype=q.dtype, device=q.device
                )
                for q_start in range(0, seq, q_rows):
                    q_end = min(q_start + q_rows, seq)
                    q_hnd = q[:, q_start:q_end].contiguous()
                    attended_chunk = flash_module.fwd(
                        q_hnd, k_hnd, v_hnd, float(HEAD_DIM) ** -0.5, False
                    )[0]
                    expected = (1, q_end - q_start, heads, HEAD_DIM)
                    if tuple(attended_chunk.shape) != expected:
                        raise RuntimeError(
                            "T4 FlashAttention returned invalid TP2 shape %s; expected %s"
                            % (tuple(attended_chunk.shape), expected)
                        )
                    attended[:, q_start:q_end].copy_(attended_chunk)
                    del q_hnd, attended_chunk
                del k_hnd, v_hnd
                if not _TURING_FLASH_LOGGED:
                    log.info(
                        "[H3 TP2 ATTENTION] backend=flash-attention-turing "
                        "heads_per_gpu=%d q_rows=%d", heads, q_rows,
                    )
                    _TURING_FLASH_LOGGED = True
                return attended.squeeze(0).reshape(seq, heads * HEAD_DIM)
            except Exception as exc:
                # Flash is optional. If an actual production shape exposes a
                # kernel/runtime issue that the startup test did not, disable
                # it for this worker and fall back to ComfyUI dense attention.
                _TURING_FLASH_MODULE = None
                log.warning("[H3 TP2 ATTENTION] FlashAttention failed; falling back to ComfyUI dense attention: %s", exc)
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()

        q_box = AttentionTensorContainer(q.transpose(1, 2))
        k_box = AttentionTensorContainer(k.transpose(1, 2))
        v_box = AttentionTensorContainer(v.transpose(1, 2))
        preferred = getattr(block.attn, "comfy_attention", None)
        kwargs = {"preferred_attention": preferred} if preferred is not None else {}
        result = optimized_attention(
            q_box, k_box, v_box, heads, mask=None, skip_reshape=True,
            transformer_options=transformer_options, **kwargs,
        )
        # Match ComfyUI's H3 attention container contract used by the
        # reference TP implementation: optimized_attention returns the
        # sequence-major flattened hidden rows after squeeze(0).
        return result.squeeze(0)

    def _mlp(self, x, shard, shift, scale, segments, lora):
        hidden = h3._mod_scale_shift(
            comfy.rmsnorm.rms_norm(x, shard["norm2"], self.mlp_norm_eps), shift, scale, segments
        ).to(torch.float16)
        activated = _int8_linear(hidden, shard["fc1"])
        if "mlp.fc1" in lora:
            activated = activated + _lora_linear(hidden, lora["mlp.fc1"])
        activated[..., activated.shape[-1] // 2:].mul_(1.0 / SCALE)
        out = _int8_linear(activated, shard["fc2"], activation="swiglu")
        if "mlp.fc2" in lora:
            gate, up = activated.chunk(2, dim=-1)
            out = out + _lora_linear(torch.nn.functional.silu(gate).mul_(up), lora["mlp.fc2"])
        return out

    def _mods(self, index, t_emb):
        mods0 = self.blocks[index].adaln_proj(t_emb)
        with torch.cuda.device(DEVICES[1]):
            mods1 = [item.to(DEVICES[1], non_blocking=True) for item in mods0]
        return mods0, mods1

    def _step_state(self, x0, args, *, rope_dtype=torch.float16):
        options = args["transformer_options"]
        state = options.get("_h3_tp2_state")
        if state is not None and state.get("x0") is x0:
            if state["rope0"] is not None and state["rope0"].dtype != rope_dtype:
                state["rope0"] = state["rope0"].to(rope_dtype)
                with torch.cuda.device(DEVICES[1]):
                    state["rope1"] = state["rope0"].to(DEVICES[1])
            return state
        rope = args["rope_freqs"]
        rope0 = None if rope is None else rope.to(rope_dtype)
        with torch.cuda.device(DEVICES[1]):
            state = {
                "x0": x0,
                "x1": x0.float().to(DEVICES[1]),
                "rope0": rope0,
                "rope1": None if rope0 is None else rope0.to(DEVICES[1]),
                "segments1": [
                    (a, b, row.to(DEVICES[1]) if torch.is_tensor(row) else row)
                    for a, b, row in args["mod_segments"]
                ],
            }
        options["_h3_tp2_state"] = state
        return state

    def begin_forward(self, transformer_options):
        self.forward_index += 1
        self.progress_bar = None
        self.step_index, self.step_count = 0, 1
        schedule = transformer_options.get("sample_sigmas")
        current = transformer_options.get("sigmas")
        if schedule is not None and current is not None and len(schedule) > 1:
            # Read once per forward: a host read inside the block loop would stall both GPUs.
            self.step_count = len(schedule) - 1
            self.step_index = int((schedule[:-1] - current.flatten()[0].to(schedule.device)).abs().argmin())
        try:
            from comfy_execution.utils import get_executing_context
            context = get_executing_context()
            self.progress_node_id = getattr(context, "node_id", None)
        except Exception:
            self.progress_node_id = None
        self.checked = os.environ.get("MMH3_TP_CHECK", "0") != "1"

    def _update_block_progress(self, index):
        # The sampler reports step/steps on this node; block progress uses the same scale so the bar never jumps back.
        block_count = len(self.blocks)
        total = self.step_count * block_count
        try:
            from comfy.utils import ProgressBar
            if self.progress_bar is None:
                self.progress_bar = ProgressBar(total, node_id=self.progress_node_id)
            self.progress_bar.update_absolute(self.step_index * block_count + index + 1, total=total)
        except Exception:
            # Progress is advisory; never let UI reporting interrupt inference.
            pass
        if index in (0, 9, 19, 29, 39, 49):
            log.info(
                "[H3 TP2 PROGRESS] step=%d/%d block=%d/%d",
                self.step_index + 1, self.step_count, index + 1, block_count,
            )

    def block(self, index, args, original_block):
        if self.shards is None:
            with comfy.model_prefetch.pause_malloc_graph(sync=True):
                self.shards = _load_shards(self.path, len(self.blocks))
        started = time.perf_counter()
        block = self.blocks[index]
        consumer_api = _streamed_h3_consumer_api(args["transformer_options"])
        qkv_output_dtype = torch.bfloat16 if consumer_api is not None else torch.float16
        x0 = args["img"].float()
        state = self._step_state(args["img"], args, rope_dtype=qkv_output_dtype)
        xs = (x0, state["x1"])
        shards = (self.shards[0][index], self.shards[1][index])
        segments = (args["mod_segments"], state["segments1"])
        rope = (state["rope0"], state["rope1"])
        lora = self._block_lora(index)
        prefetched = state.pop("prefetched_qkv", None)
        if prefetched is not None and prefetched[0] == index:
            _, mods0, mods1, qkv = prefetched
        else:
            mods0, mods1 = self._mods(index, args["t_emb"])
            qkv = None
        mods = (mods0, mods1)
        reference_output = None
        if not self.checked:
            # One-time parity diagnostic only; it intentionally executes the
            # stock block once and must remain opt-in because it doubles block 0.
            reference_output = original_block({**args, "img": args["img"].clone()})["img"].float()
        with torch.profiler.record_function("H3TP2/QKV_projection"):
            if qkv is None:
                qkv = _per_rank(lambda rank: self._qkv(
                    xs[rank], shards[rank], mods[rank][0], mods[rank][1],
                    segments[rank], lora[rank], out_dtype=qkv_output_dtype,
                ))
        with torch.profiler.record_function("H3TP2/dense_attention"):
            attn = _per_rank(lambda rank: self._attention(
                qkv[rank],
                block,
                shards[rank],
                rope[rank],
                args["transformer_options"],
                layer_index=index,
                rank=rank,
                consumer_api=consumer_api,
            ))
        qkv = None  # free the projection buffer before the next allocation

        token_count = x0.shape[0]
        shape = (token_count, x0.shape[1])
        rows_per_chunk = -(-token_count // CHUNKS)
        chunks = [(start, min(start + rows_per_chunk, token_count)) for start in range(0, token_count, rows_per_chunk)]
        self.exchange.begin("attn", shape, dtype=qkv_output_dtype)
        partial_attn, sent_attn = [], []
        with torch.profiler.record_function("H3TP2/attention_output_partial_sums"):
            for start, end in chunks:
                def project(rank):
                    value = attn[rank][start:end] * (1.0 / SCALE)
                    output = _int8_linear(value, shards[rank]["out"])
                    if "attn.out_proj" in lora[rank]:
                        lora_pair = lora[rank]["attn.out_proj"]
                        lora_input = value.to(lora_pair[0].dtype)
                        output = output + _lora_linear(lora_input, lora_pair).to(output.dtype)
                    return output
                partial_attn.append(_per_rank(project))
                sent_attn.append(self.exchange.send("attn", shape, (start, end), partial_attn[-1]))
        attn = None

        self.exchange.begin("mlp", shape)
        partial_mlp, sent_mlp = [], []
        chunk_segments = [[_chunk_segments(segments[rank], start, end) for rank in range(2)] for start, end in chunks]
        with torch.profiler.record_function("H3TP2/attention_output_projection_and_exchange"):
            for chunk_index, (start, end) in enumerate(chunks):
                received = self.exchange.recv(
                    "attn", shape, (start, end), sent_attn[chunk_index], dtype=qkv_output_dtype
                )
                def attn_then_mlp(rank):
                    x = xs[rank][start:end]
                    h3._mod_gate(x, mods[rank][2], (partial_attn[chunk_index][rank] + received[rank]).float() * SCALE, chunk_segments[chunk_index][rank])
                    partial_attn[chunk_index][rank] = None
                    return self._mlp(x, shards[rank], mods[rank][3], mods[rank][4], chunk_segments[chunk_index][rank], lora[rank])
                partial_mlp.append(_per_rank(attn_then_mlp))
                sent_mlp.append(self.exchange.send("mlp", shape, (start, end), partial_mlp[-1]))

        next_index = index + 1 if QKV_PREFETCH and index + 1 < len(self.blocks) else None
        next_mods = next_shards = next_lora = next_qkv = None
        if next_index is not None and token_count < min(
            self.prefetch_oom_tokens, int(os.environ.get("MMH3_TP_PREFETCH_MAX_TOKENS", "100000"))
        ):
            next_mods = self._mods(next_index, args["t_emb"])
            next_shards = (self.shards[0][next_index], self.shards[1][next_index])
            next_lora = self._block_lora(next_index)
            try:
                next_qkv = _per_rank(lambda rank: torch.empty(
                    (token_count, 3 * next_shards[rank]["inner"]),
                    dtype=qkv_output_dtype, device=DEVICES[rank],
                ))
            except torch.OutOfMemoryError:
                self.prefetch_oom_tokens = token_count
                log.warning("[H3 TP2] QKV prefetch disabled after OOM at %d tokens", token_count)
                next_index = None
                next_qkv = None

        with torch.profiler.record_function("H3TP2/MLP_projection_and_residual_merge"):
            for chunk_index, (start, end) in enumerate(chunks):
                received = self.exchange.recv("mlp", shape, (start, end), sent_mlp[chunk_index])
                def merge_mlp(rank):
                    x = xs[rank][start:end]
                    h3._mod_gate(x, mods[rank][5], (partial_mlp[chunk_index][rank] + received[rank]).float() * SCALE, chunk_segments[chunk_index][rank])
                    partial_mlp[chunk_index][rank] = None
                    if next_index is not None:
                        next_qkv[rank][start:end] = self._qkv(
                            x, next_shards[rank], next_mods[rank][0], next_mods[rank][1],
                            _chunk_segments(segments[rank], start, end), next_lora[rank],
                            out_dtype=qkv_output_dtype,
                        )
                _per_rank(merge_mlp)
        if next_index is not None:
            state["prefetched_qkv"] = (next_index, next_mods[0], next_mods[1], next_qkv)

        # Keep GPU0 as the canonical residual output; GPU1 retains its matching
        # replica for the next transformer block.
        if reference_output is not None:
            self.checked = True
            rel_error = float((x0 - reference_output).norm() / reference_output.norm().clamp_min(1e-12))
            replica_error = float((x0 - xs[1].to(x0.device)).abs().max())
            log.info(
                "[H3 TP2 CHECK] block=%d relative_error=%.3e replica_max_error=%.3e",
                index, rel_error, replica_error,
            )
        state["x0"] = x0
        state["x1"] = xs[1]
        self._update_block_progress(index)
        log.debug("[H3 TP2 PROFILE] forward=%d block=%d wall=%.3fs tokens=%d", self.forward_index, index, time.perf_counter() - started, token_count)
        return {"img": x0}

    def release(self, *, drop_shards: bool = False):
        self.exchange.clear()
        if drop_shards:
            self.shards = None
            _SHARD_CACHE.pop(self.path, None)
            # LoRA tensors are allocated separately from the DiT shards.
            # Release both the tensors and their identity so the next shot
            # reloads the adapter after the checkpoint shards are reloaded.
            self.lora = None
            self.lora_signature = None
        for dev in DEVICES:
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()


def _profiled(executor, *args, **kwargs):
    PROFILE_FLAG.unlink(missing_ok=True)
    for dev in DEVICES:
        torch.cuda.synchronize(dev)
    started = time.perf_counter()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profiler:
        result = executor(*args, **kwargs)
        for dev in DEVICES:
            torch.cuda.synchronize(dev)
    wall = time.perf_counter() - started
    busy = defaultdict(float)
    for event in profiler.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            busy[event.device_index] += event.self_device_time_total / 1e6
    report = [
        f"one TP2 model forward: wall={wall:.2f}s; "
        + ", ".join(f"cuda:{dev} kernel_busy={seconds:.2f}s" for dev, seconds in sorted(busy.items())),
        profiler.key_averages().table(sort_by="self_device_time_total", row_limit=40),
    ]
    Path("tp_profile.txt").write_text("\n".join(report), encoding="utf-8")
    log.info("[H3 TP2 PROFILE] wrote tp_profile.txt: %s", report[0])
    return result


def _diffusion_wrapper(tp, executor, *args, **kwargs):
    options = kwargs.get("transformer_options")
    if options is None and len(args) > 3:
        options = args[3]
    if isinstance(options, dict):
        options["prefetch_dynamic_vbars"] = False
    tp.begin_forward(options if isinstance(options, dict) else {})
    if PROFILE_FLAG.exists():
        return _profiled(executor, *args, **kwargs)
    return executor(*args, **kwargs)


def _evict_shards_for(memory_required, device):
    """Drop resident shards only when ComfyUI cannot otherwise free what it was asked for."""
    if os.environ.get("MMH3_TP_KEEP_SHARDS", "0") == "1":
        return
    if device is None or torch.device(device).type != "cuda":
        return
    resident = [tp for tp in _INSTANCES.values() if tp.shards is not None]
    if not resident or any(tp.sampling for tp in _INSTANCES.values()):
        return
    if comfy.model_management.get_free_memory(device) >= memory_required:
        return
    for tp in resident:
        log.info("[H3 TP2] releasing DiT shards to free %s; the next shot reloads them", device)
        tp.release(drop_shards=True)


def _install_shard_eviction():
    """ComfyUI cannot see the shards, so hook its free request (also used by /free and unload_all_models)."""
    original = comfy.model_management.free_memory
    if getattr(original, "_h3_tp2_eviction", False):
        return

    def free_memory(memory_required, device, *args, **kwargs):
        result = original(memory_required, device, *args, **kwargs)
        for_dynamic = kwargs.get("for_dynamic", args[1] if len(args) > 1 else False)
        if not for_dynamic:
            _evict_shards_for(memory_required, device)
        return result

    free_memory._h3_tp2_eviction = True
    comfy.model_management.free_memory = free_memory


def _outer_sample_wrapper(tp, executor, *args, **kwargs):
    # TP shards are intentionally outside ComfyUI's block-prefetch manager.
    # Free other model allocations on both cards before allocating the shards.
    tp.sampling = True
    try:
        release_vae_helpers(part="encoder")
    except Exception as exc:
        log.warning("[H3 TP2] could not release temporary VAE encoder helper: %s", exc)
    try:
        for dev in DEVICES:
            comfy.model_management.free_memory(1e30, dev)
        model = getattr(executor, "class_obj", None)
        patcher = getattr(model, "model_patcher", None)
        tp.set_lora(getattr(patcher, "patches", {}) or {})
        tp.forward_index = 0
        return executor(*args, **kwargs)
    finally:
        tp.sampling = False
        tp.release(drop_shards=False)


class UNETLoaderH3TensorParallel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": (folder_paths.get_filename_list("diffusion_models"),)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "model/loaders"
    DESCRIPTION = "Megatron-style MiniMax H3 TP2 loader for two Tesla T4 GPUs. Requires INT8 ConvRot checkpoint."

    def load(self, unet_name):
        if torch.cuda.device_count() != 2:
            raise RuntimeError(f"H3 TP2 requires exactly two visible CUDA GPUs; found {torch.cuda.device_count()}.")
        if any(torch.cuda.get_device_capability(i) != (7, 5) for i in range(2)):
            raise RuntimeError("This TP2 build is tuned for two Tesla T4 (SM75) GPUs.")
        checkpoint_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(checkpoint_path)
        diffusion_model = model.model.diffusion_model
        if not isinstance(diffusion_model, h3.MiniMaxH3Model):
            raise TypeError(f"TP2 expected MiniMaxH3Model, got {type(diffusion_model).__name__}.")
        if len(diffusion_model.blocks) != 50:
            raise RuntimeError(f"TP2 expects 50 H3 DiT blocks; found {len(diffusion_model.blocks)}.")
        comfy.cli_args.args.disable_comfy_compiler = True
        _install_shard_eviction()
        instance = _INSTANCES.get(str(Path(checkpoint_path).resolve()))
        if instance is None:
            instance = _INSTANCES[str(Path(checkpoint_path).resolve())] = H3TensorParallel(checkpoint_path, diffusion_model)
        else:
            instance.blocks = diffusion_model.blocks
        # TP2's patches_replace callback owns each main DiT block invocation.
        # The downstream H3MemoryOptimization node may still configure the
        # dense optimized_attention override and chunk FinalLayer; its object
        # patches to block.forward / attn.forward do not supersede this callback.
        for block_index in range(len(diffusion_model.blocks)):
            model.set_model_patch_replace(
                lambda args, extra, i=block_index: instance.block(i, args, extra["original_block"]),
                "dit", "double_block", block_index,
            )
        model.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "h3_tp2_no_block_prefetch",
            lambda executor, *a, **kw: _diffusion_wrapper(instance, executor, *a, **kw),
        )
        model.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            "h3_tp2_outer_sample",
            lambda executor, *a, **kw: _outer_sample_wrapper(instance, executor, *a, **kw),
        )
        log.info("[H3 TP2] loader installed: checkpoint=%s, GPUs=cuda:0+cuda:1", Path(checkpoint_path).name)
        return (model,)


NODE_CLASS_MAPPINGS = {"UNETLoaderH3TensorParallel": UNETLoaderH3TensorParallel}
NODE_DISPLAY_NAME_MAPPINGS = {"UNETLoaderH3TensorParallel": "UNET Loader H3 Tensor Parallel (2×T4)"}


# ---------------------------------------------------------------------------
# Dual-GPU temporal VAE support
# ---------------------------------------------------------------------------
log_vae = logging.getLogger("H3TP2VAE")
_ORIGINAL_DECODE_TEMPORAL = h3_vae.MiniMaxH3VideoVAE.decode_temporal
_ORIGINAL_ENCODE_TEMPORAL = h3_vae.MiniMaxH3VideoVAE.encode_temporal
_HELPERS = {}
_TP2_VAE_INSTALLED = False
_ORIGINAL_LOADER = None


def _device_pair(main_device):
    main = torch.device(main_device)
    if main.type == "cuda" and main.index == 1:
        return main, torch.device("cuda:0")
    return main, torch.device("cuda:1")


def _clips_for_decode(vae, latent):
    pad_tokens, count = vae._decode_temporal_chunks(latent.shape[2])
    if pad_tokens > 0:
        latent = torch.cat(
            [latent, latent[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2
        )
    step = vae.tokens_chunk_size
    span = step + vae.token_overlap
    return [latent[:, :, i * step:i * step + span] for i in range(count)]


def _decode_helper_clip(helper, clip, home_device, output, errors):
    try:
        device = torch.device(helper.device)
        with torch.inference_mode(), torch.cuda.device(device):
            value = helper.first_stage_model._adaptive_decode(clip.to(device))
            output.append(value.to(home_device))
            torch.cuda.synchronize(device)
    except BaseException as exc:  # propagate to the Comfy execution thread
        errors.append(exc)


def _dual_decode_temporal(self, latent, output_buffer=None):
    if torch.cuda.device_count() != 2 or latent.ndim != 5 or latent.shape[2] <= 1:
        return _ORIGINAL_DECODE_TEMPORAL(self, latent, output_buffer)
    clips = _clips_for_decode(self, latent)
    if len(clips) < 2:
        return _ORIGINAL_DECODE_TEMPORAL(self, latent, output_buffer)
    # Always resolve/load through the cache: the encoder helper may have been
    # released before TP2 to make room for the DiT shards.
    helper = _ensure_helpers(self, "decoder")
    if helper is None:
        return _ORIGINAL_DECODE_TEMPORAL(self, latent, output_buffer)
    ready = {}
    cursor = [0]
    own_decode = self._adaptive_decode

    def decode_clip(clip):
        index = cursor[0]
        cursor[0] += 1
        if index not in ready:
            output, errors = [], []
            worker = None
            if index + 1 < len(clips):
                worker = threading.Thread(
                    target=_decode_helper_clip,
                    args=(helper, clips[index + 1], clip.device, output, errors),
                    name="h3-tp2-vae-decode",
                    daemon=True,
                )
                worker.start()
            ready[index] = own_decode(clip)
            if worker is not None:
                worker.join()
                if errors:
                    raise errors[0]
                ready[index + 1] = output[0]
        return ready.pop(index)

    self._adaptive_decode = decode_clip
    try:
        return _ORIGINAL_DECODE_TEMPORAL(self, latent, output_buffer)
    finally:
        del self._adaptive_decode


def _encode_helper_clip(model, clip, device):
    clip = clip.to(device)
    if clip.shape[2] < model.clip_length:
        clip = torch.cat(
            [clip, clip[:, :, -1:].repeat(1, 1, model.clip_length - clip.shape[2], 1, 1)], dim=2
        )
    return model._adaptive_encode(model._normalize_pixels(clip))


def _dual_encode_temporal(self, pixels, device):
    if torch.cuda.device_count() != 2 or pixels.shape[2] <= self.clip_length:
        return _ORIGINAL_ENCODE_TEMPORAL(self, pixels, device)
    clips = [
        pixels[:, :, i * self.clip_length:(i + 1) * self.clip_length]
        for i in range(math.ceil(pixels.shape[2] / self.clip_length))
    ]
    if len(clips) < 2:
        return _ORIGINAL_ENCODE_TEMPORAL(self, pixels, device)
    helper = _ensure_helpers(self, "encoder")
    if helper is None:
        return _ORIGINAL_ENCODE_TEMPORAL(self, pixels, device)
    outputs, errors = {}, []

    def encode_odd_clips():
        try:
            device_helper = torch.device(helper.device)
            with torch.inference_mode(), torch.cuda.device(device_helper):
                for index in range(1, len(clips), 2):
                    outputs[index] = _encode_helper_clip(
                        helper.first_stage_model, clips[index], device_helper
                    ).to(device)
                torch.cuda.synchronize(device_helper)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(
        target=encode_odd_clips, name="h3-tp2-vae-encode", daemon=True
    )
    worker.start()
    for index in range(0, len(clips), 2):
        outputs[index] = _encode_helper_clip(self, clips[index], device).to(device)
    worker.join()
    if errors:
        raise errors[0]
    latent = torch.cat([outputs[i] for i in range(len(clips))], dim=2)
    if self.token_drop > 0:
        latent = latent[:, :, :-self.token_drop]
    return latent


def _helper(vae_name: str, device: torch.device, part: str):
    key = (str(vae_name), str(device), part)
    if key in _HELPERS:
        return _HELPERS[key]
    vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
    state_dict, metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
    dynamic_patcher = comfy.model_patcher.CoreModelPatcher
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcher
    try:
        helper = comfy.sd.VAE(
            sd=state_dict, device=torch.device(device), metadata=metadata
        )
    finally:
        comfy.model_patcher.CoreModelPatcher = dynamic_patcher
    first_stage = helper.first_stage_model
    if not isinstance(first_stage, h3_vae.MiniMaxH3VideoVAE):
        raise RuntimeError("Dual-GPU H3 VAE helper loaded a non-H3 video VAE.")
    # Keep only the side executed by this helper GPU.
    if part == "decoder":
        first_stage.encoder = None
        first_stage.quant_conv = None
    elif part == "encoder":
        first_stage.decoder = None
        first_stage.post_quant_conv = None
    else:
        raise ValueError(f"Unsupported H3 VAE helper part: {part}")
    helper.patcher.size = 0
    _HELPERS[key] = helper
    log_vae.info("[H3 TP2 VAE] cached %s helper on %s", part, device)
    return helper


def _attach_helper(vae):
    if torch.cuda.device_count() != 2:
        return
    first_stage = getattr(vae, "first_stage_model", None)
    if not isinstance(first_stage, h3_vae.MiniMaxH3VideoVAE):
        return
    name = str(getattr(vae, "_h3_tp2_vae_name", "") or "").strip()
    if not name:
        return
    main_device = torch.device(getattr(vae, "device", "cuda:0"))
    _, helper_device = _device_pair(main_device)
    first_stage._h3_tp2_vae_name = name
    first_stage._h3_tp2_helper_device = helper_device


def _ensure_helpers(first_stage, part):
    name = str(getattr(first_stage, "_h3_tp2_vae_name", "") or "").strip()
    helper_device = getattr(first_stage, "_h3_tp2_helper_device", None)
    if not name or helper_device is None:
        return None
    helper = _helper(name, torch.device(helper_device), part)
    comfy.model_management.load_models_gpu([helper.patcher], force_full_load=True)
    return helper


def _patch_vae_loader():
    global _ORIGINAL_LOADER
    if _ORIGINAL_LOADER is not None:
        return
    original = nodes.VAELoader.load_vae

    def load_vae_with_tp2(self, vae_name):
        result = original(self, vae_name)
        if result and isinstance(result[0], comfy.sd.VAE):
            vae = result[0]
            if torch.cuda.device_count() == 2:
                vae._h3_tp2_vae_name = str(vae_name)
                _attach_helper(vae)
        return result

    nodes.VAELoader.load_vae = load_vae_with_tp2
    _ORIGINAL_LOADER = original


def install_dual_vae():
    global _TP2_VAE_INSTALLED
    if _TP2_VAE_INSTALLED:
        return True
    if torch.cuda.device_count() != 2:
        log_vae.warning("[H3 TP2 VAE] dual-VAE optimization inactive: exactly two GPUs are required")
        return False
    h3_vae.MiniMaxH3VideoVAE.encode_temporal = _dual_encode_temporal
    h3_vae.MiniMaxH3VideoVAE.decode_temporal = _dual_decode_temporal
    _patch_vae_loader()
    _TP2_VAE_INSTALLED = True
    log_vae.info("[H3 TP2 VAE] dual-GPU temporal encode/decode installed")
    return True


def release_vae_helpers(*, part=None):
    """Release helper model allocations before TP2 or another GPU-heavy stage."""
    released_devices = set()
    for key, helper in list(_HELPERS.items()):
        if part is None or key[2] == part:
            device = torch.device(helper.device)
            released_devices.add(device)
            _HELPERS.pop(key, None)
    for device in released_devices:
        try:
            comfy.model_management.free_memory(1e30, device)
        except Exception as exc:
            log_vae.warning("[H3 TP2 VAE] helper free request failed on %s: %s", device, exc)
        with torch.cuda.device(device):
            torch.cuda.empty_cache()



# ---------------------------------------------------------------------------
# Tesla T4 precision adaptations
# ---------------------------------------------------------------------------
log_precision = logging.getLogger("H3TP2Precision")
_TP2_PRECISION_INSTALLED = False


def install_t4_mixed_precision() -> bool:
    global _TP2_PRECISION_INSTALLED
    if _TP2_PRECISION_INSTALLED:
        return True
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        return False
    if any(torch.cuda.get_device_capability(i) != (7, 5) for i in range(2)):
        return False

    import comfy.conds
    import comfy.model_base
    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops
    import comfy.supported_models
    import comfy.ldm.minimax.model as h3
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    model_base = comfy.model_base.MiniMaxH3
    original_extra_conds = model_base.extra_conds
    original_model_forward = h3.MiniMaxH3Model.forward

    def extra_conds_fp32_text(self, **kwargs):
        cross_attn = kwargs.get("cross_attn")
        # Let the current ComfyUI version assemble all H3 reference, layout,
        # latent-shape, seed and mask payloads exactly as before. Text features
        # are then preprocessed in FP32, as required by the T4 reference path.
        out = original_extra_conds(self, **{**kwargs, "cross_attn": None})
        if cross_attn is not None:
            out["c_crossattn"] = comfy.conds.CONDRegular(
                self.diffusion_model.preprocess_text_embeds(
                    cross_attn.to(device=kwargs["device"], dtype=torch.float32)
                )
            )
        return out

    def model_forward_fp32_text(self, x, timestep, context, *args, **kwargs):
        return original_model_forward(self, x, timestep, context.float(), *args, **kwargs)

    def attention_forward_fp16(self, x, rope_freqs=None, transformer_options=None):
        if transformer_options is None:
            transformer_options = {}
        seq = x.shape[0]
        inner = self.heads * self.head_dim
        q, k, v = self.qkv_proj(x).split(inner, dim=-1)
        v = v.view(seq, self.heads, self.head_dim)
        if rope_freqs is not None:
            q = q.view(1, seq, self.heads, self.head_dim)
            k = k.view(1, seq, self.heads, self.head_dim)
            qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
            comfy.quant_ops.ck.rms_rope_split_half_(
                q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps,
                rot_dim=rope_freqs.shape[-3] * 2,
            )
            q, k = q[0], k[0]
        else:
            q = self.q_norm(q.view(seq, self.heads, self.head_dim))
            k = self.k_norm(k.view(seq, self.heads, self.head_dim))
        q = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        k = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        v = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        attended = optimized_attention(
            q, k, v, self.heads, mask=None, skip_reshape=True,
            transformer_options=transformer_options,
        )
        return self.out_proj(attended.squeeze(0) * (1.0 / SCALE)).float() * SCALE

    def mlp_forward_fp16(self, x):
        activated = self.fc1(x)
        activated[..., activated.shape[-1] // 2:].mul_(1.0 / SCALE)
        return comfy.ops.linear_input_act(self.fc2, activated, "swiglu").float() * SCALE

    def dit_block_forward_fp16(self, x, t_emb, mod_segments, rope_freqs,
                               transformer_options=None, attention=None):
        if transformer_options is None:
            transformer_options = {}
        attention = self.attn if attention is None else attention
        x = x.float()
        rope = rope_freqs.to(torch.float16) if rope_freqs is not None else None
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = h3._mod_scale_shift(
            self.norm1(x), shift_msa, scale_msa, mod_segments
        ).to(torch.float16)
        x = h3._mod_gate(
            x, gate_msa,
            attention(h, rope_freqs=rope, transformer_options=transformer_options),
            mod_segments,
        )
        h = h3._mod_scale_shift(
            self.norm2(x), shift_mlp, scale_mlp, mod_segments
        ).to(torch.float16)
        return h3._mod_gate(x, gate_mlp, self.mlp(h), mod_segments)

    comfy.supported_models.MiniMaxH3.supported_inference_dtypes = [
        torch.bfloat16, torch.float16, torch.float32
    ]
    model_base.extra_conds = extra_conds_fp32_text
    h3.MiniMaxH3Model.forward = model_forward_fp32_text
    h3.Attention.forward = attention_forward_fp16
    h3.MLP.forward = mlp_forward_fp16
    h3.DiTBlock.forward = dit_block_forward_fp16
    _TP2_PRECISION_INSTALLED = True
    log_precision.info("[H3 TP2] T4 mixed precision installed: FP32 text/residual, FP16 projections")
    return True



# Install the auxiliary runtime patches when ComfyUI imports this custom node.
# Register the loader and runtime patches directly from this consolidated module.
install_t4_mixed_precision()
install_dual_vae()

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "UNETLoaderH3TensorParallel",
    "install_dual_vae",
    "install_t4_mixed_precision",
    "release_vae_helpers",
]
