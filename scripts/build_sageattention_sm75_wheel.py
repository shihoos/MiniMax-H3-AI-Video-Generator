#!/usr/bin/env python3
"""Build the pinned MiniMax H3 SageAttention SM75 wheel once on 2x Tesla T4.

Run in a Kaggle Python 3.12 session with two T4 GPUs:
    python scripts/build_sageattention_sm75_wheel.py

The output/work directories and production Kaggle mount path are read from
configs/model_paths.yaml. Publish the output directory as the Dataset mounted
at runtime_assets.sageattention_sm75_wheel.path.
Normal project bootstrap only installs this verified wheel; it never compiles SageAttention.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version as installed_version
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_FILE = ROOT / "configs" / "runtime_versions.yaml"
MODEL_PATHS_FILE = ROOT / "configs" / "model_paths.yaml"

# SHA-256 of NVIDIA's pinned cuda-keyring_1.1-1_all.deb per Ubuntu release.
CUDA_KEYRING_SHA256 = {
    "ubuntu2004": "cf5ca9853118b9fb2b78dd2708786e1eb5ab14e39d8738539281429428eb4efe",
    "ubuntu2204": "d93190d50b98ad4699ff40f4f7af50f16a76dac3bb8da1eaaf366d47898ff8df",
    "ubuntu2404": "d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba",
}


def run(*args: object, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    command = [str(value) for value in args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd) if cwd else None, env=env, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_torch(runtime: dict) -> None:
    """Install Torch only when its exact locked distributions are absent or mismatched."""
    cfg = dict(runtime.get("pytorch", {}) or {})
    version = str(cfg.get("version", "")).strip()
    cuda = str(cfg.get("cuda", "")).strip().lower()
    index = str(cfg.get("index", "")).strip()
    torchvision = str(cfg.get("torchvision_version", "")).strip()
    torchaudio = str(cfg.get("torchaudio_version", "")).strip()
    if not (version and cuda.startswith("cu") and len(cuda) == 5 and cuda[2:].isdigit() and index and torchvision and torchaudio):
        raise RuntimeError("runtime_versions.yaml pytorch lock is incomplete or malformed.")
    expected = {
        "torch": f"{version}+{cuda}",
        "torchvision": torchvision,
        "torchaudio": torchaudio,
    }
    observed = {}
    for package in expected:
        try:
            observed[package] = installed_version(package)
        except PackageNotFoundError:
            observed[package] = ""
    if observed != expected:
        if "torch" in sys.modules:
            raise RuntimeError(
                "The wheel builder process already imported a different Torch runtime. "
                "Run this builder as a standalone `python scripts/build_sageattention_sm75_wheel.py` process."
            )
        run(
            sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
            "--disable-pip-version-check", "--upgrade", "--index-url", index,
            f"torch=={version}", f"torchvision=={torchvision}", f"torchaudio=={torchaudio}",
        )
        observed = {package: installed_version(package) for package in expected}
    if observed != expected:
        raise RuntimeError(f"Locked Torch packages did not install correctly: expected={expected}, observed={observed}")

    # Import only after the package files are settled; pip cannot replace an already-loaded Torch module.
    import torch
    expected_cuda = f"{cuda[2:4]}.{cuda[4:]}"
    if torch.__version__ != expected["torch"] or torch.version.cuda != expected_cuda:
        raise RuntimeError(
            f"Expected Torch={expected['torch']} CUDA={expected_cuda}, "
            f"observed Torch={torch.__version__} CUDA={torch.version.cuda}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("The wheel builder requires exactly two visible CUDA GPUs.")
    capabilities = [torch.cuda.get_device_capability(i) for i in range(2)]
    if capabilities != [(7, 5), (7, 5)]:
        raise RuntimeError(f"Both GPUs must be Tesla T4/SM75; observed {capabilities!r}.")
    print(f"[BUILDER] Torch={torch.__version__} CUDA={torch.version.cuda} GPUs={capabilities}", flush=True)


def ensure_nvcc(runtime: dict) -> Path:
    cuda_cfg = dict(runtime.get("cuda_runtime", {}) or {})
    version = str(cuda_cfg.get("runtime_version", "")).strip()
    parts = version.split(".")
    if len(parts) < 2 or not all(part.isdigit() for part in parts[:2]):
        raise RuntimeError("runtime_versions.yaml cuda_runtime.runtime_version must be a version such as 13.2.86")
    major_minor = f"{parts[0]}.{parts[1]}"
    root = Path(f"/usr/local/cuda-{major_minor}")
    nvcc = root / "bin" / "nvcc"
    if nvcc.is_file():
        result = subprocess.run([str(nvcc), "--version"], text=True, capture_output=True, check=False)
        if result.returncode == 0 and f"release {major_minor}" in result.stdout:
            return root

    if not shutil.which("apt-get"):
        raise RuntimeError("nvcc is missing and apt-get is unavailable. Run this builder in Kaggle Ubuntu.")
    release = {}
    for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        release[key] = value.strip().strip('"')
    if platform.machine() != "x86_64" or release.get("ID") != "ubuntu":
        raise RuntimeError("CUDA toolkit installation requires Ubuntu x86_64.")
    distro = "ubuntu" + release.get("VERSION_ID", "").replace(".", "")
    sudo = [] if os.geteuid() == 0 else (["sudo", "-n"] if shutil.which("sudo") else [])
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    sources = list(Path("/etc/apt/sources.list.d").glob("cuda-*.list"))
    if not sources:
        keyring_url = f"https://developer.download.nvidia.com/compute/cuda/repos/{distro}/x86_64/cuda-keyring_1.1-1_all.deb"
        expected_keyring_hash = CUDA_KEYRING_SHA256.get(distro)
        if not expected_keyring_hash:
            raise RuntimeError(
                f"Unsupported Ubuntu release for verified cuda-keyring download: {distro!r}"
            )
        with tempfile.TemporaryDirectory(prefix="h3-cuda-keyring-") as tmp:
            keyring = Path(tmp) / "cuda-keyring.deb"
            with urllib.request.urlopen(keyring_url, timeout=60) as response:
                keyring.write_bytes(response.read())
            actual_keyring_hash = sha256(keyring)
            if actual_keyring_hash != expected_keyring_hash:
                raise RuntimeError(
                    "cuda-keyring download checksum mismatch: "
                    f"expected={expected_keyring_hash}, actual={actual_keyring_hash}"
                )
            run(*sudo, "dpkg", "-i", keyring, env=env)
        sources = list(Path("/etc/apt/sources.list.d").glob("cuda-*.list"))
    update = [*sudo, "apt-get", "update", "-qq"]
    if len(sources) == 1:
        update += ["-o", f"Dir::Etc::sourcelist={sources[0]}", "-o", "Dir::Etc::sourceparts=-", "-o", "APT::Get::List-Cleanup=0"]
    run(*update, env=env)
    mm = major_minor.replace(".", "-")
    packages = [f"cuda-nvcc-{mm}", f"cuda-cudart-dev-{mm}", f"libcublas-dev-{mm}", f"libcusparse-dev-{mm}", f"libcusolver-dev-{mm}"]
    run(*sudo, "apt-get", "install", "-y", "-qq", "--no-install-recommends", *packages, env=env)
    subprocess.run([*sudo, "apt-get", "clean"], env=env, check=False)
    if not nvcc.is_file():
        raise RuntimeError(f"CUDA compiler installation completed but nvcc is missing: {nvcc}")
    os.environ["CUDA_HOME"] = str(root)
    os.environ["CUDA_PATH"] = str(root)
    os.environ["PATH"] = str(root / "bin") + os.pathsep + os.environ.get("PATH", "")
    return root


def _apply_sage_sm75_source_corrections(source: str) -> str:
    old = r"""            // CRITICAL FIX: Renormalize RO AFTER computing both mq but BEFORE PV MMA
            // This ensures: O_new = exp(m_old - m_new) * O_old + P @ V
            // Each thread writes 2 output rows (2*(lane_id/4) and 2*(lane_id/4)+1).
            // Use __shfl_sync to fetch m_old/m_i from the lane that computed
            // the matching Q row (groupOf=4: src_lane = (row % 8) * 4).
            {
                uint32_t thread_row0 = (lane_id / 4) * 2;
                uint32_t thread_row1 = thread_row0 + 1;

                uint32_t src_lane0 = (thread_row0 % 8) * 4;
                uint32_t src_lane1 = (thread_row1 % 8) * 4;

                float m_old_0 = (thread_row0 < 8) ? __shfl_sync(0xffffffff, m_old[0], src_lane0) : __shfl_sync(0xffffffff, m_old[1], src_lane0);
                float m_i_0   = (thread_row0 < 8) ? __shfl_sync(0xffffffff, m_i[0],   src_lane0) : __shfl_sync(0xffffffff, m_i[1],   src_lane0);
                float m_old_1 = (thread_row1 < 8) ? __shfl_sync(0xffffffff, m_old[0], src_lane1) : __shfl_sync(0xffffffff, m_old[1], src_lane1);
                float m_i_1   = (thread_row1 < 8) ? __shfl_sync(0xffffffff, m_i[0],   src_lane1) : __shfl_sync(0xffffffff, m_i[1],   src_lane1);

                float o_scale_0 = math::ptx_exp2(m_old_0 - m_i_0);
                float o_scale_1 = math::ptx_exp2(m_old_1 - m_i_1);

                #pragma unroll
                for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
                    RO_accum[fk * 4 + 0] *= o_scale_0;
                    RO_accum[fk * 4 + 1] *= o_scale_0;
                    RO_accum[fk * 4 + 2] *= o_scale_1;
                    RO_accum[fk * 4 + 3] *= o_scale_1;
                }
            }

            // --- PV Computation (m16n8k8 FP16 MMA): RO += P × V ---
"""
    new = r"""            // H3-T4-SM75-PV-FRAGMENT-FIX
            // m16n8k8 accumulator layout: c0/c1 -> row=groupID,
            // c2/c3 -> row=groupID+8. m_old[0]/m_i[0] already belong to
            // the top 8 Q rows and m_old[1]/m_i[1] to the bottom 8 rows.
            {
                float o_scale_top = math::ptx_exp2(m_old[0] - m_i[0]);
                float o_scale_bottom = math::ptx_exp2(m_old[1] - m_i[1]);

                #pragma unroll
                for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
                    RO_accum[fk * 4 + 0] *= o_scale_top;
                    RO_accum[fk * 4 + 1] *= o_scale_top;
                    RO_accum[fk * 4 + 2] *= o_scale_bottom;
                    RO_accum[fk * 4 + 3] *= o_scale_bottom;
                }
            }

            // --- PV Computation (m16n8k8 FP16 MMA): RO += P × V ---
"""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"SageAttention SM75 PV renormalization correction: expected exactly one source match, found {count}"
        )
    source = source.replace(old, new, 1)
    print("[SAGE SM75 PATCH] SM75 PV renormalization correction: PASS")

    old = r"""    // --- Final Normalization ---
    // Each thread writes 2 output rows (2*(lane_id/4) and 2*(lane_id/4)+1).
    // Use __shfl_sync to fetch l_i from the lane group that computed
    // the matching Q row. src_lane = (row % 8) * 4 (groupOf=4 layout).
    {
        uint32_t thread_row0 = (lane_id / 4) * 2;
        uint32_t thread_row1 = thread_row0 + 1;

        uint32_t src_lane0 = (thread_row0 % 8) * 4;
        float l_i_0 = (thread_row0 < 8) ? __shfl_sync(0xffffffff, l_i[0], src_lane0) : __shfl_sync(0xffffffff, l_i[1], src_lane0);

        uint32_t src_lane1 = (thread_row1 % 8) * 4;
        float l_i_1 = (thread_row1 < 8) ? __shfl_sync(0xffffffff, l_i[0], src_lane1) : __shfl_sync(0xffffffff, l_i[1], src_lane1);

        float l_rcp_0 = (l_i_0 > 0.0f) ? math::ptx_rcp(l_i_0) : 0.0f;
        float l_rcp_1 = (l_i_1 > 0.0f) ? math::ptx_rcp(l_i_1) : 0.0f;

        #pragma unroll
        for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
            RO_accum[fk * 4 + 0] *= l_rcp_0;
            RO_accum[fk * 4 + 1] *= l_rcp_0;
            RO_accum[fk * 4 + 2] *= l_rcp_1;
            RO_accum[fk * 4 + 3] *= l_rcp_1;
        }
    }

    // --- Output ---
"""
    new = r"""    // --- Final Normalization ---
    // m16n8k8 maps c0/c1 to row=groupID and c2/c3 to row=groupID+8.
    {
        float l_rcp_top = (l_i[0] > 0.0f) ? math::ptx_rcp(l_i[0]) : 0.0f;
        float l_rcp_bottom = (l_i[1] > 0.0f) ? math::ptx_rcp(l_i[1]) : 0.0f;

        #pragma unroll
        for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
            RO_accum[fk * 4 + 0] *= l_rcp_top;
            RO_accum[fk * 4 + 1] *= l_rcp_top;
            RO_accum[fk * 4 + 2] *= l_rcp_bottom;
            RO_accum[fk * 4 + 3] *= l_rcp_bottom;
        }
    }

    // --- Output ---
"""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"SageAttention SM75 final normalization correction: expected exactly one source match, found {count}"
        )
    source = source.replace(old, new, 1)
    print("[SAGE SM75 PATCH] SM75 final normalization correction: PASS")

    old = r"""        // For m16n8k8, each thread covers a 2×2 block of the 16×8 output.
        // Thread i = lane_id: rows = 2*(i/4) and 2*(i/4)+1, cols = 2*(i%4) and 2*(i%4)+1
        uint32_t thread_row0 = (lane_id / 4) * 2;
        uint32_t thread_row1 = thread_row0 + 1;
        uint32_t thread_col0 = (lane_id % 4) * 2;
        uint32_t thread_col1 = thread_col0 + 1;
        uint32_t smem_row_base = o_start_row_warp;
"""
    new = r"""        // H3-T4-SM75-PV-FRAGMENT-FIX: c0/c1 are row=r, c2/c3 are row=r+8.
        uint32_t thread_row0 = lane_id / 4;
        uint32_t thread_row1 = thread_row0 + 8;
        uint32_t thread_col0 = (lane_id % 4) * 2;
        uint32_t thread_col1 = thread_col0 + 1;
        uint32_t smem_row_base = o_start_row_warp;
"""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"SageAttention SM75 staged-output fragment mapping correction: expected exactly one source match, found {count}"
        )
    source = source.replace(old, new, 1)
    print("[SAGE SM75 PATCH] SM75 staged-output fragment mapping correction: PASS")

    old = r"""        // Path B: Direct scattered write using the 2×2 per-thread mapping
        #pragma unroll
        for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
            uint32_t col_base = fk * MMA_SV_N_SM75;
            uint32_t thread_row0 = o_start_row_warp + (lane_id / 4) * 2;
            uint32_t thread_row1 = thread_row0 + 1;
            uint32_t thread_col0 = col_base + (lane_id % 4) * 2;
            uint32_t thread_col1 = thread_col0 + 1;

            // Check bounds and write (only write if global row < qo_len)
            if (thread_row0 < qo_len + o_start_row_warp) {
                uint32_t global_row0 = q_start_row_block + thread_row0;
                if (global_row0 < qo_len) {
                    uint32_t o_offset = batch_id * stride_bz_o + head_id * stride_h_o + global_row0 * stride_seq_o;
                    O[o_offset + thread_col0] = __float2half_rn(RO_accum[fk * 4 + 0]);
                    O[o_offset + thread_col1] = __float2half_rn(RO_accum[fk * 4 + 1]);
                }
            }
            if (thread_row1 < qo_len + o_start_row_warp) {
                uint32_t global_row1 = q_start_row_block + thread_row1;
                if (global_row1 < qo_len) {
                    uint32_t o_offset = batch_id * stride_bz_o + head_id * stride_h_o + global_row1 * stride_seq_o;
                    O[o_offset + thread_col0] = __float2half_rn(RO_accum[fk * 4 + 2]);
                    O[o_offset + thread_col1] = __float2half_rn(RO_accum[fk * 4 + 3]);
                }
            }
        }
    }
"""
    new = r"""        // Path B: Direct scattered write using the SM75 fragment row mapping.
        #pragma unroll
        for(int fk = 0; fk < NUM_N_V_TILES; ++fk) {
            uint32_t col_base = fk * MMA_SV_N_SM75;
            uint32_t thread_row0 = o_start_row_warp + (lane_id / 4);
            uint32_t thread_row1 = thread_row0 + 8;
            uint32_t thread_col0 = col_base + (lane_id % 4) * 2;
            uint32_t thread_col1 = thread_col0 + 1;

            uint32_t global_row0 = q_start_row_block + thread_row0;
            if (global_row0 < qo_len) {
                uint32_t o_offset = batch_id * stride_bz_o + head_id * stride_h_o + global_row0 * stride_seq_o;
                O[o_offset + thread_col0] = __float2half_rn(RO_accum[fk * 4 + 0]);
                O[o_offset + thread_col1] = __float2half_rn(RO_accum[fk * 4 + 1]);
            }

            uint32_t global_row1 = q_start_row_block + thread_row1;
            if (global_row1 < qo_len) {
                uint32_t o_offset = batch_id * stride_bz_o + head_id * stride_h_o + global_row1 * stride_seq_o;
                O[o_offset + thread_col0] = __float2half_rn(RO_accum[fk * 4 + 2]);
                O[o_offset + thread_col1] = __float2half_rn(RO_accum[fk * 4 + 3]);
            }
        }
    }
"""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"SageAttention SM75 direct-output fragment mapping correction: expected exactly one source match, found {count}"
        )
    source = source.replace(old, new, 1)
    print("[SAGE SM75 PATCH] SM75 direct-output fragment mapping correction: PASS")

    legacy = "constexpr int WARP_K_SM75 = 16;"
    fixed = "constexpr int WARP_K_SM75 = 64;"
    patch_marker = (
        "// H3-T4-SM75-KERNEL-FIX: pair each Q warp with the full CTA_K tile "
        "to eliminate cross-K-warp softmax/output races.\n"
    )
    legacy_count = source.count(legacy)
    fixed_count = source.count(fixed)
    marker_count = source.count("H3-T4-SM75-KERNEL-FIX")
    if not (legacy_count == 2 and fixed_count == 0 and marker_count == 0):
        raise RuntimeError(
            "SageAttention SM75 WARP_K source contract changed: expected exactly "
            "two unmodified WARP_K_SM75=16 declarations before applying the fix "
            f"(legacy={legacy_count}, fixed={fixed_count}, markers={marker_count})"
        )
    source = source.replace(legacy, patch_marker + fixed)
    print("[SAGE SM75 PATCH] SM75 WARP_K dual-declaration correction: PASS")

    return source

def _patch_sage_cxx_standard(install_dir: Path) -> None:
    """Build the Sage extension with C++20.

    PyTorch 2.14+ ATen/c10 headers need C++20, but the pinned SageAttention fork hard-codes
    -std=c++17 for both the host compiler and nvcc, which fails inside torch/extension.h
    (cascade of "no match for operator!=" errors). Replace the pinned flag, idempotently.
    """
    setup_py = install_dir / "setup.py"
    source = setup_py.read_text(encoding="utf-8")
    legacy = source.count('"-std=c++17"')
    if legacy:
        if legacy != 2:
            raise RuntimeError(
                f"SageAttention setup.py has {legacy} '-std=c++17' flags; expected exactly the cxx and nvcc lists."
            )
        source = source.replace('"-std=c++17"', '"-std=c++20"')
        setup_py.write_text(source, encoding="utf-8")
    if '"-std=c++17"' in source or source.count('"-std=c++20"') != 2:
        raise RuntimeError("SageAttention setup.py C++20 patch verification failed.")
    print("[SAGE BUILD PATCH] setup.py -std=c++17 -> -std=c++20 (cxx + nvcc): PASS")

SAGE_SM75_PROBE = r'''
import inspect
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F
import sageattention
from sageattention import sageattn
from sageattention import _qattn_sm75 as _sage_sm75
from sageattention import core as _sage_core

expected = os.environ["H3_EXPECTED_SAGE_VERSION"]
root = Path(os.environ["H3_SAGE_ROOT"]).resolve()
physical_gpu_id = os.environ["H3_SAGE_PHYSICAL_GPU_ID"]

# Package wrapper flags do not prove the underlying SM75 binary was loaded.
if str(getattr(sageattention, "__version__", "")).strip() != expected:
    raise RuntimeError(
        f"SageAttention version mismatch: expected={expected}, actual={getattr(sageattention, '__version__', '')}"
    )

package_file = Path(getattr(sageattention, "__file__", "")).resolve()
if not package_file.is_relative_to(root / "sageattention"):
    raise RuntimeError(f"SageAttention imported outside pinned checkout: {package_file}")
if not bool(getattr(sageattention, "SM75_CUDA_ENABLED", False)):
    raise RuntimeError("SageAttention SM75 CUDA wrapper is not enabled")
if not bool(getattr(_sage_core, "SM75_ENABLED", False)):
    raise RuntimeError("SageAttention core could not load the compiled _qattn_sm75 extension")
if not bool(getattr(_sage_core, "FUSED_ENABLED", False)):
    raise RuntimeError("SageAttention core could not load the compiled _fused extension")
if not callable(getattr(_sage_sm75, "qk_int8_sv_f16_accum_f32_attn_sm75", None)):
    raise RuntimeError("SageAttention _qattn_sm75 extension lacks its SM75 attention entrypoint")
if not callable(getattr(_sage_core, "per_warp_int8_cuda", None)):
    raise RuntimeError("SageAttention fused per-warp quantizer is unavailable")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable during SageAttention verification")
capability = torch.cuda.get_device_capability(0)
if capability != (7, 5):
    raise RuntimeError(f"Expected SM75/T4, got {capability}")
torch.cuda.set_device(0)

# This verifier is intentionally coupled to the SHA-pinned SM75 implementation.
# A change to the internal quantizer contract must fail closed rather than
# silently falling back to a weaker FP16-vs-INT8 statistical test.
from sageattention.quant import per_warp_int8
quant_params = set(inspect.signature(per_warp_int8).parameters)
required_quant_params = {
    "q", "k", "km", "BLKQ", "WARPQ", "BLKK", "tensor_layout",
}
missing = required_quant_params - quant_params
if missing:
    raise RuntimeError(
        "Pinned SageAttention per_warp_int8 contract changed; refusing to weaken verification. "
        f"Missing parameters: {sorted(missing)}"
    )

# These are part of the pinned SM75 implementation in core.py/attn_cuda_sm75.h:
# Q is quantized with BLKQ=64 and WARPQ=16; K is quantized per 64-key block.
BLKQ = 64
WARPQ = 16
BLKK = 64

# The Q scale indexing below is defined per WARPQ rows inside each BLKQ
# quantization tile. The pinned SM75 implementation requires BLKQ to be an
# exact multiple of WARPQ; fail closed if that geometry ever changes.
if BLKQ % WARPQ != 0:
    raise RuntimeError(
        f"Invalid SM75 quantization geometry: BLKQ={BLKQ} must be divisible by WARPQ={WARPQ}"
    )

EXPECTED_HEAD_DIMS = (64, 128)
MAX_KERNEL_RELATIVE_L2 = 0.02
MIN_KERNEL_COSINE = 0.999


def _reference_from_exact_quantized_inputs(q, v, q_int8, q_scale, k_int8, k_scale, sm_scale):
    """Reproduce the mathematical contract of the SM75 INT8-QK/FP16-PV kernel."""
    q_len = q.shape[-2]
    k_len = k_int8.shape[-2]
    expected_q_scales = ((q_len + BLKQ - 1) // BLKQ) * (BLKQ // WARPQ)
    expected_k_scales = (k_len + BLKK - 1) // BLKK

    if q_scale.ndim != 3 or q_scale.shape[-1] != expected_q_scales:
        raise RuntimeError(
            "SM75 Q scale layout mismatch: "
            f"shape={tuple(q_scale.shape)}, expected last dim={expected_q_scales} "
            f"for BLKQ={BLKQ}, WARPQ={WARPQ}, q_len={q_len}"
        )
    if k_scale.ndim != 3 or k_scale.shape[-1] != expected_k_scales:
        raise RuntimeError(
            "SM75 K scale layout mismatch: "
            f"shape={tuple(k_scale.shape)}, expected last dim={expected_k_scales} "
            f"for BLKK={BLKK}, k_len={k_len}"
        )

    q_row_scales = torch.arange(q_len, device=q.device) // WARPQ
    k_row_scales = torch.arange(k_len, device=q.device) // BLKK
    q_scale_expanded = q_scale.index_select(2, q_row_scales).unsqueeze(-1)
    k_scale_expanded = k_scale.index_select(2, k_row_scales).unsqueeze(-1)

    q_dequant = q_int8.float() * q_scale_expanded
    k_dequant = k_int8.float() * k_scale_expanded

    scores = torch.matmul(q_dequant, k_dequant.transpose(-2, -1)) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    # The CUDA kernel returns FP16, so round the dense reference to FP16 before
    # computing error metrics. This removes pure output-cast noise from the gate.
    return torch.matmul(probs, v.float()).to(torch.float16)


def _verify_case(head_dim, smooth_k, qo_len=1024, kv_len=1024, num_heads=56, seed=1729):
    torch.manual_seed(seed + head_dim + int(smooth_k) + qo_len + kv_len)
    dtype = torch.float16
    q = torch.randn((1, num_heads, qo_len, head_dim), device="cuda", dtype=dtype).contiguous()
    k = torch.randn((1, num_heads, kv_len, head_dim), device="cuda", dtype=dtype).contiguous()
    v = torch.randn((1, num_heads, kv_len, head_dim), device="cuda", dtype=dtype).contiguous()

    sm_scale = head_dim ** -0.5
    out = sageattn(
        q,
        k,
        v,
        tensor_layout="HND",
        is_causal=False,
        sm_scale=sm_scale,
        smooth_k=smooth_k,
        qk_quant_gran="per_warp",
    )
    torch.cuda.synchronize()

    if tuple(out.shape) != tuple(q.shape):
        raise RuntimeError(
            f"SageAttention output shape mismatch: {tuple(out.shape)} != {tuple(q.shape)}"
        )
    if out.dtype != torch.float16:
        raise RuntimeError(f"SageAttention SM75 output dtype mismatch: {out.dtype} != torch.float16")
    if not torch.isfinite(out).all().item():
        raise RuntimeError("SageAttention SM75 output contains non-finite values")

    # Pinned SM75 smooth-K contract: when enabled, SageAttention computes the
    # sequence-wise K mean (km) and applies the same mean-centered K contract
    # used by the fused kernel. The verifier passes that exact km to the same
    # pinned quantizer; it intentionally fails closed if the fork changes this
    # semantic contract rather than silently accepting a weaker reference.
    km = k.mean(dim=2, keepdim=True) if smooth_k else None
    q_int8, q_scale, k_int8, k_scale = per_warp_int8(
        q,
        k,
        km=km,
        tensor_layout="HND",
        BLKQ=BLKQ,
        WARPQ=WARPQ,
        BLKK=BLKK,
    )

    for name, tensor, expected_dtype in (
        ("q_int8", q_int8, torch.int8),
        ("k_int8", k_int8, torch.int8),
        ("q_scale", q_scale, torch.float32),
        ("k_scale", k_scale, torch.float32),
    ):
        if tensor.dtype != expected_dtype:
            raise RuntimeError(f"{name} dtype mismatch: {tensor.dtype} != {expected_dtype}")
        if not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")
        if not torch.isfinite(tensor.float()).all().item():
            raise RuntimeError(f"{name} contains non-finite values")

    quant_reference = _reference_from_exact_quantized_inputs(
        q, v, q_int8, q_scale, k_int8, k_scale, sm_scale
    )

    diff = out.float() - quant_reference.float()
    ref_norm = float(torch.linalg.vector_norm(quant_reference.float()).item())
    err_norm = float(torch.linalg.vector_norm(diff).item())
    relative_l2 = err_norm / max(ref_norm, 1e-12)
    cosine_tensor = F.cosine_similarity(
        out.float().reshape(1, -1),
        quant_reference.float().reshape(1, -1),
        dim=1,
    )
    if not torch.isfinite(cosine_tensor).all().item():
        raise RuntimeError("SageAttention SM75 cosine similarity is non-finite")
    # Cosine similarity is mathematically bounded to [-1, 1], but the
    # floating-point reduction can produce tiny round-off overshoots such as
    # 1.00000012. Clamp only the reported/gated metric; do not alter outputs.
    cosine = float(torch.clamp(cosine_tensor, -1.0, 1.0).item())
    if not math.isfinite(cosine):
        raise RuntimeError("SageAttention SM75 cosine similarity is non-finite after clamping")
    max_abs = float(diff.abs().max().item())
    mean_abs = float(diff.abs().mean().item())

    # Diagnostic only: compare the INT8 kernel to true FP16 SDPA. This must NOT
    # be used as a kernel-correctness gate because INT8 Q/K quantization is expected.
    k_reference = k - km if smooth_k else k
    fp16_reference = F.scaled_dot_product_attention(
        q, k_reference, v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=sm_scale,
    )
    fp16_diff = out.float() - fp16_reference.float()
    fp16_max_abs = float(fp16_diff.abs().max().item())
    fp16_mean_abs = float(fp16_diff.abs().mean().item())

    print(
        f"[SAGE SM75 CASE] gpu={physical_gpu_id} hd={head_dim} smooth_k={smooth_k} "
        f"shape={tuple(out.shape)} finite=PASS "
        f"kernel_relative_l2={relative_l2:.6g} "
        f"kernel_cosine={cosine:.8f} "
        f"kernel_max_abs={max_abs:.6g} "
        f"kernel_mean_abs={mean_abs:.6g} "
        f"fp16_max_abs={fp16_max_abs:.6g} "
        f"fp16_mean_abs={fp16_mean_abs:.6g}"
    )

    if relative_l2 > MAX_KERNEL_RELATIVE_L2 or cosine < MIN_KERNEL_COSINE:
        raise RuntimeError(
            "SageAttention SM75 kernel correctness gate failed: "
            f"gpu={physical_gpu_id}, hd={head_dim}, smooth_k={smooth_k}, relative_l2={relative_l2:.6g}, "
            f"cosine={cosine:.8f}, max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}; "
            f"required relative_l2<={MAX_KERNEL_RELATIVE_L2} and cosine>={MIN_KERNEL_COSINE}"
        )


# H3 production-shape validation: 56 heads, non-causal HND, per-warp Q/K, FP32
# accumulation, and a 1024x1024 multi-tile attention matrix. The head_dim=64 and
# smooth-K-off cases isolate architecture/quantization behavior without changing production behavior.
for _head_dim, _smooth_k in (
    (64, False),
    (64, True),
    (128, False),
    (128, True),
):
    if _head_dim not in EXPECTED_HEAD_DIMS:
        raise RuntimeError(f"Unexpected SageAttention verification head_dim={_head_dim}")
    _verify_case(
        head_dim=_head_dim,
        smooth_k=_smooth_k,
        qo_len=1024,
        kv_len=1024,
        num_heads=56,
    )

print(
    f"[SAGE SM75] version={sageattention.__version__} "
    f"gpu={torch.cuda.get_device_name(0)} capability=sm75 "
    f"all_kernel_correctness_gates=PASS"
)
'''


def main() -> None:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"Expected Python 3.12, observed {sys.version.split()[0]}.")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("SageAttention SM75 wheel requires Linux x86_64.")
    runtime = yaml.safe_load(RUNTIME_FILE.read_text(encoding="utf-8")) or {}
    model_paths = yaml.safe_load(MODEL_PATHS_FILE.read_text(encoding="utf-8")) or {}
    runtime_paths = dict(model_paths.get("runtime_paths", {}) or {})
    wheel_asset = dict((model_paths.get("runtime_assets", {}) or {}).get("sageattention_sm75_wheel", {}) or {})
    configured_work_dir = str(runtime_paths.get("sageattention_builder_work_dir", "") or "").strip()
    configured_output_dir = str(runtime_paths.get("sageattention_builder_output_dir", "") or "").strip()
    dataset_mount = str(wheel_asset.get("path", "") or "").strip()
    install_directory = str(wheel_asset.get("install_directory", "") or "").strip()
    if not configured_work_dir or not configured_output_dir or not dataset_mount or not install_directory:
        raise RuntimeError(
            "model_paths.yaml must configure runtime_paths.sageattention_builder_work_dir, "
            "runtime_paths.sageattention_builder_output_dir and "
            "runtime_assets.sageattention_sm75_wheel.path."
        )
    if not all(Path(item).is_absolute() for item in (configured_work_dir, configured_output_dir, dataset_mount)):
        raise RuntimeError("SageAttention builder and Kaggle Dataset paths in model_paths.yaml must be absolute.")
    if Path(install_directory).name != install_directory or install_directory in {".", ".."}:
        raise RuntimeError("model_paths.yaml SageAttention install_directory must be one safe directory name.")
    sage = dict(runtime.get("sage_attention", {}) or {})
    ensure_torch(runtime)
    toolkit = ensure_nvcc(runtime)
    os.environ["CUDA_HOME"] = str(toolkit)
    os.environ["CUDA_PATH"] = str(toolkit)
    os.environ["PATH"] = str(toolkit / "bin") + os.pathsep + os.environ.get("PATH", "")

    repository = str(sage.get("repository", "")).strip()
    revision = str(sage.get("revision", "")).strip()
    expected_version = str(sage.get("version", "")).strip()
    if not repository or len(revision) != 40 or not expected_version:
        raise RuntimeError("runtime_versions.yaml sage_attention repository/revision/version are incomplete.")
    work_dir = Path(configured_work_dir).expanduser().resolve()
    source_dir = work_dir / install_directory
    output_dir = Path(configured_output_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if source_dir.exists() and not (source_dir / ".git").is_dir():
        shutil.rmtree(source_dir)
    if not source_dir.exists():
        source_dir.mkdir(parents=True)
        run("git", "init", source_dir)
        run("git", "-C", source_dir, "remote", "add", "origin", repository)
    run("git", "-C", source_dir, "fetch", "--depth=1", "origin", revision)
    run("git", "-C", source_dir, "checkout", "--detach", "--force", "FETCH_HEAD")
    # The patching steps below mutate tracked sources. Reset + clean the tree
    # first so re-running the builder is idempotent instead of failing on an
    # already-patched header.
    run("git", "-C", source_dir, "reset", "--hard", "FETCH_HEAD")
    run("git", "-C", source_dir, "clean", "-fd")
    actual_revision = subprocess.check_output(["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True).strip()
    if actual_revision != revision:
        raise RuntimeError(f"SageAttention revision mismatch: expected={revision}, observed={actual_revision}.")

    kernel = source_dir / "csrc" / "qattn" / "attn_cuda_sm75.h"
    setup = source_dir / "setup.py"
    if not kernel.is_file() or not setup.is_file():
        raise RuntimeError("Pinned SageAttention source is missing setup.py or attn_cuda_sm75.h.")
    patched = _apply_sage_sm75_source_corrections(kernel.read_text(encoding="utf-8"))
    kernel.write_text(patched, encoding="utf-8")
    _patch_sage_cxx_standard(source_dir)
    if "H3-T4-SM75-KERNEL-FIX" not in kernel.read_text(encoding="utf-8"):
        raise RuntimeError("SM75 source patch did not apply.")

    for old in output_dir.glob("sageattention-*.whl"):
        old.unlink()
    for old in output_dir.glob("sageattention-*.whl.sha256"):
        old.unlink()
    build_env = dict(os.environ)
    build_env.update({"TORCH_CUDA_ARCH_LIST": "7.5", "MAX_JOBS": "1", "CMAKE_BUILD_PARALLEL_LEVEL": "1"})
    run(sys.executable, "-m", "pip", "wheel", "-v", "--no-cache-dir", "--disable-pip-version-check",
        "--no-deps", "--no-build-isolation", "--wheel-dir", output_dir, source_dir, env=build_env)
    wheels = sorted(output_dir.glob("sageattention-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one wheel, found {[item.name for item in wheels]}.")
    wheel = wheels[0]
    if "cp312" not in wheel.name or "linux_x86_64" not in wheel.name:
        raise RuntimeError(f"Unexpected wheel platform/Python tag: {wheel.name}")

    # Install into a temporary target and run the pinned SM75 correctness probe on each physical T4.
    with tempfile.TemporaryDirectory(prefix="h3_sage_wheel_test_") as tmp:
        target = Path(tmp) / "site"
        target.mkdir()
        run(sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "--no-deps", "--target", target, wheel)
        for gpu_id in (0, 1):
            env = dict(os.environ)
            env.update({
                "PYTHONPATH": str(target) + os.pathsep + env.get("PYTHONPATH", ""),
                "CUDA_VISIBLE_DEVICES": str(gpu_id),
                "H3_EXPECTED_SAGE_VERSION": expected_version,
                "H3_SAGE_ROOT": str(target),
                "H3_SAGE_PHYSICAL_GPU_ID": str(gpu_id),
            })
            check = subprocess.run([sys.executable, "-c", SAGE_SM75_PROBE], env=env,
                                   capture_output=True, text=True, check=False)
            if check.stdout:
                print(check.stdout, end="", flush=True)
            if check.returncode != 0:
                raise RuntimeError(f"Built SageAttention wheel failed SM75 verification on GPU {gpu_id}:\n{check.stderr[-4000:]}")

    digest = sha256(wheel)
    sidecar = wheel.with_suffix(wheel.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {wheel.name}\n", encoding="utf-8")
    print("[SAGE WHEEL] BUILD + BOTH T4 VERIFICATION PASSED", flush=True)
    print(f"[SAGE WHEEL] wheel={wheel}", flush=True)
    print(f"[SAGE WHEEL] sha256={sidecar}", flush=True)
    print(f"Publish this output directory as the Kaggle Dataset mounted at {dataset_mount}.", flush=True)


if __name__ == "__main__":
    main()
