"""Optional FlashAttention forward kernel for Tesla T4 (sm_75).

Builds ssiu/flash-attention-turing, then benchmarks it on this GPU against the
PyTorch SDPA path at H3's own shape. It stays installed only if it is both
faster and accurate; otherwise it is uninstalled and SDPA is used. Nothing here
is allowed to fail the bootstrap.
"""
from __future__ import annotations

import os
import re
import json
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib import metadata
from pathlib import Path

REPOSITORY = "https://github.com/ssiu/flash-attention-turing"
REVISION = "9ef98fcb506bb1e2fe3cece50935e2935bf6b124"
MODULE = "flash_attn_turing"
PACKAGE = "flash_attn_turing"
STATUS_RELATIVE_PATH = Path("data") / "workers" / "h3_turing_flash_status.json"


def _write_status(enabled: bool, *, heads: tuple[int, ...] = (), reason: str = "") -> None:
    """Persist the benchmark result for the separate Gradio/ComfyUI processes.

    Kaggle bootstrap and the later UI/worker processes are commonly separate
    Python processes, so os.environ alone cannot carry this decision forward.
    """
    import torch

    root = Path(__file__).resolve().parents[1]
    target = root / STATUS_RELATIVE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "enabled": bool(enabled),
        "heads_tested": list(heads),
        "query_rows": int(os.getenv("H3_TP2_FLASH_Q_ROWS", "5120")),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or ""),
        "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "reason": str(reason),
    }
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)

SELF_TEST = r'''
import math, sys, time
import torch, flash_attn_turing as flash
from torch.nn.attention import SDPBackend, sdpa_kernel

if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5):
    sys.exit("not a Turing (sm_75) GPU")
torch.manual_seed(0)
rows, total, dim = int(sys.argv[1]), 45546, 128

def test_heads(heads):
    g = lambda n: torch.randn((1, n, heads, dim), device="cuda", dtype=torch.float16)
    k = g(total)
    q = k[:, :rows].clone()
    v = g(total) * 1500.0  # the range the per-head V scaling produces
    scale = 1.0 / math.sqrt(dim)
    qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))

    def sdpa():
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return torch.nn.functional.scaled_dot_product_attention(qt, kt, vt).transpose(1, 2)

    def fa():
        return flash.fwd(q, k, v, scale, False)[0]

    def timed(fn):
        fn(); torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn(); torch.cuda.synchronize()
        return out, time.perf_counter() - start

    a, ta = timed(sdpa)
    b, tb = timed(fa)
    err_a = err_b = 0.0
    for h in (0, heads // 2, heads - 1):
        score = q[0, :128, h].float() @ k[0, :, h].float().T * scale
        weights = torch.softmax(score, dim=-1)
        ref = weights @ v[0, :, h].float()
        norm = ref.abs().amax().clamp_min(1e-6)
        err_a = max(err_a, float((a[0, :128, h].float() - ref).abs().amax() / norm))
        err_b = max(err_b, float((b[0, :128, h].float() - ref).abs().amax() / norm))
    blocks = math.ceil(total / rows)
    print("[H3 T4 FLASH] heads=%d one block equivalent: sdpa=%.2fs flash=%.2fs (%.2fx); "
          "max error vs fp32: sdpa=%.4f flash=%.4f" %
          (heads, ta * blocks, tb * blocks, ta / tb, err_a, err_b), flush=True)
    ok = math.isfinite(err_b) and err_b <= max(2.0 * err_a, 0.01) and tb < 0.9 * ta
    del a, b, q, k, v, qt, kt, vt
    torch.cuda.empty_cache()
    return ok

# Full H3 attention has 56 heads (one worker per GPU); TP2 gives each rank 28.
# Each is judged on its own, so a failure at one does not switch off the other.
def attempt(run):
    try:
        return run()
    except Exception as exc:
        print("[H3 T4 FLASH] test failed: %s" % exc, flush=True)
        torch.cuda.empty_cache()
        return False

results = ((56, attempt(lambda: test_heads(56))), (28, attempt(lambda: test_heads(28))))
passed = [str(heads) for heads, ok in results if ok]
print("PASSED_HEADS=" + ",".join(passed), flush=True)
sys.exit(0 if passed else "FlashAttention did not pass speed and accuracy tests at 56 or 28 heads")
'''


def _run(args, **kwargs):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, **kwargs)


def _checked(args, **kwargs):
    result = _run(args, **kwargs)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-30:])
        raise RuntimeError(f"command failed: {' '.join(str(a) for a in args[:6])}\n{tail}")
    return result


def make_forward_only(root: Path) -> None:
    """torch>=2.16 needs C++20. H3 never trains, so the backward kernels (slow and
    memory hungry to compile) are left out."""
    setup = root / "setup.py"
    text = setup.read_text()
    text = text.replace('"-std=c++17"', '"-std=c++20"')
    text = text.replace(
        "extra_compile_args={'nvcc': nvcc_flags}",
        "extra_compile_args={'cxx': ['-O3', '-std=c++20'], 'nvcc': nvcc_flags}",
    )
    text = re.sub(r'[ \t]*"csrc/flash_attn/src/flash_bwd[^"]*\.cu",?\n', "", text)
    setup.write_text(text)
    api = root / "csrc/flash_attn/flash_api.cpp"
    source, count = re.subn(
        r"void run_mha_bwd\(Flash_bwd_params &params\)\{.*?\n\}\n",
        'void run_mha_bwd(Flash_bwd_params &params){\n'
        '    TORCH_CHECK(false, "backward pass not built");\n}\n',
        api.read_text(), count=1, flags=re.S,
    )
    if count != 1 or "flash_bwd" in text or "-std=c++20" not in text:
        raise RuntimeError("flash-attention-turing source layout changed; not building")
    api.write_text(source)


def _build() -> None:
    import torch

    version = str(torch.version.cuda or "")
    major = version.split(".")[0]
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    # Keep the cuda-toolkit release torch already installed, so that adding nvcc
    # does not move the CUDA libraries the runtime is locked to.
    try:
        release = f"=={metadata.version('cuda-toolkit')}"
    except metadata.PackageNotFoundError:
        release = f"=={version}.*"
    _checked(pip + [f"cuda-toolkit[nvcc,cudart]{release}", "ninja", "wheel", "setuptools"])
    cuda_home = Path(sysconfig.get_paths()["purelib"]) / "nvidia" / f"cu{major}"
    if not (cuda_home / "bin" / "nvcc").is_file():
        raise RuntimeError(f"nvcc {version} not found under {cuda_home}")
    link = cuda_home / "lib" / "libcudart.so"
    if not link.exists():
        link.symlink_to(f"libcudart.so.{major}")
    work = Path(tempfile.mkdtemp(prefix="h3-flash-"))
    try:
        source = work / "src"
        _checked(["git", "clone", "-q", REPOSITORY, source])
        _checked(["git", "-C", source, "checkout", "-q", REVISION])
        _checked(["git", "-C", source, "submodule", "update", "--init", "--depth", "1", "csrc/cutlass"])
        make_forward_only(source)
        env = dict(os.environ)
        env.update(
            CUDA_HOME=str(cuda_home), CUDA_PATH=str(cuda_home), TORCH_CUDA_ARCH_LIST="7.5",
            MAX_JOBS=str(max(1, min(3, os.cpu_count() or 1))),
            PATH=f"{cuda_home / 'bin'}{os.pathsep}{env.get('PATH', '')}",
        )
        print("[H3 T4 FLASH] compiling (takes several minutes)", flush=True)
        _checked(pip + ["--no-deps", "--no-build-isolation", "."], cwd=source, env=env, timeout=1500)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def install_turing_flash(chunk_rows: int) -> None:
    os.environ["H3_TURING_FLASH_ENABLED"] = "0"
    os.environ["H3_TURING_FLASH_HEADS"] = ""
    os.environ["H3_TP2_FLASH_Q_ROWS"] = str(int(chunk_rows))
    if str(os.getenv("H3_TURING_FLASH", "1")).strip().lower() in {"0", "false", "no", "off"}:
        _run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", PACKAGE])
        try:
            _write_status(False, reason="disabled by H3_TURING_FLASH")
        except Exception:
            pass
        print("[H3 T4 FLASH] disabled by H3_TURING_FLASH; using SDPA", flush=True)
        return
    try:
        if _run([sys.executable, "-c", f"import torch, {MODULE}"]).returncode != 0:
            _build()
        test = _run([sys.executable, "-c", SELF_TEST, str(int(chunk_rows))], timeout=600)
        print(test.stdout, end="", flush=True)
        if test.returncode != 0:
            raise RuntimeError("\n".join((test.stderr or test.stdout).splitlines()[-12:]))
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5):
            raise RuntimeError("FlashAttention self-test passed but bootstrap device is not a Tesla T4 (SM75).")
        match = re.search(r"^PASSED_HEADS=([0-9,]+)$", test.stdout, re.M)
        if not match:
            raise RuntimeError("FlashAttention self-test did not report which head counts passed")
        heads = tuple(int(value) for value in match.group(1).split(","))
        os.environ["H3_TURING_FLASH_ENABLED"] = "1"
        os.environ["H3_TURING_FLASH_HEADS"] = match.group(1)
        _write_status(True, heads=heads, reason="speed/accuracy tests passed")
        print(f"[H3 T4 FLASH] enabled at heads={match.group(1)} (56 = one worker per GPU, 28 = TP2)", flush=True)
    except Exception as exc:  # optional speed-up only
        os.environ["H3_TURING_FLASH_ENABLED"] = "0"
        _run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", PACKAGE])
        try:
            _write_status(False, reason=f"self-test failed: {type(exc).__name__}: {exc}")
        except Exception:
            pass
        print(f"[H3 T4 FLASH] not used; keeping SDPA. Reason: {exc}", flush=True)
