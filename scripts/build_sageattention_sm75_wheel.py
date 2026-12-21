#!/usr/bin/env python3
"""Build and verify the pinned SageAttention SM75 wheel for reuse on Kaggle T4.

Run this once in the same Kaggle GPU/Python/Torch/CUDA environment as the target
runtime. Save the output directory as a Kaggle Dataset and attach it at the
runtime_versions.yaml sage_attention.prebuilt_wheel_dir path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle import bootstrap  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(item) for item in command), flush=True)
    subprocess.run(command, cwd=str(cwd) if cwd else None, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="/kaggle/working/sageattention-sm75-wheel",
        help="Directory containing the wheel and manifest to save as a Kaggle Dataset.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    runtime = bootstrap.load_yaml(bootstrap.RUNTIME_MANIFEST)
    pytorch = dict(runtime.get("pytorch", {}) or {})
    sage = dict(runtime.get("sage_attention", {}) or {})
    expected_python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if sys.version_info < (3, 12):
        raise RuntimeError(f"SageAttention wheel build requires Kaggle Python 3.12; observed {sys.version.split()[0]}.")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("SageAttention wheel build requires Linux x86_64.")

    import torch

    expected_torch = str(pytorch.get("version", "")).strip()
    expected_cuda = str(pytorch.get("cuda", "")).strip().lower()
    expected_torch_full = f"{expected_torch}+{expected_cuda}"
    if torch.__version__ != expected_torch_full:
        raise RuntimeError(f"Expected torch {expected_torch_full}, observed {torch.__version__}.")
    if str(torch.version.cuda or "").replace(".", "") != expected_cuda.replace("cu", ""):
        raise RuntimeError(f"Expected CUDA runtime {expected_cuda}, observed torch.version.cuda={torch.version.cuda!r}.")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("Two CUDA GPUs are required to build and test the production TP=2 SM75 wheel.")
    capabilities = [torch.cuda.get_device_capability(index) for index in range(2)]
    if capabilities != [(7, 5), (7, 5)]:
        raise RuntimeError(f"Both GPUs must be Tesla T4/SM75; observed capabilities={capabilities!r}.")

    bootstrap._prepare_persistent_runtime_workspace()
    toolkit = bootstrap.install_locked_cuda_toolkit(runtime)
    bootstrap.activate_locked_cuda_toolkit(runtime, toolkit)
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc is required to build SageAttention; no CUDA compiler was found.")

    repository = str(sage.get("repository", "")).strip()
    revision = str(sage.get("revision", "")).strip()
    install_dir = bootstrap.CUSTOM / str(sage.get("directory", "SageAttention-T4"))
    install_dir.parent.mkdir(parents=True, exist_ok=True)
    if not install_dir.exists():
        _run(["git", "clone", "--filter=blob:none", "--no-checkout", repository, str(install_dir)])
    bootstrap._ensure_git_revision(install_dir, revision)
    _run(["git", "-C", str(install_dir), "reset", "--hard", revision])
    actual_revision = subprocess.check_output(
        ["git", "-C", str(install_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_revision != revision:
        raise RuntimeError(f"Pinned SageAttention revision mismatch: expected={revision}, observed={actual_revision}.")

    kernel = install_dir / "csrc" / "qattn" / "attn_cuda_sm75.h"
    setup = install_dir / "setup.py"
    if not kernel.is_file() or not setup.is_file():
        raise RuntimeError("Pinned SageAttention source is missing setup.py or the SM75 attention kernel.")
    kernel.write_text(
        bootstrap._apply_sage_sm75_source_corrections(kernel.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    bootstrap._patch_sage_cxx_standard(install_dir)
    patched_kernel_sha256 = _sha256(kernel)
    patched_setup_sha256 = _sha256(setup)

    # Never reuse a stale wheel from a previous build in this output directory.
    for old_wheel in output_dir.glob("sageattention-*.whl"):
        old_wheel.unlink()
    build_env = dict(os.environ)
    build_env.update({
        "TORCH_CUDA_ARCH_LIST": "7.5",
        "MAX_JOBS": "1",
        "CMAKE_BUILD_PARALLEL_LEVEL": "1",
    })
    _run([
        sys.executable, "-m", "pip", "wheel", "-v",
        "--disable-pip-version-check", "--no-deps", "--no-build-isolation",
        "--wheel-dir", str(output_dir), str(install_dir),
    ], env=build_env)

    wheels = sorted(output_dir.glob("sageattention-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly one SageAttention wheel, found {[p.name for p in wheels]}.")
    wheel = wheels[0]
    manifest = {
        "schema": bootstrap.SAGE_PREBUILT_SCHEMA,
        "sage_revision": revision,
        "sage_version": str(sage.get("version", "")).strip(),
        "torch_version": torch.__version__,
        "torch_cuda": expected_cuda,
        "python_tag": expected_python,
        "platform": "linux_x86_64",
        "gpu_arch": "sm75",
        "patch_recipe": bootstrap.SAGE_PREBUILT_PATCH_RECIPE,
        "wheel_filename": wheel.name,
        "wheel_sha256": _sha256(wheel),
        "patched_kernel_sha256": patched_kernel_sha256,
        "patched_setup_sha256": patched_setup_sha256,
    }
    manifest_path = output_dir / str(sage.get("prebuilt_wheel_manifest", "sageattention_sm75_wheel.json"))
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Exercise the exact production prebuilt-wheel path and both physical T4s;
    # a wheel is not considered complete until the normal runtime verifier passes.
    sage_runtime = dict(runtime.get("sage_attention", {}) or {})
    sage_runtime["prebuilt_wheel_dir"] = str(output_dir)
    runtime["sage_attention"] = sage_runtime
    bootstrap.install_sageattention_sm75(runtime)
    print("[SAGE WHEEL] build and production verification PASSED", flush=True)
    print(f"[SAGE WHEEL] artifact directory: {output_dir}", flush=True)
    print(f"[SAGE WHEEL] manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
