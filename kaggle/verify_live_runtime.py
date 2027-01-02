from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import yaml


ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


PRODUCTION = {
    "ref2va": (
        ROOT
        / "workflows"
        / "generation"
        / "H3_Ref2VA_Production.json"
    ),
    "turbo_ref2va": (
        ROOT
        / "workflows"
        / "generation"
        / "H3_Turbo_Ref2VA_Production.json"
    ),
    "upscale": (
        ROOT
        / "workflows"
        / "postprocess"
        / "H3_Ref2VA_UltimateUpscale_Production.json"
    ),
}


REQUIRED_LIVE_NODES = {
    "BasicScheduler",
    "CLIPLoader",
    "CreateVideo",
    "MMH3LatentUpscaleWithModelParams",
    "MMH3SpatialSplitParams",
    "MMH3TemporalSplitParams",
    "MMH3UltimateUpscale",
    "MiniMaxH3ReferenceToVideo",
    "LoraLoaderModelOnly",
    "KSamplerSelect",
    "MinimaxH3LatentUpscalerNode2D",
    "SamplerCustomAdvanced",
    "SaveVideo",
    "UNETLoader",
    "UNETLoaderH3TensorParallel",
    "VAEDecode",
    "VAEDecodeAudio",
}


def get(
    base: str,
    endpoint: str,
):
    url = (
        base.rstrip("/")
        + endpoint
    )

    request = urllib.request.Request(
        url=url,
        method="GET",
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=60,
        ) as response:

            body = response.read()

    except urllib.error.HTTPError as exc:

        details = (
            exc.read()
            .decode(
                "utf-8",
                errors="replace",
            )
        )

        raise RuntimeError(
            f"ComfyUI returned HTTP {exc.code} "
            f"for {endpoint}.\n"
            f"{details}"
        ) from exc

    except (
        urllib.error.URLError,
        TimeoutError,
    ) as exc:

        raise RuntimeError(
            "Unable to contact ComfyUI.\n"
            f"URL: {url}\n"
            f"Error: {exc}"
        ) from exc

    if not body:

        raise RuntimeError(
            f"ComfyUI returned an empty response "
            f"for {endpoint}."
        )

    try:

        return json.loads(
            body.decode(
                "utf-8"
            )
        )

    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:

        raise RuntimeError(
            f"ComfyUI returned invalid JSON "
            f"for {endpoint}."
        ) from exc


def _director_request_json(url: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url=url,
        data=data,
        headers=headers,
        method="GET" if data is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Director vLLM returned HTTP {exc.code} for {url}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Unable to contact Director vLLM at {url}: {exc}") from exc
    if not raw:
        raise RuntimeError(f"Director vLLM returned an empty JSON response for {url}")
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Director vLLM returned invalid JSON for {url}") from exc
    if not isinstance(result, dict):
        raise RuntimeError(f"Director vLLM returned a non-object response for {url}")
    return result


def check_director_vllm() -> None:
    """Optional live vLLM smoke test; opt in after the Director server is ready."""
    enabled = os.getenv("H3_VERIFY_DIRECTOR_VLLM", "0").strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        print("SKIP Director vLLM live smoke test (set H3_VERIFY_DIRECTOR_VLLM=1 after the Director is ready)")
        return
    runtime_path = ROOT / "configs" / "runtime_versions.yaml"
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8")) or {}
    director = runtime.get("director", {}) or {}
    expected_version = str(director.get("vllm_version", "") or "").strip()
    if not expected_version:
        raise RuntimeError("runtime_versions.yaml director.vllm_version is required")
    configured_base = os.getenv(
        "H3_DIRECTOR_VLLM_BASE_URL",
        f"http://{director['host']}:{int(director['port'])}/v1",
    ).rstrip("/")
    root = configured_base[:-3] if configured_base.endswith("/v1") else configured_base
    model_paths = yaml.safe_load((ROOT / "configs" / "model_paths.yaml").read_text(encoding="utf-8")) or {}
    director_model = dict(model_paths.get("director_model", {}) or {})
    configured_model_path = str(director_model.get("path", "") or "").strip()
    if not configured_model_path:
        raise RuntimeError("model_paths.yaml director_model.path is required for the live vLLM check.")
    model_name = os.getenv("H3_DIRECTOR_VLLM_MODEL_NAME", Path(configured_model_path).name)
    timeout = max(5, int(os.getenv("H3_DIRECTOR_VLLM_SMOKE_TIMEOUT", "180")))

    health_url = root + "/health"
    health_request = urllib.request.Request(health_url, method="GET")
    try:
        with urllib.request.urlopen(health_request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"Director vLLM health returned HTTP {response.status}")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Director vLLM health returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Director vLLM health check failed: {exc}") from exc

    version = _director_request_json(root + "/version", timeout=30)
    observed_version = str(version.get("version", "") or "").strip()
    if observed_version != expected_version:
        raise RuntimeError(f"Director vLLM version mismatch: expected={expected_version}, actual={observed_version!r}")
    models = _director_request_json(root + "/v1/models", timeout=30)
    model_ids = {str(item.get("id", "")) for item in models.get("data", []) if isinstance(item, dict)}
    if model_name not in model_ids:
        raise RuntimeError(f"Director vLLM model {model_name!r} is missing; observed={sorted(model_ids)}")

    # One generated token exercises the real chat endpoint (standard Qwen decoding by default).
    # rather than accepting a health-only success as proof of readiness.
    completion = _director_request_json(
        root + "/v1/chat/completions",
        {
            "model": model_name,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 1,
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=timeout,
    )
    choices = completion.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Director vLLM chat completion returned no choices")
    print(f"PASS Director vLLM version={observed_version} model={model_name} chat endpoint")


def check_basic_endpoints(
    base: str,
    *,
    expected_cuda_devices: int | None = None,
) -> dict:

    # --------------------------------------------------------
    # SYSTEM HEALTH
    # --------------------------------------------------------

    system_stats = get(
        base,
        "/system_stats",
    )

    if not isinstance(
        system_stats,
        dict,
    ):

        raise RuntimeError(
            "ComfyUI /system_stats returned "
            "an invalid response."
        )

    devices = system_stats.get("devices", [])
    if not isinstance(devices, list):
        raise RuntimeError("ComfyUI /system_stats devices must be a list.")
    cuda_devices = [
        device for device in devices
        if isinstance(device, dict)
        and str(device.get("type", "")).lower() == "cuda"
    ]
    if expected_cuda_devices is not None and len(cuda_devices) != expected_cuda_devices:
        raise RuntimeError(
            "TP2 ComfyUI worker must expose exactly "
            f"{expected_cuda_devices} CUDA devices; /system_stats reports "
            f"{len(cuda_devices)} CUDA devices from {len(devices)} total entries."
        )

    print(
        "PASS /system_stats"
        + (f" ({len(cuda_devices)} CUDA devices)" if expected_cuda_devices is not None else "")
    )

    # --------------------------------------------------------
    # NODE REGISTRY
    # --------------------------------------------------------

    object_info = get(
        base,
        "/object_info",
    )

    if not isinstance(
        object_info,
        dict,
    ):

        raise RuntimeError(
            "ComfyUI /object_info returned "
            "an invalid response."
        )

    print(
        "PASS /object_info"
    )
    return object_info


def workflow_types(
    path: Path,
) -> set[str]:

    if not path.is_file():

        raise RuntimeError(
            f"Production workflow is missing:\n{path}"
        )

    try:

        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except json.JSONDecodeError as exc:

        raise RuntimeError(
            f"Invalid workflow JSON:\n{path}\n{exc}"
        ) from exc

    if not isinstance(
        data,
        dict,
    ):

        raise RuntimeError(
            f"Workflow root must be an object:\n{path}"
        )

    return {
        str(
            node.get(
                "type"
            )
        )
        for node in data.get(
            "nodes",
            [],
        )
        if (
            isinstance(
                node,
                dict,
            )
            and node.get(
                "type"
            )
        )
    }


def check_worker(
    port: int,
    *,
    expected_cuda_devices: int | None = None,
) -> None:

    base = (
        f"http://127.0.0.1:{port}"
    )

    print(
        f"\n=== WORKER {port} ==="
    )

    # --------------------------------------------------------
    # HTTP HEALTH
    # --------------------------------------------------------

    # --------------------------------------------------------
    # LIVE NODE REGISTRY
    # --------------------------------------------------------

    objects = check_basic_endpoints(
        base,
        expected_cuda_devices=expected_cuda_devices,
    )

    available = set(
        objects
    )

    missing = (
        REQUIRED_LIVE_NODES
        - available
    )

    for node in sorted(
        REQUIRED_LIVE_NODES
    ):

        print(
            "OK   "
            if node in available
            else "FAIL ",
            node,
        )

    if missing:

        raise RuntimeError(
            "Worker is missing required H3 nodes: "
            + ", ".join(
                sorted(
                    missing
                )
            )
        )

    print(
        "PASS required H3 node inventory"
    )

    # --------------------------------------------------------
    # WORKFLOW → LIVE NODE COMPATIBILITY
    # --------------------------------------------------------

    ignored = {
        "MarkdownNote",
        "Note",
        "PrimitiveFloat",
        "PrimitiveInt",
        "PrimitiveBoolean",
        "PrimitiveString",
        "PrimitiveStringMultiline",
        "ComfyMathExpression",
        "INTConstant",
        "LoadImage",
        "ResolutionSelector",
        "KSamplerSelect",
        "RandomNoise",
    }

    for name, path in (
        PRODUCTION.items()
    ):

        all_types = workflow_types(
            path
        )
        types = (
            all_types
            - ignored
        )

        unknown = (
            types
            - available
        )

        if unknown:

            raise RuntimeError(
                f"{name}: unregistered executable "
                "node types: "
                + ", ".join(
                    sorted(
                        unknown
                    )
                )
            )

        if "MiniMaxH3ContextIR" in all_types:
            raise RuntimeError(
                f"{name}: retired external Context-IR node is still present."
            )

        print(
            f"PASS {name} live node compatibility"
        )


def main() -> None:

    runtime = yaml.safe_load(
        (ROOT / "configs" / "runtime_versions.yaml").read_text(encoding="utf-8")
    ) or {}
    tp2 = dict((runtime.get("runtime", {}) or {}).get("tensor_parallel", {}) or {})
    from execution.h3_runtime import H3Runtime
    tp2_enabled = H3Runtime.tensor_parallel_enabled()
    configured = os.getenv(
        "H3_GPU_IDS",
        "0,1",
    )

    ids = []

    for value in (
        configured.split(",")
    ):

        value = value.strip()

        if not value:
            continue

        try:

            ids.append(
                int(value)
            )

        except ValueError as exc:

            raise RuntimeError(
                "H3_GPU_IDS contains an invalid GPU ID: "
                f"{value!r}"
            ) from exc

    if not ids:
        ids = [0, 1]

    if tp2_enabled:
        if int(tp2.get("world_size", 0)) != 2 or len(ids) != 2:
            raise RuntimeError(
                "TP2 live verification requires exactly two H3_GPU_IDS and world_size=2; "
                f"got ids={ids!r}, world_size={tp2.get('world_size')!r}."
            )
        # One ComfyUI process sees both physical GPUs as local cuda:0 and cuda:1.
        check_worker(8188, expected_cuda_devices=2)
    else:
        for index, _gpu_id in enumerate(ids):
            check_worker(8188 + index, expected_cuda_devices=1)

    print("\nAll configured H3 worker(s) are ready.")
    check_director_vllm()


if __name__ == "__main__":
    main()
