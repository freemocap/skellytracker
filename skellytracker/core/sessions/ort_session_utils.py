"""
Shared ONNX Runtime session utilities for GPU-accelerated trackers.

Used by both RTMPoseSession and CompositeGPUSession to avoid duplicating
the provider-resolution, session-building, and batched-inference boilerplate.

TRT support is wired in but currently unused — the CUDA path is the focus
for now. When TRT is needed, callers can enable it via provider="trt".
"""

import ctypes
import logging
import sys
import time
from pathlib import Path
from typing import Any, Literal

import onnx
import onnxruntime as ort
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def _load_cudart():
    if sys.platform == "win32":
        candidates = ["cudart64_12.dll", "cudart64_11.dll"]
    elif sys.platform.startswith("linux"):
        candidates = ["libcudart.so.12", "libcudart.so.11.0", "libcudart.so"]
    else:
        logger.debug("CUDA runtime: platform %r not supported -- skipping device query", sys.platform)
        return None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            logger.debug("CUDA runtime loaded: %r", name)
            return lib
        except OSError:
            continue
    logger.debug("CUDA runtime not found (tried %s) -- device_id will default to 0", candidates)
    return None


def _get_device_name(cudart, device_idx: int) -> str:
    """Query the GPU name via cudaGetDeviceProperties.

    cudaDeviceProp has 'char name[256]' as its very first field, so we can
    read the name by passing an oversized buffer — no need to define the full
    struct (which is ~800 bytes and changes across CUDA versions).
    """
    buf = ctypes.create_string_buffer(8192)
    rc = cudart.cudaGetDeviceProperties(buf, ctypes.c_int(device_idx))
    if rc != 0:
        logger.debug("  device %d: cudaGetDeviceProperties returned error %d", device_idx, rc)
        return f"device {device_idx} (name unavailable)"
    name = buf.raw[:256].rstrip(b"\x00").decode("utf-8", errors="replace").strip()
    return name or f"device {device_idx}"


def _print_device_survey(
    rows: list[tuple[int, str, int, int]],  # (idx, name, total_mib, free_mib)
    best_idx: int,
    best_name: str,
    best_mib: int,
    reason: str,
) -> None:
    """Log a formatted device survey table."""
    n = len(rows)

    # Column widths — name column expands to fit the longest name
    id_w     = 6
    name_w   = max(28, max(len(r[1]) for r in rows) + 4)
    total_w  = 15
    free_w   = 15
    status_w = 20

    ws = [id_w, name_w, total_w, free_w, status_w]

    def _rule(left, mi, r):
        return "  " + left + mi.join("═" * w for w in ws) + r

    top   = _rule("╔", "╦", "╗")
    mid   = _rule("╠", "╬", "╣")
    bot   = _rule("╚", "╩", "╝")

    inner_w = sum(ws) + len(ws) - 1  # total inner width including separators
    title   = f"  CUDA DEVICE SURVEY  —  {n} CUDA-capable device(s) found  "
    title_line = f"  ║{title:<{inner_w}}║"

    hdr = (
        f"  ║{'  ID':<{id_w}}║"
        f"{'  Device Name':<{name_w}}║"
        f"{'  Total VRAM':>{total_w}}║"
        f"{'  Free VRAM':>{free_w}}║"
        f"{'  Status':<{status_w}}║"
    )

    lines = ["", top, title_line, mid, hdr, mid]

    for idx, name, total_mib, free_mib in rows:
        total_str  = f"  {total_mib:>8,} MiB  " if total_mib >= 0 else "    unavailable"
        free_str   = f"  {free_mib:>8,} MiB  "  if free_mib  >= 0 else "    unavailable"
        status_str = "  ✓  SELECTED" if idx == best_idx else ""
        lines.append(
            f"  ║  {idx:<{id_w - 2}}║"
            f"  {name:<{name_w - 2}}║"
            f"{total_str:>{total_w}}║"
            f"{free_str:>{free_w}}║"
            f"{status_str:<{status_w}}║"
        )

    lines += [
        bot,
        "",
        f"  Selected : device_id={best_idx}",
        f"  Name     : {best_name}",
        f"  VRAM     : {best_mib:,} MiB total",
        f"  Reason   : {reason}",
        "",
    ]
    logger.info("\n".join(lines))


def select_best_cuda_device() -> tuple[int, int, int]:
    """Pick the NVIDIA GPU with the most *free* VRAM right now.

    Ranking: free VRAM (primary) → total VRAM (tiebreak) → lowest index. We rank
    by free rather than total so that, when several cards are installed (or a
    session is being rebuilt after an OOM), we land on the device with the most
    room available *now* instead of always the biggest card. Identical, equally
    loaded cards fall through to the lowest index — matching prior behavior.

    Provider priority is handled separately by `resolve_provider` (trt→cuda→cpu);
    this function only chooses *among CUDA devices*. We deliberately do not compare
    across vendors (e.g. CUDA vs CoreML) — there is no unified cross-provider
    VRAM/compute API, and on the CUDA path the only non-NVIDIA fallback is CPU,
    which is always weaker. So "prefer NVIDIA, but pick the one with the most room"
    is the whole policy here.

    Uses nvidia-cuda-runtime-cu12 (already a required dep for all GPU extras) via
    ctypes — no subprocess, no nvidia-smi, no extra packages needed.

    Returns (device_id, free_bytes, total_bytes) of the selected device.
    Free bytes are the *transient* snapshot at call time (good for device
    selection); total bytes are the hardware constant (good for arena cap
    sizing). Returns (0, 0, 0) on any failure.
    """
    cudart = _load_cudart()
    if cudart is None:
        return 0, 0, 0

    count = ctypes.c_int(0)
    rc = cudart.cudaGetDeviceCount(ctypes.byref(count))
    if rc != 0:
        logger.debug("cudaGetDeviceCount returned error %d -- using device_id=0", rc)
        return 0, 0, 0

    n = count.value
    logger.debug("cudaGetDeviceCount: %d CUDA device(s) visible", n)

    if n == 0:
        logger.info("CUDA device selection: no CUDA-capable devices found -- using device_id=0")
        return 0, 0, 0

    # Query name + VRAM for every device
    rows: list[tuple[int, str, int, int]] = []  # (idx, name, total_mib, free_mib)
    best_idx = 0
    best_free_bytes, best_total_bytes = -1, -1

    for i in range(n):
        name = _get_device_name(cudart, i)

        rc = cudart.cudaSetDevice(i)
        if rc != 0:
            logger.debug("  device %d (%s): cudaSetDevice error %d -- skipping", i, name, rc)
            rows.append((i, name, -1, -1))
            continue

        free = ctypes.c_size_t(0)
        total = ctypes.c_size_t(0)
        rc = cudart.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
        if rc != 0:
            logger.debug("  device %d (%s): cudaMemGetInfo error %d -- skipping", i, name, rc)
            rows.append((i, name, -1, -1))
            continue

        total_mib = total.value // (1024 * 1024)
        free_mib  = free.value  // (1024 * 1024)
        rows.append((i, name, total_mib, free_mib))
        logger.debug("  device %d (%s): %d MiB total, %d MiB free", i, name, total_mib, free_mib)

        # Rank by free VRAM, ties broken by total VRAM. The loop visits indices
        # ascending and we use strict `>`, so equal cards keep the lowest index.
        if (free.value > best_free_bytes
                or (free.value == best_free_bytes and total.value > best_total_bytes)):
            best_free_bytes  = free.value
            best_total_bytes = total.value
            best_idx         = i

    best_name      = next((r[1] for r in rows if r[0] == best_idx), f"device {best_idx}")
    best_total_mib = best_total_bytes // (1024 * 1024) if best_total_bytes >= 0 else 0
    best_free_mib  = best_free_bytes  // (1024 * 1024) if best_free_bytes  >= 0 else 0

    if n == 1:
        reason = "only CUDA device available"
    else:
        reason = f"most free VRAM ({best_free_mib:,} MiB free) of {n} CUDA device(s)"

    _print_device_survey(rows, best_idx, best_name, best_total_mib, reason)
    return best_idx, max(0, best_free_bytes), best_total_bytes


def select_best_cuda_device_id() -> int:
    """Pick the best CUDA device id (most free VRAM). Thin wrapper around
    `select_best_cuda_device` for callers that only need the id."""
    return select_best_cuda_device()[0]


def cuda_device_free_bytes(device_id: int) -> int | None:
    """Return free VRAM in bytes for a specific CUDA device, or None on failure.

    Mirrors the per-device query in `select_best_cuda_device`, for the case where
    the caller already chose a device (e.g. an explicit device_id) and just needs
    its current free VRAM to size an arena.
    """
    cudart = _load_cudart()
    if cudart is None:
        return None
    if cudart.cudaSetDevice(int(device_id)) != 0:
        return None
    free = ctypes.c_size_t(0)
    total = ctypes.c_size_t(0)
    if cudart.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) != 0:
        return None
    return int(free.value)


def cuda_device_total_bytes(device_id: int) -> int | None:
    """Return total (physical) VRAM in bytes for a CUDA device, or None on failure.

    Total VRAM is a stable hardware constant -- prefer this over free VRAM when
    sizing a persistent arena *ceiling*, so a transient free-VRAM reading isn't
    baked in for the life of the session.
    """
    cudart = _load_cudart()
    if cudart is None:
        return None
    if cudart.cudaSetDevice(int(device_id)) != 0:
        return None
    free = ctypes.c_size_t(0)
    total = ctypes.c_size_t(0)
    if cudart.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) != 0:
        return None
    return int(total.value)

# Re-exported from a backend-free module so consumers (configs, etc.) can import
# the type without pulling onnxruntime into their import graph.
from skellytracker.core.sessions.execution_provider_name import ExecutionProviderName  # noqa: E402


_PROVIDER_EP_NAME: dict[str, str] = {
    "trt": "TensorrtExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "directml": "DmlExecutionProvider",
    "cpu": "CPUExecutionProvider",
}


_session_probe_results: dict[str, bool] = {}


def cuda_is_a_pack() -> bool:
    """True when ONNX Runtime has no built-in CUDA EP: `cuda` then runs on the EP pack that `skellytracker-eps install cuda` installs."""
    from skellytracker.core.eps import registration

    # A registered pack is also in `get_available_providers()`, so that list alone does not show a built-in EP.
    return (any(ep.ep_key == "cuda" for ep in registration.registered())
            or _PROVIDER_EP_NAME["cuda"] not in ort.get_available_providers())


def cuda_pack_problem() -> str | None:
    """Why the CUDA pack cannot run on this system, or None when it can."""
    from skellytracker.core.eps import check_start
    from skellytracker.core.errors import EpUnavailableError

    try:
        check_start("cuda")
    except EpUnavailableError as error:
        return str(error)
    return None


def provider_loads(provider: ExecutionProviderName) -> bool:
    """Return whether *provider* registers in a real ONNX Runtime session.

    ``ort.get_available_providers()`` lists the EPs compiled into the installed
    wheel, not the ones this machine can run: onnxruntime-gpu lists CUDA and
    TensorRT without an NVIDIA GPU or driver. Building a one-node session and
    reading ``get_providers()`` is the same evidence that explicit-provider
    checks use after session creation. Session probes are cached per process,
    so this is startup work only.
    """
    if provider == "cuda" and cuda_is_a_pack():
        return cuda_pack_problem() is None
    ep = _PROVIDER_EP_NAME[provider]
    if ep not in ort.get_available_providers():
        return False
    if provider == "cpu":
        return True
    # TensorRT's EP runs on top of CUDA; skip its costlier probe when CUDA cannot load.
    if provider == "trt" and not provider_loads("cuda"):
        return False
    if ep not in _session_probe_results:
        _session_probe_results[ep] = _probe_session_provider(ep, cuda=provider in ("cuda", "trt"))
        if not _session_probe_results[ep]:
            logger.info("provider_loads: %r is installed but did not load on this machine", provider)
    return _session_probe_results[ep]


def _probe_session_provider(ep: str, *, cuda: bool) -> bool:
    try:
        if cuda:
            ensure_cuda_dlls_loaded()
        value = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])
        result = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["x"], ["y"])], "provider_probe", [value], [result])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])
        model.ir_version = 8
        options = ort.SessionOptions()
        options.log_severity_level = 3  # The expected failure is reported by the caller.
        session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=[ep])
        return ep in session.get_providers()
    except Exception as error:  # A failed EP load is a normal "no" answer here.
        logger.debug("provider probe for %s failed: %s", ep, error)
        return False


def auto_detect_provider() -> ExecutionProviderName:
    """Probe ONNX Runtime providers and return the best one that loads.

    Called when the caller did not specify an execution provider. Probes in
    preference order: trt → cuda → coreml (macOS only) → cpu. Never raises —
    cpu is always available.
    """
    probe_order: list[ExecutionProviderName] = ["trt", "cuda", "coreml", "cpu"]
    for candidate in probe_order:
        if candidate == "coreml" and sys.platform != "darwin":
            continue
        if provider_loads(candidate):
            logger.info("auto_detect_provider: selected %r (installed: %s)",
                        candidate, sorted(ort.get_available_providers()))
            return candidate
    return "cpu"


def require_provider(requested: ExecutionProviderName) -> None:
    """Verify that *requested* is available in the current ONNX Runtime install.

    Called when the caller explicitly specified an execution provider. Raises
    ``SessionCreationError`` if the provider is not registered — there is no
    fallback. This ensures users know immediately when the EP they asked for
    isn't working, rather than silently running on CPU.

    Raises
    ------
    SessionCreationError
        If the requested provider is not in ``ort.get_available_providers()``.
    """
    from skellytracker.core.sessions.session_errors import SessionCreationError

    available = set(ort.get_available_providers())
    ep_name = _PROVIDER_EP_NAME.get(requested)
    if requested == "cuda" and cuda_is_a_pack():
        problem = cuda_pack_problem()
        if problem is not None:
            raise SessionCreationError(problem)
        return
    if ep_name and ep_name in available:
        return
    raise SessionCreationError(
        f"Requested execution_provider={requested!r} is not available in this "
        f"ONNX Runtime install (available: {sorted(available)}). "
        f"Choose a different provider. No fallback will be used."
    )


def resolve_provider(
    *,
    requested: ExecutionProviderName,
    on_missing: Literal["fallback", "raise"] = "fallback",
) -> ExecutionProviderName:
    """Deprecated shim — use ``auto_detect_provider`` or ``require_provider`` instead."""
    import warnings
    warnings.warn(
        "resolve_provider() is deprecated; use auto_detect_provider() or require_provider().",
        DeprecationWarning,
        stacklevel=2,
    )
    available = set(ort.get_available_providers())
    if needs := _PROVIDER_EP_NAME.get(requested):
        if needs in available:
            return requested
    if on_missing == "raise":
        raise RuntimeError(
            f"Requested execution_provider={requested!r} but ONNX Runtime "
            f"only sees providers={sorted(available)}. Install onnxruntime-gpu "
            f"(and a TensorRT-enabled build for trt) to enable GPU execution."
        )
    fallback_order: list[ExecutionProviderName] = ["trt", "cuda", "coreml", "cpu"]
    start = fallback_order.index(requested)
    for candidate in fallback_order[start:]:
        ep = _PROVIDER_EP_NAME[candidate]
        if candidate == "coreml" and sys.platform != "darwin":
            continue
        if ep in available:
            if candidate != requested:
                logger.warning(
                    f"Requested execution_provider={requested!r} not available "
                    f"({sorted(available)}); falling back to {candidate!r}."
                )
            return candidate
    raise RuntimeError(f"No supported ONNX Runtime providers found: {sorted(available)}")


def cuda_provider_options(*, gpu_mem_limit: int = 2 * 1024 * 1024 * 1024, device_id: int = 0,
                          use_tf32: bool | None = None) -> dict:
    """CUDA EP options with exhaustive algorithm search and sensible defaults.

    gpu_mem_limit is a *ceiling* on the CUDA arena (ORT only allocates what an
    inference needs, growing toward this cap). The 2 GiB default here is a
    conservative fallback inherited from the old composite tracker (body + hand +
    face sharing one GPU); modern single-model callers (e.g. RTMPoseSession)
    should pass a value sized to the device's free VRAM so a full batch fits.
    device_id selects which CUDA GPU to use (0 = first, 1 = second, ...).
    """
    options = {
        "device_id": device_id,
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "arena_extend_strategy": "kSameAsRequested",
        "do_copy_in_default_stream": True,
        "gpu_mem_limit": gpu_mem_limit,
    }
    if use_tf32 is not None:
        options["use_tf32"] = "1" if use_tf32 else "0"
    return options


def _default_engine_cache_dir() -> Path:
    return Path.home() / ".cache" / "skellytracker" / "trt_engines"


def validate_engine_cache(engine_cache_dir: Path) -> None:
    """Delete stale TRT engine files when TRT or ORT version has changed.

    Writes a cache_manifest.json recording the current versions. On the next
    call, if stored versions differ from current, all .engine and .timing files
    are deleted so ORT/TRT will recompile fresh engines.
    """
    import json

    manifest_path = engine_cache_dir / "cache_manifest.json"

    try:
        import tensorrt as _trt
        current_trt = _trt.__version__
    except Exception:
        current_trt = "unavailable"
    current = {"trt_version": current_trt, "ort_version": ort.__version__}

    if manifest_path.exists():
        try:
            stored = json.loads(manifest_path.read_text())
        except Exception:
            stored = {}
        if stored != current:
            logger.warning(
                f"TRT engine cache version mismatch "
                f"(stored={stored}, current={current}). "
                f"Deleting stale engines in {engine_cache_dir} — "
                f"they will be recompiled on this run."
            )
            for stale in engine_cache_dir.glob("*.engine"):
                stale.unlink(missing_ok=True)
            for stale in engine_cache_dir.glob("*.timing"):
                stale.unlink(missing_ok=True)

    manifest_path.write_text(json.dumps(current, indent=2))


def _trt_dynamic_batch_profile(
    *,
    onnx_path: str,
    max_batch_size: int,
) -> dict[str, str]:
    """Build TensorRT optimization profile shape strings.

    TRT requires explicit min/opt/max shapes when any input dim is dynamic.
    Pins H/W from the ONNX and lets batch range from 1 to max_batch_size.
    """
    model = onnx.load(onnx_path)
    inp = model.graph.input[0]
    name = inp.name
    dims = inp.type.tensor_type.shape.dim
    if dims[0].HasField("dim_value") and dims[0].dim_value > 0:
        return {}  # Static-batch models retain their declared shape contract.
    fixed_shape = []
    for i, d in enumerate(dims):
        if i == 0:
            continue
        if d.HasField("dim_value") and d.dim_value > 0:
            fixed_shape.append(int(d.dim_value))
        else:
            logger.warning(
                f"TRT profile: input dim {i} of {name!r} is non-static; "
                f"skipping dynamic-batch profile."
            )
            return {}
    fixed_str = "x".join(str(x) for x in fixed_shape)
    min_str = f"{name}:1x{fixed_str}"
    opt_str = f"{name}:{max_batch_size}x{fixed_str}"
    max_str = f"{name}:{max_batch_size}x{fixed_str}"
    logger.info(
        f"TRT optimization profile for {name!r}: "
        f"min={min_str.split(':')[1]}, opt={opt_str.split(':')[1]}, "
        f"max={max_str.split(':')[1]}"
    )
    return {
        "trt_profile_min_shapes": min_str,
        "trt_profile_opt_shapes": opt_str,
        "trt_profile_max_shapes": max_str,
    }


def build_tuned_ort_session(
    *,
    onnx_path: str,
    provider: ExecutionProviderName,
    engine_cache_dir: Path | None = None,
    fp16: bool = True,
    log_label: str = "model",
    max_batch_size: int | None = None,
    trt_set_batch_profile: bool = False,
    gpu_mem_limit: int = 2 * 1024 * 1024 * 1024,
    device_id: int = 0,
    coreml_options: dict | None = None,
    intra_op_num_threads: int | None = None,
    cuda_use_tf32: bool | None = None,
) -> ort.InferenceSession:
    """Construct an ORT session with explicit SessionOptions + provider options.

    Args:
        onnx_path: Path to the ONNX model file (caller is responsible for any
                   graph surgery like dynamic-batch rewriting before passing).
        provider: Which execution provider to request.
        engine_cache_dir: TRT engine cache directory (defaults to
                          ~/.cache/skellytracker/trt_engines).
        fp16: Enable FP16 mode for TRT.
        log_label: Human-readable label for log messages.
        max_batch_size: When set with trt_set_batch_profile=True, configures
                        TRT optimization profile for this batch range.
        trt_set_batch_profile: If True, set TRT dynamic-batch optimization
                               profile. Requires max_batch_size to be set.
        gpu_mem_limit: GPU memory limit in bytes for CUDA EP arena (0 = no limit, for the CUDA pack only).
        intra_op_num_threads: Explicit thread budget (0 = ORT automatic).
            None uses automatic CPU threading or one accelerator host thread.
    """
    if provider == "cuda" and cuda_is_a_pack():
        from skellytracker.core.eps import build_session

        options = {} if cuda_use_tf32 is None else {"use_tf32": "1" if cuda_use_tf32 else "0"}
        if gpu_mem_limit:
            options["arena.max_mem"] = str(gpu_mem_limit)
        return build_session(onnx_path, execution_provider="cuda", ep_options=options)[0]

    if engine_cache_dir is None:
        engine_cache_dir = _default_engine_cache_dir()

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_num_threads is not None and intra_op_num_threads < 0:
        raise ValueError("intra_op_num_threads must be nonnegative")
    sess_options.intra_op_num_threads = (
        intra_op_num_threads if intra_op_num_threads is not None else (0 if provider == "cpu" else 1)
    )
    sess_options.inter_op_num_threads = 1
    if provider == "cpu":
        # Let ORT use the available cores, but release idle workers between
        # detector and pose inference so their separate pools do not compete.
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    if trt_set_batch_profile:
        engine_cache_dir = engine_cache_dir / "dynbatch_v1" / f"batch_{max_batch_size}"

    if provider == "trt":
        engine_cache_dir.mkdir(parents=True, exist_ok=True)
        validate_engine_cache(engine_cache_dir)

    providers: list[tuple[str, dict] | str] = []
    if provider == "trt":
        trt_options: dict[str, Any] = {
            "device_id": device_id,
            "trt_fp16_enable": fp16,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(engine_cache_dir),
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": str(engine_cache_dir),
            "trt_max_workspace_size": 2 * 1024 * 1024 * 1024,
        }
        if trt_set_batch_profile and max_batch_size is not None:
            trt_options.update(
                _trt_dynamic_batch_profile(
                    onnx_path=onnx_path,
                    max_batch_size=max(1, max_batch_size),
                )
            )
        providers.append(("TensorrtExecutionProvider", trt_options))
        providers.append(("CUDAExecutionProvider", cuda_provider_options(gpu_mem_limit=gpu_mem_limit, device_id=device_id, use_tf32=cuda_use_tf32)))
        providers.append("CPUExecutionProvider")
    elif provider == "cuda":
        providers.append(("CUDAExecutionProvider", cuda_provider_options(gpu_mem_limit=gpu_mem_limit, device_id=device_id, use_tf32=cuda_use_tf32)))
        providers.append("CPUExecutionProvider")
    elif provider == "coreml":
        # CoreML EP uses Metal on Apple Silicon. Dynamic batch dims crash CoreML
        # (SIGSEGV), so callers must use batch_size=1 (RTMPoseSession enforces
        # this via supports_batching=False). fp16 is also unsupported by CoreML.
        if coreml_options:
            providers.append(("CoreMLExecutionProvider", coreml_options))
        else:
            providers.append("CoreMLExecutionProvider")
        providers.append("CPUExecutionProvider")
    elif provider == "directml":
        logger.warning(
            "DirectML support is experimental and has not been tested on real hardware. "
            "Proceeding, but results may vary."
        )
        providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")
    else:
        providers.append("CPUExecutionProvider")

    provider_names = [p if isinstance(p, str) else p[0] for p in providers]
    logger.info(
        "Building ORT session: label=%r  requested provider=%r  device_id=%d  providers=%s",
        log_label, provider, device_id, provider_names,
    )

    if provider == "trt":
        logger.info(
            "  [%s] requesting TRT on device_id=%d (engine cache: %s) -- "
            "first-run compilation can take 1-5 minutes; subsequent runs load from cache instantly.",
            log_label, device_id, engine_cache_dir,
        )

    t0 = time.perf_counter()
    session = ort.InferenceSession(
        path_or_bytes=onnx_path,
        sess_options=sess_options,
        providers=providers,
    )
    elapsed_s = time.perf_counter() - t0
    actual = session.get_providers()
    actual_string = ", ".join(map(str, actual))
    logger.info(
        "  [%s] session ready in %.1fs  device_id=%d  active providers: %s",
        log_label, elapsed_s, device_id, actual_string,
    )

    # ORT silently drops an EP whose shared library fails to load: it keeps
    # listing the EP in `get_available_providers()` (that list is baked in at
    # build time, not probed), accepts it in the `providers=` argument, then
    # constructs the session on the next provider in the list. Nothing above
    # this point can detect that -- every log line so far reports what we
    # *asked* for. Compare against what we actually got and say so loudly.
    requested_ep = _PROVIDER_EP_NAME.get(provider)
    if requested_ep is not None and requested_ep not in actual:
        hint = ""
        if provider == "trt":
            hint = (
                " TensorRT libraries are most likely missing from the DLL search path "
                "(onnxruntime_providers_tensorrt.dll needs nvinfer_10.dll and "
                "nvonnxparser_10.dll) -- install the `onnx-trt` extra."
            )
        logger.warning(
            "  [%s] EXECUTION PROVIDER FELL BACK: requested %r (%s) but the session is "
            "running on [%s]. Inference will still work, but every %r-specific option "
            "passed here (fp16=%s, engine cache, batch profile) is being ignored.%s",
            log_label, provider, requested_ep, actual_string, provider, fp16, hint,
        )
    elif provider == "trt" and elapsed_s > 30:
        logger.info(
            "  [%s] TRT engine compiled and cached to %s -- next run will load in seconds.",
            log_label, engine_cache_dir,
        )
    return session


def probe_supports_batch(session: ort.InferenceSession, label: str = "") -> bool:
    """Return True if the session's first input has a dynamic (or > 1) batch dim."""
    try:
        first_input_shape = session.get_inputs()[0].shape
    except Exception:
        return True
    if not first_input_shape:
        return True
    batch_dim = first_input_shape[0]
    if isinstance(batch_dim, str):
        return True
    supports = int(batch_dim) > 1
    if not supports:
        logger.debug(
            f"{label!r} ONNX model has static batch_size={batch_dim}; "
            f"per-image inference will be used."
        )
    return supports


def session_run_batched(
    session: ort.InferenceSession,
    batch: NDArray,
    *,
    input_name: str | None = None,
    output_names: list[str] | None = None,
) -> list[NDArray]:
    """Run an ORT session with a batched input.

    Prefer passing *input_name* and *output_names* (cached at session build
    time) to avoid per-frame graph-metadata traversal overhead.
    """
    if input_name is None:
        input_name = session.get_inputs()[0].name
    if output_names is None:
        output_names = [o.name for o in session.get_outputs()]
    return session.run(output_names, {input_name: batch})


_DYNBATCH_PARAM = "N"
_DYNBATCH_SUFFIX = ".dynbatch.onnx"


def ensure_dynamic_batch_onnx(
    src_path: str | Path,
    dst_path: str | Path | None = None,
) -> Path:
    """Rewrite an ONNX model to accept dynamic batch sizes.

    Changes ``dim[0]`` from a static ``dim_value=1`` to the symbolic
    ``dim_param="N"`` on the first graph input and all graph outputs.

    **No Reshape surgery is performed.**  Models whose graph contains
    Reshape nodes that hardcode ``batch=1`` will continue to fail.
    For YOLOX-style models see ``_yolox_dynamic_batch.py`` for the full
    Reshape fixup pipeline.

    Parameters
    ----------
    src_path : Path
        Path to the static-batch ONNX model.
    dst_path : Path or None
        Where to write the modified model.  Defaults to
        ``<src_stem>.dynbatch.onnx`` in the same directory.

    Returns
    -------
    Path
        Path to the dynamic-batch model (cached if it already exists).
    """
    import onnx

    src = Path(src_path)
    dst = Path(dst_path) if dst_path else src.with_suffix("").with_suffix(_DYNBATCH_SUFFIX)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        logger.info(f"Using cached dynamic-batch model: {dst}")
        return dst

    logger.info(f"Rewriting static-batch ONNX → dynamic batch: {src}")
    model = onnx.load(str(src))

    # --- Symbolize batch dim on first input ---
    graph = model.graph
    if graph.input:
        _symbolize_batch_dim(graph.input[0])

    # --- Symbolize batch dim on all outputs ---
    for out in graph.output:
        _symbolize_batch_dim(out)

    onnx.save(model, str(dst))
    logger.info(f"Dynamic-batch model written: {dst}")
    return dst


def _symbolize_batch_dim(value_info) -> None:
    """Replace a hard ``dim_value=1`` on the leading axis with ``dim_param='N'``."""
    tensor_type = value_info.type.tensor_type
    shape = tensor_type.shape
    if not shape.dim:
        return
    leading = shape.dim[0]
    if leading.HasField("dim_value") and leading.dim_value == 1:
        leading.ClearField("dim_value")
        leading.dim_param = _DYNBATCH_PARAM
    elif not leading.HasField("dim_param"):
        leading.dim_param = _DYNBATCH_PARAM


def ensure_cuda_dlls_loaded() -> None:
    """Make NVIDIA CUDA/cuDNN DLLs loadable, exactly as OnnxSession does.

    On Windows, OnnxSession's helper first adds the pip-installed
    ``nvidia/*/bin`` directories; every platform then runs ``ort.preload_dlls()``.
    """
    if sys.platform == "win32":
        # Imported here because onnx_session imports this module at load time.
        from skellytracker.core.sessions.onnx_session import _load_nvidia_dlls_on_windows

        _load_nvidia_dlls_on_windows()
    ort.preload_dlls()
