"""The `cuda` choice of the old `Tracker` on the CUDA EP pack that `skellytracker-eps install cuda` installs.

An ONNX Runtime build with its own CUDA EP does not use this module: `is_active()` is then false.

The old `Tracker` is a reference to upstream, so a failed trial run of `verify()` does not stop it (ADR-V7NW).
"""

import onnxruntime as ort

from skellytracker.core import eps
from skellytracker.core.eps import gate, registration, store
from skellytracker.core.errors import EpUnavailableError
from skellytracker.core.system.host import probe_host


def is_active() -> bool:
    """True when ONNX Runtime has no built-in CUDA EP: `cuda` then runs on the pack."""
    # A registered pack is also in `get_available_providers()`, so that list alone does not show a built-in EP.
    return (any(ep.ep_key == "cuda" for ep in registration.registered())
            or "CUDAExecutionProvider" not in ort.get_available_providers())


def problem() -> str | None:
    """Why the pack cannot run on this system, or None when it can. It registers the pack in this process."""
    try:
        with gate.without_trials():
            eps.check_start("cuda")
        eps.ensure_registered("cuda")
    except (EpUnavailableError, OSError) as error:  # OSError: on Linux, a library of the pack does not load
        return str(error)
    return None


def open_model(onnx_path: str, *, gpu_mem_limit: int | None, use_tf32: bool | None,
               intra_op_num_threads: int | None) -> ort.InferenceSession:
    """Open a session on the pack. It selects the GPU with the most VRAM. A `gpu_mem_limit` of None or 0 is no limit."""
    options = {} if use_tf32 is None else {"use_tf32": "1" if use_tf32 else "0"}
    if gpu_mem_limit:
        options["arena.max_mem"] = str(gpu_mem_limit)
    with gate.without_trials():
        return eps.build_session(onnx_path, execution_provider="cuda", ep_options=options, intra_op_num_threads=intra_op_num_threads)[0]


def warn_when_a_gpu_is_not_used() -> None:
    """Log one warning for each process when the CPU was selected on a system with an NVIDIA GPU: the reason and the command that helps."""
    gpus = [gpu for gpu in probe_host().gpus if gpu.vendor == "nvidia"]
    if not gpus:
        return
    catalog = eps.load_catalog()
    floors = [catalog.floors_reason(catalog.pack("cuda"), gpu) for gpu in gpus]
    if not is_active():
        reason = "The CUDA EP of this ONNX Runtime build does not load."
    elif None in floors:
        reason = problem()
    else:  # an install alone does not help
        code, text = floors[0]
        reason = f"For CUDA, {text}." + (" Update the driver, then run `skellytracker-eps install cuda`." if code == "driver-too-old" else "")
    store.warn_once("cuda-pack", f"The Tracker runs on the CPU, but this system has an NVIDIA GPU. {reason}")
