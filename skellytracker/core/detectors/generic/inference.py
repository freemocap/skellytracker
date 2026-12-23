"""The run of the generic detectors: the preprocess, the batch loop through a session with any batch form, and the decode."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor
from skellytracker.core.eps.session import run_session
from skellytracker.core.model_spec.model import SidecarModel


def session_batch(session: Any) -> int | None:
    """Return the fixed batch of a session: dim 0 of its first input. None is a dynamic batch."""
    batch = session.get_inputs()[0].shape[0]
    return batch if isinstance(batch, int) and batch > 0 else None


def run_batches(session: Any, sidecar: SidecarModel, tensors: Sequence[np.ndarray] | np.ndarray) -> dict[str, np.ndarray]:
    """Run N input tensors, one for each image or crop. Return each output by name, with N rows.

    Implements: common.outputs

    `tensors` is the batch of `BatchPreprocessor` (N items on axis 0), or a sequence of N tensors.
    The function feeds the tensors to the input `input.name`, in their dtype: the preprocess
    gives the `input.dtype` of the precision. It reads each output by its `outputs[].name`. A
    session with a fixed batch runs groups of that batch. Zero tensors fill the last group, and
    their output rows go. A session with a dynamic batch runs the N tensors in one call. A float16
    output becomes float32, which changes no value. `tensors` must hold one tensor or more. An
    out-of-memory error of the session raises `VRAMExhaustionError`, with no retry. Each session
    call ends before the function returns, and no output shares memory with `tensors`.
    """
    names = [output.name for output in sidecar.outputs]
    stacked = tensors if isinstance(tensors, np.ndarray) else np.stack(tensors)
    batch = session_batch(session) or len(stacked)
    parts: list[list[np.ndarray]] = []
    for start in range(0, len(stacked), batch):
        group = stacked[start : start + batch]
        count = len(group)
        if count < batch:
            group = np.concatenate([group, np.zeros((batch - count, *group.shape[1:]), dtype=group.dtype)])
        parts.append([output[:count] for output in run_session(session, names, {sidecar.input.name: group})])
    return _joined(names, parts)


@dataclass
class GenericDetector:
    """The parts that the generic object detector and the generic keypoint detector share: the model, its session and the run.

    `sidecar`, `size` and `precision` give each parameter. `session` is an ONNX Runtime session of
    the artifact of that size and precision, with any batch. The result of a call does not depend
    on an earlier call. The detector uses one input batch again at each call (`BatchPreprocessor`),
    so its preprocess and its model run are one call at a time.
    """

    sidecar: SidecarModel
    size: str
    precision: str
    session: Any
    _preprocessor: Any = field(default=None, init=False, repr=False, compare=False)
    _lock: Any = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def _run(
        self, images: Sequence[np.ndarray], rois: Sequence[Sequence[Any]] | None, decode: Callable[[Any, list[Any]], Any],
        timer: Callable[[str, int, int], None] | None,
    ) -> Any:
        """Return `decode(outputs, geometries)` of the images. With no image, the model does not run: it is `decode(None, [])`.

        `timer` gets `(span, start_ns, end_ns)` for the spans `preprocess`, `inference` and
        `postprocess` of a call that runs the model, on the clock `perf_counter_ns`.
        """
        # A local reference: a `close` from an other thread does not stop a call that started.
        session = self.session
        if session is None:
            raise RuntimeError(f"the detector of {self.sidecar.model_id} is closed")
        if not images:
            return decode(None, [])
        clock = time.perf_counter_ns
        with self._lock:  # the next call writes into the batch: the model run ends in the lock
            marks = [clock()]
            if self._preprocessor is None:
                self._preprocessor = BatchPreprocessor(self.sidecar, self.size, self.precision)
            batch, geometries = self._preprocessor.preprocess(images, rois)
            marks.append(clock())
            outputs = run_batches(session, self.sidecar, batch)
            marks.append(clock())
        found = decode(outputs, geometries)
        marks.append(clock())
        if timer is not None:
            for index, span in enumerate(("preprocess", "inference", "postprocess")):
                timer(span, marks[index], marks[index + 1])
        return found

    def close(self) -> None:
        """Release the session. A `detect` call that runs on an other thread ends normally. A later call raises `RuntimeError`."""
        self.session = None


def _joined(names: list[str], parts: list[list[np.ndarray]]) -> dict[str, np.ndarray]:
    # shortcut: the groups of one output must have one shape after dim 0, which each implemented
    # decode gives; a decode with a row count for each image must return the groups apart.
    joined = [np.concatenate(group_outputs) for group_outputs in zip(*parts, strict=True)]
    return {
        name: (output.astype(np.float32) if output.dtype == np.float16 else output)
        for name, output in zip(names, joined, strict=True)
    }
