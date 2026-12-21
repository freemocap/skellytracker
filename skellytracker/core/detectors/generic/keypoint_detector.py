"""The generic keypoint detector: one keypoint model of the sidecar spec, on a batch of crops or images."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from skellytracker.core.detectors.generic.inference import run_batches
from skellytracker.core.detectors.generic.overlay import OverlayGroup, overlay_groups
from skellytracker.core.detectors.processing.post.keypoint_decode_simcc import (
    decode_simcc,
)
from skellytracker.core.detectors.processing.post.keypoint_schema import (
    derived_points,
    mark_missing,
)
from skellytracker.core.detectors.processing.post.keypoint_score_map import map_scores
from skellytracker.core.detectors.processing.post.unprojection import resize_inverse
from skellytracker.core.detectors.processing.pre.preprocess import (
    BatchPreprocessor,
    ResizeGeometry,
)
from skellytracker.core.model_spec.model import SidecarModel


@dataclass(frozen=True)
class KeypointDetections:
    """The keypoints of N crops or images, in source pixels.

    `keypoints` are (N, P, 2) float64 in the order of `keypoint.point_names`. `scores` (N, P) are
    the mapped scores in `[0, 1]` of the score map of the size (`post.keypoint.score_map`), and
    `raw_scores` (N, P) are the decode scores before the map. `derived_keypoints` (N, D, 2) and
    `derived_scores` (N, D) are in the order of `keypoint.derived_points`; a derived score is the
    minimum of the mapped scores of its sources. A missing point has NaN coordinates, the score 0
    and the raw score 0.
    """

    keypoints: np.ndarray
    scores: np.ndarray
    derived_keypoints: np.ndarray
    derived_scores: np.ndarray
    raw_scores: np.ndarray


@dataclass
class GenericKeypointDetector:
    """One keypoint model: the sidecar preprocessing, the inference and the sidecar decode.

    `sidecar`, `size` and `precision` give each parameter. `session` is an ONNX Runtime session of
    the artifact of that size and precision, with any batch. The detector has no score threshold:
    it applies only the rule of a missing keypoint. The result of a call does not depend on an
    earlier call. The detector uses one input batch again at each call (`BatchPreprocessor`), so
    its preprocess and its model run are one call at a time.
    """

    sidecar: SidecarModel
    size: str
    precision: str
    session: Any
    _preprocessor: Any = field(default=None, init=False, repr=False, compare=False)
    _lock: Any = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        keypoint = self.sidecar.keypoint
        if "keypoint_detector" not in self.sidecar.role or keypoint is None:
            raise ValueError(f"{self.sidecar.model_id} is not a keypoint detector")
        if "object_detector" in self.sidecar.role:
            raise ValueError(f"this release does not run {self.sidecar.model_id}: a model with both roles")
        if keypoint.decode.method != "simcc":
            raise ValueError(f"this release has no decode for keypoint.decode.method: {keypoint.decode.method}")
        self.sidecar.artifact(self.size, self.precision)  # an unknown size or precision is an error
        score_map = self.sidecar.sizes[self.size].score_map
        if score_map is None:
            raise ValueError(f"the size {self.size!r} of {self.sidecar.model_id} has no score_map (V-post.keypoint.score_map-1)")
        if score_map.groups and self.sidecar.point_groups is None:
            raise ValueError(f"{self.sidecar.model_id}: the score map has groups, but the sidecar has no point groups; load it with load_sidecar")

    @property
    def takes_crops(self) -> bool:
        """True for a top-down model: each input is an image with an ROI. A `bottom_up` model takes the full image."""
        return self.sidecar.keypoint.estimator_type != "bottom_up"

    @property
    def point_names(self) -> list[str]:
        return self.sidecar.keypoint.point_names

    @property
    def derived_names(self) -> list[str]:
        return list(self.sidecar.keypoint.derived_points)

    @property
    def overlay_groups(self) -> tuple[OverlayGroup, ...]:
        """The edge groups for drawing, from `keypoint.overlay` and `keypoint.skeletons`."""
        return overlay_groups(self.sidecar.keypoint)

    def detect(
        self, images: Sequence[np.ndarray], rois: Sequence[Sequence[Any]] | None = None,
        timer: Callable[[str, int, int], None] | None = None,
    ) -> KeypointDetections:
        """Return the keypoints of each crop of a top-down model, or of each image of a `bottom_up` model.

        An image is a host frame: uint8, BGR, (H, W, 3). For a top-down model, `rois[i]` is the ROI
        `(c_x, c_y, w, h, rotation)` in the pixels of `images[i]`, so an image with two ROIs is in
        `images` two times. A `bottom_up` model takes no `rois`.

        `timer` gets `(span, start_ns, end_ns)` for the spans `preprocess`, `inference` and
        `postprocess` of a call that runs the model, on the clock `perf_counter_ns`.
        """
        if self.takes_crops != (rois is not None):
            raise ValueError(f"an estimator_type {self.sidecar.keypoint.estimator_type} model {'needs' if self.takes_crops else 'takes no'} rois")
        if rois is not None and len(rois) != len(images):
            raise ValueError(f"images and rois need one length: {len(images)} and {len(rois)}")
        session = self._open_session()
        if not images:
            return self.decode_outputs(None, [])
        clock = time.perf_counter_ns
        with self._lock:  # the next call writes into the batch: the model run ends in the lock
            marks = [clock()]
            if self._preprocessor is None:
                self._preprocessor = BatchPreprocessor(self.sidecar, self.size, self.precision)
            batch, geometries = self._preprocessor.preprocess(images, rois)
            marks.append(clock())
            outputs = run_batches(session, self.sidecar, batch)
            marks.append(clock())
        found = self.decode_outputs(outputs, geometries)
        if timer is not None:
            marks.append(clock())
            for index, span in enumerate(("preprocess", "inference", "postprocess")):
                timer(span, marks[index], marks[index + 1])
        return found

    def decode_outputs(self, outputs: Mapping[str, np.ndarray] | None, geometries: Sequence[ResizeGeometry]) -> KeypointDetections:
        """Decode the model outputs of N crops or images. `geometries` holds the resize geometry of each, from `resize_geometry`.

        `outputs` maps each output name to its N rows, as `run_batches` gives them. It is None for no item.
        """
        keypoint = self.sidecar.keypoint
        count = len(keypoint.point_names)
        if not geometries:
            points, scores = np.zeros((0, count, 2)), np.zeros((0, count), np.float32)
        else:
            simcc = {
                spec.semantic: np.moveaxis(outputs[spec.name], spec.keypoint_axis, 1)
                for spec in self.sidecar.outputs if spec.semantic in ("simcc_x", "simcc_y")
            }
            decoded = decode_simcc(simcc["simcc_x"], simcc["simcc_y"], geometries[0].input_size)
            source = np.stack([resize_inverse(decoded["keypoints"][index], geometry) for index, geometry in enumerate(geometries)])
            points, scores = mark_missing(source, decoded["scores"])
        raw_scores = scores
        scores = map_scores(raw_scores, self.sidecar.sizes[self.size].score_map, self.sidecar.point_groups)
        derived, derived_scores = derived_points(points, scores, keypoint.point_names, keypoint.derived_points, present=raw_scores > 0)
        return KeypointDetections(points, scores, derived, derived_scores, raw_scores)

    def _open_session(self) -> Any:
        # A local reference: a `close` from an other thread does not stop a call that started.
        session = self.session
        if session is None:
            raise RuntimeError(f"the detector of {self.sidecar.model_id} is closed")
        return session

    def close(self) -> None:
        """Release the session. A `detect` call that runs on an other thread ends normally. A later call raises `RuntimeError`."""
        self.session = None
