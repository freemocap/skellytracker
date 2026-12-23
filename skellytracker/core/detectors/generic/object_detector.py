"""The generic object detector: one object model of the sidecar spec, on a batch of images."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any  # noqa: F401 - beartype reads the inherited hints here

import numpy as np

from skellytracker.core.detectors.generic.inference import GenericDetector
from skellytracker.core.detectors.processing.post.object_selection_nms import decode_nms
from skellytracker.core.detectors.processing.post.object_selection_top_k import (
    decode_top_k,
)
from skellytracker.core.detectors.processing.pre.preprocess import ResizeGeometry
from skellytracker.core.model_spec.model import ObjectDecodeSpec, SidecarModel

_PRIMARY = ("packed_detections", "boxes")


@dataclass(frozen=True)
class ObjectDetections:
    """The final detections of one image, in descending score order.

    `boxes` are (N, 4) xyxy in source pixels, float64. `scores` are (N,) float64.
    `class_indices` are (N,) int64 indexes into `object.classes`.
    """

    boxes: np.ndarray
    scores: np.ndarray
    class_indices: np.ndarray


def read_object_outputs(
    outputs: Mapping[str, np.ndarray], sidecar: SidecarModel, decode: ObjectDecodeSpec
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return the boxes (B, Q, 4), the scores (B, Q) and the class indexes (B, Q) of the object outputs.

    Implements: post.object.outputs

    `outputs` maps each output name to its tensor. The primary output is the one that
    `boxes_output` names, else the one output with the semantic `packed_detections` or `boxes`. The
    boxes of a `packed_detections` output are `fields[0:4]`. The scores are the `score_field`
    column or the `scores_output` tensor, else None. The class indexes are the `class_field`
    column, else None: the sidecar then has no class source in the rows.
    """
    primary = next(
        spec for spec in sidecar.outputs
        if spec.semantic in _PRIMARY and decode.boxes_output in (None, spec.name)
    )
    rows = outputs[primary.name]
    fields = primary.fields or []
    scores = classes = None
    if decode.score_field is not None:
        scores = rows[..., fields.index(decode.score_field)]
    elif decode.scores_output is not None:
        scores = outputs[decode.scores_output]
    if decode.class_field is not None:
        classes = rows[..., fields.index(decode.class_field)]
    return rows[..., :4], scores, classes


def decode_objects(
    outputs: Mapping[str, np.ndarray],
    sidecar: SidecarModel,
    decode: ObjectDecodeSpec,
    geometries: Sequence[ResizeGeometry],
    min_score: float | int | None = None,
) -> list[ObjectDetections]:
    """Decode the object outputs of a batch of images with the mode of `decode.selection`.

    Implements: post.object.decode

    `geometries` holds the resize geometry of each image. `min_score` is the value of the caller
    for the last filter. With None, it is `decode.min_score`. `selection: none` has no decode.
    """
    if decode.selection == "none":
        raise ValueError("this release has no decode for object.decode.selection: none")
    boxes, scores, classes = read_object_outputs(outputs, sidecar, decode)
    logits = None
    if decode.selection == "top_k":
        spec = next(spec for spec in sidecar.outputs if spec.name == decode.class_logits_output)
        logits = np.moveaxis(outputs[spec.name], spec.class_axis, -1)
    elif scores is None:
        raise ValueError("selection: nms needs a score source: score_field or scores_output")
    results = []
    for index, geometry in enumerate(geometries):
        if logits is not None:
            found = decode_top_k(
                boxes[index], logits[index], decode, sidecar.object.classes, geometry.input_size, geometry, min_score,
            )
        else:
            found = decode_nms(
                boxes[index], scores[index], None if classes is None else classes[index],
                decode, sidecar.object.classes, geometry.input_size, geometry, min_score,
            )
        results.append(ObjectDetections(found["boxes"], found["scores"], found["class_indices"]))
    return results


@dataclass
class GenericObjectDetector(GenericDetector):
    """One object model: the sidecar preprocessing, the inference and the sidecar decode (`GenericDetector`).

    `decode` replaces `object.decode` of the sidecar when the caller changes fields of it.
    """

    decode: ObjectDecodeSpec | None = None

    def __post_init__(self) -> None:
        if "object_detector" not in self.sidecar.role or self.sidecar.object is None:
            raise ValueError(f"{self.sidecar.model_id} is not an object detector")
        if "keypoint_detector" in self.sidecar.role:
            raise ValueError(f"this release does not run {self.sidecar.model_id}: a model with both roles")
        self.sidecar.artifact(self.size, self.precision)  # an unknown size or precision is an error
        if self.decode is None:
            self.decode = self.sidecar.object.decode
        if self.decode.selection == "none":
            raise ValueError("this release has no decode for object.decode.selection: none")

    @property
    def classes(self) -> list[str | None]:
        return self.sidecar.object.classes

    def detect(
        self, images: Sequence[np.ndarray], min_score: float | int | None = None,
        timer: Callable[[str, int, int], None] | None = None,
    ) -> list[ObjectDetections]:
        """Return the detections of each image. An image is a host frame: uint8, BGR, (H, W, 3).

        `min_score` replaces `object.decode.min_score` in the last filter. `timer` is the argument of `GenericDetector._run`.
        """
        return self._run(
            images, None, lambda outputs, geometries: decode_objects(outputs, self.sidecar, self.decode, geometries, min_score) if geometries else [], timer
        )
