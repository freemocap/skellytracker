"""The decode of `selection: top_k` for one image (section `post.object.selection.top_k`).

The model gives class logits for each row. The activation and each score comparison are in float32.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from skellytracker.core.detectors.processing.post.object_decode import (
    filter_classes,
    score_order,
    to_model_boxes,
    unproject_and_filter,
)
from skellytracker.core.detectors.processing.pre.preprocess import ResizeGeometry
from skellytracker.core.model_spec.model import ObjectDecodeSpec


def decode_top_k(
    boxes: Any,
    class_logits: Any,
    decode: ObjectDecodeSpec,
    classes: Sequence[str | None],
    input_size: Sequence[int],
    geometry: ResizeGeometry | None,
    min_score: float | None = None,
) -> dict[str, np.ndarray]:
    """Run the decode of `selection: top_k` for one image. Return `rows`, `scores`, `class_indices` and `boxes`.

    Implements: post.object.selection.top_k

    `boxes` are the `(Q, 4)` boxes of the primary output, in `box_format` and `box_space`.
    `class_logits` are `(Q, C)`: the class axis is last. `classes` is `object.classes`. `input_size`
    is `(height, width)` of the model input. `min_score` is the value of the caller for the last
    filter. With `None`, it is `object.decode.min_score`.

    The `top_k` best (row, class) pairs of the image stay, then the class filter drops pairs. So the
    result can have fewer than `top_k` pairs. One row can stay with several classes. No NMS runs.

    `rows` are the input rows in output order. The boxes are xyxy in source pixels. With no
    `geometry`, the unprojection, the clamp and the size filter do not run, and the boxes stay in
    model-input pixels.
    """
    if decode.top_k is None:
        raise ValueError("the decode of selection: top_k needs object.decode.top_k")
    scores = np.asarray(class_logits, dtype=np.float32)
    box = np.asarray(boxes).reshape(-1, 4)
    if scores.ndim != 2 or scores.shape[0] != box.shape[0]:
        raise ValueError(f"class_logits must have the shape ({box.shape[0]}, C), not {scores.shape}")
    if decode.score_activation == "sigmoid":
        with np.errstate(over="ignore"):  # a large negative logit gives inf, and the score 0
            scores = np.float32(1) / (np.float32(1) + np.exp(-scores))
    pairs = score_order(scores)[: decode.top_k]
    rows, indexes = np.divmod(pairs, scores.shape[1])
    class_indices = filter_classes(indexes, classes, decode.keep_classes)
    kept = class_indices >= 0
    rows, class_indices = rows[kept], class_indices[kept]
    score = scores[rows, class_indices].astype(np.float64)
    positions, out_boxes = unproject_and_filter(to_model_boxes(box[rows], decode, input_size), score, decode, geometry, min_score)
    return {"rows": rows[positions], "scores": score[positions], "class_indices": class_indices[positions], "boxes": out_boxes}
