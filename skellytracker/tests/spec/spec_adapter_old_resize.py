"""The adapter of the old resize functions for the vector suite of skellyspecs (`spec_adapter.py` holds the rules).

`letterbox_preprocess` and `fit_preprocess` are a second implementation of two sections, in the old
detectors. One adapter gives one implementation, so they have their own suite in `pyproject.toml`.
Delete this file with the old detectors.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from skellytracker.core.detectors.processing.image_preprocessing import (
    fit_preprocess,
    letterbox_preprocess,
)

SOURCE_VALUE = 200
LETTERBOX_PAD = 114


def letterbox_runner(function: Any, case: dict[str, Any]) -> dict[str, int] | None:
    """Run `letterbox_preprocess` on a flat image; None when it cannot run the case.

    The function reports only a scale factor, so the geometry is read from the
    padded image: the source value (200) differs from the padding (114). The
    function does not compute the Inverse.
    """
    params = case["params"]
    if "function" in case or params["pad_position"] != "top_left":
        return None  # the function has no Inverse and no `center`
    image = np.full(
        (case["input"]["src_h"], case["input"]["src_w"], 3),
        SOURCE_VALUE,
        dtype=np.uint8,
    )
    try:
        padded, _ratio = function(
            image, tuple(params["target_size"]), pad_value=LETTERBOX_PAD
        )
    except cv2.error:
        return None
    covered = (padded != LETTERBOX_PAD).any(axis=2)
    columns, rows = np.flatnonzero(covered.any(axis=0)), np.flatnonzero(
        covered.any(axis=1)
    )
    return {
        "n_w": len(columns),
        "n_h": len(rows),
        "left": int(columns[0]) if len(columns) else 0,
        "top": int(rows[0]) if len(rows) else 0,
    }


def _axis_extent(mask_axis: np.ndarray) -> tuple[int, int]:
    indexes = np.flatnonzero(mask_axis)
    return int(indexes[0]), int(indexes[-1])


def fit_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    """Run `fit_preprocess` on a flat image.

    A forward case gives the reported geometry, after a check that the warped
    image agrees with it. An `-inverse` case gives `model_xy` mapped through the
    inverted warp matrix of the function: the function has no Inverse. A
    `border` case gives pixel (0, 0), which is in the padding of each such case.
    """
    t_h, t_w = case["params"]["target_size"]
    src_w, src_h = case["input"]["src_w"], case["input"]["src_h"]
    image = np.full((src_h, src_w, 3), SOURCE_VALUE, dtype=np.uint8)
    if case.get("function") == "border":
        padded, _ = function(image, (t_h, t_w), pad_value=case["params"]["pad_value"])
        return {"border": padded[0, 0].tolist()}
    padded, (scale, left, top) = function(image, (t_h, t_w), pad_value=0)

    if case.get("function") == "inverse":
        matrix = np.array([[scale, 0, left], [0, scale, top]], dtype=float)
        model_x, model_y = case["input"]["model_xy"]
        source = cv2.invertAffineTransform(matrix) @ np.array([model_x, model_y, 1.0])
        return {"source_xy": source.tolist()}

    # The warped image agrees with the reported geometry. The edges blend with
    # the border, so allow the blend zone of one source pixel (`scale` pixels).
    assert padded.shape == (t_h, t_w, 3)
    margin = math.ceil(scale) + 1
    covered = (padded > 0).any(axis=2)
    for axis, size, start, length in ((0, t_w, left, src_w), (1, t_h, top, src_h)):
        first, last = _axis_extent(covered.any(axis=axis))
        low, high = max(start, 0.0), min(start + length * scale, size)
        assert math.floor(low) - margin <= first <= math.ceil(low) + 1
        assert math.floor(high) - 2 <= last <= math.ceil(high) + margin
    return {"scale": scale, "left": left, "top": top}


def run_case(section: str, case: dict[str, Any]) -> dict[str, Any]:
    result = fit_runner(fit_preprocess, case) if section == "pre.resize.fit" else letterbox_runner(letterbox_preprocess, case)
    if result is None:
        raise NotImplementedError("the function does not have this part of the section")
    return result
