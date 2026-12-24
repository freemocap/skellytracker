"""The node ``smooth_boxes``: a One Euro filter on the box of each instance row.

Implements: node.smooth_boxes

The state of one camera is a tuple with one item for each row, or ``None`` at the start. An item is
``None`` (the row has no state), or ``(est, d, t_prev)`` with the corner estimates and their
derivatives.
"""
from __future__ import annotations

import math
from typing import Any

from skellytracker.core.pipelines._runtime.context import (
    TIMESTAMP_RULE,
    FrameContext,
    TimestampOrderError,
)
from skellytracker.core.pipelines.params import SmoothBoxesParams
from skellytracker.core.pipelines.values import InstanceBoxes, PortInfo

# The node clears its state on an empty input, so it gets it (Behaviour step 2).
READS_EMPTY: frozenset[str] = frozenset({"boxes"})


def output_info(
    node_id: str, params: SmoothBoxesParams, inputs: dict[str, PortInfo]
) -> tuple[dict[str, PortInfo], list[dict[str, Any]]]:
    """Return the facts of the output ``boxes``: those of the input.

    Implements: node.smooth_boxes
    """
    return {"boxes": inputs["boxes"]}, []


def _alpha(cutoff: float, dt: float) -> float:
    """Return 1 / (1 + 1 / (2 pi x cutoff x dt)) (node.smooth_keypoints, Behaviour step 7)."""
    return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))


def _one_euro_row(state: Any, roi: list[float], t: float, params: SmoothBoxesParams) -> tuple[Any, ...]:
    """Return the new state ``(est, d, t_prev)`` of one row for a present box (steps 5 and 6)."""
    cx, cy, w, h = roi[:4]
    corners = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
    if state is None or t - state[2] > params.reset_after_ms:
        return (corners, (0.0,) * 4, t)
    dt = (t - state[2]) / 1000.0
    if dt <= 0:
        raise TimestampOrderError(f"{TIMESTAMP_RULE}: timestamp_ms must increase from frame to frame")
    est, d = [], []
    for z, before, slope in zip(corners, state[0], state[1], strict=True):
        a_d = _alpha(params.filter.d_cutoff, dt)
        slope = a_d * (z - before) / dt + (1.0 - a_d) * slope
        a = _alpha(params.filter.min_cutoff + params.filter.beta * abs(slope), dt)
        est.append(a * z + (1.0 - a) * before)
        d.append(slope)
    # Step 6.2: exchange the estimates of two corners that crossed. The derivatives do not move.
    if est[0] > est[2]:
        est[0], est[2] = est[2], est[0]
    if est[1] > est[3]:
        est[1], est[3] = est[3], est[1]
    return (tuple(est), tuple(d), t)


def run(
    params: SmoothBoxesParams, inputs: dict[str, Any], state: Any, frame: FrameContext, infos: Any = None
) -> tuple[dict[str, InstanceBoxes], Any]:
    """Smooth the box of each row of one frame. Return the output and the new state.

    Implements: node.smooth_boxes
    """
    boxes: InstanceBoxes = inputs["boxes"]
    if frame.running_mode == "image":
        return {"boxes": boxes}, None
    count = len(boxes.present)
    if not boxes.present.any():
        return {"boxes": InstanceBoxes.empty(count)}, None  # step 2: an empty input clears the state of each row
    rows = list(state) if state is not None else [None] * count
    out = InstanceBoxes.empty(count)
    for i in range(count):
        if not boxes.present[i]:
            rows[i] = None  # step 4: a row that is not present clears its state
            continue
        roi = boxes.boxes[i].tolist()
        if frame.timestamp_ms is None:
            raise ValueError("the node smooth_boxes needs the timestamp_ms of the frame")
        rows[i] = _one_euro_row(rows[i], roi, frame.timestamp_ms, params)
        x1, y1, x2, y2 = rows[i][0]
        out.boxes[i] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1, roi[4])
        out.instance_score[i], out.class_index[i] = boxes.instance_score[i], boxes.class_index[i]
        out.present[i] = True
    return {"boxes": out}, tuple(rows)
