"""The node ``associate``: a track id for each row of a ``keypoints`` value, for each camera.

Implements: node.associate
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from skellytracker.core.pipelines._runtime.context import FrameContext
from skellytracker.core.pipelines.config import AssociateParams
from skellytracker.core.pipelines.values import InstanceKeypoints, PortInfo

# An empty input is a frame with no present row: each track gets no match (Behaviour step 2).
READS_EMPTY: frozenset[str] = frozenset({"keypoints"})


@dataclass(frozen=True)
class Track:
    """One track of one camera. ``run`` makes new tracks and changes no track in place."""

    id: int
    xy: NDArray[np.float64]
    """``(P, 2)``: the points of the last matched row."""
    score: NDArray[np.float64]
    """``(P,)``: the scores of the last matched row."""
    box: NDArray[np.float64]
    """``(4,)``: the box ``(x1, y1, x2, y2)`` of the last matched row."""
    t: float
    """The ``timestamp_ms`` of the last match."""
    v: NDArray[np.float64]
    """``(2,)``: the velocity, in pixels per millisecond."""
    misses: int
    sides: tuple[int, ...]
    """The sides of the last ``side_vote_frames`` matches, the oldest first."""


@dataclass(frozen=True)
class AssociateState:
    """The state of one camera."""

    last_t: float
    tracks: tuple[Track, ...]
    """The tracks, in the order of their ids."""
    next_id: int


def output_info(
    node_id: str, params: AssociateParams, inputs: dict[str, PortInfo]
) -> tuple[dict[str, PortInfo], list[dict[str, Any]]]:
    """Return the facts of the output ``keypoints``: those of the input, with ``tracked``. Check V-node.associate-2.

    Implements: node.associate
    """
    info = inputs["keypoints"]
    if not info.sided and params.side_vote_frames != 1:
        raise ValueError(f"V-node.associate-2: {node_id}: the input is not a sided port, so side_vote_frames must be 1")
    return {"keypoints": dataclasses.replace(info, tracked=True)}, []


def _box(xy: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """The smallest upright box around the points that are not missing, or None (step 5)."""
    points = xy[~np.isnan(xy).any(axis=1)]
    return None if not len(points) else np.concatenate([points.min(axis=0), points.max(axis=0)])


def _iou(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - width * height
    return 0.0 if union <= 0.0 else float(width * height / union)


def _cost(params: AssociateParams, track: Track, t: float, xy: NDArray[np.float64], score: NDArray[np.float64], box: NDArray[np.float64]) -> float:
    """The match cost of a track, at its predicted place, and a candidate row (steps 6.1 to 6.4)."""
    dt = t - track.t
    move = track.v * dt if 0 < dt <= params.predict_max_gap_ms else np.zeros(2)
    box_cost = 1.0 - _iou(track.box + np.tile(move, 2), box)
    low = params.keypoint_min_score
    shared = (track.score >= low) & (score >= low) & ~np.isnan(track.xy).any(axis=1) & ~np.isnan(xy).any(axis=1)
    if not shared.any():
        return box_cost
    distance = np.linalg.norm(track.xy[shared] + move - xy[shared], axis=1).mean()
    point_cost = min(float(distance) / params.keypoint_distance_px, 1.0)
    return (params.iou_weight * box_cost + params.keypoint_weight * point_cost) / (params.iou_weight + params.keypoint_weight)


def run(
    params: AssociateParams, inputs: dict[str, Any], state: AssociateState | None, frame: FrameContext, infos: Any = None
) -> tuple[dict[str, InstanceKeypoints], AssociateState | None]:
    """Give each present row of one frame its track id, and vote its side. Return the output and the new state.

    Implements: node.associate

    The function refuses a ``timestamp_ms`` that does not increase with a ``ValueError`` that
    starts with ``V-node.associate-3``. It changes no state in place.
    """
    keypoints: InstanceKeypoints = inputs["keypoints"]
    if frame.running_mode == "image":
        return {"keypoints": keypoints}, None  # step 1
    t = frame.timestamp_ms
    if t is None:
        raise ValueError("the node associate needs the timestamp_ms of the frame")
    if state is not None and not t > state.last_t:
        raise ValueError("V-node.associate-3: timestamp_ms must increase from frame to frame")
    tracks = () if state is None else state.tracks
    next_id = 0 if state is None else state.next_id
    rows = [(i, box) for i in np.flatnonzero(keypoints.present) if (box := _box(keypoints.xy[i])) is not None]  # step 5
    owner: dict[int, Track | None] = dict.fromkeys(range(len(rows)))  # candidate index -> its matched track
    matched: set[int] = set()
    if tracks and rows:  # step 6.5: the Hungarian method, then the cost gate
        cost = np.array([[_cost(params, track, t, keypoints.xy[i], keypoints.score[i], box) for i, box in rows] for track in tracks])
        for k, r in zip(*linear_sum_assignment(cost), strict=True):
            if cost[k, r] <= params.max_match_cost:
                owner[int(r)] = tracks[k]
                matched.add(tracks[k].id)
    kept = [dataclasses.replace(track, misses=track.misses + 1) for track in tracks if track.id not in matched]  # step 6.6
    kept = [track for track in kept if track.misses <= params.max_age]
    track_ids = np.full(len(keypoints.present), -1, dtype=np.int64)
    side = keypoints.side.copy()  # type: ignore[union-attr]
    for r, (i, box) in enumerate(rows):
        old = owner[r]
        xy = keypoints.xy[i]
        v = np.zeros(2)
        if old is not None and 0 < t - old.t <= params.predict_max_gap_ms:  # step 7
            both = ~np.isnan(old.xy).any(axis=1) & ~np.isnan(xy).any(axis=1)
            if both.any():
                v = np.median(xy[both] - old.xy[both], axis=0) / (t - old.t)
        sides = () if old is None else old.sides
        if side[i] != -1:  # step 9: each row of a port that is not sided has -1, so its side stays
            sides = (*sides, int(side[i]))[-params.side_vote_frames:]
        if sides:
            side[i] = max(sides, key=sides.count)  # the most common side; `max` gives the oldest of the tied sides
        if old is None:  # step 6.7
            track_id, next_id = next_id, next_id + 1
        else:
            track_id = old.id
        track_ids[i] = track_id
        kept.append(Track(track_id, xy.copy(), keypoints.score[i].copy(), box, float(t), v, 0, sides))
    out = dataclasses.replace(keypoints, track_ids=track_ids, side=side)
    return {"keypoints": out}, AssociateState(float(t), tuple(sorted(kept, key=lambda track: track.id)), next_id)
