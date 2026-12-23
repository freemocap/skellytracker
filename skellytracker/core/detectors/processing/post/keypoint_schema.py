"""The run-time rules of the keypoint schema: missing keypoints and derived points (section `post.keypoint.schema`)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


def mark_missing(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the rule of a missing keypoint, after the decode and the unprojection.

    Implements: post.keypoint.schema

    `keypoints` has the shape (..., P, D) and `scores` has the shape (..., P). A keypoint with a
    score `<= 0` or a NaN score is missing: each coordinate becomes NaN and the score becomes 0.
    The results are new float arrays. A host compares the scores with its thresholds after this
    rule.
    """
    points = np.array(keypoints, dtype=np.result_type(keypoints.dtype, np.float32))
    marked = np.array(scores, dtype=np.result_type(scores.dtype, np.float32))
    missing = ~(marked > 0)  # A comparison with NaN is false, so a NaN score is missing too.
    points[missing] = np.nan
    marked[missing] = 0
    return points, marked


@dataclass(frozen=True)
class DerivedPoint:
    """One entry of `keypoint.derived_points`, with the columns of its sources."""

    sources: NDArray[np.intp]
    weights: NDArray[np.float64] | None
    """`(S, 1)` for a weighted sum. None for the mean of the sources, which is a copy when there is one source."""


def prepare_derived_points(point_names: Sequence[str], derived: Mapping[str, Any]) -> tuple[DerivedPoint, ...]:
    """Return the entries of `derived` (`KeypointSpec.derived_points`) for keypoints in the order of `point_names`.

    A name is the keypoint with that name, a list is the unweighted mean of its keypoints, and a map is
    the weighted sum with the weights as given.
    """
    index = {name: position for position, name in enumerate(point_names)}
    return tuple(
        DerivedPoint(
            np.array([index[name] for name in ([entry] if isinstance(entry, str) else entry)], dtype=np.intp),
            np.array(list(entry.values()), dtype=np.float64)[:, None] if isinstance(entry, Mapping) else None,
        )
        for entry in derived.values()
    )


def apply_derived_points(
    keypoints: np.ndarray, scores: np.ndarray, prepared: Sequence[DerivedPoint], present: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute prepared derived points. `derived_points` gives the rules and the shapes."""
    out_points = np.empty((*keypoints.shape[:-2], len(prepared), keypoints.shape[-1]), dtype=keypoints.dtype)
    out_scores = np.empty((*scores.shape[:-1], len(prepared)), dtype=scores.dtype)
    for position, entry in enumerate(prepared):
        sources = keypoints[..., entry.sources, :]
        point = sources.mean(axis=-2) if entry.weights is None else (sources * entry.weights).sum(axis=-2)
        missing = ~present[..., entry.sources].all(axis=-1)
        point[missing] = np.nan
        out_points[..., position, :] = point
        out_scores[..., position] = np.where(missing, 0, scores[..., entry.sources].min(axis=-1))
    return out_points, out_scores


def derived_points(
    keypoints: np.ndarray,
    scores: np.ndarray,
    point_names: Sequence[str],
    derived: Mapping[str, Any],
    present: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the derived points of `keypoint.derived_points`, in the order of the map.

    Implements: post.keypoint.schema

    `keypoints` (..., P, D) and `scores` (..., P) are the results of `mark_missing`, in the order
    of `point_names`. `derived` is `KeypointSpec.derived_points` (`prepare_derived_points`). A derived
    point is missing when a source is missing: its coordinates are NaN and its score is 0. If not, its
    score is the minimum of the scores of its sources. Returns the
    coordinates (..., N, D) and the scores (..., N).

    `present` (..., P) tells which keypoints are not missing. With None, a keypoint is present when
    its score is `> 0`. Give it when `scores` are mapped scores: a mapped score of a present
    keypoint can be exactly 0 in float32 (`post.keypoint.score_map`).
    """
    if present is None:
        present = scores > 0
    return apply_derived_points(keypoints, scores, prepare_derived_points(point_names, derived), present)
