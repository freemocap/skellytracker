from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from skellytracker.core.data_primitives.observation import Observation
from skellytracker.core.parametric.camera_parameters import CameraParameters


@dataclass
class FitInputs:
    """Synchronized keypoint evidence for fitting one person's parametric model.

    C cameras, F frames, N named keypoints. Missing 2D/3D points are NaN with
    zero confidence. Monocular fitting is C == 1 with points_3d=None. points_3d
    are expected to be triangulated with outlier rejection upstream, in the same
    world frame and units as the camera extrinsics; world_unit_m converts those
    units to meters (0.001 for millimeters).
    """

    keypoint_names: tuple[str, ...]
    points_2d: NDArray[np.float64]       # (C, F, N, 2) distorted pixels
    confidence_2d: NDArray[np.float64]   # (C, F, N)
    cameras: tuple[CameraParameters, ...]
    timestamps_s: NDArray[np.float64]    # (F,)
    points_3d: NDArray[np.float64] | None = None      # (F, N, 3) world units
    confidence_3d: NDArray[np.float64] | None = None  # (F, N)
    world_unit_m: float = 1.0

    def __post_init__(self) -> None:
        n = len(self.keypoint_names)
        if self.points_2d.ndim != 4 or self.points_2d.shape[2:] != (n, 2):
            raise ValueError(f"points_2d must be (C, F, {n}, 2), got {self.points_2d.shape}")
        c, f = self.points_2d.shape[:2]
        if self.confidence_2d.shape != (c, f, n):
            raise ValueError(f"confidence_2d must be {(c, f, n)}, got {self.confidence_2d.shape}")
        if len(self.cameras) != c:
            raise ValueError(f"{len(self.cameras)} cameras supplied for {c} camera views")
        if self.timestamps_s.shape != (f,):
            raise ValueError(f"timestamps_s must be ({f},), got {self.timestamps_s.shape}")
        if f > 1 and not np.all(np.diff(self.timestamps_s) > 0):
            raise ValueError("timestamps_s must be strictly increasing")
        if self.points_3d is not None:
            if self.points_3d.shape != (f, n, 3):
                raise ValueError(f"points_3d must be {(f, n, 3)}, got {self.points_3d.shape}")
            if self.confidence_3d is None:
                self.confidence_3d = np.isfinite(self.points_3d).all(axis=-1).astype(np.float64)
            elif self.confidence_3d.shape != (f, n):
                raise ValueError(f"confidence_3d must be {(f, n)}, got {self.confidence_3d.shape}")
        elif self.confidence_3d is not None:
            raise ValueError("confidence_3d given without points_3d")
        if self.world_unit_m <= 0:
            raise ValueError("world_unit_m must be positive")

    @property
    def n_cameras(self) -> int:
        return self.points_2d.shape[0]

    @property
    def n_frames(self) -> int:
        return self.points_2d.shape[1]

    @property
    def n_keypoints(self) -> int:
        return len(self.keypoint_names)

    @property
    def has_3d(self) -> bool:
        return self.points_3d is not None

    def with_mean_keypoints(self, derived: Mapping[str, Sequence[str]]) -> FitInputs:
        """Append keypoints formed as the mean of existing ones, where they are absent.

        A derived point is observed only where all of its sources are; its
        confidence is the smallest source confidence. Names already present and
        names whose sources are not all present are skipped. Returns self if
        nothing is added; otherwise a new FitInputs with copied arrays.
        """
        columns = {name: i for i, name in enumerate(self.keypoint_names)}
        additions = [
            (name, [columns[source] for source in sources])
            for name, sources in derived.items()
            if name not in columns and sources and all(source in columns for source in sources)
        ]
        if not additions:
            return self
        new_2d = [self.points_2d[:, :, idx].mean(axis=2) for _, idx in additions]
        new_conf_2d = [self.confidence_2d[:, :, idx].min(axis=2) for _, idx in additions]
        points_3d, confidence_3d = self.points_3d, self.confidence_3d
        if points_3d is not None and confidence_3d is not None:
            points_3d = np.concatenate(
                [points_3d, np.stack([points_3d[:, idx].mean(axis=1) for _, idx in additions], axis=1)], axis=1
            )
            confidence_3d = np.concatenate(
                [confidence_3d, np.stack([confidence_3d[:, idx].min(axis=1) for _, idx in additions], axis=1)],
                axis=1,
            )
        confidence_2d = np.concatenate([self.confidence_2d, np.stack(new_conf_2d, axis=2)], axis=2)
        points_2d = np.concatenate([self.points_2d, np.stack(new_2d, axis=2)], axis=2)
        confidence_2d[~np.isfinite(points_2d).all(axis=-1)] = 0.0
        if points_3d is not None and confidence_3d is not None:
            confidence_3d[~np.isfinite(points_3d).all(axis=-1)] = 0.0
        return FitInputs(
            keypoint_names=self.keypoint_names + tuple(name for name, _ in additions),
            points_2d=points_2d,
            confidence_2d=confidence_2d,
            cameras=self.cameras,
            timestamps_s=self.timestamps_s.copy(),
            points_3d=points_3d,
            confidence_3d=confidence_3d,
            world_unit_m=self.world_unit_m,
        )

    @classmethod
    def from_observations(
        cls,
        per_camera_observations: Sequence[Sequence[Observation]],
        stage_name: str,
        cameras: Sequence[CameraParameters],
        *,
        timestamps_s: NDArray[np.float64] | None = None,
        fps: float | None = None,
        keypoint_names: tuple[str, ...] | None = None,
        points_3d: NDArray[np.float64] | None = None,
        confidence_3d: NDArray[np.float64] | None = None,
        world_unit_m: float = 1.0,
    ) -> FitInputs:
        """Pack synchronized Tracker observations into dense arrays.

        per_camera_observations[c][f] must refer to the same instant for every c.
        Keypoint names default to the first schema found for stage_name; each
        distinct source schema is indexed once and then copied as whole arrays.
        Timestamps come from timestamps_s, else from fps and frame order.
        """
        if not per_camera_observations:
            raise ValueError("At least one camera's observations are required")
        n_frames = len(per_camera_observations[0])
        if any(len(obs) != n_frames for obs in per_camera_observations):
            raise ValueError("Every camera must supply the same number of synchronized frames")

        if keypoint_names is None:
            keypoint_names = _first_stage_names(per_camera_observations, stage_name)
        name_to_column = {name: i for i, name in enumerate(keypoint_names)}
        n = len(keypoint_names)
        c = len(per_camera_observations)

        points_2d = np.full((c, n_frames, n, 2), np.nan, dtype=np.float64)
        confidence_2d = np.zeros((c, n_frames, n), dtype=np.float64)
        prepared: dict[tuple[str, ...], tuple[NDArray[np.intp], NDArray[np.intp]]] = {}

        for cam_index, observations in enumerate(per_camera_observations):
            for frame_index, observation in enumerate(observations):
                stage = observation.stages.get(stage_name)
                if stage is None or stage.keypoints is None:
                    continue
                keypoints = stage.keypoints
                indices = prepared.get(keypoints.names)
                if indices is None:
                    pairs = [
                        (src, name_to_column[name])
                        for src, name in enumerate(keypoints.names)
                        if name in name_to_column
                    ]
                    src_idx = np.array([p[0] for p in pairs], dtype=np.intp)
                    dst_idx = np.array([p[1] for p in pairs], dtype=np.intp)
                    indices = (src_idx, dst_idx)
                    prepared[keypoints.names] = indices
                src_idx, dst_idx = indices
                points_2d[cam_index, frame_index, dst_idx] = keypoints.xyz[src_idx, :2]
                confidence_2d[cam_index, frame_index, dst_idx] = keypoints.visibility[src_idx]

        missing = ~np.isfinite(points_2d).all(axis=-1)
        confidence_2d[missing] = 0.0
        points_2d[missing] = np.nan

        if timestamps_s is None:
            if fps is None:
                raise ValueError("Pass timestamps_s or fps so temporal terms know frame spacing")
            timestamps_s = np.arange(n_frames, dtype=np.float64) / float(fps)

        return cls(
            keypoint_names=keypoint_names,
            points_2d=points_2d,
            confidence_2d=confidence_2d,
            cameras=tuple(cameras),
            timestamps_s=np.asarray(timestamps_s, dtype=np.float64).copy(),
            points_3d=None if points_3d is None else np.asarray(points_3d, dtype=np.float64).copy(),
            confidence_3d=None if confidence_3d is None else np.asarray(confidence_3d, dtype=np.float64).copy(),
            world_unit_m=world_unit_m,
        )


def _first_stage_names(
    per_camera_observations: Sequence[Sequence[Observation]],
    stage_name: str,
) -> tuple[str, ...]:
    for observations in per_camera_observations:
        for observation in observations:
            stage = observation.stages.get(stage_name)
            if stage is not None and stage.keypoints is not None:
                return stage.keypoints.names
    raise ValueError(f"No observation contains keypoints for stage {stage_name!r}")
