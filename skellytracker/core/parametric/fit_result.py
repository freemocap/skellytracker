from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from skellytracker.core.data_primitives.keypoints import Keypoints


@dataclass(frozen=True)
class PersonShape:
    """A person's identity coefficients, solved once and frozen for later fits.

    model_name identifies the model and version the coefficients belong to
    (e.g. "gnm_head_v4.0"); identities are not interchangeable across models.
    """

    model_name: str
    identity: NDArray[np.float64]  # (I,)

    def save(self, path: str | Path) -> None:
        np.savez(path, model_name=np.array(self.model_name), identity=self.identity)

    @classmethod
    def load(cls, path: str | Path) -> PersonShape:
        with np.load(path, allow_pickle=False) as data:
            return cls(model_name=str(data["model_name"]), identity=data["identity"].astype(np.float64))


@dataclass
class ParametricFitResult:
    """Per-frame parametric model fit for one person.

    Model parameters are in the model's native units (meters, axis-angle radians)
    in the input world frame scaled to meters. fitted_keypoints_3d are in input
    world units. reprojection_error_px compares the fitted keypoints, projected
    with each camera's full distortion model, against the observed 2D points; it
    is NaN where a point was not observed. Arrays are owned by this result.
    """

    model_name: str
    keypoint_names: tuple[str, ...]
    shape: PersonShape
    expression: NDArray[np.float64]           # (F, E)
    rotations: NDArray[np.float64]            # (F, J, 3)
    translation: NDArray[np.float64]          # (F, 3) meters
    joint_names: tuple[str, ...]
    fitted_keypoints_3d: NDArray[np.float64]  # (F, N, 3) world units
    reprojection_error_px: NDArray[np.float64]  # (C, F, N)
    valid_frames: NDArray[np.bool_]           # (F,)
    timestamps_s: NDArray[np.float64]         # (F,)
    world_unit_m: float
    loss_history: dict[str, NDArray[np.float64]] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return self.expression.shape[0]

    def to_keypoints(self, frame: int) -> Keypoints:
        """Fitted 3D keypoints for one frame (world units); invalid frames are NaN."""
        if self.valid_frames[frame]:
            xyz = self.fitted_keypoints_3d[frame].copy()
            visibility = np.ones(len(self.keypoint_names), dtype=np.float64)
        else:
            return Keypoints.empty(self.keypoint_names)
        return Keypoints(names=self.keypoint_names, xyz=xyz, visibility=visibility)

    def save(self, path: str | Path) -> None:
        arrays: dict[str, NDArray] = {
            "model_name": np.array(self.model_name),
            "keypoint_names": np.array(self.keypoint_names),
            "joint_names": np.array(self.joint_names),
            "identity": self.shape.identity,
            "expression": self.expression,
            "rotations": self.rotations,
            "translation": self.translation,
            "fitted_keypoints_3d": self.fitted_keypoints_3d,
            "reprojection_error_px": self.reprojection_error_px,
            "valid_frames": self.valid_frames,
            "timestamps_s": self.timestamps_s,
            "world_unit_m": np.array(self.world_unit_m),
        }
        for stage, history in self.loss_history.items():
            arrays[f"loss_history__{stage}"] = history
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> ParametricFitResult:
        with np.load(path, allow_pickle=False) as data:
            model_name = str(data["model_name"])
            return cls(
                model_name=model_name,
                keypoint_names=tuple(str(n) for n in data["keypoint_names"]),
                shape=PersonShape(model_name=model_name, identity=data["identity"].astype(np.float64)),
                expression=data["expression"],
                rotations=data["rotations"],
                translation=data["translation"],
                joint_names=tuple(str(n) for n in data["joint_names"]),
                fitted_keypoints_3d=data["fitted_keypoints_3d"],
                reprojection_error_px=data["reprojection_error_px"],
                valid_frames=data["valid_frames"],
                timestamps_s=data["timestamps_s"],
                world_unit_m=float(data["world_unit_m"]),
                loss_history={
                    key.removeprefix("loss_history__"): data[key]
                    for key in data.files
                    if key.startswith("loss_history__")
                },
            )
