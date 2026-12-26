from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CameraParameters:
    """Calibrated OpenCV camera: x_cam = R @ x_world + t, then K and distortion.

    Translation is in world units; FitInputs.world_unit_m converts them to meters.
    Calibration itself is produced outside SkellyTracker; this class only parses
    and applies it.
    """

    name: str
    intrinsic_matrix: NDArray[np.float64]
    distortion: NDArray[np.float64]
    rotation_vector: NDArray[np.float64]
    translation: NDArray[np.float64]
    image_size: tuple[int, int]  # (width, height) in pixels
    _rotation_matrix: NDArray[np.float64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        intrinsic = np.asarray(self.intrinsic_matrix, dtype=np.float64).reshape(3, 3)
        distortion = np.asarray(self.distortion, dtype=np.float64).ravel()
        rotation_vector = np.asarray(self.rotation_vector, dtype=np.float64).reshape(3)
        translation = np.asarray(self.translation, dtype=np.float64).reshape(3)
        object.__setattr__(self, "intrinsic_matrix", intrinsic)
        object.__setattr__(self, "distortion", distortion)
        object.__setattr__(self, "rotation_vector", rotation_vector)
        object.__setattr__(self, "translation", translation)
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        object.__setattr__(self, "_rotation_matrix", rotation_matrix)

    @property
    def rotation_matrix(self) -> NDArray[np.float64]:
        return self._rotation_matrix

    @property
    def position_world(self) -> NDArray[np.float64]:
        """Camera center in world coordinates."""
        return -self._rotation_matrix.T @ self.translation

    @classmethod
    def from_anipose_dict(cls, entry: Mapping[str, Any], name: str | None = None) -> CameraParameters:
        """Parse one camera table of an anipose/FreeMoCap calibration TOML."""
        size = entry["size"]
        return cls(
            name=str(entry.get("name", name if name is not None else "camera")),
            intrinsic_matrix=np.asarray(entry["matrix"], dtype=np.float64),
            distortion=np.asarray(entry["distortions"], dtype=np.float64),
            rotation_vector=np.asarray(entry["rotation"], dtype=np.float64),
            translation=np.asarray(entry["translation"], dtype=np.float64),
            image_size=(int(size[0]), int(size[1])),
        )

    @classmethod
    def approximate_from_image_size(
        cls,
        width: int,
        height: int,
        *,
        horizontal_fov_deg: float = 60.0,
        name: str = "camera",
    ) -> CameraParameters:
        """Uncalibrated pinhole guess at the world origin, for monocular fitting.

        Absolute depth from a single uncalibrated view is only as good as this
        focal-length guess; relative motion and expression are less sensitive.
        """
        focal = 0.5 * width / np.tan(np.deg2rad(horizontal_fov_deg) / 2.0)
        intrinsic = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return cls(
            name=name,
            intrinsic_matrix=intrinsic,
            distortion=np.zeros(5, dtype=np.float64),
            rotation_vector=np.zeros(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
            image_size=(int(width), int(height)),
        )

    def project(self, points_world: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project (..., 3) world points to (..., 2) distorted pixel coordinates."""
        points = np.asarray(points_world, dtype=np.float64)
        flat = points.reshape(-1, 3)
        out = np.full((flat.shape[0], 2), np.nan, dtype=np.float64)
        valid = np.isfinite(flat).all(axis=1)
        if valid.any():
            projected, _ = cv2.projectPoints(
                flat[valid].reshape(-1, 1, 3),
                self.rotation_vector,
                self.translation,
                self.intrinsic_matrix,
                self.distortion,
            )
            out[valid] = projected.reshape(-1, 2)
        return out.reshape(*points.shape[:-1], 2)

    def undistort_points(self, points_xy: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map (..., 2) distorted pixels to ideal pinhole pixels with the same K.

        NaN entries stay NaN. Fitting works in this undistorted space so the
        differentiable projection can stay a plain pinhole.
        """
        points = np.asarray(points_xy, dtype=np.float64)
        flat = points.reshape(-1, 2)
        out = np.full_like(flat, np.nan)
        valid = np.isfinite(flat).all(axis=1)
        if valid.any():
            if not np.any(self.distortion):
                out[valid] = flat[valid]
            else:
                undistorted = cv2.undistortPoints(
                    flat[valid].reshape(-1, 1, 2),
                    self.intrinsic_matrix,
                    self.distortion,
                    P=self.intrinsic_matrix,
                )
                out[valid] = undistorted.reshape(-1, 2)
        return out.reshape(points.shape)


def load_anipose_calibration_toml(path: str | Path) -> tuple[CameraParameters, ...]:
    """Load every camera table from an anipose/FreeMoCap calibration TOML.

    Camera tables are those with a 'matrix' entry: anipose keys them 'cam_0',
    'cam_1', ...; SkellyCam-era FreeMoCap keys them by camera id ('2725') and
    records an 'index'. Cameras are ordered by 'index' when every table has
    one, otherwise by file order.
    """
    with open(path, "rb") as f:
        data = tomllib.load(f)
    tables = [(key, value) for key, value in data.items() if isinstance(value, dict) and "matrix" in value]
    if not tables:
        raise ValueError(f"No camera tables (with a 'matrix' entry) found in calibration file {path}")
    if all("index" in value for _, value in tables):
        tables.sort(key=lambda item: int(item[1]["index"]))
    return tuple(CameraParameters.from_anipose_dict(value, name=key) for key, value in tables)
