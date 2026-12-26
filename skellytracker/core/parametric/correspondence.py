from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray


@dataclass(frozen=True)
class ModelCorrespondence:
    """Keypoint names → points on a parametric model's surface.

    Each keypoint is a convex combination of three model vertices, the same
    (vertex, weight) x3 layout GNM uses for its own landmark files. This is
    distinct from anatomical mappings: it ties detector keypoints to a specific
    mesh topology and model version, not to named anatomical landmarks.

    derived_keypoints names keypoints that may be absent from detector output
    but can be formed as the mean of other keypoints (e.g. an iris center from
    its ring points); FitInputs.with_mean_keypoints appends them before fitting.
    """

    name: str
    model: str
    model_version: str
    keypoint_names: tuple[str, ...]
    vertex_indices: NDArray[np.int32]  # (N, 3)
    weights: NDArray[np.float64]       # (N, 3)
    derived_keypoints: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.keypoint_names)
        if self.vertex_indices.shape != (n, 3) or self.weights.shape != (n, 3):
            raise ValueError(
                f"Correspondence {self.name!r}: expected ({n}, 3) indices and weights, got "
                f"{self.vertex_indices.shape} and {self.weights.shape}"
            )
        if len(set(self.keypoint_names)) != n:
            raise ValueError(f"Correspondence {self.name!r} has duplicate keypoint names")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelCorrespondence:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        entries: dict[str, list[int | float]] = data["correspondences"]
        names = tuple(entries)
        rows = np.array([entries[name] for name in names], dtype=np.float64).reshape(len(names), 6)
        return cls(
            name=str(data["name"]),
            model=str(data["model"]),
            model_version=str(data["model_version"]),
            keypoint_names=names,
            vertex_indices=rows[:, ::2].astype(np.int32),
            weights=rows[:, 1::2].copy(),
            derived_keypoints={
                str(name): tuple(str(source) for source in sources)
                for name, sources in (data.get("derived_keypoints") or {}).items()
            },
        )

    def check_model(self, model: str, model_version: str) -> None:
        if (self.model, self.model_version) != (model, model_version):
            raise ValueError(
                f"Correspondence {self.name!r} was built for {self.model} v{self.model_version}, "
                f"but the loaded model is {model} v{model_version}; regenerate it."
            )

    def select(self, input_names: tuple[str, ...]) -> SelectedCorrespondence:
        """Prepare the overlap between input keypoints and this correspondence once."""
        own = {name: i for i, name in enumerate(self.keypoint_names)}
        input_columns = [i for i, name in enumerate(input_names) if name in own]
        if not input_columns:
            raise ValueError(
                f"None of the {len(input_names)} input keypoints appear in correspondence {self.name!r}"
            )
        rows = np.array([own[input_names[i]] for i in input_columns], dtype=np.intp)
        return SelectedCorrespondence(
            input_columns=np.array(input_columns, dtype=np.intp),
            keypoint_names=tuple(input_names[i] for i in input_columns),
            vertex_indices=self.vertex_indices[rows].copy(),
            weights=self.weights[rows].copy(),
        )


@dataclass(frozen=True)
class SelectedCorrespondence:
    """Correspondence rows aligned to a subset of input columns."""

    input_columns: NDArray[np.intp]   # (K,) columns of FitInputs keypoints
    keypoint_names: tuple[str, ...]   # (K,)
    vertex_indices: NDArray[np.int32]  # (K, 3)
    weights: NDArray[np.float64]       # (K, 3)

    @property
    def n_points(self) -> int:
        return len(self.keypoint_names)
