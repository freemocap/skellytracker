from __future__ import annotations

import importlib
from abc import ABC, abstractmethod

from pydantic import BaseModel

from skellytracker.core.parametric.fit_inputs import FitInputs
from skellytracker.core.parametric.fit_result import ParametricFitResult, PersonShape


class ParametricFitterConfig(BaseModel, ABC):
    """Base config for ParametricFitter implementations.

    Subclasses set fitter_type to a Literal value and add model-specific fields.
    """

    fitter_type: str


class ParametricFitter(ABC):
    """Fits a parametric body/head model to keypoint evidence over a sequence.

    Unlike KeypointDetector this consumes keypoints and calibrated cameras, not
    images, and operates on whole sequences: temporal smoothing and solving
    shape once per person both need more than one frame. Shape is fitted once
    (fit_shape) and then held fixed for every later fit_sequence call.
    """

    config: ParametricFitterConfig

    @abstractmethod
    def fit_shape(self, inputs: FitInputs) -> PersonShape:
        """Solve this person's identity coefficients from a subset of frames."""
        ...

    @abstractmethod
    def fit_sequence(self, inputs: FitInputs, shape: PersonShape | None = None) -> ParametricFitResult:
        """Fit per-frame parameters with shape held fixed; solves shape first if None."""
        ...

    @classmethod
    @abstractmethod
    def create(cls, config: ParametricFitterConfig) -> ParametricFitter:
        ...

    def close(self) -> None:  # noqa: B027
        """Release any resources owned by this fitter. Override if needed."""


PARAMETRIC_FITTER_REGISTRY: dict[str, type[ParametricFitter]] = {}

# Fitters with optional heavy dependencies register on import of these modules.
_LAZY_FITTER_MODULES: dict[str, str] = {
    "gnm_head": "skellytracker.core.parametric.gnm.gnm_head_fitter",
}


def build_parametric_fitter(config: ParametricFitterConfig) -> ParametricFitter:
    """Instantiate a ParametricFitter from config using the registry."""
    cls = PARAMETRIC_FITTER_REGISTRY.get(config.fitter_type)
    if cls is None and config.fitter_type in _LAZY_FITTER_MODULES:
        importlib.import_module(_LAZY_FITTER_MODULES[config.fitter_type])
        cls = PARAMETRIC_FITTER_REGISTRY.get(config.fitter_type)
    if cls is None:
        raise KeyError(
            f"No ParametricFitter registered for type {config.fitter_type!r}. "
            f"Registered types: {sorted(set(PARAMETRIC_FITTER_REGISTRY) | set(_LAZY_FITTER_MODULES))}"
        )
    return cls.create(config)
