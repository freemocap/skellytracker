"""Parametric model fitting (e.g. GNM) on top of detector keypoints.

The base types here need neither JAX nor GNM. Concrete fitters with heavy
optional dependencies live in subpackages and register themselves on import;
build_parametric_fitter imports them on demand.
"""

from skellytracker.core.parametric.camera_parameters import (
    CameraParameters,
    load_anipose_calibration_toml,
)
from skellytracker.core.parametric.correspondence import (
    ModelCorrespondence,
    SelectedCorrespondence,
)
from skellytracker.core.parametric.fit_inputs import FitInputs
from skellytracker.core.parametric.fit_result import ParametricFitResult, PersonShape
from skellytracker.core.parametric.parametric_fitter import (
    PARAMETRIC_FITTER_REGISTRY,
    ParametricFitter,
    ParametricFitterConfig,
    build_parametric_fitter,
)

__all__ = [
    "PARAMETRIC_FITTER_REGISTRY",
    "CameraParameters",
    "FitInputs",
    "ModelCorrespondence",
    "ParametricFitResult",
    "ParametricFitter",
    "ParametricFitterConfig",
    "PersonShape",
    "SelectedCorrespondence",
    "build_parametric_fitter",
    "load_anipose_calibration_toml",
]
