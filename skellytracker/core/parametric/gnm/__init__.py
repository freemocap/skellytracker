"""GNM (Google's Generative aNthropometric Model) fitters.

Only the config is imported here so it stays usable without the 'gnm' extra;
importing gnm_head_fitter (or calling build_parametric_fitter with a
GnmHeadFitterConfig) loads JAX and GNM and registers the fitter.
"""

from skellytracker.core.parametric.gnm.gnm_head_fitter_config import (
    DEFAULT_CORRESPONDENCE_PATH,
    GnmHeadFitterConfig,
    GnmLossWeights,
    GnmStageIterations,
)

__all__ = [
    "DEFAULT_CORRESPONDENCE_PATH",
    "GnmHeadFitterConfig",
    "GnmLossWeights",
    "GnmStageIterations",
]
