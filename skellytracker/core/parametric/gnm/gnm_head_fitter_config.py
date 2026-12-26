from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from skellytracker.core.parametric.parametric_fitter import ParametricFitterConfig

DEFAULT_CORRESPONDENCE_PATH = Path(__file__).parent / "mediapipe_face_to_gnm_head.yaml"

JointLimit = tuple[tuple[float, float, float], tuple[float, float, float]]


class GnmLossWeights(BaseModel):
    """Relative weights; every term is a mean normalized so ~1 means 'one sigma off'."""

    data_3d: float = 1.0
    data_2d: float = 1.0
    identity_prior: float = 2e-3
    expression_prior: float = 1e-3
    pose_prior: float = 1e-2
    joint_limits: float = 1e2
    temporal_points: float = 1e-1
    temporal_expression: float = 1e-2
    temporal_rotation: float = 1e-1
    # Optional 3D anchor during 2D refinement; 0 follows the 2D-only refinement design.
    refine_data_3d: float = 0.0


class GnmStageIterations(BaseModel):
    fit_2d: int = Field(default=300, ge=1)
    shape: int = Field(default=500, ge=1)
    fit_3d: int = Field(default=300, ge=1)
    refine_2d: int = Field(default=400, ge=1)


class GnmHeadFitterConfig(ParametricFitterConfig):
    """Fits GNM Head to face keypoints: rigid init → shape → 3D fit → 2D refinement.

    Without 3D points, a per-frame multi-view 2D fit replaces the 3D fit and
    runs before the shape solve.

    Only identity/expression components observable from face keypoints are
    optimized; the rest (teeth, tongue, pupil dilation) stay at zero. The head
    joint is redundant with the root neck rotation when only face keypoints are
    observed, so it is held at zero by default and the neck carries head pose.
    """

    fitter_type: Literal["gnm_head"] = "gnm_head"
    model_major_version: Literal["4"] = "4"
    correspondence_path: Path = DEFAULT_CORRESPONDENCE_PATH

    active_identity_prefixes: tuple[str, ...] = ("head_", "eyes_")
    active_expression_prefixes: tuple[str, ...] = (
        "left_eye_region",
        "right_eye_region",
        "lower_face_region",
    )
    active_joints: tuple[str, ...] = ("neck", "left_eye", "right_eye")
    root_joint: str = "neck"

    robust_kernel: Literal["l2", "huber", "cauchy", "geman_mcclure"] = "geman_mcclure"
    sigma_3d_m: float = Field(default=0.008, gt=0)
    sigma_2d_px: float = Field(default=4.0, gt=0)
    min_confidence: float = Field(default=0.3, ge=0, le=1)
    min_points_per_frame: int = Field(default=12, ge=3)

    # Acceleration scales (per s²); ~2 mm, 0.2 and 0.02 rad per frame² at 30 fps.
    temporal_point_sigma_m_s2: float = Field(default=2.0, gt=0)
    temporal_expression_sigma_s2: float = Field(default=180.0, gt=0)
    temporal_rotation_sigma_rad_s2: float = Field(default=18.0, gt=0)
    temporal_max_gap_s: float = Field(default=0.25, gt=0)

    # Axis-angle component limits (radians) per non-root joint: ((lo_x, lo_y, lo_z), (hi_x, hi_y, hi_z)).
    joint_limits: dict[str, JointLimit] = Field(
        default_factory=lambda: {
            "head": ((-0.7, -1.0, -0.6), (0.7, 1.0, 0.6)),
            "left_eye": ((-0.5, -0.7, -0.05), (0.5, 0.7, 0.05)),
            "right_eye": ((-0.5, -0.7, -0.05), (0.5, 0.7, 0.05)),
        }
    )

    weights: GnmLossWeights = Field(default_factory=GnmLossWeights)
    # Monocular depth and face size trade off; a stronger shape prior keeps scale plausible.
    monocular_identity_prior_scale: float = Field(default=10.0, gt=0)
    iterations: GnmStageIterations = Field(default_factory=GnmStageIterations)
    learning_rate: float = Field(default=0.03, gt=0)
    final_learning_rate_fraction: float = Field(default=0.05, gt=0, le=1)

    shape_keyframes: int = Field(default=16, ge=1)
    window_size: int | None = Field(default=None, ge=8)
    window_overlap: int = Field(default=16, ge=0)

    ransac_threshold_m: float = Field(default=0.015, gt=0)
    ransac_iterations: int = Field(default=100, ge=1)
    pnp_threshold_px: float = Field(default=8.0, gt=0)
    seed: int = 0
    # Input sanity checks. Observed face size relative to GNM's average head
    # (from 3D or multi-view points): outside [1/warn, warn] logs a warning,
    # outside [1/error, error] raises, since no real head is that far from
    # average and the usual cause is wrong calibration units (board square
    # size) or world_unit_m. Given 3D points must also reproject onto the 2D
    # keypoints; a larger median disagreement means they are not in the
    # calibration's world frame.
    scale_warning_ratio: float = Field(default=1.2, gt=1)
    scale_error_ratio: float = Field(default=1.5, gt=1)
    max_3d_reprojection_disagreement_px: float = Field(default=30.0, gt=0)
