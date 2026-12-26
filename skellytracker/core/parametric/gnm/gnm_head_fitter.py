from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

try:
    import jax
    import jax.numpy as jnp
    import optax
except ImportError as error:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "GNM fitting requires the optional 'gnm' extra (Python >= 3.12): "
        "pip install 'skellytracker[gnm]'"
    ) from error

from skellytracker.core.parametric import losses
from skellytracker.core.parametric.camera_parameters import CameraParameters
from skellytracker.core.parametric.correspondence import (
    ModelCorrespondence,
    SelectedCorrespondence,
)
from skellytracker.core.parametric.fit_inputs import FitInputs
from skellytracker.core.parametric.fit_result import ParametricFitResult, PersonShape
from skellytracker.core.parametric.gnm.gnm_head_fitter_config import GnmHeadFitterConfig
from skellytracker.core.parametric.gnm.gnm_model import (
    GNM_HEAD_MODEL,
    SparseGnm,
    indices_with_prefixes,
    load_gnm_head,
    model_version_string,
    prepare_sparse_gnm,
    sparse_points,
)
from skellytracker.core.parametric.losses import TemporalSpacing
from skellytracker.core.parametric.parametric_fitter import (
    PARAMETRIC_FITTER_REGISTRY,
    ParametricFitter,
)
from skellytracker.core.parametric.rigid_alignment import (
    fill_missing_poses,
    pnp_world_pose,
    ransac_rigid_transform,
    similarity_scale,
    triangulate_views,
)

logger = logging.getLogger(__name__)

# Translation is optimized in centimeters so one Adam step means a similar
# magnitude for translation, rotation (radians) and basis coefficients.
_TRANSLATION_PARAM_SCALE_M = 0.01


class _FitData(NamedTuple):
    """NaN-free arrays for one optimization problem (a JAX pytree)."""

    points_3d: jax.Array        # (F, K, 3) meters
    confidence_3d: jax.Array    # (F, K)
    points_2d: jax.Array        # (C, F, K, 2) undistorted pixels
    confidence_2d: jax.Array    # (C, F, K)
    camera_rotations: jax.Array     # (C, 3, 3)
    camera_translations: jax.Array  # (C, 3) meters
    camera_intrinsics: jax.Array    # (C, 3, 3)
    spacing: TemporalSpacing


@dataclass(frozen=True)
class _StageTerms:
    """Static switches selecting a stage's objective; hashable for runner caching."""

    optimize_identity: bool
    use_3d: bool
    use_2d: bool
    use_temporal: bool
    weight_3d: float
    identity_prior_scale: float
    iterations: int


@dataclass
class _PreparedProblem:
    """Everything derived once per input schema and sequence."""

    selection: SelectedCorrespondence
    sparse: SparseGnm
    data: _FitData
    valid_frames: NDArray[np.bool_]
    frame_scores: NDArray[np.float64]
    monocular: bool


class GnmHeadFitter(ParametricFitter):
    """GNM Head fitter for face keypoints (MediaPipe face mesh by default).

    Stages: per-frame rigid init (RANSAC Kabsch on 3D points, else PnP), a
    per-frame multi-view 2D pose fit when there are no 3D points, a one-off
    shape solve on keyframes, a per-frame 3D fit when 3D points exist, then
    robust multi-view 2D refinement with priors, joint limits and temporal
    smoothing, with identity frozen.
    """

    def __init__(self, config: GnmHeadFitterConfig, model: Any, correspondence: ModelCorrespondence) -> None:
        self.config = config
        self._model = model
        self._correspondence = correspondence
        self._model_name = f"{GNM_HEAD_MODEL}_v{model_version_string(model)}"
        self._active_identity = indices_with_prefixes(model.identity_names, config.active_identity_prefixes)
        self._active_expression = indices_with_prefixes(model.expression_names, config.active_expression_prefixes)
        joint_names = tuple(str(n) for n in model.joint_names)
        unknown = set(config.active_joints) - set(joint_names)
        if unknown:
            raise ValueError(f"Unknown GNM joints {sorted(unknown)}; model joints are {joint_names}")
        if config.root_joint not in config.active_joints or joint_names.index(config.root_joint) != 0:
            raise ValueError(f"root_joint {config.root_joint!r} must be active and be the model's root joint")
        self._joint_names = joint_names
        self._active_joints = np.array([joint_names.index(n) for n in config.active_joints], dtype=np.intp)
        lower = np.full((len(config.active_joints), 3), -1e3, dtype=np.float32)
        upper = np.full((len(config.active_joints), 3), 1e3, dtype=np.float32)
        for row, name in enumerate(config.active_joints):
            if name in config.joint_limits:
                lower[row], upper[row] = config.joint_limits[name]
        self._joint_lower = jnp.asarray(lower)
        self._joint_upper = jnp.asarray(upper)
        self._non_root_mask = jnp.asarray(
            [0.0 if name == config.root_joint else 1.0 for name in config.active_joints], dtype=jnp.float32
        )
        self._sparse_cache: dict[tuple[str, ...], tuple[SelectedCorrespondence, SparseGnm]] = {}
        self._runners: dict[_StageTerms, Callable[..., Any]] = {}

    @classmethod
    def create(cls, config: GnmHeadFitterConfig) -> GnmHeadFitter:
        model = load_gnm_head(config.model_major_version)
        correspondence = ModelCorrespondence.from_yaml(config.correspondence_path)
        correspondence.check_model(GNM_HEAD_MODEL, model_version_string(model))
        return cls(config, model, correspondence)

    @property
    def model(self) -> Any:
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    def fit_shape(self, inputs: FitInputs) -> PersonShape:
        inputs = inputs.with_mean_keypoints(self._correspondence.derived_keypoints)
        problem = self._prepare(inputs)
        params, _ = self._initialize(inputs, problem)
        shape, _ = self._solve_shape(problem, params)
        return shape

    def fit_sequence(self, inputs: FitInputs, shape: PersonShape | None = None) -> ParametricFitResult:
        """Fit every frame; the result's keypoint_names are the inputs' plus any derived keypoints."""
        inputs = inputs.with_mean_keypoints(self._correspondence.derived_keypoints)
        problem = self._prepare(inputs)
        params, history = self._initialize(inputs, problem)

        if shape is None:
            shape, history["shape"] = self._solve_shape(problem, params)
        elif shape.model_name != self._model_name:
            raise ValueError(f"PersonShape is for {shape.model_name}, fitter model is {self._model_name}")
        identity = jnp.asarray(shape.identity[problem.sparse.active_identity], dtype=jnp.float32)

        if inputs.has_3d:
            terms = self._terms(problem, optimize_identity=False, use_3d=True, use_2d=False, use_temporal=False,
                                iterations=self.config.iterations.fit_3d)
            params, history["fit_3d"] = self._run_stage(terms, params, identity, problem.sparse, problem.data)

        terms = self._terms(problem, optimize_identity=False, use_3d=self.config.weights.refine_data_3d > 0,
                            use_2d=True, use_temporal=True, iterations=self.config.iterations.refine_2d)
        params, history["refine_2d"] = self._refine_windows(terms, params, identity, problem)

        return self._assemble_result(inputs, problem, shape, params, history)

    def _initialize(
        self, inputs: FitInputs, problem: _PreparedProblem
    ) -> tuple[dict[str, jax.Array], dict[str, NDArray[np.float64]]]:
        """Rigid init, then (without 3D points) a per-frame multi-view 2D pose fit.

        Without 3D points the rigid init uses keypoints triangulated from all
        views (single-view PnP only as a fallback), since a single view's depth
        error leaves the others outside the robust 2D kernel. The per-frame 2D
        fit (mean-shape identity, no temporal terms) then aligns pose and
        expression to every view before shape solving.
        """
        params = self._rigid_initialization(inputs, problem)
        history: dict[str, NDArray[np.float64]] = {}
        if not inputs.has_3d:
            terms = self._terms(problem, optimize_identity=False, use_3d=False, use_2d=True, use_temporal=False,
                                iterations=self.config.iterations.fit_2d)
            identity = jnp.zeros(problem.sparse.active_identity.size, jnp.float32)
            params, history["fit_2d"] = self._run_stage(terms, params, identity, problem.sparse, problem.data)
        return params, history

    def vertices(self, result: ParametricFitResult, frames: NDArray[np.intp] | None = None) -> NDArray[np.float64]:
        """Full GNM mesh vertices (len(frames), V, 3) in input world units."""
        frames = np.arange(result.n_frames) if frames is None else np.asarray(frames)
        identity = np.broadcast_to(result.shape.identity.astype(np.float32), (len(frames), result.shape.identity.size))
        vertices = self._model(
            identity,
            result.expression[frames].astype(np.float32),
            result.rotations[frames].astype(np.float32),
            result.translation[frames].astype(np.float32),
        )
        return np.asarray(vertices, dtype=np.float64) / result.world_unit_m

    def _prepare(self, inputs: FitInputs) -> _PreparedProblem:
        cached = self._sparse_cache.get(inputs.keypoint_names)
        if cached is None:
            selection = self._correspondence.select(inputs.keypoint_names)
            sparse = prepare_sparse_gnm(
                self._model, selection.vertex_indices, selection.weights,
                self._active_identity, self._active_expression,
            )
            cached = (selection, sparse)
            self._sparse_cache[inputs.keypoint_names] = cached
        selection, sparse = cached
        columns = selection.input_columns
        threshold = self.config.min_confidence

        points_2d = np.stack(
            [cam.undistort_points(inputs.points_2d[c][:, columns]) for c, cam in enumerate(inputs.cameras)]
        )
        confidence_2d = inputs.confidence_2d[:, :, columns].copy()
        confidence_2d[confidence_2d < threshold] = 0.0
        missing_2d = ~np.isfinite(points_2d).all(axis=-1)
        confidence_2d[missing_2d] = 0.0
        points_2d[missing_2d] = 0.0

        n_frames, k = inputs.n_frames, len(columns)
        if inputs.has_3d:
            points_3d = inputs.points_3d[:, columns] * inputs.world_unit_m
            confidence_3d = inputs.confidence_3d[:, columns].copy()
            confidence_3d[confidence_3d < threshold] = 0.0
            missing_3d = ~np.isfinite(points_3d).all(axis=-1)
            confidence_3d[missing_3d] = 0.0
            points_3d[missing_3d] = 0.0
            counts = (confidence_3d > 0).sum(axis=1).astype(np.float64)
        else:
            points_3d = np.zeros((n_frames, k, 3))
            confidence_3d = np.zeros((n_frames, k))
            counts = (confidence_2d > 0).sum(axis=2).max(axis=0).astype(np.float64)
        valid_frames = counts >= self.config.min_points_per_frame
        frame_scores = counts

        rotations = np.stack([cam.rotation_matrix for cam in inputs.cameras])
        translations = np.stack([cam.translation for cam in inputs.cameras]) * inputs.world_unit_m
        intrinsics = np.stack([cam.intrinsic_matrix for cam in inputs.cameras])
        f32 = jnp.float32
        data = _FitData(
            points_3d=jnp.asarray(points_3d, f32),
            confidence_3d=jnp.asarray(confidence_3d, f32),
            points_2d=jnp.asarray(points_2d, f32),
            confidence_2d=jnp.asarray(confidence_2d, f32),
            camera_rotations=jnp.asarray(rotations, f32),
            camera_translations=jnp.asarray(translations, f32),
            camera_intrinsics=jnp.asarray(intrinsics, f32),
            spacing=losses.temporal_spacing(inputs.timestamps_s, self.config.temporal_max_gap_s),
        )
        return _PreparedProblem(
            selection=selection,
            sparse=sparse,
            data=data,
            valid_frames=valid_frames,
            frame_scores=frame_scores,
            monocular=inputs.n_cameras == 1 and not inputs.has_3d,
        )

    def _rigid_initialization(self, inputs: FitInputs, problem: _PreparedProblem) -> dict[str, jax.Array]:
        """Per-frame head pose from the neutral template; unsolved frames are interpolated."""
        sparse = problem.sparse
        n_frames = inputs.n_frames
        template = np.asarray(
            sparse_points(
                sparse.arrays, sparse.joint_parent_indices,
                jnp.zeros(sparse.active_identity.size),
                jnp.zeros((1, sparse.active_expression.size)),
                jnp.zeros((1, sparse.num_joints, 3)),
                jnp.zeros((1, 3)),
            )[0],
            dtype=np.float64,
        )
        data = problem.data
        points_3d = np.asarray(data.points_3d, dtype=np.float64)
        confidence_3d = np.asarray(data.confidence_3d, dtype=np.float64)
        points_2d = np.asarray(data.points_2d, dtype=np.float64)
        confidence_2d = np.asarray(data.confidence_2d, dtype=np.float64)
        rng = np.random.default_rng(self.config.seed)
        scaled_cameras = tuple(_scaled_camera(inputs, c) for c in range(inputs.n_cameras))
        triangulate = not inputs.has_3d and inputs.n_cameras >= 2

        if inputs.has_3d:
            self._check_3d_matches_2d(points_3d, confidence_3d, points_2d, confidence_2d, scaled_cameras)

        rotations = np.tile(np.eye(3), (n_frames, 1, 1))
        translations = np.zeros((n_frames, 3))
        solved = np.zeros(n_frames, dtype=bool)
        scales: list[float] = []
        for frame in np.flatnonzero(problem.valid_frames):
            pose = None
            if inputs.has_3d or triangulate:
                if triangulate:
                    # Init only: single-view PnP depth errors put the other views far outside
                    # the robust 2D kernel, so seed the pose from all views at once.
                    frame_points, frame_confidence = triangulate_views(
                        points_2d[:, frame], confidence_2d[:, frame], scaled_cameras
                    )
                else:
                    frame_points, frame_confidence = points_3d[frame], confidence_3d[frame]
                valid = frame_confidence > 0
                fit = ransac_rigid_transform(
                    template[valid], frame_points[valid], frame_confidence[valid],
                    inlier_threshold=self.config.ransac_threshold_m,
                    iterations=self.config.ransac_iterations, rng=rng,
                )
                if fit is not None:
                    pose = fit[:2]
                    inliers = np.flatnonzero(valid)[fit[2]]
                    scales.append(similarity_scale(template[inliers], frame_points[inliers]))
            if pose is None:
                counts = (confidence_2d[:, frame] > 0).sum(axis=1)
                for camera_index in np.argsort(-counts):
                    valid = confidence_2d[camera_index, frame] > 0
                    pose = pnp_world_pose(
                        template[valid], points_2d[camera_index, frame, valid],
                        scaled_cameras[int(camera_index)],
                        reprojection_threshold_px=self.config.pnp_threshold_px,
                    )
                    if pose is not None:
                        break
            if pose is not None:
                rotations[frame], translations[frame] = pose
                solved[frame] = True
        if not solved.any():
            raise ValueError(
                "Could not initialize GNM head pose on any frame; check keypoint coverage, "
                "camera calibration and world_unit_m"
            )
        logger.info(f"Rigid init solved {solved.sum()}/{n_frames} frames")
        if scales:
            self._check_face_scale(float(np.median(scales)), inputs.world_unit_m)
        rotations, translations = fill_missing_poses(rotations, translations, solved, inputs.timestamps_s)

        root_joint = np.asarray(sparse.arrays.template_joints[0], dtype=np.float64)
        # LBS root: x_world = R (x - j0) + j0 + T, so T = t - j0 + R j0 for x_world = R x + t.
        root_translation = translations - root_joint + rotations @ root_joint
        rotvecs = _matrix_to_rotvec(rotations)
        joint_rotations = np.zeros((n_frames, len(self._active_joints), 3))
        joint_rotations[:, 0] = rotvecs
        return {
            "expression": jnp.zeros((n_frames, sparse.active_expression.size), jnp.float32),
            "rotations": jnp.asarray(joint_rotations, jnp.float32),
            "translation": jnp.asarray(root_translation / _TRANSLATION_PARAM_SCALE_M, jnp.float32),
        }

    def _check_3d_matches_2d(
        self,
        points_3d: NDArray[np.float64],
        confidence_3d: NDArray[np.float64],
        points_2d: NDArray[np.float64],
        confidence_2d: NDArray[np.float64],
        cameras: tuple[CameraParameters, ...],
    ) -> None:
        """Raise if the 3D points don't reproject onto the 2D keypoints (different world frame)."""
        disagreements = []
        for camera_index, camera in enumerate(cameras):
            both = (confidence_3d > 0) & (confidence_2d[camera_index] > 0)
            if not both.any():
                continue
            pinhole = dataclasses.replace(camera, distortion=np.zeros_like(camera.distortion))
            projected = pinhole.project(points_3d[both])
            disagreements.append(np.linalg.norm(projected - points_2d[camera_index][both], axis=-1))
        if not disagreements:
            return
        median = float(np.median(np.concatenate(disagreements)))
        logger.info(f"3D points reproject onto the 2D keypoints with median {median:.1f} px")
        if median > self.config.max_3d_reprojection_disagreement_px:
            raise ValueError(
                f"The 3D points reproject {median:.0f} px (median) from the 2D keypoints, so they are not in "
                "the calibration's world frame or units (e.g. the 3D data was re-oriented after "
                "triangulation, or comes from a different calibration). Pass 3D points triangulated with "
                "these cameras, or fit without 3D points."
            )

    def _check_face_scale(self, scale: float, world_unit_m: float) -> None:
        """Compare the observed face size with GNM's average head; wrong units show up here."""
        ratio = max(scale, 1.0 / scale)
        message = (
            f"Observed face is {scale:.2f}x the size of GNM's average head. If the camera calibration's "
            "units are wrong (check the calibration board's square size), the world unit is about "
            f"{world_unit_m / scale:.6g} m instead of {world_unit_m:.6g} m (--world-unit-m / world_unit_m)."
        )
        if ratio > self.config.scale_error_ratio:
            raise ValueError(message)
        if ratio > self.config.scale_warning_ratio:
            logger.warning(message)
        else:
            logger.info(f"Observed face is {scale:.2f}x the size of GNM's average head")

    def _solve_shape(
        self, problem: _PreparedProblem, init: dict[str, jax.Array]
    ) -> tuple[PersonShape, NDArray[np.float64]]:
        keyframes = _select_keyframes(problem.frame_scores, problem.valid_frames, self.config.shape_keyframes)
        logger.info(f"Solving GNM shape on {keyframes.size} keyframes")
        data = _slice_frames(problem.data, keyframes)
        params = {key: value[keyframes] for key, value in init.items()}
        params["identity"] = jnp.zeros(problem.sparse.active_identity.size, jnp.float32)
        has_3d = bool(np.asarray(jnp.sum(data.confidence_3d)) > 0)
        terms = self._terms(problem, optimize_identity=True, use_3d=has_3d, use_2d=True, use_temporal=False,
                            iterations=self.config.iterations.shape)
        params, history = self._run_stage(terms, params, None, problem.sparse, data)
        identity = np.zeros(problem.sparse.identity_dim, dtype=np.float64)
        identity[problem.sparse.active_identity] = np.asarray(params["identity"], dtype=np.float64)
        return PersonShape(model_name=self._model_name, identity=identity), history

    def _terms(
        self, problem: _PreparedProblem, *, optimize_identity: bool, use_3d: bool, use_2d: bool,
        use_temporal: bool, iterations: int,
    ) -> _StageTerms:
        weights = self.config.weights
        weight_3d = weights.refine_data_3d if (use_3d and use_2d and use_temporal) else weights.data_3d
        return _StageTerms(
            optimize_identity=optimize_identity,
            use_3d=use_3d,
            use_2d=use_2d,
            use_temporal=use_temporal,
            weight_3d=float(weight_3d),
            identity_prior_scale=self.config.monocular_identity_prior_scale if problem.monocular else 1.0,
            iterations=iterations,
        )

    def _refine_windows(
        self, terms: _StageTerms, params: dict[str, jax.Array], identity: jax.Array, problem: _PreparedProblem
    ) -> tuple[dict[str, jax.Array], NDArray[np.float64]]:
        n_frames = params["expression"].shape[0]
        window = self.config.window_size
        if window is None or n_frames <= window:
            return self._run_stage(terms, params, identity, problem.sparse, problem.data)
        starts = _window_starts(n_frames, window, self.config.window_overlap)
        owner = _window_owner(n_frames, starts, window)
        refined = {key: np.asarray(value).copy() for key, value in params.items()}
        histories = []
        for index, start in enumerate(starts):
            frames = np.arange(start, start + window)
            window_params = {key: value[frames] for key, value in params.items()}
            out, history = self._run_stage(terms, window_params, identity, problem.sparse,
                                           _slice_frames(problem.data, frames))
            keep = owner[frames] == index
            for key, value in out.items():
                refined[key][frames[keep]] = np.asarray(value)[keep]
            histories.append(history)
        return {key: jnp.asarray(value) for key, value in refined.items()}, np.mean(histories, axis=0)

    def _run_stage(
        self, terms: _StageTerms, params: dict[str, jax.Array], identity: jax.Array | None,
        sparse: SparseGnm, data: _FitData,
    ) -> tuple[dict[str, jax.Array], NDArray[np.float64]]:
        runner = self._runners.get(terms)
        if runner is None:
            runner = self._build_runner(terms, sparse.joint_parent_indices)
            self._runners[terms] = runner
        frozen_identity = jnp.zeros(0, jnp.float32) if identity is None else identity
        new_params, history, final_parts = runner(params, frozen_identity, sparse.arrays, data)
        if logger.isEnabledFor(logging.DEBUG):
            breakdown = ", ".join(f"{name}={float(value):.4g}" for name, value in final_parts.items())
            logger.debug(f"Stage terms after {terms.iterations} iterations: {breakdown}")
        return new_params, np.asarray(history, dtype=np.float64)

    def _build_runner(self, terms: _StageTerms, joint_parent_indices: tuple[int, ...]) -> Callable[..., Any]:
        config = self.config
        weights = config.weights
        kernel = config.robust_kernel
        active_joints = jnp.asarray(self._active_joints)
        num_joints = len(self._joint_names)
        joint_lower, joint_upper = self._joint_lower, self._joint_upper
        non_root_mask = self._non_root_mask

        def objective(params, frozen_identity, arrays, data):
            identity = params["identity"] if terms.optimize_identity else frozen_identity
            n_frames = params["expression"].shape[0]
            rotations = jnp.zeros((n_frames, num_joints, 3), jnp.float32).at[:, active_joints].set(params["rotations"])
            translation = params["translation"] * _TRANSLATION_PARAM_SCALE_M
            points = sparse_points(arrays, joint_parent_indices, identity, params["expression"], rotations, translation)

            parts: dict[str, jax.Array] = {}
            if terms.use_3d:
                parts["data_3d"] = terms.weight_3d * losses.point_loss_3d(
                    points, data.points_3d, data.confidence_3d, config.sigma_3d_m, kernel)
            if terms.use_2d:
                projected = losses.project_pinhole(
                    points, data.camera_rotations, data.camera_translations, data.camera_intrinsics)
                parts["data_2d"] = weights.data_2d * losses.reprojection_loss(
                    projected, data.points_2d, data.confidence_2d, config.sigma_2d_px, kernel)
            if terms.optimize_identity:
                parts["identity_prior"] = (
                    weights.identity_prior * terms.identity_prior_scale * losses.quadratic_prior(identity))
            parts["expression_prior"] = weights.expression_prior * losses.quadratic_prior(params["expression"])
            parts["pose_prior"] = weights.pose_prior * losses.quadratic_prior(
                params["rotations"] * non_root_mask[None, :, None])
            parts["joint_limits"] = weights.joint_limits * losses.joint_limit_loss(
                params["rotations"], joint_lower, joint_upper)
            if terms.use_temporal:
                parts["temporal_points"] = weights.temporal_points * losses.temporal_loss(
                    points, data.spacing, config.temporal_point_sigma_m_s2, order=2)
                parts["temporal_expression"] = weights.temporal_expression * losses.temporal_loss(
                    params["expression"], data.spacing, config.temporal_expression_sigma_s2, order=2)
                parts["temporal_rotation"] = weights.temporal_rotation * losses.temporal_loss(
                    params["rotations"], data.spacing, config.temporal_rotation_sigma_rad_s2, order=2)
            return sum(parts.values()), parts

        schedule = optax.cosine_decay_schedule(
            config.learning_rate, terms.iterations, alpha=config.final_learning_rate_fraction)
        optimizer = optax.adam(schedule)
        value_and_grad = jax.value_and_grad(objective, has_aux=True)

        @jax.jit
        def run(params, frozen_identity, arrays, data):
            def step(carry, _):
                current, opt_state = carry
                (value, _), grads = value_and_grad(current, frozen_identity, arrays, data)
                updates, opt_state = optimizer.update(grads, opt_state, current)
                return (optax.apply_updates(current, updates), opt_state), value

            (final, _), history = jax.lax.scan(step, (params, optimizer.init(params)), None, length=terms.iterations)
            _, final_parts = objective(final, frozen_identity, arrays, data)
            return final, history, final_parts

        return run

    def _assemble_result(
        self, inputs: FitInputs, problem: _PreparedProblem, shape: PersonShape,
        params: dict[str, jax.Array], history: dict[str, NDArray[np.float64]],
    ) -> ParametricFitResult:
        sparse = problem.sparse
        n_frames = inputs.n_frames
        expression = np.zeros((n_frames, sparse.expression_dim))
        expression[:, sparse.active_expression] = np.asarray(params["expression"], dtype=np.float64)
        rotations = np.zeros((n_frames, sparse.num_joints, 3))
        rotations[:, self._active_joints] = np.asarray(params["rotations"], dtype=np.float64)
        translation = np.asarray(params["translation"], dtype=np.float64) * _TRANSLATION_PARAM_SCALE_M

        identity = jnp.asarray(shape.identity[sparse.active_identity], jnp.float32)
        points_m = np.asarray(
            sparse_points(sparse.arrays, sparse.joint_parent_indices, identity,
                          jnp.asarray(params["expression"]), jnp.asarray(rotations, jnp.float32),
                          jnp.asarray(translation, jnp.float32)),
            dtype=np.float64,
        )
        columns = problem.selection.input_columns
        fitted = np.full((n_frames, inputs.n_keypoints, 3), np.nan)
        fitted[:, columns] = points_m / inputs.world_unit_m
        fitted[~problem.valid_frames] = np.nan

        errors = np.full((inputs.n_cameras, n_frames, inputs.n_keypoints), np.nan)
        for c, camera in enumerate(inputs.cameras):
            projected = camera.project(fitted)
            observed = inputs.points_2d[c]
            seen = (inputs.confidence_2d[c] >= self.config.min_confidence) & np.isfinite(observed).all(axis=-1)
            distance = np.linalg.norm(projected - observed, axis=-1)
            errors[c][seen] = distance[seen]

        return ParametricFitResult(
            model_name=self._model_name,
            keypoint_names=inputs.keypoint_names,
            shape=shape,
            expression=expression,
            rotations=rotations,
            translation=translation,
            joint_names=self._joint_names,
            fitted_keypoints_3d=fitted,
            reprojection_error_px=errors,
            valid_frames=problem.valid_frames.copy(),
            timestamps_s=inputs.timestamps_s.copy(),
            world_unit_m=inputs.world_unit_m,
            loss_history=history,
        )


def _scaled_camera(inputs: FitInputs, camera_index: int) -> CameraParameters:
    """Camera with translation in meters, matching the fitter's internal units."""
    camera = inputs.cameras[camera_index]
    if inputs.world_unit_m == 1.0:
        return camera
    return CameraParameters(
        name=camera.name,
        intrinsic_matrix=camera.intrinsic_matrix,
        distortion=camera.distortion,
        rotation_vector=camera.rotation_vector,
        translation=camera.translation * inputs.world_unit_m,
        image_size=camera.image_size,
    )


def _matrix_to_rotvec(rotations: NDArray[np.float64]) -> NDArray[np.float64]:
    return Rotation.from_matrix(rotations).as_rotvec()


def _slice_frames(data: _FitData, frames: NDArray[np.intp]) -> _FitData:
    frames_j = jnp.asarray(frames)
    full = data.spacing
    if frames.size >= 3 and np.all(np.diff(frames) == 1):
        start, stop = int(frames[0]), int(frames[-1])
        spacing = TemporalSpacing(
            inverse_dt=full.inverse_dt[start:stop],
            velocity_mask=full.velocity_mask[start:stop],
            inverse_dt_mid=full.inverse_dt_mid[start:stop - 1],
            acceleration_mask=full.acceleration_mask[start:stop - 1],
        )
    else:
        spacing = losses.temporal_spacing(np.arange(frames.size, dtype=np.float64), max_gap_s=0.0)
    return _FitData(
        points_3d=data.points_3d[frames_j],
        confidence_3d=data.confidence_3d[frames_j],
        points_2d=data.points_2d[:, frames_j],
        confidence_2d=data.confidence_2d[:, frames_j],
        camera_rotations=data.camera_rotations,
        camera_translations=data.camera_translations,
        camera_intrinsics=data.camera_intrinsics,
        spacing=spacing,
    )


def _select_keyframes(scores: NDArray[np.float64], valid: NDArray[np.bool_], count: int) -> NDArray[np.intp]:
    """Best-scoring valid frame from each of `count` equal chunks of the valid frames."""
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        raise ValueError("No frame has enough keypoints to solve shape")
    if valid_idx.size <= count:
        return valid_idx
    chunks = np.array_split(valid_idx, count)
    return np.array([chunk[np.argmax(scores[chunk])] for chunk in chunks], dtype=np.intp)


def _window_starts(n_frames: int, window: int, overlap: int) -> list[int]:
    step = max(window - overlap, 1)
    starts = list(range(0, n_frames - window, step))
    starts.append(n_frames - window)
    return starts


def _window_owner(n_frames: int, starts: list[int], window: int) -> NDArray[np.intp]:
    """Assign each frame to the window whose center is nearest."""
    centers = np.array(starts, dtype=np.float64) + (window - 1) / 2.0
    frames = np.arange(n_frames, dtype=np.float64)
    return np.argmin(np.abs(frames[:, None] - centers[None, :]), axis=1)


PARAMETRIC_FITTER_REGISTRY["gnm_head"] = GnmHeadFitter
