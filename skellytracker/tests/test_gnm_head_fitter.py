"""GNM Head fitting on synthetic MediaPipe-face keypoints (requires the 'gnm' extra).

Ground truth is generated with GNM's full forward pass and the packaged
correspondence, independently of the fitter's sparse forward pass.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("gnm")
pytest.importorskip("optax")
jnp = pytest.importorskip("jax.numpy")

import skellytracker
from skellytracker.core.detectors.keypoint_detectors._schema_loader import (
    load_point_names,
)
from skellytracker.core.parametric.camera_parameters import (
    CameraParameters,
)
from skellytracker.core.parametric.correspondence import (
    ModelCorrespondence,
)
from skellytracker.core.parametric.fit_inputs import FitInputs
from skellytracker.core.parametric.fit_result import PersonShape
from skellytracker.core.parametric.gnm.gnm_head_fitter import (
    GnmHeadFitter,
)
from skellytracker.core.parametric.gnm.gnm_head_fitter_config import (
    DEFAULT_CORRESPONDENCE_PATH,
    GnmHeadFitterConfig,
)
from skellytracker.core.parametric.gnm.gnm_model import (
    load_gnm_head,
    prepare_sparse_gnm,
    sparse_points,
)
from skellytracker.core.parametric.parametric_fitter import (
    build_parametric_fitter,
)

pytestmark = pytest.mark.gnm

_FACE_SCHEMA_PATH = (
    Path(skellytracker.__file__).parent
    / "core/detectors/keypoint_detectors/mediapipe/face/mediapipe_face_contour.yaml"
)
_N_FRAMES = 40


@pytest.fixture(scope="module")
def model():
    try:
        return load_gnm_head()
    except (OSError, ConnectionError) as error:
        pytest.skip(f"GNM Head weights unavailable: {error}")


@pytest.fixture(scope="module")
def correspondence() -> ModelCorrespondence:
    return ModelCorrespondence.from_yaml(DEFAULT_CORRESPONDENCE_PATH)


@pytest.fixture(scope="module")
def fitter(model) -> GnmHeadFitter:
    return build_parametric_fitter(GnmHeadFitterConfig())


def _ground_truth(model, correspondence: ModelCorrespondence, names: tuple[str, ...], seed: int = 1):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, _N_FRAMES)
    identity = np.zeros(model.identity_dim, np.float32)
    identity[:170] = rng.normal(size=170) * 0.8
    expression = np.zeros((_N_FRAMES, model.expression_dim), np.float32)
    for start, count in ((0, 10), (100, 10), (200, 15)):
        expression[:, start:start + count] = np.sin(2 * np.pi * t + rng.uniform(0, 6))[:, None] * rng.normal(
            size=count) * 0.8
    rotations = np.zeros((_N_FRAMES, model.num_joints, 3), np.float32)
    rotations[:, 0, 1] = 0.4 * np.sin(2 * np.pi * t)
    rotations[:, 0, 0] = 0.15 * np.cos(2 * np.pi * t)
    rotations[:, 2:, 1] = 0.2 * np.sin(4 * np.pi * t)[:, None]
    translation = np.zeros((_N_FRAMES, 3), np.float32)
    translation[:, 0] = 0.05 * t
    vertices = np.asarray(
        model(np.broadcast_to(identity, (_N_FRAMES, identity.size)), expression, rotations, translation),
        dtype=np.float64,
    )
    known = {name: i for i, name in enumerate(correspondence.keypoint_names)}
    points = np.full((_N_FRAMES, len(names), 3), np.nan)
    for column, name in enumerate(names):
        if name in known:
            row = known[name]
            points[:, column] = (
                vertices[:, correspondence.vertex_indices[row]] * correspondence.weights[row][None, :, None]
            ).sum(axis=1)
    # Iris rings straddle the corresponded centers so the derived (mean) center is exact in 3D.
    ring_offsets = np.array([[0.005, 0, 0], [0, 0.005, 0], [-0.005, 0, 0], [0, -0.005, 0]])
    for center, ring in correspondence.derived_keypoints.items():
        center_row = known[center]
        center_points = (
            vertices[:, correspondence.vertex_indices[center_row]]
            * correspondence.weights[center_row][None, :, None]
        ).sum(axis=1)
        for offset, name in zip(ring_offsets, ring, strict=True):
            if name in names:
                points[:, names.index(name)] = center_points + offset
    return identity, vertices, points


def _look_at_camera(name: str, position: np.ndarray, world_unit_m: float) -> CameraParameters:
    target = np.array([0.0, 0.27, 0.05])
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(np.array([0.0, -1.0, 0.0]), forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    rotation_vector, _ = cv2.Rodrigues(rotation)
    return CameraParameters(
        name=name,
        intrinsic_matrix=np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]),
        distortion=np.array([0.05, -0.02, 0.0, 0.0, 0.0]),
        rotation_vector=rotation_vector.ravel(),
        translation=(-rotation @ position) / world_unit_m,
        image_size=(1280, 720),
    )


def _inputs(points_m: np.ndarray, names: tuple[str, ...], *, n_cameras: int, with_3d: bool,
            world_unit_m: float = 0.001, seed: int = 2) -> FitInputs:
    """Noisy, outlier-contaminated observations; world units are millimeters."""
    rng = np.random.default_rng(seed)
    positions = [np.array([0.0, 0.27, 1.0]), np.array([0.7, 0.3, 0.75]), np.array([-0.7, 0.25, 0.75])]
    cameras = tuple(_look_at_camera(f"cam_{i}", positions[i], world_unit_m) for i in range(n_cameras))
    points_world = points_m / world_unit_m
    points_2d = np.stack([camera.project(points_world) for camera in cameras])
    points_2d += rng.normal(size=points_2d.shape)
    outliers = rng.random(points_2d.shape[:3]) < 0.1
    points_2d[outliers] += rng.normal(size=(int(outliers.sum()), 2)) * 40.0
    confidence = np.where(np.isfinite(points_2d).all(axis=-1), 0.9, 0.0)
    points_3d = None
    if with_3d:
        points_3d = points_world + rng.normal(size=points_world.shape) * 2.0
        bad = rng.random(points_3d.shape[:2]) < 0.1
        points_3d[bad] += rng.normal(size=(int(bad.sum()), 3)) * 30.0
    return FitInputs(
        keypoint_names=names, points_2d=points_2d, confidence_2d=confidence, cameras=cameras,
        timestamps_s=np.arange(_N_FRAMES) / 30.0, points_3d=points_3d, world_unit_m=world_unit_m,
    )


@pytest.fixture(scope="module")
def scenario(model, correspondence):
    names = load_point_names(_FACE_SCHEMA_PATH)
    identity, vertices, points = _ground_truth(model, correspondence, names)
    return names, identity, vertices, points


def _corresponded_error_mm(result, points_m: np.ndarray) -> np.ndarray:
    fitted_m = result.fitted_keypoints_3d[:, : points_m.shape[1]] * result.world_unit_m
    return np.linalg.norm(fitted_m - points_m, axis=-1) * 1000.0


def test_sparse_forward_matches_full_model(model, correspondence, scenario) -> None:
    names, identity, _, _ = scenario
    selection = correspondence.select(names)
    sparse = prepare_sparse_gnm(
        model, selection.vertex_indices, selection.weights,
        np.arange(model.identity_dim), np.arange(model.expression_dim),
    )
    rng = np.random.default_rng(5)
    expression = rng.normal(size=(3, model.expression_dim)).astype(np.float32) * 0.5
    rotations = rng.normal(size=(3, model.num_joints, 3)).astype(np.float32) * 0.2
    translation = rng.normal(size=(3, 3)).astype(np.float32) * 0.1
    full = np.asarray(model(np.broadcast_to(identity, (3, identity.size)), expression, rotations, translation))
    expected = (full[:, selection.vertex_indices] * selection.weights[None, :, :, None]).sum(axis=2)
    actual = np.asarray(sparse_points(
        sparse.arrays, sparse.joint_parent_indices,
        jnp.asarray(identity), jnp.asarray(expression), jnp.asarray(rotations), jnp.asarray(translation),
    ))
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_multiview_fit_recovers_keypoints_despite_outliers(fitter, scenario) -> None:
    names, _, _, points = scenario
    inputs = _inputs(points, names, n_cameras=3, with_3d=True)
    result = fitter.fit_sequence(inputs)

    assert result.valid_frames.all()
    errors = _corresponded_error_mm(result, points)
    assert np.nanmedian(errors) < 1.5
    assert np.nanpercentile(errors, 95) < 4.0
    assert np.nanmedian(result.reprojection_error_px) < 1.6
    assert set(result.loss_history) == {"shape", "fit_3d", "refine_2d"}
    for history in result.loss_history.values():
        assert history[-1] < history[0]
    assert result.keypoint_names[: len(names)] == names
    assert result.keypoint_names[len(names):] == ("face_0468", "face_0473")
    iris_fitted_m = result.fitted_keypoints_3d[:, len(names):] * result.world_unit_m
    iris_truth_m = np.stack([points[:, [names.index(f"face_{i:04d}") for i in ring]].mean(axis=1)
                             for ring in ((469, 470, 471, 472), (474, 475, 476, 477))], axis=1)
    assert np.median(np.linalg.norm(iris_fitted_m - iris_truth_m, axis=-1)) * 1000 < 2.0
    unmapped = names.index("face_0474")
    assert np.isnan(result.fitted_keypoints_3d[:, unmapped]).all()


def test_monocular_fit_matches_image_and_shape_up_to_depth(fitter, scenario) -> None:
    names, _, _, points = scenario
    inputs = _inputs(points, names, n_cameras=1, with_3d=False)
    result = fitter.fit_sequence(inputs)

    assert np.nanmedian(result.reprojection_error_px) < 1.6
    fitted_m = result.fitted_keypoints_3d[:, : points.shape[1]] * result.world_unit_m
    offset = np.nanmean(fitted_m - points, axis=1, keepdims=True)
    aligned_mm = np.linalg.norm(fitted_m - points - offset, axis=-1) * 1000.0
    assert np.nanmedian(aligned_mm) < 3.0
    assert np.linalg.norm(offset, axis=-1).mean() < 0.06


def test_shape_solved_once_is_frozen(fitter, scenario) -> None:
    names, _, _, points = scenario
    inputs = _inputs(points, names, n_cameras=2, with_3d=False)
    shape = fitter.fit_shape(inputs)
    assert shape.model_name == fitter.model_name

    result = fitter.fit_sequence(inputs, shape)
    np.testing.assert_array_equal(result.shape.identity, shape.identity)
    assert "shape" not in result.loss_history
    assert np.nanmedian(result.reprojection_error_px) < 1.6

    with pytest.raises(ValueError, match="PersonShape"):
        fitter.fit_sequence(inputs, PersonShape(model_name="other_model", identity=shape.identity))


def test_windowed_refinement_matches_whole_sequence(scenario) -> None:
    names, _, _, points = scenario
    inputs = _inputs(points, names, n_cameras=3, with_3d=True)
    windowed = build_parametric_fitter(GnmHeadFitterConfig(window_size=16, window_overlap=6))
    result = windowed.fit_sequence(inputs)
    assert np.nanmedian(_corresponded_error_mm(result, points)) < 1.5
    assert np.nanmedian(result.reprojection_error_px) < 1.6


def test_missing_frames_are_masked_and_bridged(fitter, scenario) -> None:
    names, _, _, points = scenario
    inputs = _inputs(points, names, n_cameras=2, with_3d=False)
    inputs.points_2d[:, 10:13] = np.nan
    inputs.confidence_2d[:, 10:13] = 0.0
    result = fitter.fit_sequence(inputs)
    assert not result.valid_frames[10:13].any() and result.valid_frames[:10].all()
    assert np.isnan(result.fitted_keypoints_3d[10:13]).all()
    assert np.isfinite(result.translation[10:13]).all()
    np.testing.assert_allclose(result.translation[11], result.translation[[9, 13]].mean(axis=0), atol=0.01)


def test_vertices_are_in_world_units(fitter, scenario) -> None:
    names, _, vertices, points = scenario
    inputs = _inputs(points, names, n_cameras=3, with_3d=True)
    result = fitter.fit_sequence(inputs)
    mesh = fitter.vertices(result, np.array([0, 20]))
    assert mesh.shape == (2, vertices.shape[1], 3)
    face = fitter.model.vertex_group_mask("hockey_mask")
    error_mm = np.linalg.norm(mesh[:, face] * result.world_unit_m - vertices[[0, 20]][:, face], axis=-1) * 1000
    assert np.median(error_mm) < 3.0


def test_wrong_calibration_units_are_reported(fitter, scenario) -> None:
    names, _, _, points = scenario
    inputs = _inputs(points, names, n_cameras=2, with_3d=False)
    mislabeled = dataclasses.replace(inputs, world_unit_m=0.0005)
    with pytest.raises(ValueError, match=r"0\.5\dx the size of GNM's average head.*about 0\.00(09|10)"):
        fitter.fit_sequence(mislabeled)


def test_3d_points_in_another_world_frame_are_rejected(fitter, scenario) -> None:
    names, _, _, points = scenario
    inputs = _inputs(points, names, n_cameras=2, with_3d=True)
    rotation, _ = cv2.Rodrigues(np.array([0.0, 0.0, 2.0]))
    reoriented = dataclasses.replace(inputs, points_3d=inputs.points_3d @ rotation.T + 300.0, confidence_3d=None)
    with pytest.raises(ValueError, match="not in the calibration's world frame"):
        fitter.fit_sequence(reoriented)
