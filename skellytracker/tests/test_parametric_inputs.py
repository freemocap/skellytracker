"""Parametric fitting primitives that need neither JAX nor GNM."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import skellytracker
from skellytracker.core.data_primitives.keypoints import Keypoints
from skellytracker.core.data_primitives.observation import Observation, StageObservation
from skellytracker.core.detectors.keypoint_detectors._schema_loader import (
    load_point_names,
)
from skellytracker.core.parametric.camera_parameters import (
    CameraParameters,
    load_anipose_calibration_toml,
)
from skellytracker.core.parametric.correspondence import ModelCorrespondence
from skellytracker.core.parametric.fit_inputs import FitInputs
from skellytracker.core.parametric.fit_result import ParametricFitResult, PersonShape
from skellytracker.core.parametric.gnm.gnm_head_fitter_config import (
    DEFAULT_CORRESPONDENCE_PATH,
    GnmHeadFitterConfig,
)
from skellytracker.core.parametric.parametric_fitter import (
    ParametricFitterConfig,
    build_parametric_fitter,
)
from skellytracker.core.parametric.rigid_alignment import (
    fill_missing_poses,
    pnp_world_pose,
    ransac_rigid_transform,
    similarity_scale,
    triangulate_views,
    weighted_rigid_transform,
)

_FACE_SCHEMA_PATH = (
    Path(skellytracker.__file__).parent
    / "core/detectors/keypoint_detectors/mediapipe/face/mediapipe_face_contour.yaml"
)


def _camera(distortion=(0.08, -0.03, 0.001, -0.001, 0.0)) -> CameraParameters:
    return CameraParameters(
        name="cam_0",
        intrinsic_matrix=np.array([[900.0, 0, 640], [0, 910.0, 360], [0, 0, 1]]),
        distortion=np.array(distortion),
        rotation_vector=np.array([0.1, -0.2, 0.05]),
        translation=np.array([0.02, -0.01, 1.2]),
        image_size=(1280, 720),
    )


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(rng.normal(size=3) * 0.5)
    return rotation


def test_camera_projection_matches_cv2_and_undistort_round_trips() -> None:
    camera = _camera()
    rng = np.random.default_rng(0)
    points = rng.normal(size=(5, 7, 3)) * 0.1
    projected = camera.project(points)
    expected, _ = cv2.projectPoints(
        points.reshape(-1, 1, 3), camera.rotation_vector, camera.translation,
        camera.intrinsic_matrix, camera.distortion,
    )
    np.testing.assert_allclose(projected.reshape(-1, 2), expected.reshape(-1, 2))

    pinhole = CameraParameters(
        name="ideal", intrinsic_matrix=camera.intrinsic_matrix, distortion=np.zeros(5),
        rotation_vector=camera.rotation_vector, translation=camera.translation, image_size=camera.image_size,
    )
    np.testing.assert_allclose(camera.undistort_points(projected), pinhole.project(points), atol=1e-3)


def test_camera_nan_points_stay_nan() -> None:
    camera = _camera()
    points = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]])
    assert np.isnan(camera.project(points)[1]).all()
    assert np.isfinite(camera.project(points)[0]).all()
    pixels = np.array([[640.0, 360.0], [np.nan, np.nan]])
    undistorted = camera.undistort_points(pixels)
    assert np.isnan(undistorted[1]).all() and np.isfinite(undistorted[0]).all()


def test_load_anipose_calibration(tmp_path) -> None:
    path = tmp_path / "calibration.toml"
    path.write_text(
        """
[cam_0]
name = "cam_0"
size = [ 1280, 720,]
matrix = [ [ 900.0, 0.0, 640.0,], [ 0.0, 900.0, 360.0,], [ 0.0, 0.0, 1.0,],]
distortions = [ 0.1, -0.05, 0.0, 0.0, 0.0,]
rotation = [ 0.0, 0.1, 0.0,]
translation = [ 10.0, 0.0, 1000.0,]

[metadata]
adjusted = false
"""
    )
    (camera,) = load_anipose_calibration_toml(path)
    assert camera.name == "cam_0"
    assert camera.image_size == (1280, 720)
    np.testing.assert_allclose(camera.translation, [10.0, 0.0, 1000.0])


def test_load_id_keyed_calibration_orders_by_index(tmp_path) -> None:
    table = """
[{key}]
name = "{key}"
id = "{key}"
index = {index}
size = [ 1280, 720,]
matrix = [ [ 900.0, 0.0, 640.0,], [ 0.0, 900.0, 360.0,], [ 0.0, 0.0, 1.0,],]
distortions = [ 0.0, 0.0, 0.0, 0.0, 0.0,]
rotation = [ 0.0, 0.0, 0.0,]
translation = [ 0.0, 0.0, 0.0,]
"""
    path = tmp_path / "calibration.toml"
    path.write_text(
        table.format(key="539d", index=1)
        + table.format(key="2725", index=0)
        + "\n[metadata]\nsolver_method = \"anipose\"\n[metadata.board]\nsquares_x = 7\n"
    )
    cameras = load_anipose_calibration_toml(path)
    assert [camera.name for camera in cameras] == ["2725", "539d"]


def _observation(frame: int, names: tuple[str, ...], xy: np.ndarray, visibility: np.ndarray) -> Observation:
    xyz = np.zeros((len(names), 3))
    xyz[:, :2] = xy
    keypoints = Keypoints(names=names, xyz=xyz, visibility=visibility)
    return Observation(
        frame_number=frame, image_size=(720, 1280),
        stages={"face": StageObservation(name="face", keypoints=keypoints)},
    )


def test_fit_inputs_from_observations_indexes_names_and_copies() -> None:
    names = ("face_0001", "face_0002", "face_0003")
    xy_a = np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan]])
    obs_a = _observation(0, names, xy_a, np.array([0.9, 0.8, 0.7]))
    reordered = ("face_0003", "extra", "face_0001")
    obs_b = _observation(0, reordered, np.array([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]), np.array([0.5, 0.5, 0.6]))
    empty = Observation(frame_number=1, image_size=(720, 1280), stages={})
    inputs = FitInputs.from_observations(
        [[obs_a, empty], [obs_b, obs_b]], "face", [_camera(), _camera()], fps=30.0,
    )
    assert inputs.keypoint_names == names
    assert inputs.points_2d.shape == (2, 2, 3, 2)
    np.testing.assert_allclose(inputs.points_2d[0, 0, :2], xy_a[:2])
    assert np.isnan(inputs.points_2d[0, 0, 2]).all() and inputs.confidence_2d[0, 0, 2] == 0.0
    assert np.isnan(inputs.points_2d[0, 1]).all() and not inputs.confidence_2d[0, 1].any()
    np.testing.assert_allclose(inputs.points_2d[1, 0, 0], [9.0, 10.0])
    np.testing.assert_allclose(inputs.points_2d[1, 0, 2], [5.0, 6.0])
    assert np.isnan(inputs.points_2d[1, 0, 1]).all()
    np.testing.assert_allclose(inputs.timestamps_s, [0.0, 1 / 30])

    obs_a.stages["face"].keypoints.xyz[:] = -1.0
    np.testing.assert_allclose(inputs.points_2d[0, 0, 0], [1.0, 2.0])


def test_with_mean_keypoints_appends_derived_points_only_where_sources_exist() -> None:
    names = ("ring_a", "ring_b", "other")
    points_2d = np.array([[[[0.0, 0.0], [2.0, 4.0], [9.0, 9.0]], [[0.0, 0.0], [np.nan, np.nan], [9.0, 9.0]]]])
    confidence_2d = np.array([[[0.9, 0.6, 1.0], [0.9, 0.0, 1.0]]])
    points_3d = np.array([[[0.0, 0, 0], [2.0, 2, 2], [5.0, 5, 5]], [[0.0, 0, 0], [4.0, 4, 4], [5.0, 5, 5]]])
    inputs = FitInputs(names, points_2d, confidence_2d, (_camera(),), np.arange(2.0), points_3d=points_3d)
    derived = inputs.with_mean_keypoints({"center": ("ring_a", "ring_b"), "other": ("ring_a",), "x": ("nope",)})
    assert derived.keypoint_names == ("ring_a", "ring_b", "other", "center")
    np.testing.assert_allclose(derived.points_2d[0, 0, 3], [1.0, 2.0])
    assert derived.confidence_2d[0, 0, 3] == pytest.approx(0.6)
    assert np.isnan(derived.points_2d[0, 1, 3]).all() and derived.confidence_2d[0, 1, 3] == 0.0
    np.testing.assert_allclose(derived.points_3d[:, 3], [[1.0, 1, 1], [2.0, 2, 2]])
    assert inputs.n_keypoints == 3
    assert inputs.with_mean_keypoints({"other": ("ring_a",)}) is inputs


def test_fit_inputs_validation() -> None:
    names = ("a", "b")
    with pytest.raises(ValueError, match="points_2d"):
        FitInputs(names, np.zeros((1, 2, 3, 2)), np.zeros((1, 2, 3)), (_camera(),), np.arange(2.0))
    with pytest.raises(ValueError, match="cameras"):
        FitInputs(names, np.zeros((2, 2, 2, 2)), np.zeros((2, 2, 2)), (_camera(),), np.arange(2.0))
    with pytest.raises(ValueError, match="increasing"):
        FitInputs(names, np.zeros((1, 2, 2, 2)), np.zeros((1, 2, 2)), (_camera(),), np.zeros(2))
    inputs = FitInputs(
        names, np.zeros((1, 2, 2, 2)), np.zeros((1, 2, 2)), (_camera(),), np.arange(2.0),
        points_3d=np.array([[[0, 0, 0], [np.nan, 0, 0]]] * 2, dtype=np.float64),
    )
    np.testing.assert_array_equal(inputs.confidence_3d, [[1.0, 0.0], [1.0, 0.0]])


def test_packaged_mediapipe_correspondence_covers_face_schema() -> None:
    correspondence = ModelCorrespondence.from_yaml(DEFAULT_CORRESPONDENCE_PATH)
    assert correspondence.model == "gnm_head"
    np.testing.assert_allclose(correspondence.weights.sum(axis=1), 1.0, atol=1e-5)
    assert (correspondence.weights >= 0).all()
    contour = load_point_names(_FACE_SCHEMA_PATH)
    selected = correspondence.select(("unrelated", *contour))
    assert selected.input_columns[0] == 1
    iris_ring = {f"face_{i:04d}" for i in (469, 470, 471, 472, 474, 475, 476, 477)}
    assert set(contour) - set(selected.keypoint_names) <= iris_ring
    with pytest.raises(ValueError, match="built for"):
        correspondence.check_model("gnm_head", "99.0")
    with pytest.raises(ValueError, match="None of"):
        correspondence.select(("nothing",))


def test_shape_and_result_round_trip(tmp_path) -> None:
    shape = PersonShape(model_name="gnm_head_v4.0", identity=np.arange(5, dtype=np.float64))
    shape.save(tmp_path / "shape.npz")
    loaded_shape = PersonShape.load(tmp_path / "shape.npz")
    assert loaded_shape.model_name == shape.model_name
    np.testing.assert_array_equal(loaded_shape.identity, shape.identity)

    fitted = np.random.default_rng(0).normal(size=(3, 2, 3))
    result = ParametricFitResult(
        model_name="gnm_head_v4.0", keypoint_names=("a", "b"), shape=shape,
        expression=np.zeros((3, 4)), rotations=np.zeros((3, 2, 3)), translation=np.zeros((3, 3)),
        joint_names=("neck", "head"), fitted_keypoints_3d=fitted,
        reprojection_error_px=np.zeros((1, 3, 2)), valid_frames=np.array([True, False, True]),
        timestamps_s=np.arange(3.0), world_unit_m=0.001, loss_history={"refine_2d": np.ones(4)},
    )
    result.save(tmp_path / "result.npz")
    loaded = ParametricFitResult.load(tmp_path / "result.npz")
    assert loaded.keypoint_names == ("a", "b") and loaded.world_unit_m == 0.001
    np.testing.assert_array_equal(loaded.fitted_keypoints_3d, fitted)
    np.testing.assert_array_equal(loaded.loss_history["refine_2d"], np.ones(4))
    keypoints = loaded.to_keypoints(0)
    keypoints.xyz[:] = 0.0
    np.testing.assert_array_equal(loaded.fitted_keypoints_3d, fitted)
    assert np.isnan(loaded.to_keypoints(1).xyz).all()


def test_rigid_alignment_recovers_pose_with_outliers() -> None:
    rng = np.random.default_rng(3)
    source = rng.normal(size=(40, 3)) * 0.05
    rotation = _random_rotation(rng)
    translation = np.array([0.1, -0.2, 0.9])
    target = source @ rotation.T + translation
    r, t = weighted_rigid_transform(source, target)
    np.testing.assert_allclose(r, rotation, atol=1e-9)
    np.testing.assert_allclose(t, translation, atol=1e-9)

    corrupted = target.copy()
    corrupted[:8] += rng.normal(size=(8, 3)) * 0.1
    r, t, inliers = ransac_rigid_transform(
        source, corrupted, np.ones(40), inlier_threshold=0.01, iterations=100, rng=rng
    )
    np.testing.assert_allclose(r, rotation, atol=1e-6)
    assert inliers[8:].all()


def test_pnp_world_pose_round_trip() -> None:
    rng = np.random.default_rng(4)
    model_points = rng.normal(size=(30, 3)) * 0.05
    rotation = _random_rotation(rng)
    translation = np.array([0.0, 0.05, 0.1])
    camera = _camera(distortion=(0.0, 0.0, 0.0, 0.0, 0.0))
    pixels = camera.project(model_points @ rotation.T + translation)
    pose = pnp_world_pose(model_points, pixels, camera, reprojection_threshold_px=2.0)
    assert pose is not None
    np.testing.assert_allclose(pose[0], rotation, atol=1e-5)
    np.testing.assert_allclose(pose[1], translation, atol=1e-5)


def test_triangulate_views_recovers_points_and_masks_single_view() -> None:
    rng = np.random.default_rng(5)
    points = rng.normal(size=(20, 3)) * 0.05 + np.array([0.0, 0.0, 0.1])
    front = _camera(distortion=(0.0, 0.0, 0.0, 0.0, 0.0))
    side = CameraParameters(
        name="cam_1",
        intrinsic_matrix=front.intrinsic_matrix,
        distortion=front.distortion,
        rotation_vector=np.array([0.0, -0.9, 0.0]),
        translation=np.array([0.1, 0.0, 1.1]),
        image_size=front.image_size,
    )
    pixels = np.stack([front.project(points), side.project(points)])
    confidence = np.ones((2, 20))
    confidence[1, 0] = 0.0
    pixels[1, 1] = np.nan
    triangulated, out_confidence = triangulate_views(pixels, confidence, (front, side))
    np.testing.assert_allclose(triangulated[2:], points[2:], atol=1e-6)
    assert np.isnan(triangulated[:2]).all() and (out_confidence[:2] == 0).all()
    np.testing.assert_allclose(out_confidence[2:], 1.0)


def test_triangulate_views_millimeter_calibration_with_camera_at_origin() -> None:
    rng = np.random.default_rng(6)
    points = rng.normal(size=(30, 3)) * 50.0 + np.array([0.0, 0.0, 600.0])
    intrinsics = np.array([[945.0, 0, 639.5], [0, 945.0, 359.5], [0, 0, 1]])
    origin_camera = CameraParameters(
        name="2725", intrinsic_matrix=intrinsics, distortion=np.zeros(5),
        rotation_vector=np.zeros(3), translation=np.zeros(3), image_size=(1280, 720),
    )
    side_camera = CameraParameters(
        name="539d", intrinsic_matrix=intrinsics, distortion=np.zeros(5),
        rotation_vector=np.array([-0.1, 1.04, 0.12]), translation=np.array([-530.0, -199.0, 162.0]),
        image_size=(1280, 720),
    )
    cameras = (origin_camera, side_camera)
    pixels = np.stack([camera.project(points) for camera in cameras])
    pixels += rng.normal(scale=1.0, size=pixels.shape)
    triangulated, _ = triangulate_views(pixels, np.ones((2, 30)), cameras)
    errors = np.stack([np.linalg.norm(camera.project(triangulated) - pixels[i], axis=-1)
                       for i, camera in enumerate(cameras)])
    assert np.median(errors[0]) > 0.05 and np.median(errors[1]) > 0.05
    assert np.median(errors) < 1.5
    assert np.median(np.linalg.norm(triangulated - points, axis=-1)) < 3.0


def test_fill_missing_poses_interpolates_and_holds_ends() -> None:
    rotations = np.tile(np.eye(3), (4, 1, 1))
    rotations[3], _ = cv2.Rodrigues(np.array([0.0, 0.6, 0.0]))
    translations = np.array([[0.0, 0, 0], [9, 9, 9], [9, 9, 9], [3.0, 0, 0]])
    solved = np.array([True, False, False, True])
    r, t = fill_missing_poses(rotations, translations, solved, np.arange(4.0))
    np.testing.assert_allclose(t[:, 0], [0, 1, 2, 3])
    rvec, _ = cv2.Rodrigues(r[1])
    np.testing.assert_allclose(rvec.ravel(), [0, 0.2, 0], atol=1e-9)
    with pytest.raises(ValueError):
        fill_missing_poses(rotations, translations, np.zeros(4, bool), np.arange(4.0))


def test_unknown_fitter_type_is_rejected() -> None:
    class UnknownConfig(ParametricFitterConfig):
        fitter_type: str = "no_such_model"

    with pytest.raises(KeyError, match="no_such_model"):
        build_parametric_fitter(UnknownConfig())


def test_gnm_config_round_trips_through_json() -> None:
    config = GnmHeadFitterConfig(window_size=64, sigma_2d_px=3.0)
    restored = GnmHeadFitterConfig.model_validate_json(config.model_dump_json())
    assert restored == config


def test_similarity_scale_recovers_scale_under_rotation() -> None:
    rng = np.random.default_rng(7)
    source = rng.normal(size=(25, 3))
    target = 0.54 * source @ _random_rotation(rng).T + np.array([1.0, -2.0, 3.0])
    assert similarity_scale(source, target) == pytest.approx(0.54)
