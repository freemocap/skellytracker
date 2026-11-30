"""Exercise partial batches through real stage/session code without model downloads."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper
import pytest

from skellytracker.core.data_primitives.bounding_box import BoundingBox
from skellytracker.core.data_primitives.keypoints import Keypoints
from skellytracker.core.detectors.detector_base_classes import KeypointDetector, ObjectDetector
from skellytracker.core.sessions.onnx_session import OnnxSession
from skellytracker.core.sessions.session_errors import InferencePipelineError
from skellytracker.core.tracker.detection_stage import DetectionStage
from skellytracker.core.detectors.detection_context import DetectionContext
from skellytracker.core.tracker.tracker_state import StageState
from skellytracker.core.tracker.tracker_presets import skeleton_tracker_config
from skellytracker.core.temporal_processing.bbox_policy import BBoxPolicy
from skellytracker.core.temporal_processing.keypoint_filtering import OneEuroFilter


def make_session(batch_dimension="batch"):
    shape = [batch_dimension, 3, 8, 8]
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["output"])],
        "batch_identity",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    runtime = ort.InferenceSession(model.SerializeToString(), options,
                                  providers=["CPUExecutionProvider"])
    return OnnxSession(_sessions={"identity": runtime}, batch_size=4)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_supported_batch_sizes_are_quiet_and_preserve_identity(count, caplog):
    session = make_session()
    tensors = {f"camera-{i}": np.full((3, 8, 8), i, np.float32)
               for i in reversed(range(count))}
    try:
        with caplog.at_level(logging.WARNING):
            result = session.run_batched("identity", tensors)
        assert list(result) == list(tensors)
        for camera, tensor in tensors.items():
            np.testing.assert_array_equal(result[camera][0], tensor[None])
        assert not caplog.records
    finally:
        session.close()


def test_unsupported_static_batch_still_raises_model_error():
    session = make_session(batch_dimension=4)
    try:
        with pytest.raises(InferencePipelineError, match="identity"):
            session.run_batched("identity", {"camera": np.ones((3, 8, 8), np.float32)})
    finally:
        session.close()


@pytest.mark.parametrize("present", [(), ("west",), ("west", "south"),
                                     ("west", "south", "north", "east")])
def test_stage_skips_missing_crops_but_retains_every_camera(present, caplog):
    session = make_session()
    session.run = Mock(wraps=session.run)
    preprocess = Mock(side_effect=lambda image: (image.transpose(2, 0, 1).astype(np.float32), None))
    detector = Mock(spec=KeypointDetector,
        session=session, config=SimpleNamespace(model_name="identity"),
        point_names=("test_point",), preprocess=preprocess,
        postprocess=lambda raw, meta: Keypoints(
            names=("test_point",), xyz=np.full((1, 3), raw[0][0, 0, 0, 0], dtype=np.float64),
            visibility=np.ones(1)),
        close=lambda: None,
    )
    # The stage checks the detector class for a custom batch implementation.
    type(detector).detect_batch = KeypointDetector.detect_batch
    objects = Mock(spec=ObjectDetector,
        session=SimpleNamespace(kind="cpu"), close=lambda: None,
        detect=lambda image, *args: [BoundingBox.full_image(8, 8)] if image[0, 0, 0] else [],
    )
    stage = DetectionStage(name="person", keypoint_detectors=[detector], object_detector=objects)
    cameras = ("west", "north", "south", "east")
    images = {camera: np.full((8, 8, 3), i + 1 if camera in present else 0, np.uint8)
              for i, camera in enumerate(cameras)}
    try:
        with caplog.at_level(logging.WARNING):
            observations, states = stage.run_batch(images, {})
        assert list(observations) == list(cameras)
        assert set(states) == set(cameras)
        assert preprocess.call_count == len(present)
        assert session.run.call_count == bool(present)
        if present:
            submitted = session.run.call_args.args[1]["images"]
            assert submitted.shape == (len(present), 3, 8, 8)
            assert np.all(submitted > 0)  # No placeholder images were submitted.
        for i, camera in enumerate(cameras):
            points = observations[camera].keypoints
            assert points.names == ("test_point",)
            if camera in present:
                np.testing.assert_array_equal(points.xyz, np.full((1, 3), i + 1))
                np.testing.assert_array_equal(points.visibility, np.ones(1))
            else:
                assert np.isnan(points.xyz).all()
                np.testing.assert_array_equal(points.visibility, np.zeros(1))
        assert not caplog.records
    finally:
        stage.close()
        session.close()


def test_fixed_batch_uses_warmup_shape_and_returns_only_real_camera_rows():
    session = make_session(batch_dimension=4)
    session._fixed_batch_models = frozenset({"identity"})
    try:
        for keys in ("abcd", "d", "bca", "da", "", "abcde", "dcba"):
            tensors = {key: np.full((3, 8, 8), ord(key), np.float32) for key in keys}
            result = session.run_batched("identity", tensors)
            assert list(result) == list(keys)
            for key, outputs in result.items():
                np.testing.assert_array_equal(outputs[0], tensors[key][None])
    finally:
        session.close()


@pytest.mark.parametrize("mode", ["single", "dynamic", "fixed"])
@pytest.mark.parametrize("smooth", [False, True])
def test_four_camera_leave_and_return(mode, smooth):
    """Real CPU ONNX sessions exercise dynamic and fixed provider shape contracts."""
    objects = make_session()
    poses = make_session(4 if mode == "fixed" else "batch")
    if mode == "fixed":
        poses._fixed_batch_models = frozenset({"identity"})
    poses.run = Mock(wraps=poses.run)
    objects.run = Mock(wraps=objects.run)
    def preprocess(image):
        return image.transpose(2, 0, 1).astype(np.float32), None

    def boxes(value):
        return [BoundingBox.full_image(8, 8)] if value else []

    def points(value):
        if not value:
            return Keypoints.empty(("p", "q"))
        return Keypoints(names=("p", "q"), xyz=np.array([[0., 0., value], [7., 7., value]]),
                         visibility=np.ones(2))

    obj = Mock(spec=ObjectDetector, session=objects, config=SimpleNamespace(model_name="identity"),
               preprocess=preprocess, postprocess=lambda raw, meta: boxes(raw[0].flat[0]),
               detect=lambda image, *args: boxes(image.flat[0]))
    pose = Mock(spec=KeypointDetector, session=poses, config=SimpleNamespace(model_name="identity"),
                point_names=("p", "q"), preprocess=preprocess,
                postprocess=lambda raw, meta: points(raw[0].flat[0]),
                detect=lambda image, *args: points(image.flat[0]))
    type(pose).detect_batch = KeypointDetector.detect_batch
    config = skeleton_tracker_config(model_name="rtmw", confidence_threshold=0.5,
                                     video_fps=2.0, keypoint_bbox_expansion=0.05)
    policy = BBoxPolicy.from_config(config.stages[0].bbox_policy)
    assert policy.redetect_interval == 10
    stage = DetectionStage(name="body", keypoint_detectors=[pose], object_detector=obj, bbox_policy=policy)
    if smooth:
        stage.keypoint_filter = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0, max_gap_frames=2)
    states = {}
    keys = "B" if mode == "single" else "ABCD"
    try:
        for frame in range(27):
            # B exits at 2, stays out across one periodic search, returns at 17.
            # Every camera exits at 24 to exercise the all-empty batch.
            values = {key: ord(key) if frame < 24 and (key != "B" or frame < 2 or frame >= 17)
                      else 0 for key in keys}
            images = {key: np.full((8, 8, 3), value, np.uint8) for key, value in values.items()}
            context = DetectionContext(frame_number=frame, timestamp_ms=500 * frame)
            poses.run.reset_mock()
            objects.run.reset_mock()
            if mode == "single":
                observation, state = stage.run(images["B"], states.get("B", StageState()), context=context)
                observations, states = {"B": observation}, {"B": state}
            else:
                observations, states = stage.run_batch(images, states, context)
            searched = frame in (0, 3, 13, 23, 25)
            for key in keys:
                assert observations[key].detector_ran == searched
                visible = bool(values[key]) and (key != "B" or frame < 2 or frame == 23)
                result = observations[key].keypoints
                assert states[key].bbox_state.pose_measured == visible
                if visible:
                    np.testing.assert_array_equal(result.xyz[:, 2], [ord(key)] * 2)
                elif not smooth:
                    assert result.n_valid == 0
            if mode != "single":
                assert objects.run.call_count == int(searched)
                if searched:
                    assert objects.run.call_args.args[1]["images"].shape[0] == 4
                active = sum(bool(observation.bounding_boxes) for observation in observations.values())
                assert poses.run.call_count == int(active > 0)
                if active:
                    expected = 4 if mode == "fixed" else active
                    assert poses.run.call_args.args[1]["images"].shape[0] == expected
    finally:
        stage.close()
        objects.close()
        poses.close()
