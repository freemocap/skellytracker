"""The stages of a pipeline result have the names and the layout of the legacy `Tracker` preset."""
from types import SimpleNamespace

import numpy as np
import pytest

from skellytracker.core.io.pipeline_observations import (
    observation_layout,
    stages_from_result,
)
from skellytracker.core.io.tracker_profiles import tracker_profile
from skellytracker.core.pipelines import check_pipeline, load_pipeline

OUTPUT = {"yolox-rtmw-wholebody": "wholebody", "yolox-rtmw-wholebody-high-res": "wholebody",
          "mediapipe-holistic-tasks": "holistic", "mediapipe-hands-tasks": "hands"}


def output(pipeline: str, *, present: bool = True, score: float = 0.9):
    """The output of a pipeline with the row number of each point as its x, and minus that as its y."""
    names = tuple(check_pipeline(load_pipeline(f"{pipeline}@skellytracker")).output_schema[OUTPUT[pipeline]]["point_names"])
    rows = np.arange(len(names), dtype=float)
    return names, SimpleNamespace(point_names=names, present=np.array([present]), xy=np.stack([rows, -rows], axis=1)[None],
                                  z=None, score=np.full((1, len(names)), score), side=np.array([1]), track_ids=np.array([7]))


def boxes(present: bool = True):
    return SimpleNamespace(present=np.array([present]), xyxy=np.array([[-5.0, 10.0, 700.0, 300.0]]),
                           score=np.array([0.8]), detector_ran=np.array([True]))


def result(pipeline: str, value) -> dict:
    return {OUTPUT[pipeline]: value, "boxes": boxes(), "image_width": 640, "image_height": 480}


@pytest.mark.parametrize(("pipeline", "preset"), [
    ("yolox-rtmw-wholebody", "rtmpose"), ("yolox-rtmw-wholebody-high-res", "rtmpose"), ("mediapipe-holistic-tasks", "mediapipe")])
def test_each_legacy_point_has_its_own_pipeline_point(pipeline, preset):
    names, value = output(pipeline)
    points = stages_from_result(result(pipeline, value), preset, 0.5)["body"].keypoints
    assert points.names == tracker_profile(preset).keypoint_names
    rows = points.xyz[:, 0].astype(int)
    assert len(set(rows)) == len(rows)
    source = dict(zip(points.names, (names[row] for row in rows), strict=True))
    expected = {"left_wrist": "body/left_wrist", "face_0007": "face/face-7", "right_hand_forefinger2": "right_hand/index_finger_pip",
                "left_hand_pinky_finger4": "left_hand/pinky_tip", "left_hand_root": "left_hand/wrist"} if preset == "rtmpose" else {
                "left_wrist": "body/left_wrist", "face_0007": "face/face_0007", "right_hand_index_finger_pip": "right_hand/index_finger_pip"}
    assert {name: source[name] for name in expected} == expected


def test_a_point_below_the_threshold_and_an_absent_person_are_missing():
    _, low = output("yolox-rtmw-wholebody", score=0.4)
    _, absent = output("yolox-rtmw-wholebody", present=False)
    for value in (low, absent):
        points = stages_from_result(result("yolox-rtmw-wholebody", value), "rtmpose", 0.5)["body"].keypoints
        assert np.isnan(points.xyz).all() and not points.visibility.any()


def test_the_person_box_stays_in_the_image():
    _, value = output("yolox-rtmw-wholebody")
    box, = stages_from_result(result("yolox-rtmw-wholebody", value), "rtmpose", 0.5)["body"].bounding_boxes
    assert (box.x1, box.y1, box.x2, box.y2) == (0, 10, 640, 300)


def test_a_hand_keeps_its_side_and_its_track():
    _, value = output("mediapipe-hands-tasks")
    hand, = stages_from_result(result("mediapipe-hands-tasks", value), "mediapipe_hands", 0.5)["hands"].hands
    assert (hand.track_id, hand.handedness) == (7, "right")
    assert set(hand.sided_keypoints().names) < set(tracker_profile("mediapipe_hands").keypoint_names)


def test_a_body_only_pipeline_with_no_person_box_has_missing_hands_and_no_box():
    names, value = output("yolox-rtmw-wholebody")
    body = [row for row, name in enumerate(names) if name.startswith("body/")]
    value.point_names, value.xy, value.score = tuple(names[row] for row in body), value.xy[:, body], value.score[:, body]
    layout = observation_layout({"wholebody": {"point_names": value.point_names}})
    assert (layout.preset, layout.gives) == ("rtmpose", ("body",))
    stage = stages_from_result({"wholebody": value, "image_width": 640, "image_height": 480}, layout.preset, 0.5)["body"]
    seen = {name for name, point in zip(stage.keypoints.names, stage.keypoints.xyz, strict=True) if not np.isnan(point).any()}
    assert "left_wrist" in seen and not any(name.startswith(("left_hand_", "right_hand_", "face_")) for name in seen)
    assert not stage.bounding_boxes


@pytest.mark.parametrize(("schema", "reason"), [
    ({"boxes": {}}, "gives no points"), ({"hands": {"tracked": False}}, "no track ids"),
    ({"wholebody": {"point_names": ("body/tail",)}}, "no body point")])
def test_a_pipeline_that_cannot_fill_a_layout_has_a_reason(schema, reason):
    with pytest.raises(ValueError, match=reason):
        observation_layout(schema)
