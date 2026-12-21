"""Tests for the node type ``associate``, the field ``side`` and the output ``hands``."""
from __future__ import annotations

import numpy as np
import pytest

from skellytracker.core.pipelines import Frame, load_pipeline, start_pipeline
from skellytracker.core.pipelines._runtime import node_associate as node
from skellytracker.core.pipelines._runtime.context import FrameContext
from skellytracker.core.pipelines.canonical import HandKeypoints
from skellytracker.core.pipelines.config import AssociateParams
from skellytracker.core.pipelines.values import InstanceKeypoints, PortInfo

NAMES = tuple(f"hands/p{i}" for i in range(4))
LEFT, RIGHT = 0, 1
HANDS = {
    "schema_version": "2.0.0",
    "pipeline_id": "hands-test",
    "source": {"name": "skellytracker", "version": "2.0.0"},
    "description": "Hands only.",
    "nodes": [
        {"id": "hands", "type": "mediapipe_tasks", "inputs": {"image": "frame.image"}, "params": {"variant": "hand", "max_instances": 4}},
        {"id": "tracked", "type": "associate", "inputs": {"keypoints": "hands.keypoints"}},
    ],
    "outputs": {"hands": "tracked.keypoints"},
}


def _value(hands: list[tuple[float, int]], rows: int) -> InstanceKeypoints:
    """A value with one square hand of 30 pixels at each ``(x, side)``, then padding rows."""
    value = InstanceKeypoints.empty(NAMES, rows)
    for row, (x, side) in enumerate(hands):
        value.xy[row] = [[x, 30], [x + 30, 30], [x + 30, 60], [x, 60]]
        value.score[row] = value.raw_score[row] = 1.0
        value.instance_score[row], value.present[row], value.side[row] = 1.0, True, side
    return value


def _run(frames: list[list[tuple[float, int]]], rows: int, step_ms: float = 33.0, **params) -> list[tuple[list[int], list[int]]]:
    state, found = None, []
    for index, hands in enumerate(frames):
        context = FrameContext(index, index * step_ms, 640, 480, "video")
        out, state = node.run(AssociateParams(**params), {"keypoints": _value(hands, rows)}, state, context)
        found.append((out["keypoints"].track_ids.tolist(), out["keypoints"].side.tolist()))
    return found


def test_tracks_keep_their_ids_through_a_new_row_order_a_missing_hand_and_one_changed_label():
    # The frames, the ids and the sides of `test_independent_hands.py` of the old hand tracker.
    a, b, c = (10, RIGHT), (300, LEFT), (600, RIGHT)
    found = _run([[a, b, c], [c, a], [b, c, a], [(10, LEFT)]], rows=3)
    assert [ids for ids, _ in found] == [[0, 1, 2], [2, 0, -1], [1, 2, 0], [0, -1, -1]]
    assert found[2][1] == [LEFT, RIGHT, RIGHT]
    assert found[3][1] == [RIGHT, -1, -1]  # the vote over right, right, right, left


def test_two_right_hands_that_cross_keep_their_ids_when_the_row_order_reverses():
    xs = ((20, 132), (40, 112), (60, 92), (80, 72), (100, 52))
    frames = [[(a, RIGHT), (b, RIGHT)] if i < 3 else [(b, RIGHT), (a, RIGHT)] for i, (a, b) in enumerate(xs)]
    assert [ids for ids, _ in _run(frames, rows=2)] == [[0, 1], [0, 1], [0, 1], [1, 0], [1, 0]]


def test_a_refused_timestamp_changes_no_state_and_the_image_mode_passes_the_input():
    value = _value([(10, RIGHT)], 1)
    _, state = node.run(AssociateParams(), {"keypoints": value}, None, FrameContext(0, 0.0, 640, 480, "video"))
    with pytest.raises(ValueError, match="V-node.associate-3"):
        node.run(AssociateParams(), {"keypoints": value}, state, FrameContext(1, 0.0, 640, 480, "video"))
    assert state.next_id == 1 and state.tracks[0].misses == 0
    out, new = node.run(AssociateParams(), {"keypoints": value}, None, FrameContext(0, None, 640, 480, "image"))
    assert out["keypoints"] is value and new is None


def test_the_load_rules_of_the_params_and_of_a_port_that_is_not_sided():
    with pytest.raises(ValueError, match="V-node.associate-1"):
        AssociateParams(iou_weight=0, keypoint_weight=0)
    info = PortInfo("keypoints", max_instances=2, instance_source="body", point_names=NAMES)
    with pytest.raises(ValueError, match="V-node.associate-2"):
        node.output_info("tracked", AssociateParams(), {"keypoints": info})
    outputs, warnings = node.output_info("tracked", AssociateParams(side_vote_frames=1), {"keypoints": info})
    assert outputs["keypoints"].tracked and not outputs["keypoints"].sided and warnings == []


def test_the_output_hands_needs_a_sided_port_with_one_group():
    holistic = {**HANDS, "nodes": [{"id": "holistic", "type": "mediapipe_tasks", "inputs": {"image": "frame.image"}, "params": {"variant": "holistic"}}],
                "outputs": {"hands": "holistic.keypoints"}}
    with pytest.raises(ValueError, match="V-pipeline.outputs-4"), start_pipeline(load_pipeline(holistic), camera_ids=[0], running_mode="image"):
        pass


def test_a_hands_pipeline_gives_the_side_and_a_track_id_for_each_hand(test_image: np.ndarray):
    pytest.importorskip("mediapipe", reason="mediapipe not installed")
    with start_pipeline(load_pipeline(HANDS), camera_ids=[0], running_mode="video", fps=30.0) as run:
        schema = run.output_schema["hands"]
        assert (schema["max_instances"], schema["tracked"], schema["sided"], schema["instance_source"]) == (4, True, True, "hands")
        assert [(group["name"], group["count"]) for group in schema["groups"]] == [("hands", 21)]
        values = [run.process(Frame(test_image, index))["hands"] for index in range(3)]
    for value in values:
        assert isinstance(value, HandKeypoints) and value.xy.shape == (4, 21, 2) and value.point_names[0] == "hands/wrist"
        assert value.present[0] and not value.present.all()  # the test image has a hand, and fewer than 4
        assert set(value.side[value.present].tolist()) <= {LEFT, RIGHT} and (value.side[~value.present] == -1).all()
        assert (value.track_ids[value.present] >= 0).all() and (value.track_ids[~value.present] == -1).all()
    assert values[0].track_ids.tolist() == values[1].track_ids.tolist() == values[2].track_ids.tolist()  # the same image: the same tracks
