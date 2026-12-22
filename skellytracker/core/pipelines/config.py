"""The model of the pipeline config: ``PipelineConfig``, the node configs and the node types.

Implements: pipeline.file
Implements: pipeline.graph

This module has the code of ``tracker-pipelines/reference/pipeline_config.py`` of the specs
repository. Its JSON Schema must agree with the committed ``tracker-pipelines/pipeline.schema.json``
(ADR-3SF2 item 3). A doc test checks it.

The module imports only the standard library and pydantic. It holds:

- one params model for each node type. A param group, for example ``filter``, is a nested model, or
  a union of nested models with the discriminator ``method``. Each field has a description, and
  ``json_schema_extra`` with ``set_during_run`` (``PipelineRun.set_params`` can change the value
  during a run) and ``source`` (where the default comes from);
- one node class for each node type in ``NODE_TYPES``, with ``type``, ``section``, ``Params``,
  ``inputs`` and ``outputs`` (port name to port type) and ``timing_spans``;
- ``PipelineConfig``, the model of one pipeline file, with the structural load checks of the
  pipeline spec. Each check raises ``ValueError`` with a message that starts with its rule ID.

The load checks that need a sidecar or an installed model (hashes, roles, decode params, point
names, geometries, instance sources, ``max_instances`` limits) are not in this module.
``_runtime/resolve.py`` does them at load.
"""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The port types (pipeline.graph, Fields). A `flag` is one boolean for one camera on one frame.
PORT_TYPES = ("image", "boxes", "keypoints", "flag")
# The port types of an instance port. An `@prev` input names only such a port (V-pipeline.graph-12).
INSTANCE_TYPES = ("boxes", "keypoints")
# A name of a node, a pipeline, an output, a tap, a slot or a derived point.
NAME = r"^[a-z][a-z0-9_-]*$"
# The name of a source, as `source.name` of a sidecar (V-common.identity-6 of the sidecar spec).
SOURCE_NAME = r"^[a-z0-9]+(-[a-z0-9]+)*$"
# `<node>.<port>`, with an optional `@prev`.
PORT_REF = re.compile(r"^(?P<node>[a-z][a-z0-9_-]*)\.(?P<port>[a-z][a-z0-9_]*)(?P<prev>@prev)?$")
# A point name in the graph: `<group>/<point>` (pipeline.graph, Behaviour item 7).
POINT_NAME = re.compile(r"^(?P<group>[a-z][a-z0-9_-]*)/(?P<point>[^/\s]+)$")
SEMVER = r"^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$"
# The reserved node id of the timing span of one frame call.
RESERVED_NODE_ID = "pipeline"
# The reserved source of the graph: the camera frame of the call, as the port `frame.image`. It is the only image port.
FRAME = "frame"
FRAME_PORTS = {"image": "image"}
# The keys of the `outputs` block and the port type of each (pipeline.outputs, V-pipeline.outputs-1 and -4).
OUTPUT_TYPES = {"wholebody": "keypoints", "holistic": "keypoints", "hands": "keypoints", "boxes": "boxes"}
# The input name of a variadic node in the reference model. Its `inputs` is a list.
VARIADIC = "*"
# The optional inputs of `merge`: each part joins `body` and gives the group of its name (ADR-9HTX item 11).
MERGE_PARTS = ("left_hand", "right_hand", "face")
# The inputs whose box a node passes to its output with its rotation (V-pipeline.outputs-5).
PASSES_BOXES = {"gate": ("value",), "first_of": (VARIADIC,), "hold_boxes": ("previous", "current"), "smooth_boxes": ("boxes",)}
# The tolerance of the weight sum of a weighted derived point (sidecar spec, post.keypoint.schema).
WEIGHT_SUM_TOLERANCE = 1e-6


def param(default: Any = ..., *, description: str, set_during_run: bool, source: str, **constraints: Any) -> Any:
    """Return a pydantic field with the `set_during_run` and `source` marks of the pipeline spec."""
    return Field(default, description=description, json_schema_extra={"set_during_run": set_during_run, "source": source}, **constraints)


class Strict(BaseModel):
    """A model that refuses unknown keys."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------------------------
# Params of the node types
# ---------------------------------------------------------------------------------------------


class OnnxModelParams(Strict):
    key: str = param(
        description="The catalog key of the model, `<model_id>@<source.name>`, with an optional pin `==<version>`.",
        set_during_run=False,
        source="ADR-7NY2 item 10; ADR-88WQ item 7",
    )
    sidecar_sha256: str | None = param(
        None,
        description="The SHA-256 of the sidecar file bytes. Required in a shipped or an exported file.",
        set_during_run=False,
        source="ADR-7NY2 item 10",
        pattern=r"^[0-9a-f]{64}$",
    )
    size: str = param(description="A size key of the `sizes` of the sidecar.", set_during_run=False, source="ADR-7NY2 item 10")
    precision: Literal["fp32", "fp16"] | None = param(
        None,
        description="The precision of the artifact. Empty: fp16 on a GPU EP and fp32 on CPU; fp32 when the size has no fp16 artifact.",
        set_during_run=False,
        source="ADR-7NY2 item 10",
    )
    execution_provider: str | None = param(
        None,
        description="A key of the EP catalog for this node, for example `cuda`, `trt-rtx` or `cpu`. Empty: the EP of the run.",
        set_during_run=False,
        source="ADR-7NY2 item 12; ADR-9NW0 item 1",
    )
    ep_options: dict[str, str] = param(
        default_factory=dict,
        description="EP options for this node: option names and values that the EP catalog allows for its EP. Empty: the EP options of the run when the node uses the EP of the run, else none.",
        set_during_run=False,
        source="ADR-9NW0 item 2",
    )
    max_instances: int = param(
        1,
        description="The number of instance rows `I` that this node makes (object detector or one-stage model).",
        set_during_run=False,
        source="ADR-ZYS9 item 1",
        ge=1,
    )
    object_decode: dict[str, Any] = param(
        default_factory=dict,
        description="Changes of the fields of the `object.decode` block of the sidecar. The load checks each name against the sidecar.",
        set_during_run=False,
        source="ADR-7NY2 item 11; ADR-88WQ item 7",
    )


class MediapipeTasksParams(Strict):
    variant: Literal["body", "hand", "face", "holistic"] = param(
        description="The Tasks landmarker: pose (`body`), hand, face or holistic.", set_during_run=False, source="ADR-V7GZ item 4; ADR-88WQ item 4"
    )
    max_instances: int = param(
        1,
        description="`num_poses`, `num_hands` or `num_faces`. Holistic is single person: 1.",
        set_during_run=False,
        source="MediaPipe `num_poses`, `num_hands`, `num_faces` (Tasks default 1); ADR-V7GZ item 4",
        ge=1,
    )
    size: Literal["lite", "full", "heavy"] = param(
        "heavy",
        description="The model size of the pose landmarker. Only the variant `body` takes it (V-node.mediapipe_tasks-2).",
        set_during_run=False,
        source="MediaPipe asset `pose_landmarker_<size>`; MediapipePoseDetectorConfig.model_complexity",
    )
    min_detection_score: float = param(
        0.5,
        description="The minimum detection score (Holistic: the pose and the face detection).",
        set_during_run=False,
        source="MediaPipe `min_*_detection_confidence` (Tasks default 0.5)",
        ge=0.0,
        le=1.0,
    )
    min_presence_score: float = param(
        0.5,
        description="The minimum presence score (Holistic: the landmark score of each part).",
        set_during_run=False,
        source="MediaPipe `min_*_presence_confidence`, Holistic `min_*_landmarks_confidence` (Tasks default 0.5)",
        ge=0.0,
        le=1.0,
    )
    min_tracking_score: float = param(
        0.5,
        description="The minimum tracking score in VIDEO mode. Holistic has no tracking option.",
        set_during_run=False,
        source="MediaPipe `min_tracking_confidence` (Tasks default 0.5)",
        ge=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def _single_person_holistic(self) -> MediapipeTasksParams:
        if self.variant == "holistic" and self.max_instances != 1:
            raise ValueError("V-node.mediapipe_tasks-1: the variant holistic is single person; max_instances must be 1")
        return self

    @model_validator(mode="after")
    def _size_only_for_body(self) -> MediapipeTasksParams:
        if self.variant != "body" and "size" in self.model_fields_set:
            raise ValueError(f"V-node.mediapipe_tasks-2: the variant {self.variant} does not take size")
        return self


# A derived point: passthrough (a name), mean (a list of names) or weighted (name to weight).
Derivation = str | list[str] | dict[str, float]


def derivation_sources(derivation: Derivation) -> list[str]:
    """Return the source point names of one derivation (sidecar spec, `keypoint.derived_points`)."""
    if isinstance(derivation, str):
        return [derivation]
    return list(derivation)


class BoxesFromPointsParams(Strict):
    points: list[str | list[str]] | None = param(
        None,
        description="The points of the box. A list of names is one point with aliases: the first present name counts. "
        "Empty: each present point of the input.",
        set_during_run=False,
        source="ADR-7NY2 item 6; ADR-RA0E item 2",
        min_length=1,
    )
    derived_points: dict[str, Derivation] = param(
        default_factory=dict,
        description="Derived point name to derivation, in the map form of the sidecar `keypoint.derived_points`: passthrough, mean or weighted.",
        set_during_run=False,
        source="ADR-7NY2 item 6; ADR-88WQ item 6",
    )
    size_rule: Literal["bounds", "alignment"] = param(
        "bounds",
        description="`bounds`: the box around the points. `alignment`: centre at the start point, size 2 × the distance from start to end.",
        set_during_run=False,
        source="MediaPipe AlignmentPointsRectsCalculator; ADR-7NY2 item 6",
    )
    alignment_start: str | None = param(
        None, description="The start point of the alignment rule.", set_during_run=False, source="ADR-7NY2 item 6"
    )
    alignment_end: str | None = param(
        None, description="The end point of the alignment rule.", set_during_run=False, source="ADR-7NY2 item 6"
    )
    target_rotation_deg: float | None = param(
        None,
        description="The rotation target in degrees. Empty: rotation `none`, an axis-aligned box.",
        set_during_run=False,
        source="MediaPipe rect rotation; ADR-7NY2 item 6",
    )
    score_threshold: float = param(
        0.0,
        description="A point counts only when its score is greater than this value.",
        set_during_run=True,
        source="ADR-7NY2 item 6; ADR-88WQ item 6",
        ge=0.0,
    )
    shift_x: float = param(0.0, description="Shift along the box x axis, in box widths.", set_during_run=True, source="MediaPipe RectTransformationCalculator default")
    shift_y: float = param(0.0, description="Shift along the box y axis, in box heights.", set_during_run=True, source="MediaPipe RectTransformationCalculator default")
    square_long: bool = param(False, description="Make the box square with its longer side.", set_during_run=True, source="MediaPipe RectTransformationCalculator default")
    expand_ratio: float = param(
        1.0, description="Multiply the width and the height by this value.", set_during_run=True,
        source="MediaPipe RectTransformationCalculator scale default; ADR-88WQ item 4", gt=0.0,
    )
    min_previous_ratio: float | None = param(
        None, description="The smallest width and height, as a part of the box of `previous_boxes`. Empty: no floor.",
        set_during_run=True, source="BBoxPolicyConfig.min_shrink_ratio_per_frame; ADR-RA0E item 3", ge=0.0, le=1.0,
    )
    min_reference_ratio: float | None = param(
        None, description="The smallest width and height, as a part of the box of `reference_boxes`. Empty: no floor.",
        set_during_run=True, source="BBoxPolicyConfig.min_detected_bbox_ratio; ADR-RA0E item 3", ge=0.0,
    )
    min_size_px: float = param(
        0.0, description="The smallest width and height, in source-image pixels.", set_during_run=True,
        source="BBoxPolicyConfig.min_bbox_size_px; ADR-RA0E item 3", ge=0.0,
    )

    @model_validator(mode="after")
    def _rules(self) -> BoxesFromPointsParams:
        no_alignment = self.alignment_start is None or self.alignment_end is None
        if self.size_rule == "alignment" and no_alignment:
            raise ValueError("V-node.boxes_from_points-1: the size rule alignment needs alignment_start and alignment_end")
        for name, derivation in self.derived_points.items():
            if re.match(NAME, name) is None:
                raise ValueError(f"V-node.boxes_from_points-3: the derived point name {name!r} is not a name")
            if not derivation_sources(derivation):
                raise ValueError(f"V-node.boxes_from_points-5: the derived point {name!r} has no source")
            if isinstance(derivation, dict) and abs(math.fsum(derivation.values()) - 1.0) > WEIGHT_SUM_TOLERANCE:
                raise ValueError(f"V-node.boxes_from_points-5: the weights of {name!r} do not sum to 1")
        if self.size_rule == "bounds" and self.target_rotation_deg is not None and no_alignment:
            raise ValueError(
                "V-node.boxes_from_points-4: the size rule bounds with a target rotation needs alignment_start and alignment_end"
            )
        return self


class HoldBoxesParams(Strict):
    max_rotation_deg: float = param(
        40.0, description="Keep the previous box only when the rotation differs by this much or less.", set_during_run=True,
        source="MediaPipe Holistic hand RoiTrackingCalculator (face: 15)", ge=0.0,
    )
    max_offset: float = param(
        0.2, description="The largest x and y offset, as a part of the new box size.", set_during_run=True,
        source="MediaPipe Holistic hand RoiTrackingCalculator (face: 0.1)", ge=0.0,
    )
    max_size_change: float = param(
        0.4, description="The largest width and height difference, as a part of the new box size.", set_during_run=True,
        source="MediaPipe Holistic hand RoiTrackingCalculator (face: 0.3)", ge=0.0,
    )
    keypoint_margin: float = param(
        -0.1, description="Each previous point must be inside the new box grown by this part (negative: shrunk).", set_during_run=True,
        source="MediaPipe Holistic hand RoiTrackingCalculator (face: -0.2)",
    )

    @model_validator(mode="after")
    def _margin(self) -> HoldBoxesParams:
        if self.keypoint_margin <= -1.0:
            raise ValueError("V-node.hold_boxes-1: keypoint_margin must be greater than -1")
        return self


class GateParams(Strict):
    mode: Literal["is_empty", "is_present", "score_above", "is_true", "is_false"] = param(
        description="Pass `value` when `condition` is empty, is present, or has a score greater than `threshold` (a boxes or keypoints "
        "condition), or when the flag `condition` is true or false.",
        set_during_run=False, source="ADR-7NY2 item 6; ADR-9HTX item 9",
    )
    threshold: float | None = param(
        None, description="The score threshold of the mode `score_above`.", set_during_run=True, source="ADR-7NY2 item 6; ADR-88WQ item 6",
        ge=0.0,
    )
    points: list[str] | None = param(
        None,
        description="score_above on a keypoints `condition`: the points whose scores count. Empty: each point of the row.",
        set_during_run=False,
        source="ADR-HB6X",
        min_length=1,
    )

    @model_validator(mode="after")
    def _score_params(self) -> GateParams:
        if (self.mode == "score_above") != (self.threshold is not None):
            raise ValueError("V-node.gate-1: the mode score_above needs a threshold, and the other modes have none")
        if self.points is not None and self.mode != "score_above":
            raise ValueError("V-node.gate-5: points is only for the mode score_above")
        return self


class FlagWhenParams(Strict):
    mode: Literal["is_present", "is_empty", "score_above"] = param(
        description="The test on all present rows of `value`, as step 2 of `gate`: `is_empty`, `is_present` or `score_above`.",
        set_during_run=False,
        source="ADR-9HTX item 8",
    )
    threshold: float | None = param(
        None, description="The score threshold of the mode `score_above`.", set_during_run=True, source="ADR-9HTX item 8", ge=0.0,
    )
    points: list[str] | None = param(
        None,
        description="score_above on a keypoints `value`: the points whose scores count. Empty: each point of the row.",
        set_during_run=False,
        source="ADR-HB6X",
        min_length=1,
    )

    @model_validator(mode="after")
    def _score_params(self) -> FlagWhenParams:
        if (self.mode == "score_above") != (self.threshold is not None):
            raise ValueError("V-node.flag_when-1: the mode score_above needs a threshold, and the other modes have none")
        if self.points is not None and self.mode != "score_above":
            raise ValueError("V-node.flag_when-2: points is only for the mode score_above")
        return self


class NoParams(Strict):
    """A node type with no params."""


class AssignKeypointsParams(Strict):
    slots: dict[str, str] = param(
        description="Slot name to the target point that anchors the slot, for example `left_hand: body/left_wrist`. "
        "A slot with the name of a group of `target` replaces that group. A slot with another name adds a group.",
        set_during_run=False,
        source="ADR-KW76 items 2 and 3",
        min_length=1,
    )
    source_anchor: str = param(
        description="The point of `source` that the node compares with the slot anchors, for example `hand/root`.",
        set_during_run=False,
        source="ADR-KW76 item 6",
    )
    max_distance: float = param(
        description="The largest anchor distance, as a part of the diagonal of the box around the present points of the target row.",
        set_during_run=True,
        source="ADR-KW76 item 6",
        gt=0.0,
    )
    map: dict[str, str] = param(
        default_factory=dict,
        description="Target point to slot point `<slot>/<point>`, where `<point>` is a point of `source`. A present slot point replaces the target point.",
        set_during_run=False,
        source="ADR-KW76 item 4",
    )

    @model_validator(mode="after")
    def _slots(self) -> AssignKeypointsParams:
        for slot in self.slots:
            if re.match(NAME, slot) is None:
                raise ValueError(f"V-node.assign_keypoints-1: the slot name {slot!r} is not a name")
        for target, column in self.map.items():
            match = POINT_NAME.match(column)
            if match is None or match["group"] not in self.slots:
                raise ValueError(f"V-node.assign_keypoints-2: map {target!r}: {column!r} is not a slot point `<slot>/<point>`")
        return self


class AssociateParams(Strict):
    iou_weight: float = param(
        0.5, description="The weight of the box cost in the match cost.", set_during_run=False,
        source="upstream `MultiPersonTrackingConfig.iou_weight`", ge=0.0,
    )
    keypoint_weight: float = param(
        0.5, description="The weight of the point cost in the match cost.", set_during_run=False,
        source="upstream `MultiPersonTrackingConfig.keypoint_weight`", ge=0.0,
    )
    max_match_cost: float = param(
        0.8, description="A pair with a higher cost does not match.", set_during_run=False,
        source="upstream `MultiPersonTrackingConfig.max_match_cost`", ge=0.0, le=1.0,
    )
    max_age: int = param(
        10, description="A track with no match on more than this many frames in a row ends.", set_during_run=False,
        source="upstream `MultiPersonTrackingConfig.max_age`", ge=0,
    )
    keypoint_min_score: float = param(
        0.3, description="The point cost uses a point only when its score is at least this value in the track and in the row.",
        set_during_run=False, source="upstream `keypoint_distance_cost_matrix(confidence_threshold=0.3)`", ge=0.0, le=1.0,
    )
    keypoint_distance_px: float = param(
        200.0, description="The mean point distance, in pixels, that gives the point cost 1.", set_during_run=False,
        source="upstream `keypoint_distance_cost_matrix(normalization_px=200.0)`", gt=0.0,
    )
    predict_max_gap_ms: float = param(
        500.0, description="The node predicts the position of a track only when its last match is at most this many milliseconds old.",
        set_during_run=False, source="upstream `HandTrack.predicted`", ge=0.0,
    )
    side_vote_frames: int = param(
        5, description="The side of a track is the most common side of its last this-many matches. 1: the side of the frame.",
        set_during_run=False, source="upstream `HandTrack.sides` (`deque(maxlen=5)`)", ge=1,
    )

    @model_validator(mode="after")
    def _weights(self) -> AssociateParams:
        if not self.iou_weight + self.keypoint_weight > 0:
            raise ValueError("V-node.associate-1: iou_weight + keypoint_weight must be greater than 0")
        return self


class MergeParams(Strict):
    format: Literal["wholebody", "holistic"] = param(
        description="The layout of groups of the output. `wholebody`: `body`, `feet`, `face`, `left_hand`, `right_hand`, as "
        "`COCO_WholeBody`. `holistic`: `body`, `right_hand`, `left_hand`, `face`, as MediaPipe Holistic.",
        set_during_run=False,
        source="ADR-9HTX item 11",
    )
    map: dict[str, str] = param(
        default_factory=dict,
        description="Output point to part point `<part>/<point>`, for example `body/left_wrist: left_hand/root`. "
        "A present part point replaces the output point.",
        set_during_run=False,
        source="ADR-9HTX item 11",
    )

    @model_validator(mode="after")
    def _map(self) -> MergeParams:
        for point, part in self.map.items():
            match = POINT_NAME.match(part)
            if match is None or match["group"] not in MERGE_PARTS:
                raise ValueError(f"V-node.merge-9: map {point!r}: {part!r} is not a part point `<part>/<point>` of {', '.join(MERGE_PARTS)}")
        return self


class OneEuroKeypointFilter(Strict):
    method: Literal["one_euro"] = param(description="The filter method.", set_during_run=False, source="KeypointSmoothingConfig.kind; ADR-HB6X")
    min_cutoff: float = param(1.0, description="one_euro: the minimum cutoff frequency, in Hz.", set_during_run=True, source="KeypointSmoothingConfig", gt=0.0)
    beta: float = param(0.0, description="one_euro: the speed coefficient, in Hz per px/s.", set_during_run=True, source="KeypointSmoothingConfig", ge=0.0)
    d_cutoff: float = param(1.0, description="one_euro: the cutoff frequency of the derivative, in Hz.", set_during_run=True, source="KeypointSmoothingConfig", gt=0.0)


class KalmanKeypointFilter(Strict):
    method: Literal["kalman"] = param(description="The filter method.", set_during_run=False, source="KeypointSmoothingConfig.kind; ADR-HB6X")
    process_noise_pos: float = param(
        30.0, description="kalman: the process noise of the position, in px² per second.", set_during_run=True,
        source="KalmanKeypointSmoothingConfig (1 px² per frame at 30 fps)", gt=0.0,
    )
    process_noise_vel: float = param(
        2700.0, description="kalman: the process noise of the velocity, in (px/s)² per second.", set_during_run=True,
        source="KalmanKeypointSmoothingConfig (0.1 (px/frame)² per frame at 30 fps)", gt=0.0,
    )
    measurement_noise: float = param(10.0, description="kalman: the measurement noise, in px².", set_during_run=True, source="KalmanKeypointSmoothingConfig", gt=0.0)


class SmoothKeypointsParams(Strict):
    filter: OneEuroKeypointFilter | KalmanKeypointFilter = param(
        default_factory=lambda: OneEuroKeypointFilter(method="one_euro"),
        description="The filter: its `method` and the params of that method.", set_during_run=True, source="ADR-HB6X", discriminator="method",
    )
    max_gap_ms: float | None = param(
        None, description="Hold the last value of a missing point for this many milliseconds after its last detection. Empty: no hold.",
        set_during_run=False, source="KeypointSmoothingConfig.max_gap_frames", gt=0.0,
    )
    max_velocity: float | None = param(
        None, description="Refuse a point that moves faster than this many pixels per second since its last detection. Empty: accept each point.",
        set_during_run=True, source="KeypointSmoothingConfig", gt=0.0,
    )
    reset_after_ms: float | None = param(
        None, description="Clear the filter state of a row after this many milliseconds with no valid point. Empty: no reset.",
        set_during_run=False, source="KeypointResetPolicyConfig", gt=0.0,
    )


class OneEuroBoxFilter(Strict):
    method: Literal["one_euro"] = param(description="The filter method.", set_during_run=False, source="ADR-RA0E item 5; ADR-HB6X")
    min_cutoff: float = param(
        3.0, description="one_euro: the minimum cutoff frequency, in Hz.", set_during_run=True,
        source="BBoxSmoothingConfig.min_cutoff of the branch sfn26; ADR-RA0E item 5", gt=0.0,
    )
    beta: float = param(
        0.02, description="one_euro: the speed coefficient, in Hz per px/s.", set_during_run=True,
        source="BBoxSmoothingConfig.beta of the branch sfn26; ADR-RA0E item 5", ge=0.0,
    )
    d_cutoff: float = param(
        1.0, description="one_euro: the cutoff frequency of the derivative, in Hz.", set_during_run=True,
        source="BBoxSmoothingConfig.d_cutoff of the branch sfn26; ADR-RA0E item 5", gt=0.0,
    )


class SmoothBoxesParams(Strict):
    filter: OneEuroBoxFilter = param(
        default_factory=lambda: OneEuroBoxFilter(method="one_euro"),
        description="The filter: its `method` and the params of that method.", set_during_run=True, source="ADR-HB6X",
    )
    reset_after_ms: float = param(
        500.0,
        description="Start the filter again when the time since the last box of the row is more than this many milliseconds.",
        set_during_run=False, source="BBoxSmoothingConfig.reset_after_seconds of the branch sfn26; ADR-RA0E item 5", gt=0.0,
    )


class FitnessCheck(Strict):
    check: Literal["min_keypoint_score", "keypoints_within_bbox_ratio", "bbox_area_collapse", "box_missing"] = Field(
        description="The check. A check that fails asks for a new detection."
    )
    threshold: float | None = Field(
        None, description="min_keypoint_score (0.3) or keypoints_within_bbox_ratio (0.5).", ge=0.0
    )
    min_area_ratio: float | None = Field(None, description="bbox_area_collapse (0.25).", ge=0.0)
    expand_ratio: float | None = Field(None, description="bbox_area_collapse (1.10).", gt=0.0)
    min_score: float | None = Field(None, description="bbox_area_collapse (0.0).", ge=0.0)

    FIELDS: ClassVar[dict[str, frozenset[str]]] = {
        "min_keypoint_score": frozenset({"threshold"}),
        "keypoints_within_bbox_ratio": frozenset({"threshold"}),
        "bbox_area_collapse": frozenset({"min_area_ratio", "expand_ratio", "min_score"}),
        "box_missing": frozenset(),
    }

    @model_validator(mode="after")
    def _own_fields(self) -> FitnessCheck:
        foreign = sorted((self.model_fields_set - {"check"}) - self.FIELDS[self.check])
        if foreign:
            raise ValueError(f"V-node.redetect_trigger-1: the check {self.check} does not take {', '.join(foreign)}")
        return self


class RedetectTriggerParams(Strict):
    max_frames_without_redetect: int = param(
        description="The maximum number of frames from one detection request to the next. A fitness check can ask earlier. 1: ask on each frame.",
        set_during_run=True, source="BBoxPolicyConfig.redetect_interval; ADR-HB6X", ge=1,
    )
    fitness_checks: list[FitnessCheck] = param(
        default_factory=list, description="Checks on the previous frame that ask for a new detection.", set_during_run=False,
        source="BBoxPolicyConfig.fitness_checks",
    )


# ---------------------------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------------------------


class NodeType:
    """The fixed facts of one node type."""

    type: ClassVar[str]
    section: ClassVar[str]
    Params: ClassVar[type[BaseModel]]
    # Port name -> the port types that an input accepts, or that an output can give.
    inputs: ClassVar[dict[str, tuple[str, ...]]]
    outputs: ClassVar[dict[str, tuple[str, ...]]]
    required_inputs: ClassVar[tuple[str, ...]] = ()
    # The inputs that give an output with more than one port type its type (pipeline.graph, Behaviour item 4).
    any_from: ClassVar[tuple[str, ...]] = ()
    timing_spans: ClassVar[tuple[str, ...]] = ("run",)


class OnnxModel(NodeType):
    type = "onnx_model"
    section = "node.onnx_model"
    Params = OnnxModelParams
    # `boxes` is for a top-down keypoint model only; the role of the sidecar decides the ports that it uses.
    # `run_if` is optional: when it is false, the node does not run (V-node.onnx_model-6).
    inputs = {"image": ("image",), "boxes": ("boxes",), "run_if": ("flag",)}
    outputs = {"boxes": ("boxes",), "keypoints": ("keypoints",)}
    required_inputs = ("image",)
    timing_spans = ("preprocess", "inference", "postprocess")


class MediapipeTasks(NodeType):
    type = "mediapipe_tasks"
    section = "node.mediapipe_tasks"
    Params = MediapipeTasksParams
    # `run_if` is optional, and not for the variant `holistic` (V-node.mediapipe_tasks-3).
    inputs = {"image": ("image",), "run_if": ("flag",)}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("image",)


class BoxesFromPoints(NodeType):
    type = "boxes_from_points"
    section = "node.boxes_from_points"
    Params = BoxesFromPointsParams
    # `previous_boxes` and `reference_boxes` are optional: they give the sizes of two size floors.
    inputs = {"keypoints": ("keypoints",), "previous_boxes": ("boxes",), "reference_boxes": ("boxes",)}
    outputs = {"boxes": ("boxes",)}
    required_inputs = ("keypoints",)


class HoldBoxes(NodeType):
    type = "hold_boxes"
    section = "node.hold_boxes"
    Params = HoldBoxesParams
    inputs = {"previous": ("boxes",), "current": ("boxes",), "previous_keypoints": ("keypoints",)}
    outputs = {"boxes": ("boxes",)}
    required_inputs = ("previous", "current")


class Gate(NodeType):
    type = "gate"
    section = "node.gate"
    Params = GateParams
    inputs = {"value": INSTANCE_TYPES, "condition": (*INSTANCE_TYPES, "flag")}
    outputs = {"value": INSTANCE_TYPES}
    required_inputs = ("value", "condition")
    any_from = ("value",)


class FirstOf(NodeType):
    type = "first_of"
    section = "node.first_of"
    Params = NoParams
    inputs = {VARIADIC: INSTANCE_TYPES}
    outputs = {"value": INSTANCE_TYPES}
    any_from = (VARIADIC,)


class AssignKeypoints(NodeType):
    type = "assign_keypoints"
    section = "node.assign_keypoints"
    Params = AssignKeypointsParams
    inputs = {"target": ("keypoints",), "source": ("keypoints",)}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("target", "source")


class Associate(NodeType):
    type = "associate"
    section = "node.associate"
    Params = AssociateParams
    # The input can have `I` > 1: the node is not in the list of V-pipeline.graph-11.
    inputs = {"keypoints": ("keypoints",)}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("keypoints",)


class Merge(NodeType):
    type = "merge"
    section = "node.merge"
    Params = MergeParams
    # `body` is required. Each part is optional and joins `body` row for row (ADR-9HTX item 11).
    inputs = {"body": ("keypoints",), **dict.fromkeys(MERGE_PARTS, ("keypoints",))}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("body",)


class FlagWhen(NodeType):
    type = "flag_when"
    section = "node.flag_when"
    Params = FlagWhenParams
    # The node runs on each frame: an empty `value` does not stop it. The output is true or false.
    inputs = {"value": INSTANCE_TYPES}
    outputs = {"flag": ("flag",)}
    required_inputs = ("value",)


class SmoothKeypoints(NodeType):
    type = "smooth_keypoints"
    section = "node.smooth_keypoints"
    Params = SmoothKeypointsParams
    inputs = {"keypoints": ("keypoints",)}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("keypoints",)


class SmoothBoxes(NodeType):
    type = "smooth_boxes"
    section = "node.smooth_boxes"
    Params = SmoothBoxesParams
    inputs = {"boxes": ("boxes",)}
    outputs = {"boxes": ("boxes",)}
    required_inputs = ("boxes",)


class RedetectTrigger(NodeType):
    type = "redetect_trigger"
    section = "node.redetect_trigger"
    Params = RedetectTriggerParams
    # The output is true when a new detection is needed, else false. Both inputs are optional, so the node runs on each frame.
    inputs = {"previous_keypoints": ("keypoints",), "previous_boxes": ("boxes",)}
    outputs = {"redetect": ("flag",)}


NODE_TYPES: tuple[type[NodeType], ...] = (
    OnnxModel, MediapipeTasks, BoxesFromPoints, HoldBoxes, Gate, FirstOf, AssignKeypoints, Associate, Merge, FlagWhen, SmoothKeypoints, SmoothBoxes,
    RedetectTrigger,
)
BY_TYPE: dict[str, type[NodeType]] = {node.type: node for node in NODE_TYPES}


# ---------------------------------------------------------------------------------------------
# Node configs and the pipeline file
# ---------------------------------------------------------------------------------------------


class NodeBase(Strict):
    id: str = Field(description="The node id. `pipeline` and `frame` are reserved.", pattern=NAME)
    description: str = Field("", description="Text for people about the node. It can have more than one line.")
    inputs: dict[str, str] = Field(
        default_factory=dict, description="Input name to `<node>.<port>`, with an optional `@prev`."
    )


class VariadicNodeBase(NodeBase):
    inputs: list[str] = Field(  # type: ignore[assignment]
        default_factory=list,
        description="A list of `<node>.<port>`, each with an optional `@prev`. At least one item.",
        json_schema_extra={"minItems": 1},
    )


class OnnxModelNode(NodeBase):
    type: Literal["onnx_model"]
    params: OnnxModelParams


class MediapipeTasksNode(NodeBase):
    type: Literal["mediapipe_tasks"]
    params: MediapipeTasksParams


class BoxesFromPointsNode(NodeBase):
    type: Literal["boxes_from_points"]
    params: BoxesFromPointsParams = Field(default_factory=BoxesFromPointsParams)


class HoldBoxesNode(NodeBase):
    type: Literal["hold_boxes"]
    params: HoldBoxesParams = Field(default_factory=HoldBoxesParams)


class GateNode(NodeBase):
    type: Literal["gate"]
    params: GateParams


class FirstOfNode(VariadicNodeBase):
    type: Literal["first_of"]
    params: NoParams = Field(default_factory=NoParams)


class AssignKeypointsNode(NodeBase):
    type: Literal["assign_keypoints"]
    params: AssignKeypointsParams


class AssociateNode(NodeBase):
    type: Literal["associate"]
    params: AssociateParams = Field(default_factory=AssociateParams)


class MergeNode(NodeBase):
    type: Literal["merge"]
    params: MergeParams


class FlagWhenNode(NodeBase):
    type: Literal["flag_when"]
    params: FlagWhenParams


class SmoothKeypointsNode(NodeBase):
    type: Literal["smooth_keypoints"]
    params: SmoothKeypointsParams = Field(default_factory=SmoothKeypointsParams)


class SmoothBoxesNode(NodeBase):
    type: Literal["smooth_boxes"]
    params: SmoothBoxesParams = Field(default_factory=SmoothBoxesParams)


class RedetectTriggerNode(NodeBase):
    type: Literal["redetect_trigger"]
    params: RedetectTriggerParams


NodeConfig = Annotated[
    OnnxModelNode | MediapipeTasksNode | BoxesFromPointsNode | HoldBoxesNode | GateNode | FirstOfNode
    | AssignKeypointsNode | AssociateNode | MergeNode | FlagWhenNode | SmoothKeypointsNode | SmoothBoxesNode | RedetectTriggerNode,
    Field(discriminator="type"),
]


class Tap(Strict):
    action: Literal["record", "replay"] = Field(description="`record` writes the port; `replay` reads it from files.")
    port: str = Field(description="`<node>.<port>`, with no `@prev`.")
    name: str = Field(description="The name of the tap and of its sub-folder.", pattern=NAME)


class Instrumentation(Strict):
    timing_spans: list[str] = Field(
        default_factory=list, description="`<node>.<span>`, `pipeline.run`, `frame.decode` or `frame.upload`. Empty: no timing span is on."
    )
    taps: list[Tap] = Field(default_factory=list, description="The record and replay taps.")


class Source(Strict):
    name: str = Field(
        description="Who made the file, for example `skellytracker`. The key is `<pipeline_id>@<name>`.", pattern=SOURCE_NAME
    )
    version: str = Field(description="The version of the file. Without a version pin, the newest version of a key in the channels builtin and prod wins, in PEP 440 order.", min_length=1)


class PipelineConfig(Strict):
    """One pipeline file: `<pipeline_id>.pipeline.yaml`."""

    schema_version: str = Field(description="The pipeline spec version, in SemVer, in quotes.", pattern=SEMVER)
    pipeline_id: str = Field(description="The id of the pipeline. The file name is `<pipeline_id>.pipeline.yaml`.", pattern=NAME)
    name: str = Field("", description="The name of the pipeline for people, on one line. A host shows `pipeline_id` when it is empty.", pattern=r"^[^\r\n]*$")
    source: Source = Field(description="The source of the file, as the sidecar `source`: `{name, version}`.")
    description: str = Field("", description="Text for people about the pipeline. It can have more than one line.")
    nodes: list[NodeConfig] = Field(description="The nodes, in any order.", min_length=1)
    outputs: dict[str, str] = Field(
        description="The delivered outputs: `wholebody`, `holistic`, `hands` or `boxes` to `<node>.<port>`, with no `@prev`. One key or more.",
        min_length=1,
        json_schema_extra={
            "properties": {key: {"type": "string", "description": f"A `{kind}` port."} for key, kind in OUTPUT_TYPES.items()},
            "additionalProperties": False,
        },
    )
    instrumentation: Instrumentation = Field(default_factory=Instrumentation, description="Timing spans and taps.")

    @model_validator(mode="after")
    def _structure(self) -> PipelineConfig:
        check_structure(self)
        return self


def input_items(node: Any) -> list[tuple[str, str]]:
    """Return (input name, port reference) of each input. A variadic input has the name `*`."""
    if isinstance(node.inputs, list):
        return [(VARIADIC, ref) for ref in node.inputs]
    return list(node.inputs.items())


def _port(ref: str, nodes: dict[str, Any], rule: str, *, graph_input: bool = True) -> tuple[str, str, bool]:
    """Return the node id, the port and the `@prev` flag of `ref`, or raise.

    An output or a tap (`graph_input` false) must name an output port of a node, with no `@prev`.
    """
    match = PORT_REF.match(ref)
    if match is None:
        raise ValueError(f"{rule}: {ref!r} is not `<node>.<port>` with an optional `@prev`")
    node_id, port, prev = match["node"], match["port"], match["prev"] is not None
    if not graph_input and (prev or node_id == FRAME):
        raise ValueError(f"{rule}: {ref!r}: an output or a tap must not be `@prev` or the frame")
    if node_id == FRAME:
        if port not in FRAME_PORTS or prev:
            raise ValueError(f"{rule}: {ref!r}: the frame has only the port `image`, with no `@prev`")
        return node_id, port, prev
    if node_id not in nodes:
        raise ValueError(f"{rule}: {ref!r} names no node")
    if port not in BY_TYPE[nodes[node_id].type].outputs:
        raise ValueError(f"{rule}: {ref!r} names no output port of a {nodes[node_id].type} node")
    return node_id, port, prev


def _ref_type(ref: str, nodes: dict[str, Any]) -> str | None:
    """Return the port type of a valid port reference. `x@prev` has the type of `x`.

    An output with more than one port type takes the type of its `any_from` inputs that are not
    `@prev` (pipeline.graph, Behaviour item 4). The result is None when these inputs give no type
    or more than one: the load then refuses the file with V-pipeline.graph-9 or V-node.first_of-1.
    Call it only after the cycle check: it follows only same-frame edges.
    """
    match = PORT_REF.match(ref)
    assert match is not None  # noqa: S101 (`_port` checked the reference)
    node_id, port = match["node"], match["port"]
    if node_id == FRAME:
        return FRAME_PORTS[port]
    kinds = BY_TYPE[nodes[node_id].type].outputs[port]
    if len(kinds) == 1:
        return kinds[0]
    types = {_ref_type(ref, nodes) for ref in _type_refs(nodes[node_id])} - {None}
    return types.pop() if len(types) == 1 else None


def _type_refs(node: Any) -> list[str]:
    """Return the inputs that give the output of `node` its type: the `any_from` inputs that are not `@prev`."""
    names = BY_TYPE[node.type].any_from
    return [ref for name, ref in input_items(node) if name in names and not ref.endswith("@prev")]


def check_structure(config: PipelineConfig) -> None:
    """Run the structural load checks of the pipeline spec on `config`."""
    nodes: dict[str, Any] = {}
    for node in config.nodes:
        if node.id in (RESERVED_NODE_ID, FRAME):
            raise ValueError(f"V-pipeline.graph-1: the node id {node.id!r} is reserved")
        if node.id in nodes:
            raise ValueError(f"V-pipeline.graph-1: the node id {node.id!r} is not unique")
        nodes[node.id] = node
    edges: dict[str, set[str]] = {node_id: set() for node_id in nodes}
    for node in config.nodes:
        kind = BY_TYPE[node.type]
        for name, ref in input_items(node):
            expected = kind.inputs.get(name)
            if expected is None:
                raise ValueError(f"V-pipeline.graph-5: {node.id}: a {node.type} node has no input {name!r}")
            source_id, _, prev = _port(ref, nodes, "V-pipeline.graph-2")
            if not prev and source_id != FRAME:
                edges[node.id].add(source_id)
        missing = [name for name in kind.required_inputs if name not in node.inputs]
        if VARIADIC in kind.inputs and not node.inputs:
            missing = [VARIADIC]
        if missing:
            raise ValueError(f"V-pipeline.graph-6: {node.id}: missing input {missing[0]!r}")
    _check_acyclic(edges)
    for node in config.nodes:
        kind = BY_TYPE[node.type]
        if "run_if" in kind.inputs:
            _check_run_if(node, nodes)
        for name, ref in input_items(node):
            accepted, given = kind.inputs[name], _ref_type(ref, nodes)
            if given is None:
                continue  # V-pipeline.graph-9 or V-node.first_of-1 refuses the node that gives this port
            if ref.endswith("@prev") and given not in INSTANCE_TYPES:
                raise ValueError(f"V-pipeline.graph-12: {node.id}.{name}: {ref!r} has the type {given}; `@prev` names only a boxes or a keypoints port")
            if given not in accepted:
                raise ValueError(f"V-pipeline.graph-3: {node.id}.{name} takes {' or '.join(accepted)}, but {ref!r} gives {given}")
        if kind.any_from and not _type_refs(node):
            raise ValueError(f"V-pipeline.graph-9: {node.id}: each input that gives the output its type is `@prev`")
        # V-node.first_of-1 compares each item, also an `@prev` item.
        if node.type == "first_of" and len(types := {_ref_type(ref, nodes) for _, ref in input_items(node)} - {None}) > 1:
            raise ValueError(f"V-node.first_of-1: {node.id}: the inputs have the port types {sorted(types)}")
    _check_point_names(config)
    _check_optional_inputs(config)
    for name, ref in config.outputs.items():
        if name not in OUTPUT_TYPES:
            raise ValueError(f"V-pipeline.outputs-1: the output key {name!r} is not one of {list(OUTPUT_TYPES)}")
        _port(ref, nodes, "V-pipeline.outputs-1", graph_input=False)
        given = _ref_type(ref, nodes)
        if given is not None and given != OUTPUT_TYPES[name]:
            raise ValueError(f"V-pipeline.outputs-4: the output {name} must name a {OUTPUT_TYPES[name]} port, but {ref!r} gives {given}")
    if "boxes" in config.outputs:
        _check_upright(config.outputs["boxes"], nodes)
    for span in config.instrumentation.timing_spans:
        node_id, _, span_name = span.partition(".")
        if (node_id, span_name) in ((RESERVED_NODE_ID, "run"), (FRAME, "decode"), (FRAME, "upload")):
            continue
        if node_id not in nodes or span_name not in BY_TYPE[nodes[node_id].type].timing_spans:
            raise ValueError(f"V-pipeline.timing-1: {span!r} names no timing span")
    tap_names: set[str] = set()
    for tap in config.instrumentation.taps:
        if tap.name in tap_names:
            raise ValueError(f"V-pipeline.taps-1: the tap name {tap.name!r} is not unique")
        tap_names.add(tap.name)
        _port(tap.port, nodes, "V-pipeline.taps-1", graph_input=False)


def _check_run_if(node: Any, nodes: dict[str, Any]) -> None:
    """Check the input `run_if` of an inference node (V-node.onnx_model-6, V-node.mediapipe_tasks-3)."""
    ref = node.inputs.get("run_if")
    if ref is None:
        return
    rule = "V-node.onnx_model-6" if node.type == "onnx_model" else "V-node.mediapipe_tasks-3"
    if node.type == "mediapipe_tasks" and node.params.variant == "holistic":
        raise ValueError(f"{rule}: {node.id}: the variant holistic takes no run_if")
    given = _ref_type(ref, nodes)
    if given is not None and given != "flag":
        raise ValueError(f"{rule}: {node.id}: run_if must name a flag port, but {ref!r} gives {given}")


def _check_upright(ref: str, nodes: dict[str, Any]) -> None:
    """Refuse an output `boxes` that can hold a rotated box (V-pipeline.outputs-5).

    The walk follows each box that a node passes, also through `@prev`, to the node that makes
    the box. Only `boxes_from_points` with `target_rotation_deg` makes a rotated box.
    """
    todo, seen = [ref], set()
    while todo:
        node_id = PORT_REF.match(todo.pop())["node"]
        if node_id in seen:
            continue
        seen.add(node_id)
        node = nodes[node_id]
        if node.type == "boxes_from_points" and node.params.target_rotation_deg is not None:
            raise ValueError(f"V-pipeline.outputs-5: the output boxes can hold a rotated box of the node {node_id} (target_rotation_deg)")
        todo += [item for name, item in input_items(node) if name in PASSES_BOXES.get(node.type, ())]


def _check_point_names(config: PipelineConfig) -> None:
    """Check that each point name of a param is `<group>/<point>` (V-pipeline.graph-8).

    The host checks at load that each name is a point of the input port, because the groups come
    from the sidecars and the registry.
    """
    for node in config.nodes:
        local: set[str] = set()
        if node.type == "boxes_from_points":
            params = node.params
            local = set(params.derived_points)
            names = [name for entry in params.points or [] for name in ([entry] if isinstance(entry, str) else entry)]
            names += [name for name in (params.alignment_start, params.alignment_end) if name is not None]
            sources = [name for derivation in params.derived_points.values() for name in derivation_sources(derivation)]
            names = [name for name in names if name not in local] + sources
        elif node.type == "assign_keypoints":
            names = [*node.params.slots.values(), node.params.source_anchor, *node.params.map]
        elif node.type == "merge":
            names = list(node.params.map)
        elif node.type in ("gate", "flag_when"):
            names = node.params.points or []
        else:
            continue
        for name in names:
            if POINT_NAME.match(name) is None:
                raise ValueError(f"V-pipeline.graph-8: {node.id}: the point name {name!r} is not `<group>/<point>`")


def _check_optional_inputs(config: PipelineConfig) -> None:
    """Check the optional inputs that a param or a check needs (V-node.boxes_from_points-6, V-node.redetect_trigger-2)."""
    for node in config.nodes:
        if node.type == "boxes_from_points":
            for name, port in (("min_previous_ratio", "previous_boxes"), ("min_reference_ratio", "reference_boxes")):
                if getattr(node.params, name) is not None and port not in node.inputs:
                    raise ValueError(f"V-node.boxes_from_points-6: {node.id}: {name} needs the input {port}")
        elif node.type == "redetect_trigger":
            checks = {check.check for check in node.params.fitness_checks}
            if "box_missing" in checks and "previous_boxes" not in node.inputs:
                raise ValueError(f"V-node.redetect_trigger-2: {node.id}: the check box_missing needs the input previous_boxes")


def _check_acyclic(edges: dict[str, set[str]]) -> None:
    """Raise when the same-frame edges make a cycle (`@prev` edges do not count)."""
    state: dict[str, int] = {}

    def visit(node_id: str, path: tuple[str, ...]) -> None:
        if state.get(node_id) == 2:
            return
        if state.get(node_id) == 1:
            cycle = " -> ".join((*path[path.index(node_id):], node_id))
            raise ValueError(f"V-pipeline.graph-4: the same-frame edges make a cycle: {cycle}")
        state[node_id] = 1
        for source_id in sorted(edges[node_id]):
            visit(source_id, (*path, node_id))
        state[node_id] = 2

    for node_id in sorted(edges):
        visit(node_id, ())
