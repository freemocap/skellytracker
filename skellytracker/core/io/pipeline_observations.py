"""Give the result of a pipeline as the observation stages of the legacy `Tracker`.

The points get the names of `tracker_profile(preset)`, so a mapping or a consumer of the `Tracker` reads the two alike.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from skellytracker.core.data_primitives.bounding_box import BoundingBox
from skellytracker.core.data_primitives.keypoints import Keypoints
from skellytracker.core.data_primitives.observation import StageObservation
from skellytracker.core.data_primitives.tracked_hand import TrackedHand
from skellytracker.core.io.tracker_profiles import tracker_profile

HAND_SIDES = ("left", "right")


@dataclass(frozen=True)
class ObservationLayout:
    """How `stages_from_result` gives a pipeline: the `Tracker` preset with the same points, and what the pipeline finds."""

    preset: str
    gives: tuple[str, ...]
    """Of `body`, `hands` and `face`. A point of the preset that the pipeline does not find is missing on each frame."""


def observation_layout(output_schema: Mapping[str, Mapping[str, Any]]) -> ObservationLayout:
    """The layout for the outputs of a pipeline (`PipelineCheck.output_schema`). Raise `ValueError` with the reason when there is none."""
    for output, preset in (("wholebody", "rtmpose"), ("holistic", "mediapipe")):
        if output in output_schema:
            names = tracker_profile(preset).keypoint_names
            found = _selection(names, tuple(output_schema[output]["point_names"]), preset) >= 0
            parts = {("hands" if (group := _group(name)).endswith("_hand") else group) for name, here in zip(names, found, strict=True) if here}
            if "body" in parts:
                return ObservationLayout(preset, tuple(part for part in ("body", "hands", "face") if part in parts))
            raise ValueError(f"The output {output} has no body point that SkellyTracker knows.")
    if "hands" in output_schema:
        if not output_schema["hands"]["tracked"]:
            raise ValueError("The output hands has no track ids. Put an associate node before it.")
        return ObservationLayout("mediapipe_hands", ("hands",))
    raise ValueError("The pipeline gives no points. Connect a wholebody, a holistic or a hands output.")

# RTMW numbers the joints of each finger from its base. MediaPipe names them.
_RTMW_FINGERS = {
    "thumb": ("thumb", ("cmc", "mcp", "ip", "tip")),
    **{old: (new, ("mcp", "pip", "dip", "tip")) for old, new in (
        ("forefinger", "index_finger"), ("middle_finger", "middle_finger"),
        ("ring_finger", "ring_finger"), ("pinky_finger", "pinky"))},
}


def _rtmw_pipeline_names() -> dict[str, str]:
    """Legacy RTMW point name -> the name of the same point in the pipeline output."""
    hands = {f"{side}_hand_root": f"{side}_hand/wrist" for side in HAND_SIDES}
    for side in HAND_SIDES:
        for old, (new, joints) in _RTMW_FINGERS.items():
            hands |= {f"{side}_hand_{old}{number}": f"{side}_hand/{new}_{joint}" for number, joint in enumerate(joints, 1)}
    faces = {f"face_{number:04d}": f"face/face-{number}" for number in range(68)}
    return hands | faces


def _group(name: str) -> str:
    return next((side for side in ("left_hand", "right_hand", "face") if name.startswith(f"{side}_")), "body")


@cache
def _selection(stage_names: tuple[str, ...], pipeline_names: tuple[str, ...], preset: str) -> NDArray[np.intp]:
    """The row of the pipeline output for each legacy point, or -1 for a point that the pipeline does not find."""
    rows = {name: row for row, name in enumerate(pipeline_names)}
    renamed = _rtmw_pipeline_names() if preset == "rtmpose" else {}
    indices = []
    for name in stage_names:
        group = _group(name)
        point = name if group in ("body", "face") else name.removeprefix(f"{group}_")
        indices.append(rows.get(renamed.get(name, f"{group}/{point}"), -1))
    return np.asarray(indices, dtype=np.intp)


def _stage_keypoints(value: Any, names: tuple[str, ...], preset: str, min_score: float) -> Keypoints:
    """Row 0, the one person, in the legacy names. A missing point is NaN with visibility 0."""
    if not value.present[0]:
        return Keypoints(names=names, xyz=np.full((len(names), 3), np.nan), visibility=np.zeros(len(names)))
    rows = _selection(names, tuple(value.point_names), preset)
    depth = np.zeros(len(names)) if value.z is None else value.z[0][rows]
    xyz = np.column_stack([value.xy[0][rows], depth]).astype(np.float64)
    visibility = value.score[0][rows].astype(np.float64)
    missing = (rows < 0) | (visibility < min_score) | ~np.isfinite(xyz[:, :2]).all(axis=1)
    xyz[missing], visibility[missing] = np.nan, 0.0
    return Keypoints(names=names, xyz=xyz, visibility=visibility)


def _hands_stage(value: Any) -> StageObservation:
    hands = []
    for row in np.flatnonzero(value.present):
        depth = np.zeros(len(value.point_names)) if value.z is None else value.z[row]
        hands.append(TrackedHand(
            track_id=int(value.track_ids[row]), handedness=HAND_SIDES[int(value.side[row])],
            keypoints=Keypoints(names=tuple(name.split("/", 1)[1] for name in value.point_names),
                                xyz=np.column_stack([value.xy[row], depth]).astype(np.float64),
                                visibility=value.score[row].astype(np.float64))))
    return StageObservation(name="hands", hands=tuple(hands))


def stages_from_result(result: Mapping[str, Any], preset: str, min_score: float) -> dict[str, StageObservation]:
    """One camera's pipeline result as the stages that the `Tracker` preset gives."""
    if preset == "mediapipe_hands":
        return {"hands": _hands_stage(result["hands"])}
    names = tracker_profile(preset).keypoint_names
    if preset == "mediapipe":
        return {"body": StageObservation(name="body", keypoints=_stage_keypoints(result["holistic"], names, preset, 0.0))}
    boxes, detected = [], result.get("boxes")
    if detected is not None and detected.present[0]:
        limit = np.tile((result["image_width"], result["image_height"]), 2)
        boxes.append(BoundingBox(*(int(side) for side in np.clip(detected.xyxy[0], 0, limit)), float(detected.score[0])))
    return {"body": StageObservation(
        name="body", bounding_boxes=boxes, detector_ran=detected is not None and bool(detected.detector_ran[0]),
        keypoints=_stage_keypoints(result["wholebody"], names, preset, min_score))}
