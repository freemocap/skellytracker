"""The value lists of the sidecar spec, and the small checks and conversions that the rules share.

A resolved sidecar is a tree of YAML values that can have a wrong type at each place. An `as_...` function gives the
value when its form is valid, and an empty value or None when it is not.
"""
from __future__ import annotations

import re
import sys
from typing import Any

from skellytracker.core.model_spec.resolution import HEX64

PLACEHOLDER_SHA256 = "0" * 64
NULL_VALUE = "format.composition:null"
"""The rule name of a field with the value null. The Behaviour text gives this rule no ID."""

PRECISIONS = ("fp32", "fp16")
ROLES = ("object_detector", "keypoint_detector")
INPUT_DTYPES = ("float32", "float16", "uint8")
OUTPUT_DTYPES = ("float32", "float16", "uint8", "int8")
FLOAT_DTYPES = ("float32", "float16")
RESIZE_METHODS = ("letterbox", "stretch", "fit", "affine_crop", "none")
INTERPOLATIONS = ("linear", "area", "cubic", "nearest")
COMPUTE_DTYPES = ("uint8", "float32")
NORMALIZATION_MODES = ("none", "unit_float", "imagenet")
DETECTION_SEMANTICS = ("packed_detections", "boxes", "scores", "class_logits")
KEYPOINT_SEMANTICS = ("simcc_x", "simcc_y", "keypoint_coordinates", "instance_keypoints")
PRIMARY_SEMANTICS = ("packed_detections", "boxes")
SELECTIONS = ("none", "top_k", "nms")
BOX_FORMATS = ("xyxy", "xywh", "cxcywh")
COORDINATE_SPACES = ("pixel", "normalized_01", "normalized_11")
SCORE_ACTIVATIONS = ("none", "sigmoid")
ESTIMATOR_TYPES = ("top_down", "bottom_up")
TOP_DOWN_TYPES = ESTIMATOR_TYPES[:1]
DECODE_METHODS = ("simcc", "coordinate")
DEPTH_UNITS = ("m", "mm", "pixel")
PACKED_COMPONENTS = ("x", "y", "z", "score")
BATCH_CONVERSION_PROFILES = ("static-batch-v1",)
BODY_REGIONS = ("hand", "face", "body", "wholebody")
TOKENS = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    # Not `math.isfinite`: it raises OverflowError for an int that is larger than each float.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= sys.float_info.max


def is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def is_positive_int(value: Any) -> bool:
    return is_int(value) and value > 0


def is_in_unit_range(value: Any) -> bool:
    return is_number(value) and 0 <= value <= 1


def as_dict(value: Any) -> dict[Any, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def as_texts(value: Any) -> list[str] | None:
    """Return `value` when it is a list of non-empty strings, else None."""
    return value if isinstance(value, list) and all(is_text(item) for item in value) else None


def is_one_of(value: Any, allowed: tuple[Any, ...]) -> bool:
    return isinstance(value, str) and value in allowed


def as_shape(value: Any) -> list[int] | None:
    """Return a tensor shape: a non-empty list in which each dim is -1 or a positive int."""
    if isinstance(value, list) and value and all(is_int(d) and (d == -1 or d > 0) for d in value):
        return value
    return None


def as_pad_values(value: Any) -> list[Any] | None:
    """Return the numbers of a pad value (a number, or 3 numbers), or None when its form is not valid."""
    if is_number(value):
        return [value]
    if isinstance(value, list) and len(value) == 3 and all(is_number(item) for item in value):
        return value
    return None


def as_edge(value: Any) -> frozenset[str] | None:
    """Return one skeleton edge `[name, name]` as a set. An edge has no direction."""
    if isinstance(value, list) and len(value) == 2 and all(is_text(item) for item in value):
        return frozenset(value)
    return None


def is_hash(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def is_color(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(is_number(item) for item in value)
