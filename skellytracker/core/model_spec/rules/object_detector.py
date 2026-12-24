"""The rules of an object detector: its outputs, `object.decode` and the selection."""
from __future__ import annotations

from typing import Any

from skellytracker.core.model_spec.model import NmsSpec, ObjectDecodeSpec
from skellytracker.core.model_spec.rules.values import (
    BOX_FORMATS,
    COORDINATE_SPACES,
    DETECTION_SEMANTICS,
    FLOAT_DTYPES,
    PRIMARY_SEMANTICS,
    SCORE_ACTIVATIONS,
    SELECTIONS,
    as_dict,
    as_list,
    as_shape,
    as_texts,
    is_in_unit_range,
    is_int,
    is_number,
    is_one_of,
    is_positive_int,
    is_text,
)
from skellytracker.core.model_spec.rules.view import SidecarView, field_names


def _class_axis(view: SidecarView, logits: dict[Any, Any]) -> tuple[list[int], int] | None:
    """Return the shape of a `class_logits` output and its class axis, as a non-negative index."""
    shape, axis = as_shape(logits.get("shape")), logits.get("class_axis", -1)
    if shape is None or not is_int(axis) or not -len(shape) <= axis < len(shape) or axis % len(shape) == 0:
        return None
    return shape, axis % len(shape)


def check_object_outputs(view: SidecarView) -> None:
    rule = "V-post.object.outputs-"
    scores, logits = view.with_semantic("scores"), view.with_semantic("class_logits")
    if not isinstance(view.object.get("decode"), dict):
        view.fail(rule + "1", "an object detector must declare object.decode")
    if len(view.primaries) != 1 or len(scores) > 1 or len(logits) > 1:
        view.fail(rule + "1", "an object detector must declare exactly one primary output (packed_detections or boxes), and at most one scores and one class_logits output")
    view.only(view.object, {"classes", "decode"}, "object")
    view.only(view.object_decode, field_names(ObjectDecodeSpec), "object.decode")
    primary_shape = as_shape(view.primary.get("shape")) if view.primary else None
    for output in view.outputs:
        name, semantic, shape = output.get("name"), output.get("semantic"), as_shape(output.get("shape"))
        if semantic == "packed_detections":
            fields, packed = as_texts(output.get("fields")), as_dict(output.get("packed_keypoints"))
            if not fields:
                view.fail(rule + "2", f"the packed_detections output {name!r} must declare fields")
            elif "offset" in packed:
                if len(fields) != packed["offset"]:
                    view.fail(rule + "2", f"output {name!r}: len(fields) must equal packed_keypoints.offset")
            elif shape and shape[-1] != -1 and len(fields) != shape[-1]:
                view.fail(rule + "2", f"output {name!r}: len(fields) {len(fields)} must equal shape[-1] {shape[-1]}")
        elif "fields" in output:
            view.fail(rule + "2", f"output {name!r}: fields is valid only on a packed_detections output")
        if semantic == "boxes" and shape and shape[-1] != 4:
            view.fail(rule + "3", f"the last dimension of the boxes output {name!r} must be 4")
        if semantic == "scores" and shape and primary_shape and shape != primary_shape[:-1]:
            view.fail(rule + "3", f"the shape of the scores output {name!r} must be the primary shape without its last dimension")
        if semantic == "class_logits":
            found = _class_axis(view, output)
            if found is None:
                view.fail(rule + "3", f"the class_logits output {name!r} needs a shape, and class_axis must be a valid axis that is not the batch axis")
                continue
            shape, axis = found
            if shape[axis] == -1:
                view.fail(rule + "3", f"the class dimension of {name!r} must be concrete")
            if view.primary and view.primary.get("semantic") == "boxes" and primary_shape and shape[:axis] + shape[axis + 1:] != primary_shape[:-1]:
                view.fail(rule + "3", f"the non-class axes of {name!r} must equal the outer axes of the boxes output")
        if semantic in DETECTION_SEMANTICS and not all(is_one_of(v, FLOAT_DTYPES) for v in as_dict(output.get("dtype")).values()):
            view.fail(rule + "4", f"the dtype of the {semantic} output {name!r} must be a float type")


def check_object_decode(view: SidecarView) -> None:
    rule, decode, primary = "V-post.object.decode-", view.object_decode, view.primary
    by_name = {output["name"]: output for output in view.outputs if is_text(output.get("name"))}
    for key, semantics in (
        ("boxes_output", PRIMARY_SEMANTICS),
        ("scores_output", ("scores",)),
        ("class_logits_output", ("class_logits",)),
    ):
        if key in decode and not (is_text(decode[key]) and is_one_of(as_dict(by_name.get(decode[key])).get("semantic"), semantics)):
            view.fail(rule + "1", f"object.decode.{key} {decode[key]!r} must name an output with the semantic {' or '.join(semantics)}")
    fields = as_texts(primary.get("fields")) or [] if primary and primary.get("semantic") == "packed_detections" else []
    for key in ("score_field", "class_field"):
        if key in decode and not (is_text(decode[key]) and decode[key] in fields):
            view.fail(rule + "2", f"object.decode.{key} {decode[key]!r} must be in the fields of a packed_detections primary output")
    if "score_field" in decode and "scores_output" in decode:
        view.fail(rule + "2", "score_field and scores_output must not both be present")
    if "class_field" in decode and "class_logits_output" in decode:
        view.fail(rule + "2", "class_field and class_logits_output must not both be present")
    selection = decode.get("selection")
    if primary and primary.get("semantic") == "packed_detections":
        if selection != "top_k" and "score_field" not in decode and "scores_output" not in decode:
            view.fail(rule + "3", "a packed_detections primary output needs score_field or scores_output")
    elif primary and "scores_output" not in decode and "class_logits_output" not in decode:
        view.fail(rule + "3", "a boxes primary output needs scores_output or class_logits_output")
    if not is_one_of(selection, SELECTIONS):
        view.fail(rule + "4", f"object.decode.selection must be one of {list(SELECTIONS)}")
    for key, allowed in (("box_format", BOX_FORMATS), ("box_space", COORDINATE_SPACES), ("score_activation", SCORE_ACTIVATIONS)):
        if key in decode and not is_one_of(decode[key], allowed):
            view.fail(rule + "5", f"object.decode.{key} must be one of {list(allowed)}")
    if "clamp_boxes" in decode and not isinstance(decode["clamp_boxes"], bool):
        view.fail(rule + "5", "object.decode.clamp_boxes must be a boolean")
    if "min_score" in decode and not is_in_unit_range(decode["min_score"]):
        view.fail(rule + "8", "object.decode.min_score must be in [0, 1]")
    if "min_box_size" in decode and not (is_number(decode["min_box_size"]) and decode["min_box_size"] >= 0):
        view.fail(rule + "8", "object.decode.min_box_size must be a non-negative number")

    classes = view.object.get("classes")
    names = [item for item in as_list(classes) if isinstance(item, str)]
    good_items = isinstance(classes, list) and all(item is None or is_text(item) for item in classes)
    if not (good_items and names and len(set(names)) == len(names)):
        view.fail(rule + "10", "object.classes must be a non-empty list of unique, non-empty names; null marks a gap, and one item or more must be a name")
    elif (count := _class_count(view)) is not None and len(classes) != count:
        view.fail(rule + "10", f"object.classes has {len(classes)} items, but the class dimension of class_logits is {count}")
    if "class_field" not in decode and "class_logits_output" not in decode and isinstance(classes, list) and not (len(classes) == 1 and names):
        view.fail(rule + "9", "a sidecar with no class source must have exactly one name in object.classes")
    if "keep_classes" in decode:
        keep = as_texts(decode["keep_classes"])
        if not (keep and len(set(keep)) == len(keep) and set(keep) <= set(names)):
            view.fail(rule + "11", "object.decode.keep_classes must be a non-empty list of unique names of object.classes")


def _class_count(view: SidecarView) -> int | None:
    logits = view.with_semantic("class_logits")
    found = _class_axis(view, logits[0]) if len(logits) == 1 else None
    return None if found is None or found[0][found[1]] == -1 else found[0][found[1]]


def check_selection(view: SidecarView) -> None:
    decode, selection, primary = view.object_decode, view.object_decode.get("selection"), view.primary
    present = lambda *keys: [key for key in keys if key in decode]
    if selection == "none":
        rule = "V-post.object.selection.none-1"
        if found := present("top_k", "nms", "class_logits_output"):
            view.fail(rule, f"selection: none must not have {found}")
        if "max_detections" in decode:
            rows = (as_shape(as_dict(primary).get("shape")) or [-1, -1])[1:2]
            if not is_positive_int(decode["max_detections"]):
                view.fail(rule, "object.decode.max_detections must be a positive integer")
            elif rows and rows[0] != -1 and rows[0] != decode["max_detections"]:
                view.fail(rule, f"max_detections {decode['max_detections']} must equal the row dimension {rows[0]} of the primary output")
    elif selection == "top_k":
        rule = "V-post.object.selection.top_k-1"
        if not (primary and primary.get("semantic") == "boxes"):
            view.fail(rule, "selection: top_k needs a boxes primary output")
        if "class_logits_output" not in decode or not is_positive_int(decode.get("top_k")):
            view.fail(rule, "selection: top_k needs class_logits_output and a positive integer top_k")
        if found := present("nms", "max_detections", "scores_output", "score_field"):
            view.fail(rule, f"selection: top_k must not have {found}")
    elif selection == "nms":
        rule, nms = "V-post.object.selection.nms-1", as_dict(decode.get("nms"))
        view.only(nms, field_names(NmsSpec), "object.decode.nms")
        if not (is_in_unit_range(nms.get("iou_threshold")) and is_in_unit_range(nms.get("score_threshold"))):
            view.fail(rule, "selection: nms needs nms with iou_threshold and score_threshold, each in [0, 1]")
        if found := present("class_logits_output", "top_k", "max_detections"):
            view.fail(rule, f"selection: nms must not have {found}")
        if "class_agnostic" in nms and not isinstance(nms["class_agnostic"], bool):
            view.fail(rule, "nms.class_agnostic must be a boolean")
        if "post_nms_top_k" in nms and not is_positive_int(nms["post_nms_top_k"]):
            view.fail(rule, "nms.post_nms_top_k must be a positive integer")