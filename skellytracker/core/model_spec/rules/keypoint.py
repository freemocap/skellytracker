"""The rules of a keypoint detector: the schema, the outputs, the packed keypoints and the score map."""
from __future__ import annotations

from typing import Any

from skellytracker.core.model_spec.derived_points import expand_derived_points
from skellytracker.core.model_spec.landmark_schemas import (
    has_bad_point_character,
    source_names,
)
from skellytracker.core.model_spec.model import KeypointDecodeSpec, KeypointSpec
from skellytracker.core.model_spec.rules.values import (
    COORDINATE_SPACES,
    DECODE_METHODS,
    DEPTH_UNITS,
    ESTIMATOR_TYPES,
    PACKED_COMPONENTS,
    ROLES,
    as_edge,
    as_list,
    as_shape,
    as_texts,
    is_int,
    is_number,
    is_one_of,
    is_text,
)
from skellytracker.core.model_spec.rules.view import SidecarView, field_names


def check_keypoint_schema(view: SidecarView) -> None:
    rule, keypoint, decode = "V-post.keypoint.schema-", view.keypoint, view.keypoint_decode
    required = ("estimator_type", "geometry", "landmark_schema", "decode", "point_names", "skeletons")
    if missing := [key for key in required if key not in keypoint]:
        view.fail(rule + "1", f"a keypoint detector must declare keypoint, with {missing}")
    view.only(keypoint, field_names(KeypointSpec), "keypoint")
    view.only(decode, field_names(KeypointDecodeSpec), "keypoint.decode")
    if "estimator_type" in keypoint and not is_one_of(keypoint["estimator_type"], ESTIMATOR_TYPES):
        view.fail(rule + "3", f"keypoint.estimator_type must be one of {list(ESTIMATOR_TYPES)}")
    if "decode" in keypoint and not is_one_of(decode.get("method"), DECODE_METHODS):
        view.fail(rule + "3", f"keypoint.decode.method must be one of {list(DECODE_METHODS)}")

    points = view.point_names
    if "point_names" in keypoint:
        if not points or len(set(points)) != len(points):
            view.fail(rule + "4", "keypoint.point_names must be a non-empty list of unique names")
        if bad := [name for name in points or [] if has_bad_point_character(name)]:
            view.fail(rule + "11", f"the point names {bad} contain `/` or a whitespace character")
    _check_derived_points(view)
    known = set(points or []) | view.derived_names

    skeletons = keypoint.get("skeletons")
    if "skeletons" in keypoint:
        entries = [entry for entry in as_list(skeletons) if isinstance(entry, dict)]
        names = [entry.get("name") for entry in entries]
        well_formed = isinstance(skeletons, list) and len(entries) == len(skeletons) and all(
            set(entry) == {"name", "edges"} and is_text(entry["name"]) and isinstance(entry["edges"], list)
            for entry in entries
        )
        if not well_formed or len(set(names)) != len(names):
            view.fail(rule + "5", "keypoint.skeletons must be a list of {name, edges} entries with unique names")
        for entry in entries:
            edges = [as_edge(edge) for edge in as_list(entry.get("edges"))]
            if any(edge is None or not edge <= known for edge in edges):
                view.fail(rule + "5", f"each edge of the skeleton {entry.get('name')!r} must join two names of point_names or derived_points")

    geometry = keypoint.get("geometry")
    if "geometry" in keypoint and not is_one_of(geometry, ("2d", "3d")):
        view.fail(rule + "9", "keypoint.geometry must be 2d or 3d")
    if geometry == "3d" and not is_one_of(decode.get("depth_unit"), DEPTH_UNITS):
        view.fail(rule + "9", f"keypoint.geometry 3d needs keypoint.decode.depth_unit: one of {list(DEPTH_UNITS)}")
    if geometry != "3d" and "depth_unit" in decode:
        view.fail(rule + "9", "keypoint.decode.depth_unit is valid only with keypoint.geometry: 3d")

    if view.landmark_schemas is not None and "landmark_schema" in keypoint:
        name = keypoint["landmark_schema"]
        schema = view.landmark_schemas.get(name) if isinstance(name, str) else None
        if schema is None:
            view.fail(rule + "10", f"keypoint.landmark_schema {name!r} is not the name of a schema of the registry")
        elif list(schema.point_names) != points:
            view.fail(rule + "10", f"keypoint.point_names must equal the point names of the schema {name!r}, in the same order")

    if "coordinate_space" in decode and not (decode.get("method") == "coordinate" and is_one_of(decode["coordinate_space"], COORDINATE_SPACES)):
        view.fail("V-post.keypoint.decode.coordinate-1", f"keypoint.decode.coordinate_space is valid only with method: coordinate, and must be one of {list(COORDINATE_SPACES)}")


def _check_derived_points(view: SidecarView) -> dict[str, Any]:
    """Check V-post.keypoint.schema-6 and return the derived points."""
    rule, derived = "V-post.keypoint.schema-6", view.keypoint.get("derived_points")
    if "derived_points" not in view.keypoint:
        return {}
    if not isinstance(derived, dict):
        view.fail(rule, "keypoint.derived_points must be a map of derived point name to derivation")
        return {}
    try:
        expanded = expand_derived_points(derived)
    except ValueError as exc:
        view.fail(rule, f"keypoint.derived_points: {exc}")
        return {}
    points = set(view.point_names or [])
    for name, derivation in expanded.items():
        sources = source_names(derivation)
        if not is_text(name) or name in points:
            view.fail(rule, f"the derived point name {name!r} must be a string that is not in keypoint.point_names")
        if sources is None:
            view.fail(rule, f"the derivation of {name!r} must be a name, a list of names or a name-to-number map that sums to 1")
        elif unknown := sorted(set(sources) - points):
            view.fail(rule, f"the derivation of {name!r} names {unknown}, which are not in keypoint.point_names")
    return expanded


def check_keypoint_outputs(view: SidecarView) -> None:
    keypoint, decode = view.keypoint, view.keypoint_decode
    count = lambda semantic: len(view.with_semantic(semantic))
    packed = [output for output in view.outputs if "packed_keypoints" in output]
    method, bottom_up = decode.get("method"), keypoint.get("estimator_type") == "bottom_up"
    rule = "V-post.keypoint.schema-7"
    if method == "simcc":
        if count("simcc_x") != 1 or count("simcc_y") != 1:
            view.fail(rule, "a simcc decoder must declare exactly one simcc_x output and exactly one simcc_y output")
        if keypoint.get("geometry") != "2d":
            view.fail(rule, "a simcc decoder must have keypoint.geometry: 2d")
    elif method == "coordinate" and bottom_up:
        if len(view.primaries) != 1 or count("instance_keypoints") + len(packed) != 1:
            view.fail(rule, "a bottom-up coordinate decoder must declare one primary detection output, and either one instance_keypoints output or packed_keypoints")
    elif method == "coordinate" and count("keypoint_coordinates") != 1:
        view.fail(rule, "a single-person coordinate decoder must declare exactly one keypoint_coordinates output")
    if bottom_up and view.object_decode.get("selection") == "top_k":
        view.fail("V-post.keypoint.bottom_up-3", "a bottom-up model must not have object.decode.selection: top_k")

    points = view.point_names or []
    primary_shape = as_shape(view.primary.get("shape")) if view.primary else None
    for output in view.outputs:
        name, shape = output.get("name"), as_shape(output.get("shape"))
        if "keypoint_count" in output and output["keypoint_count"] != len(points):
            view.fail("V-post.keypoint.schema-8", f"output {name!r}: keypoint_count must equal len(keypoint.point_names) {len(points)}")
        if output.get("semantic") == "instance_keypoints":
            rule = "V-post.keypoint.bottom_up-1"
            if not (is_int(output.get("keypoint_axis")) and output["keypoint_axis"] == 2):
                view.fail(rule, f"the instance_keypoints output {name!r} must declare keypoint_axis: 2")
            if shape and primary_shape and (len(shape) < 2 or len(primary_shape) < 2 or shape[1] != primary_shape[1]):
                view.fail(rule, f"the instance axis of {name!r} must equal the row axis of the primary detection output")
    for output in packed:
        _check_packed_keypoints(view, output, points)


def _check_packed_keypoints(view: SidecarView, output: dict[Any, Any], points: list[str]) -> None:
    packed, name = output["packed_keypoints"], output.get("name")
    fail = lambda message: view.fail("V-post.keypoint.bottom_up-2", f"output {name!r}: {message}")
    if output.get("semantic") != "packed_detections":
        fail("packed_keypoints is valid only on a packed_detections output")
    if set(view.roles) != set(ROLES) or view.keypoint.get("estimator_type") != "bottom_up" or view.keypoint_decode.get("method") != "coordinate":
        fail("packed keypoints need both roles, estimator_type: bottom_up and keypoint.decode.method: coordinate")
    if "coordinate_space" in view.keypoint_decode:
        fail("keypoint.decode.coordinate_space must not be present; packed keypoints use object.decode.box_space")
    if not (isinstance(packed, dict) and set(packed) == {"offset", "components"}):
        fail("packed_keypoints must have exactly offset and components")
        return
    offset, components = packed["offset"], as_texts(packed["components"])
    fields, shape = as_texts(output.get("fields")) or [], as_shape(output.get("shape"))
    if not (is_int(offset) and offset == len(fields)):
        fail("packed_keypoints.offset must equal len(fields)")
    good = components and set(components) <= set(PACKED_COMPONENTS) and len(set(components)) == len(components)
    if not (good and {"x", "y"} <= set(components)):
        fail(f"packed_keypoints.components must be a list of unique values from {list(PACKED_COMPONENTS)}, with x and y")
        return
    if ("z" in components) != (view.keypoint.get("geometry") == "3d"):
        fail("packed_keypoints.components must contain z if and only if keypoint.geometry is 3d")
    if is_int(offset) and shape and shape[-1] != -1 and offset + len(points) * len(components) != shape[-1]:
        fail("offset + len(point_names) * len(components) must equal shape[-1]")


def check_score_map(view: SidecarView, where: str, entry: dict[Any, Any]) -> None:
    """V-post.keypoint.score_map-1 to -6: the score map of one size."""
    rule = "V-post.keypoint.score_map-"
    simcc = view.keypoint_decode.get("method") == "simcc"
    if "score_map" not in entry:
        if simcc:
            view.fail(rule + "1", f"{where}: a size of a simcc model must have score_map")
        return
    if not simcc:
        view.fail(rule + "6", f"{where}.score_map is valid only with keypoint.decode.method: simcc")
    block, at = entry["score_map"], f"{where}.score_map"
    if not isinstance(block, dict):
        view.fail(rule + "2", f"{at} must be a mapping")
        return
    if missing := [key for key in ("method", "a", "b") if key not in block]:
        view.fail(rule + "2", f"{at} must have {missing}")
    view.only(block, {"method", "a", "b", "groups", "fit"}, at, rule + "2")
    if "method" in block and block["method"] != "logistic":
        view.fail(rule + "2", f"{at}.method must be logistic")
    _check_score_pair(view, at, block)
    if "groups" in block:
        _check_score_groups(view, f"{at}.groups", block["groups"])
    if "fit" in block:
        fit = block["fit"]
        if not (isinstance(fit, dict) and set(fit) == {"dataset", "split", "recipe"} and all(is_text(v) for v in fit.values())):
            view.fail(rule + "5", f"{at}.fit must have exactly dataset, split and recipe, each a non-empty string")


def _check_score_pair(view: SidecarView, at: str, pair: dict[Any, Any]) -> None:
    """V-post.keypoint.score_map-3: `a` is a finite number > 0, and `b` is a finite number."""
    a, b = pair.get("a"), pair.get("b")
    if "a" in pair and not (is_number(a) and a > 0):
        view.fail("V-post.keypoint.score_map-3", f"{at}.a must be a finite number > 0")
    if "b" in pair and not is_number(b):
        view.fail("V-post.keypoint.score_map-3", f"{at}.b must be a finite number")


def _check_score_groups(view: SidecarView, at: str, groups: Any) -> None:
    """V-post.keypoint.score_map-4, and -3 on each pair: the pairs of the landmark-schema groups."""
    rule = "V-post.keypoint.score_map-4"
    if not (isinstance(groups, dict) and groups):
        view.fail(rule, f"{at} must be a non-empty mapping")
        return
    name = view.keypoint.get("landmark_schema")
    schema = view.landmark_schemas.get(name) if view.landmark_schemas is not None and isinstance(name, str) else None
    known = None if schema is None else {group.name for group in schema.groups}
    for group, pair in groups.items():
        if known is not None and group not in known:
            view.fail(rule, f"{at}.{group} is not a group of the landmark schema {name!r}")
        if not (isinstance(pair, dict) and set(pair) == {"a", "b"}):
            view.fail(rule, f"{at}.{group} must have exactly the keys a and b")
        if isinstance(pair, dict):
            _check_score_pair(view, f"{at}.{group}", pair)