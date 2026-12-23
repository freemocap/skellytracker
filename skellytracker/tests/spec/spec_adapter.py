"""The adapter of skellytracker for the conformance suites of skellyspecs (implementer-guide.md there).

`tests/test_skellyspecs.py` names it to each suite of `[tool.skellyspecs]` in `pyproject.toml`. A
suite calls the functions at the end of this file. They run the package code on the input of the
suite and return plain data. The suite holds each expected value and each comparison.

This file imports nothing of skellyspecs. A `ValueError` of the package is a refusal, and the suite
reads its rule ID. `NotImplementedError` means that the package cannot run the case: the case then
needs a row in `spec_expected.toml`.
"""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "skellytracker"
SOURCE_VALUE = 200

Runner = Callable[[Any, dict[str, Any]], dict[str, Any] | None]


def package_function(module: str, name: str) -> Any:
    return getattr(importlib.import_module(module), name)


# ---------------------------------------------------------------------------
# The spec processing modules (`processing/pre/` and `processing/post/`)
# ---------------------------------------------------------------------------

PRE = "skellytracker.core.detectors.processing.pre"
POST = "skellytracker.core.detectors.processing.post"
NMS_KEYS = ("iou_threshold", "score_threshold", "class_agnostic", "post_nms_top_k")


def sibling(function: Any, name: str) -> Any:
    """Return another function of the module of `function`."""
    return getattr(sys.modules[function.__module__], name)


def flat_image(case: dict[str, Any], value: int = SOURCE_VALUE) -> np.ndarray:
    return np.full((case["input"]["src_h"], case["input"]["src_w"], 3), value, dtype=np.uint8)


def case_geometry(resize: dict[str, Any], inp: dict[str, Any]) -> Any:
    """The `ResizeGeometry` of the flat `resize` keys of a case, from the resize dispatcher."""
    from skellytracker.core.detectors.processing.pre.preprocess import resize_geometry
    from skellytracker.core.detectors.processing.pre.resize_affine_crop import (
        roi_from_box,
    )
    from skellytracker.core.model_spec.model import ResizeSpec

    fields = {key: resize[key] for key in ("method", "pad_position", "rounding") if key in resize}
    roi = None
    if resize["method"] == "affine_crop":
        policy = {key: resize[key] for key in ("expand_ratio", "maintain_aspect_ratio") if key in resize}
        fields["crop_policy"] = policy
        roi = inp["roi"] if "roi" in inp else roi_from_box(inp["bbox_xyxy"])
    return resize_geometry(
        ResizeSpec(**fields), resize.get("target_size"), inp.get("src_w", 0), inp.get("src_h", 0), roi
    )


def batch_tensor(
    input_spec: Any, pixels: np.ndarray, precision: str = "fp32", target_size: list[int] | None = None, roi: Any = None
) -> np.ndarray:
    """The tensor of one image from `BatchPreprocessor`, the preprocess of the pipelines, in HWC layout."""
    from skellytracker.core.detectors.processing.pre.preprocess import (
        BatchPreprocessor,
        resize_geometry,
    )
    from skellytracker.core.model_spec.model import (
        SidecarModel,
        SizeInputSpec,
        SizeResizeSpec,
        SizeSpec,
    )

    # `model_construct` checks nothing: a case gives only the input block of a sidecar.
    size = SizeSpec.model_construct(input=SizeInputSpec(shape=[1, 3, -1, -1], resize=SizeResizeSpec(target_size=target_size)))
    preprocessor = BatchPreprocessor(SidecarModel.model_construct(input=input_spec, sizes={"case": size}), "case", precision)
    if pixels.dtype == np.uint8:
        batch, _ = preprocessor.preprocess([pixels], None if roi is None else [roi])
    else:  # the pixels that a float32 resize leaves: no 8-bit frame gives them, so they go to the step after the resize
        height, width = pixels.shape[:2]
        batch = preprocessor._batch(1, (3, height, width))
        preprocessor._write(0, pixels, resize_geometry(input_spec.resize, None, width, height))
    return batch[0].transpose(1, 2, 0)


def border_input(method: str, **fields: Any) -> Any:
    """The input block of a `border` case, with the pixels of the resized image as the tensor."""
    from skellytracker.core.model_spec.model import InputSpec, ResizeSpec

    return InputSpec(name="input", dtype={"fp32": "uint8"}, color_format="bgr", normalization="none", resize=ResizeSpec(method=method, **fields))


def letterbox_geometry_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    if "function" in case:
        return None
    params, inp = case["params"], case["input"]
    return function(inp["src_w"], inp["src_h"], params["target_size"], params["pad_position"], params["rounding"])


def letterbox_inverse_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    if case.get("function") != "inverse":
        return None
    params, inp = case["params"], case["input"]
    geometry = sibling(function, "letterbox_geometry")(
        inp["src_w"], inp["src_h"], params["target_size"], params["pad_position"], params["rounding"]
    )
    return {"source_xy": function(inp["model_xy"], geometry, inp["src_w"], inp["src_h"]).tolist()}


def new_fit_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Run `fit` on a flat image: the geometry of a forward case, or pixel (0, 0) of a `border` case."""
    from skellytracker.core.detectors.processing.pre.resize_interpolation import (
        border_values,
    )

    if case.get("function") == "inverse":
        return None
    target = case["params"]["target_size"]
    if case.get("function") == "border":
        pad = case["params"]["pad_value"]
        canvas, _ = function(flat_image(case), target, border_values(pad), cv2.INTER_LINEAR)
        np.testing.assert_array_equal(batch_tensor(border_input("fit", pad_value=pad), flat_image(case), target_size=target), canvas)
        return {"border": canvas[0, 0].tolist()}
    return function(flat_image(case), target, (0.0, 0.0, 0.0), cv2.INTER_LINEAR)[1]


def fit_inverse_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    if case.get("function") != "inverse":
        return None
    inp = case["input"]
    geometry = sibling(function, "fit_geometry")(inp["src_w"], inp["src_h"], case["params"]["target_size"])
    return {"source_xy": function(inp["model_xy"], geometry).tolist()}


def stretch_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    if "function" in case:
        return None
    return function(case["input"]["src_w"], case["input"]["src_h"], case["params"]["target_size"])


def stretch_inverse_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    if case.get("function") != "inverse":
        return None
    inp = case["input"]
    return {"source_xy": function(inp["model_xy"], case["params"]["target_size"], inp["src_w"], inp["src_h"]).tolist()}


def _crop_geometry(crop_geometry: Any, case: dict[str, Any]) -> dict[str, Any]:
    params, inp = case["params"], case["input"]
    roi = inp["roi"] if "roi" in inp else sibling(crop_geometry, "roi_from_box")(inp["bbox_xyxy"])
    return crop_geometry(
        roi, params["target_size"], float(params.get("expand_ratio", 1.25)), params.get("maintain_aspect_ratio", True)
    )


def crop_geometry_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    if "function" in case:
        return None

    geometry = _crop_geometry(function, case)
    return {**geometry, "matrix": geometry["matrix"].tolist()}


def crop_unproject_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    if case.get("function") != "inverse":
        return None
    matrix = _crop_geometry(sibling(function, "crop_geometry"), case)["matrix"]
    return {"source_xy": function(case["input"]["model_xy"], matrix).tolist()}


def affine_crop_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Run `affine_crop` on a black image: pixel (0, 0) of a `border` case."""
    from skellytracker.core.detectors.processing.pre.resize_interpolation import (
        border_values,
    )

    if case.get("function") != "border":
        return None
    params, inp = case["params"], case["input"]
    roi = inp["roi"] if "roi" in inp else sibling(function, "roi_from_box")(inp["bbox_xyxy"])
    crop, _ = function(
        flat_image(case, 0),
        roi,
        params["target_size"],
        float(params.get("expand_ratio", 1.25)),
        params.get("maintain_aspect_ratio", True),
        border_values(params.get("pad_value", 0)),
        cv2.INTER_LINEAR,
    )
    policy = {key: params[key] for key in ("expand_ratio", "maintain_aspect_ratio", "pad_value") if key in params}
    np.testing.assert_array_equal(
        batch_tensor(border_input("affine_crop", crop_policy=policy), flat_image(case, 0), target_size=params["target_size"], roi=roi), crop
    )
    return {"border": crop[0, 0].tolist()}


def normalize_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Run `normalize` on the pixels of a numeric case, with the resolved mode of the spec model."""
    from skellytracker.core.model_spec.model import InputSpec

    if case.get("function") == "none":
        return None
    params = case["params"]
    precision, dtype = params.get("precision", "fp32"), params.get("dtype")
    compute = (params.get("resize") or {}).get("compute_dtype", "uint8")
    pixels = np.asarray(case["input"]["pixels_bgr"], dtype=np.float64)
    if compute == "uint8" and not np.array_equal(pixels, pixels.astype(np.uint8)):
        return None  # these pixels are not an 8-bit image
    spec = InputSpec(
        name="input",
        dtype={precision: dtype or "float32"},
        color_format=params["color_format"],
        normalization=params["normalization"],
        normalization_by_precision=params.get("normalization_by_precision", {}),
    )
    mode = spec.normalization_for(precision)
    values = function(pixels.astype(compute), mode, spec.color_format, dtype)
    np.testing.assert_array_equal(batch_tensor(spec, pixels.astype(compute)[None], precision)[0], values)
    return {
        "resolved_mode": mode if isinstance(mode, str) else "custom",
        "channel_order": spec.color_format,
        "values": values.tolist(),
    }


def resize_limit_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Run `within_resize_limit` on the two images of a `check_resize` case."""
    if case.get("function") != "check_resize":
        return None
    inp, compute = case["input"], case["params"]["resize"].get("compute_dtype", "uint8")

    difference, within = function(np.asarray(inp["reference"]), np.asarray(inp["result"]), compute)
    return {"max_difference": difference, "within_limit": within}


def simcc_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    x, y = (np.asarray(case["input"][key], dtype=np.float32) for key in ("simcc_x", "simcc_y"))
    result = function(x, y, case["params"]["target_size"])
    return {
        "bins": result["bins"].tolist(),
        "keypoints": result["keypoints"].tolist(),
        "scores": result["scores"].astype(np.float64).tolist(),
    }


def score_map_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Run `map_scores` on a numeric case of `post.keypoint.score_map`, with the block as a `ScoreMapSpec`."""
    from skellytracker.core.model_spec.model import ScoreMapSpec

    if case.get("function") == "none":
        return None
    params = case["params"]

    raw = np.asarray(case["input"]["raw"], dtype=np.float32)
    scores = function(raw, ScoreMapSpec.model_validate(params["score_map"]), params.get("point_groups"))
    return {"scores": scores.astype(np.float64).tolist()}


def nms_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Run `decode_nms` on a numeric case. The box space comes from `resize` of the case (ADR-0PK7)."""
    from skellytracker.core.model_spec.model import ObjectDecodeSpec

    if case.get("function") == "none":
        return None
    params, inp = case["params"], case["input"]
    other = {key: value for key, value in params.items() if key not in (*NMS_KEYS, "classes", "input_size", "resize")}
    decode = ObjectDecodeSpec(selection="nms", nms={key: params[key] for key in NMS_KEYS if key in params}, **other)
    class_indexes = None
    if "rows" in inp:
        table = np.asarray(inp["rows"], dtype=np.float64).reshape(-1, len(inp["fields"]))
        boxes, scores = table[:, 0:4], table[:, inp["fields"].index(params["score_field"])]
        if params.get("class_field") is not None:
            class_indexes = table[:, inp["fields"].index(params["class_field"])]
    else:
        boxes, scores = inp["boxes"], inp["scores"]
    geometry = case_geometry(params["resize"], inp) if "resize" in params else None
    found = function(boxes, scores, class_indexes, decode, params["classes"], params.get("input_size", [1, 1]), geometry)
    return selection_result(found, geometry)


def top_k_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Run `decode_top_k` on a numeric case, as `nms_runner`."""
    from skellytracker.core.model_spec.model import ObjectDecodeSpec

    if case.get("function") == "none":
        return None
    params, inp = case["params"], case["input"]
    decode = ObjectDecodeSpec(selection="top_k", **{key: value for key, value in params.items() if key not in ("classes", "input_size", "resize")})
    geometry = case_geometry(params["resize"], inp) if "resize" in params else None
    return selection_result(function(inp["boxes"], inp["class_logits"], decode, params["classes"], params.get("input_size", [1, 1]), geometry), geometry)


def selection_result(found: dict[str, np.ndarray], geometry: Any) -> dict[str, Any]:
    return {
        "kept_rows": found["rows"].tolist(),
        "scores": found["scores"].tolist(),
        "class_indices": found["class_indices"].tolist(),
        "boxes_xyxy": found["boxes"].tolist(),
        "boxes_space": "model_input" if geometry is None else "source",
    }


def unproject_points_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    params, inp = case["params"], case["input"]
    if "decoded_xy" not in inp:
        return None
    geometry = case_geometry(params["resize"], inp)
    model = sibling(function, "to_model_pixels")(inp["decoded_xy"], params["scale"], geometry.input_size)
    return {"model_xy": model.tolist(), "source_xy": function(inp["decoded_xy"], params["scale"], geometry).tolist()}


def unproject_boxes_runner(function: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Run `unproject_boxes`, then the clamp and the size filter of the object decode, on a box case."""
    from skellytracker.core.detectors.processing.post.object_decode import (
        clamp,
        size_mask,
    )

    params, inp = case["params"], case["input"]
    if "decoded_xyxy" not in inp:
        return None
    geometry = case_geometry(params["resize"], inp)
    corners = np.asarray(inp["decoded_xyxy"], dtype=np.float64).reshape(2, 2)
    model = sibling(function, "to_model_pixels")(corners, params["scale"], geometry.input_size).reshape(4)
    source = function(inp["decoded_xyxy"], params["scale"], geometry)
    output = clamp(source, inp["src_w"], inp["src_h"]) if params.get("clamp_boxes", True) else source
    keep = bool(size_mask(output, params.get("min_box_size")))
    return {"model_xyxy": model.tolist(), "source_xyxy": source.tolist(), "output_xyxy": output.tolist() if keep else None}


# ---------------------------------------------------------------------------
# The glue nodes of the pipeline spec (`core/pipelines/_runtime/`)
# ---------------------------------------------------------------------------

NODES = "skellytracker.core.pipelines._runtime"


def node_frame(index: int = 0, timestamp_ms: float | int | None = 0.0, running_mode: str = "video") -> Any:  # beartype refuses an int for float
    from skellytracker.core.pipelines._runtime.context import FrameContext

    stamp = None if running_mode == "image" or timestamp_ms is None else float(timestamp_ms)
    return FrameContext(index, stamp, 640, 480, running_mode)


def executor_stops(function: Any, inputs: dict[str, Any]) -> bool:
    """True when the executor does not call the node, for example for an empty required input. Its output is then empty."""
    from skellytracker.core.pipelines._runtime.executor import Executor
    from skellytracker.core.pipelines._runtime.resolve import ResolvedNode

    node_type = function.__module__.rpartition(".node_")[2]
    return Executor._stops(ResolvedNode("node", node_type, None, (), {}, {}, None, None), inputs)


def keypoints_info(names: list[str], rows: int, source: str | None = "person", geometry: str | None = "2d") -> Any:
    """The facts of a `keypoints` port with the groups of `names`."""
    from skellytracker.core.pipelines.values import Group, PortInfo

    groups: list[Any] = []
    for column, name in enumerate(names):
        group = name.partition("/")[0]
        if groups and groups[-1].name == group:
            groups[-1] = Group(group, groups[-1].start, groups[-1].count + 1, None)
        else:
            groups.append(Group(group, column, 1, None))
    return PortInfo(
        "keypoints", max_instances=rows, instance_source=source, point_names=tuple(names), groups=tuple(groups), geometry=geometry
    )


def boxes_info(rows: int, source: str | None = "person") -> Any:
    from skellytracker.core.pipelines.values import PortInfo

    return PortInfo("boxes", max_instances=rows, instance_source=source)


def keypoints_value(value: dict[str, Any] | None, info: Any) -> Any:
    """A `keypoints` value from the mapping form of a case. None gives the empty value."""
    from skellytracker.core.pipelines.values import InstanceKeypoints

    if value is None:
        return info.empty()
    rows, points = len(value["present"]), len(info.point_names)
    score = np.array(value["score"], dtype=np.float64).reshape(rows, points)
    return InstanceKeypoints(
        info.point_names,
        np.array(value["xy"], dtype=np.float64).reshape(rows, points, 2),
        score,
        score.copy(),  # a case gives no raw score: raw_score equals score, as for a model with no score map
        np.array(value["instance_score"], dtype=np.float64),
        np.array(value["present"], dtype=bool),
        np.array(value["track_ids"], dtype=np.int64),
        np.array(value["z"], dtype=np.float64).reshape(rows, points) if "z" in value else None,
    )


def keypoints_mapping(value: Any, info: Any) -> dict[str, Any] | None:
    """The mapping form of a `keypoints` value, or None for an empty value."""
    if not value.present.any():
        return None
    # Each input has raw_score = score, so each node that treats raw_score as score keeps them equal (pipeline.outputs item 9).
    np.testing.assert_array_equal(value.raw_score, value.score)
    return {
        "point_names": list(value.point_names),
        "xy": value.xy.tolist(),
        **({} if value.z is None else {"z": value.z.tolist()}),
        "score": value.score.tolist(),
        "instance_score": value.instance_score.tolist(),
        "present": value.present.tolist(),
        "track_ids": value.track_ids.tolist(),
        "instance_source": info.instance_source,
        "geometry": info.geometry,
    }


def xy_keypoints(rows: list[Any], present: list[bool], info: Any, scores: list[Any] | None = None, **row_values: Any) -> Any:
    """A `keypoints` value from rows of [x, y] points. A row can be None or shorter than `P`."""
    from skellytracker.core.pipelines.values import InstanceKeypoints

    out = InstanceKeypoints.empty(info.point_names, info.max_instances)
    for i, row in enumerate(rows):
        if row is None or not present[i]:
            continue
        out.xy[i, : len(row)] = [point[:2] for point in row]
        out.score[i, : len(row)] = out.raw_score[i, : len(row)] = [1.0] * len(row) if scores is None else scores[i]
        out.present[i] = True
        out.instance_score[i] = row_values["instance_score"][i] if "instance_score" in row_values else 0.0
        out.track_ids[i] = row_values["track_ids"][i] if "track_ids" in row_values else -1
    return out


def boxes_value(rows: list[Any] | None, count: int, scores: list[float] | None = None) -> Any:
    """A `boxes` value from rows of [cx, cy, w, h, rotation] or None. None gives the empty value."""
    from skellytracker.core.pipelines.values import InstanceBoxes

    out = InstanceBoxes.empty(count)
    for i, row in enumerate(rows or []):
        if row is not None:
            out.boxes[i], out.present[i] = row, True
            out.instance_score[i] = 0.0 if scores is None else scores[i]
    return out


def boxes_rows(value: Any) -> list[Any]:
    return [row.tolist() if present else None for row, present in zip(value.boxes, value.present, strict=True)]


def first_of_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    from skellytracker.core.pipelines.params import NoParams

    given = case["input"]["values"]
    infos, values = [], []
    for item in given:
        info = None if item is None else keypoints_info(item["point_names"], len(item["present"]), item["instance_source"], item["geometry"])
        infos.append(info)
        values.append(None if item is None else keypoints_value(item, info))
    typed = next(info for info in infos if info is not None)  # each case has a `keypoints` value
    infos = [typed if info is None else info for info in infos]
    values = [typed.empty() if value is None else value for value in values]
    params = NoParams(**case["params"])
    outputs, _ = sibling(function, "output_info")("node", params, infos)
    plan = sibling(function, "prepare")("node", params, infos, outputs)
    value = function(params, values, None, node_frame(), plan)[0]["value"]
    if not value.present.any():
        return {"value": None}
    return {"value": keypoints_mapping(value, infos[next(i for i, item in enumerate(values) if item is value)])}


def assign_keypoints_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    from skellytracker.core.pipelines.params import AssignKeypointsParams

    inp = case["input"]
    infos, values = {}, {}
    for name in ("target", "source"):
        item = inp[name] or {}
        rows = len(item["present"]) if item else 1
        infos[name] = keypoints_info(inp[f"{name}_names"], rows, item.get("instance_source", name), item.get("geometry", "2d"))
        values[name] = keypoints_value(inp[name], infos[name])
    params, canonical = AssignKeypointsParams(**case["params"]), inp.get("canonical")
    outputs, _ = sibling(function, "output_info")("node", params, infos, canonical)
    if executor_stops(function, values):
        return {"keypoints": None}
    plan = sibling(function, "prepare")("node", params, infos, outputs, canonical)
    result = function(params, values, None, node_frame(), plan)[0]["keypoints"]
    return {"keypoints": keypoints_mapping(result, outputs["keypoints"])}


def merge_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    """The node `merge`: the layout, the canonical names, the schemas and the regions of a case are the facts that the load gives."""
    import dataclasses

    from skellytracker.core.pipelines.params import MERGE_PARTS, MergeParams
    from skellytracker.core.pipelines.values import Group, PortInfo

    inp = case["input"]
    given = [inp.get(name) for name in ("body", *MERGE_PARTS) if inp.get(name)]
    rows = len(given[0]["present"]) if given else 1
    schemas = inp.get("schemas", {})
    infos, values = {}, {}
    for name in ("body", *MERGE_PARTS):
        if f"{name}_names" not in inp:
            continue
        item = inp.get(name) or {}
        info = keypoints_info(inp[f"{name}_names"], rows, item.get("instance_source", "person"), item.get("geometry", (given[0] if given else {}).get("geometry", "2d")))
        if name in schemas:
            info = dataclasses.replace(info, groups=tuple(dataclasses.replace(group, landmark_schema=schemas[name]) for group in info.groups))
        infos[name], values[name] = info, keypoints_value(inp.get(name), info)
    names, groups = [], []
    for item in inp["layout"]:
        groups.append(Group(item["name"], len(names), len(item["points"]), None))
        names += [f"{item['name']}/{point}" for point in item["points"]]
    layout = PortInfo("keypoints", point_names=tuple(names), groups=tuple(groups))
    regions = {name: tuple(value) for name, value in inp.get("regions", {}).items()}
    params, canonical = MergeParams(**case["params"]), inp.get("canonical")
    outputs, _ = sibling(function, "output_info")("node", params, infos, canonical, layout, regions)
    if executor_stops(function, values):
        return {"keypoints": None}
    plan = sibling(function, "prepare")("node", params, infos, outputs, canonical)
    result = function(params, values, None, node_frame(), plan)[0]["keypoints"]
    return {"keypoints": keypoints_mapping(result, outputs["keypoints"])}


def flag_when_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    """The node `flag_when`: the rows of `value` in the form of node.gate."""
    from skellytracker.core.pipelines.params import FlagWhenParams
    from skellytracker.core.pipelines.values import InstanceBoxes, PortInfo

    inp = case["input"]
    params, kind, given = FlagWhenParams(**case["params"]), inp["value_type"], inp["value"]
    rows = len(given) if given else 1
    if kind == "keypoints":
        points = max((len(row["xy"]) for row in given or [] if row), default=1)
        info = keypoints_info(inp.get("point_names") or [f"g/p{column}" for column in range(points)], rows)
        value = xy_keypoints([row and row["xy"] for row in given or [None] * rows], [row is not None for row in given or [None] * rows], info,
                             [row and row["score"] for row in given or [None] * rows])
    else:
        info = PortInfo("boxes", max_instances=rows, instance_source="person")
        value = InstanceBoxes.empty(rows)
        for i, row in enumerate(given or []):
            if row is not None:
                value.boxes[i], value.instance_score[i], value.present[i] = [10, 10, 4, 4, 0], row["instance_score"], True
    outputs, _ = sibling(function, "output_info")("node", params, {"value": info})
    assert outputs == {"flag": PortInfo("flag")}
    plan = sibling(function, "prepare")("node", params, {"value": info}, outputs)
    return {"flag": function(params, {"value": value}, None, node_frame(), plan)[0]["flag"]}


def gate_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    from skellytracker.core.pipelines.params import GateParams
    from skellytracker.core.pipelines.values import InstanceBoxes, PortInfo

    instance = ("boxes", "keypoints")

    inp = case["input"]
    value, condition = inp["value"], inp["condition"]
    params = GateParams(**case["params"])
    points = max((len(row["xy"]) for row in (condition if isinstance(condition, list) else []) if row and "xy" in row), default=1)
    infos = {}
    for name, item, other in (("value", value, condition), ("condition", condition, value)):
        kind = inp[f"{name}_type"]
        rows = len(item) if isinstance(item, list) else len(other) if isinstance(other, list) else 1
        if kind == "keypoints":
            infos[name] = keypoints_info(inp.get("point_names") or [f"g/p{column}" for column in range(points)], rows)
        else:
            infos[name] = PortInfo(
                kind, max_instances=rows if kind in instance else None, instance_source="person" if kind in instance else None
            )
    outputs, _ = sibling(function, "output_info")("node", params, infos)
    rows = infos["condition"].max_instances or 0
    if inp["condition_type"] == "keypoints":
        given = condition or [None] * rows
        sent = xy_keypoints(
            [row and row["xy"] for row in given], [row is not None for row in given], infos["condition"],
            [row and row["score"] for row in given],
        )
    elif inp["condition_type"] == "boxes":
        sent = InstanceBoxes.empty(rows)
        for i, row in enumerate(condition or []):
            if row is not None:
                sent.boxes[i], sent.instance_score[i], sent.present[i] = 0.0, row["instance_score"], True
    else:
        sent = condition  # a flag
    values = {"value": boxes_value(value, infos["value"].max_instances), "condition": sent}
    if executor_stops(function, values):
        return {"value": None}
    plan = sibling(function, "prepare")("node", params, infos, outputs)
    result = function(params, values, None, node_frame(), plan)[0]["value"]
    if inp["condition_type"] in instance or result.present.any():
        return {"value": boxes_rows(result)}
    return {"value": None}


def boxes_from_points_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    from skellytracker.core.pipelines.params import BoxesFromPointsParams

    inp = case["input"]
    keypoints = inp["keypoints"]
    params = BoxesFromPointsParams(**case["params"])
    rows = 1 if keypoints is None else len(keypoints["present"])
    infos = {"keypoints": keypoints_info(inp["point_names"], rows)}
    floors = [name for name in ("previous_boxes", "reference_boxes") if name in inp]
    infos.update({name: boxes_info(rows) for name in floors})
    outputs, _ = sibling(function, "output_info")("node", params, infos)
    values = {
        "keypoints": infos["keypoints"].empty() if keypoints is None else xy_keypoints(
            keypoints["xy"], keypoints["present"], infos["keypoints"], keypoints["score"],
            **({"instance_score": keypoints["instance_score"]} if "instance_score" in keypoints else {}),
        ),
        **{name: boxes_value(inp[name], rows) for name in floors},
    }
    if executor_stops(function, values):
        return {"boxes": None}
    result = function(params, values, None, node_frame(), sibling(function, "prepare")("node", params, infos, outputs))[0]["boxes"]
    out = {"boxes": boxes_rows(result)}
    if "instance_score" in keypoints:
        out["instance_score"] = result.instance_score.tolist()
    return out


def hold_boxes_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    from skellytracker.core.pipelines.params import HoldBoxesParams

    inp = case["input"]
    previous, current, keypoints = inp["previous"], inp["current"], inp.get("previous_keypoints")
    params = HoldBoxesParams(**case["params"])
    rows = len(current or previous or [None])
    infos = {"previous": boxes_info(rows), "current": boxes_info(rows)}
    values = {
        "previous": boxes_value(previous, rows, inp.get("previous_instance_score")),
        "current": boxes_value(current, rows, inp.get("current_instance_score")),
    }
    if keypoints is not None:
        points = max(len(row) for row in keypoints["xy"])
        infos["previous_keypoints"] = keypoints_info([f"g/p{column}" for column in range(points)], rows)
        values["previous_keypoints"] = xy_keypoints(keypoints["xy"], keypoints["present"], infos["previous_keypoints"])
    sibling(function, "output_info")("node", params, infos)
    if executor_stops(function, values):
        return {"boxes": None}
    result = function(params, values, None, node_frame())[0]["boxes"]
    out = {"boxes": boxes_rows(result)}
    if "current_instance_score" in inp:
        out["instance_score"] = result.instance_score.tolist()
    return out


def smooth_boxes_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    from skellytracker.core.pipelines.params import SmoothBoxesParams

    inp = case["input"]
    params = SmoothBoxesParams(**case["params"])
    frames = inp["frames"]
    rows = max(len(frame) for frame in frames if frame is not None)
    stamps = inp.get("timestamps_ms") or [index * 1000.0 / 30.0 for index in range(len(frames))]
    sibling(function, "output_info")("node", params, {"boxes": boxes_info(rows)})
    state, output = None, []
    for index, frame in enumerate(frames):
        context = node_frame(index, stamps[index], inp["running_mode"])
        result, state = function(params, {"boxes": boxes_value(frame, rows)}, state, context)
        output.append(None if frame is None else boxes_rows(result["boxes"]))
    return {"boxes": output}


def smooth_keypoints_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    from skellytracker.core.pipelines.params import SmoothKeypointsParams

    inp = case["input"]
    params = SmoothKeypointsParams(**case["params"])
    frames, mode, with_rows = inp["frames"], inp["running_mode"], "present" in inp
    shaped = next(frame for frame in frames if frame is not None)
    info = keypoints_info([f"g/p{column}" for column in range(len(shaped[0]))], len(shaped))
    stamps = inp.get("timestamps_ms") or [index * 1000.0 / inp.get("fps", 30.0) for index in range(len(frames))]
    sibling(function, "output_info")("node", params, {"keypoints": info})
    state = None
    out: dict[str, list[Any]] = {"keypoints": [], "instance_score": [], "track_ids": []}
    for index, frame in enumerate(frames):
        if frame is None:
            value = info.empty()
        else:
            # A row of a case with no `present` is present when it has a valid point.
            valid = [any(not (math.isnan(x) or math.isnan(y)) for x, y in row) for row in frame]
            row_values = {key: inp[key][index] for key in ("instance_score", "track_ids")} if with_rows else {}
            value = xy_keypoints(frame, inp["present"][index] if with_rows else valid, info, **row_values)
        result, state = function(params, {"keypoints": value}, state, node_frame(index, stamps[index], mode))
        ran = not (frame is None and state is None)  # before its first input, the node does not run
        result = result["keypoints"]
        out["keypoints"].append(result.xy.tolist() if ran else None)
        out["instance_score"].append(result.instance_score.tolist() if ran else None)
        out["track_ids"].append(result.track_ids.tolist() if ran else None)
    return out if with_rows else {"keypoints": out["keypoints"]}


def associate_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    import dataclasses

    from skellytracker.core.pipelines.params import AssociateParams

    inp = case["input"]
    params = AssociateParams(**case["params"])
    frames, mode = inp["frames"], inp["running_mode"]
    shaped = next(frame for frame in frames if frame is not None)
    info = keypoints_info([f"hands/p{column}" for column in range(len(shaped["xy"][0]))], len(shaped["present"]), "hands")
    info = dataclasses.replace(info, sided=inp["sided"])
    stamps = inp.get("timestamps_ms") or [index * 1000.0 / inp.get("fps", 30.0) for index in range(len(frames))]
    sibling(function, "output_info")("node", params, {"keypoints": info})
    state = None
    out: dict[str, list[Any]] = {"track_ids": [], "side": []}
    for index, frame in enumerate(frames):
        if frame is None:
            value = info.empty()
        else:
            value = xy_keypoints(frame["xy"], frame["present"], info, frame["score"])
            value.side[:] = frame["side"]
        result, state = function(params, {"keypoints": value}, state, node_frame(index, None if mode == "image" else stamps[index], mode))
        result = result["keypoints"]
        out["track_ids"].append(None if frame is None else result.track_ids.tolist())  # the output of an empty input is empty
        out["side"].append(None if frame is None else result.side.tolist())
    return out


def redetect_trigger_runner(function: Any, case: dict[str, Any]) -> dict[str, Any]:
    from skellytracker.core.pipelines.params import RedetectTriggerParams

    inp = case["input"]
    params = RedetectTriggerParams(**case["params"])
    frames = inp["frames"]
    connected = any("previous_keypoints" in frame for frame in frames)
    given = [(frame.get("previous_keypoints") or [], frame["previous_boxes"] or []) for frame in frames]
    rows = max([1, *(max(len(keypoints), len(boxes)) for keypoints, boxes in given)])
    points = max([1, *(len(row) for keypoints, _ in given for row in keypoints if row is not None)])
    info = keypoints_info([f"g/p{column}" for column in range(points)], rows)
    infos = {"previous_boxes": boxes_info(rows), **({"previous_keypoints": info} if connected else {})}
    sibling(function, "output_info")("node", params, infos)
    state, triggered = None, []
    for frame, (keypoints, boxes) in zip(frames, given, strict=True):
        values = {"previous_boxes": boxes_value(boxes, rows)}
        if connected:
            values["previous_keypoints"] = xy_keypoints(
                keypoints, [row is not None for row in keypoints], info,
                [row and [point[2] for point in row] for row in keypoints],
            )
        context = node_frame(frame["frame_index"], frame["frame_index"] * 1000.0 / 30.0, inp["running_mode"])
        result, state = function(params, values, state, context)
        triggered.append(result["redetect"])
    return {"triggered": triggered}


# The package functions of each section of the vectors, each with the function that runs it on a case. A runner gives
# None for a case of another function.
RUNNERS: dict[str, tuple[tuple[str, str, Runner], ...]] = {
    "pre.resize.letterbox": (
        (f"{PRE}.resize_letterbox", "letterbox_geometry", letterbox_geometry_runner),
        (f"{PRE}.resize_letterbox", "inverse_points", letterbox_inverse_runner),
    ),
    "pre.resize.fit": (
        (f"{PRE}.resize_fit", "fit", new_fit_runner),
        (f"{PRE}.resize_fit", "inverse_points", fit_inverse_runner),
    ),
    "pre.resize.stretch": (
        (f"{PRE}.resize_stretch", "stretch_geometry", stretch_runner),
        (f"{PRE}.resize_stretch", "inverse_points", stretch_inverse_runner),
    ),
    "pre.resize.affine_crop": (
        (f"{PRE}.resize_affine_crop", "crop_geometry", crop_geometry_runner),
        (f"{PRE}.resize_affine_crop", "unproject", crop_unproject_runner),
        (f"{PRE}.resize_affine_crop", "affine_crop", affine_crop_runner),
    ),
    "pre.resize.interpolation": (
        (f"{PRE}.resize_interpolation", "within_resize_limit", resize_limit_runner),
    ),
    "pre.normalize": (
        (f"{PRE}.normalize", "normalize", normalize_runner),
    ),
    "post.keypoint.decode.simcc": (
        (f"{POST}.keypoint_decode_simcc", "decode_simcc", simcc_runner),
    ),
    "post.keypoint.score_map": (
        (f"{POST}.keypoint_score_map", "map_scores", score_map_runner),
    ),
    "post.object.selection.nms": (
        (f"{POST}.object_selection_nms", "decode_nms", nms_runner),
    ),
    "post.object.selection.top_k": (
        (f"{POST}.object_selection_top_k", "decode_top_k", top_k_runner),
    ),
    "post.unprojection": (
        (f"{POST}.unprojection", "unproject_points", unproject_points_runner),
        (f"{POST}.unprojection", "unproject_boxes", unproject_boxes_runner),
    ),
    "node.boxes_from_points": (
        (f"{NODES}.node_boxes_from_points", "run", boxes_from_points_runner),
    ),
    "node.hold_boxes": (
        (f"{NODES}.node_hold_boxes", "run", hold_boxes_runner),
    ),
    "node.gate": (
        (f"{NODES}.node_gate", "run", gate_runner),
    ),
    "node.first_of": (
        (f"{NODES}.node_first_of", "run", first_of_runner),
    ),
    "node.assign_keypoints": (
        (f"{NODES}.node_assign_keypoints", "run", assign_keypoints_runner),
    ),
    "node.associate": (
        (f"{NODES}.node_associate", "run", associate_runner),
    ),
    "node.merge": (
        (f"{NODES}.node_merge", "run", merge_runner),
    ),
    "node.flag_when": (
        (f"{NODES}.node_flag_when", "run", flag_when_runner),
    ),
    "node.smooth_keypoints": (
        (f"{NODES}.node_smooth_keypoints", "run", smooth_keypoints_runner),
    ),
    "node.smooth_boxes": (
        (f"{NODES}.node_smooth_boxes", "run", smooth_boxes_runner),
    ),
    "node.redetect_trigger": (
        (f"{NODES}.node_redetect_trigger", "run", redetect_trigger_runner),
    ),
}


# ---------------------------------------------------------------------------
# The functions that the suites call
# ---------------------------------------------------------------------------


def run_case(section: str, case: dict[str, Any]) -> dict[str, Any]:
    for module, name, runner in RUNNERS.get(section, ()):
        result = runner(package_function(module, name), case)
        if result is not None:
            return result
    raise NotImplementedError(f"no function of the package runs this case of {section}")


def failed_rules(sidecar: dict[str, Any], path: str | None) -> list[str]:
    from skellytracker.core.model_spec.landmark_schemas import (
        load_landmark_schema_registry,
    )
    from skellytracker.core.model_spec.rules import check_sidecar

    failures = check_sidecar(sidecar, relative_path=path, landmark_schemas=load_landmark_schema_registry())
    return [failure.rule for failure in failures]


def resolve_sidecar(path: Path, root: Path) -> dict[str, Any]:
    from skellytracker.core.model_spec import resolve_sidecar_composition

    return resolve_sidecar_composition(path, root)


def load_sidecar(path: Path, root: Path) -> None:
    from skellytracker.core import model_spec

    model_spec.load_sidecar(path, root)


def landmark_schema_folder() -> Path:
    return PACKAGE / "core" / "model_zoo" / "landmark_schemas"


def pipeline_config_schema() -> dict[str, Any]:
    from skellytracker.core.pipelines.config import PipelineConfig

    return PipelineConfig.model_json_schema()


def pipeline_schema_file() -> Path:
    return PACKAGE / "core" / "pipelines" / "pipeline.schema.json"


def pipeline_versions() -> list[str]:
    from skellytracker.core.pipelines.loading import IMPLEMENTED_VERSIONS

    return list(IMPLEMENTED_VERSIONS)
