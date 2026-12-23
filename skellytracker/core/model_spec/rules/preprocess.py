"""The rules of the block `input`: the input tensor, the resize and the normalization."""
from __future__ import annotations

from skellytracker.core.model_spec.model import CropPolicySpec, InputSpec, ResizeSpec
from skellytracker.core.model_spec.rules.common import dtype_problem
from skellytracker.core.model_spec.rules.values import (
    COMPUTE_DTYPES,
    INPUT_DTYPES,
    INTERPOLATIONS,
    NORMALIZATION_MODES,
    PRECISIONS,
    RESIZE_METHODS,
    TOP_DOWN_TYPES,
    as_dict,
    as_pad_values,
    is_number,
    is_one_of,
)
from skellytracker.core.model_spec.rules.view import SidecarView, field_names


def check_input(view: SidecarView) -> None:
    if not isinstance(view.sidecar.get("input"), dict):
        return
    rule, inp = "V-common.input-", view.input
    view.only(inp, field_names(InputSpec), "input")
    if problem := dtype_problem(view, inp.get("dtype"), INPUT_DTYPES):
        view.fail(rule + "2", f"input: {problem}")
    if "color_format" in inp and not is_one_of(inp["color_format"], ("rgb", "bgr")):
        view.fail(rule + "5", "input.color_format must be rgb or bgr")
    if "resize" not in inp:
        return
    if not isinstance(inp["resize"], dict):
        view.fail(rule + "3", "input.resize must be a mapping with method")
        return
    resize = view.resize
    view.only(resize, field_names(ResizeSpec), "input.resize")
    if not is_one_of(resize.get("method"), RESIZE_METHODS):
        view.fail(rule + "3", f"input.resize.method must be one of {list(RESIZE_METHODS)}")
    if "interpolation" in resize and not is_one_of(resize["interpolation"], INTERPOLATIONS):
        view.fail(rule + "3", f"input.resize.interpolation must be one of {list(INTERPOLATIONS)}")
    for where, holder in (("input.resize", resize), ("input.resize.crop_policy", as_dict(resize.get("crop_policy")))):
        if "pad_value" in holder and as_pad_values(holder["pad_value"]) is None:
            view.fail(rule + "4", f"{where}.pad_value must be a number or an array of 3 numbers")


def check_resize(view: SidecarView) -> None:
    resize, method = view.resize, view.method
    has_target = {name: "target_size" in as_dict(as_dict(entry.get("input")).get("resize")) for name, entry in view.sizes.items()}
    without = sorted(str(name) for name, found in has_target.items() if not found)
    present = lambda *keys: [key for key in keys if key in resize]

    def target_and_keys(rule: str, *forbidden: str) -> None:
        if without:
            view.fail(rule, f"the sizes {without} must declare input.resize.target_size")
        if found := present(*forbidden):
            view.fail(rule, f"a {method} resize must not declare {found}")

    if method == "letterbox":
        rule = "V-pre.resize.letterbox-1"
        if not is_one_of(resize.get("pad_position"), ("top_left", "center")):
            view.fail(rule, "a letterbox resize must declare pad_position: top_left or center")
        if not is_one_of(resize.get("rounding"), ("half_even", "half_up")):
            view.fail(rule, "a letterbox resize must declare rounding: half_even or half_up")
        target_and_keys(rule, "crop_policy")
    elif method == "stretch":
        target_and_keys("V-pre.resize.stretch-1", "pad_value", "pad_position", "rounding", "crop_policy")
    elif method == "fit":
        if "pad_value" not in resize:
            view.fail("V-pre.resize.fit-1", "a fit resize must declare pad_value")
        target_and_keys("V-pre.resize.fit-1", "pad_position", "rounding", "crop_policy")
    elif method == "affine_crop":
        target_and_keys("V-pre.resize.affine_crop-3", "pad_value", "pad_position", "rounding")
    elif method == "none":
        rule = "V-pre.resize.none-1"
        if with_target := sorted(str(name) for name, found in has_target.items() if found):
            view.fail(rule, f"the sizes {with_target} must omit input.resize.target_size")
        if found := present("pad_value", "pad_position", "rounding", "crop_policy", "compute_dtype"):
            view.fail(rule, f"a none resize must not declare {found}")

    if method in ("fit", "affine_crop") and resize.get("interpolation") == "area":
        view.fail("V-pre.resize.interpolation-3", f"a {method} resize must not declare interpolation: area, because cv2.warpAffine runs it as linear")
    policy = as_dict(resize.get("crop_policy"))
    if "crop_policy" in resize:
        rule = "V-pre.resize.affine_crop-1"
        view.only(policy, field_names(CropPolicySpec), "input.resize.crop_policy")
        if not isinstance(resize["crop_policy"], dict):
            view.fail(rule, "input.resize.crop_policy must be a mapping")
        if "expand_ratio" in policy and not (is_number(policy["expand_ratio"]) and policy["expand_ratio"] > 0):
            view.fail(rule, "crop_policy.expand_ratio must be a positive float")
        if "maintain_aspect_ratio" in policy and not isinstance(policy["maintain_aspect_ratio"], bool):
            view.fail(rule, "crop_policy.maintain_aspect_ratio must be a boolean")
    if is_one_of(view.keypoint.get("estimator_type"), TOP_DOWN_TYPES) and method != "affine_crop":
        view.fail("V-pre.resize.affine_crop-2", "a top-down keypoint detector must declare input.resize.method: affine_crop")

    if "compute_dtype" in resize and not is_one_of(resize["compute_dtype"], COMPUTE_DTYPES):
        view.fail("V-pre.resize.interpolation-1", f"input.resize.compute_dtype must be one of {list(COMPUTE_DTYPES)}")
    if resize.get("compute_dtype", "uint8") == "uint8":
        for where, holder in (("input.resize", resize), ("input.resize.crop_policy", policy)):
            values = as_pad_values(holder.get("pad_value")) or []
            if not all(float(value).is_integer() and 0 <= value <= 255 for value in values):
                view.fail("V-pre.resize.interpolation-2", f"{where}.pad_value {holder['pad_value']!r}: with an 8-bit resize, each pad value must be an integer from 0 to 255")


def check_normalization(view: SidecarView) -> None:
    if not isinstance(view.sidecar.get("input"), dict):
        return
    rule, inp = "V-pre.normalize-", view.input
    normalization = inp.get("normalization")
    if "normalization" not in inp:
        view.fail(rule + "1", "input.normalization must be present; it has no default")
    elif isinstance(normalization, dict):
        if normalization.get("mode") != "custom" or set(normalization) - {"mode", "scale", "mean", "std"}:
            view.fail(rule + "1", "a custom normalization must have mode: custom and only the keys mode, scale, mean and std")
        for key in ("mean", "std"):
            value = normalization.get(key)
            if key in normalization and not (isinstance(value, list) and as_pad_values(value) is not None):
                view.fail(rule + "1", f"input.normalization.{key} must have 3 numbers")
            elif key == "std" and key in normalization and min(value) <= 0:
                view.fail(rule + "1", "each number of input.normalization.std must be above 0")
        if "scale" in normalization and not (is_number(normalization["scale"]) and normalization["scale"] > 0):
            view.fail(rule + "1", "input.normalization.scale must be positive")
    elif not is_one_of(normalization, NORMALIZATION_MODES):
        view.fail(rule + "1", f"input.normalization must be one of {list(NORMALIZATION_MODES)} or a custom object")
    if "color_format" not in inp:
        view.fail(rule + "1", "input.color_format must be present; it has no default")

    overrides = inp.get("normalization_by_precision")
    if "normalization_by_precision" in inp and not (
        isinstance(overrides, dict)
        and set(overrides) <= set(PRECISIONS)
        and all(is_one_of(value, NORMALIZATION_MODES) for value in overrides.values())
    ):
        view.fail(rule + "2", f"normalization_by_precision must map precision keys to one of {list(NORMALIZATION_MODES)}")
    for precision, dtype in as_dict(inp.get("dtype")).items():
        if dtype != "uint8":
            continue
        if as_dict(overrides).get(precision, normalization) != "none":
            view.fail(rule + "3", f"input.dtype.{precision} is uint8, so the normalization of {precision} must be none")
        elif view.resize.get("compute_dtype", "uint8") != "uint8":
            view.fail(rule + "3", f"input.dtype.{precision} is uint8, so input.resize.compute_dtype must be absent or uint8")