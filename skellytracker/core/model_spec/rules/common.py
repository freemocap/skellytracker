"""The rules of the blocks that each sidecar has: identity, sizes, artifacts, batching, outputs and license."""
from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

from skellytracker.core.model_spec.model import ArtifactSpec, OutputSpec
from skellytracker.core.model_spec.rules.keypoint import check_score_map
from skellytracker.core.model_spec.rules.values import (
    BATCH_CONVERSION_PROFILES,
    BODY_REGIONS,
    DETECTION_SEMANTICS,
    KEYPOINT_SEMANTICS,
    NULL_VALUE,
    OUTPUT_DTYPES,
    PLACEHOLDER_SHA256,
    PRECISIONS,
    ROLES,
    TOKENS,
    as_dict,
    as_list,
    as_shape,
    as_texts,
    is_hash,
    is_int,
    is_one_of,
    is_positive_int,
    is_text,
)
from skellytracker.core.model_spec.rules.view import SidecarView, field_names
from skellytracker.core.model_spec.spdx import has_license_ref, is_spdx_expression

_KEYPOINT_SET = re.compile(r"[a-z]+([1-9][0-9]*)")
_KEYPOINT_BRANCH = ("detectors", "keypoint_detectors")


def check_nulls(view: SidecarView, node: Any, path: tuple[Any, ...]) -> None:
    """No field has the value null. Only an item of `object.classes` can be null: a gap."""
    if node is None and path[:2] != ("object", "classes"):
        view.fail(NULL_VALUE, f"{'.'.join(map(str, path))} is null; a sidecar omits a field that has no value")
    elif isinstance(node, dict):
        for key, value in node.items():
            check_nulls(view, value, (*path, key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            check_nulls(view, value, (*path, index))


def check_identity(view: SidecarView) -> None:
    s, rule = view.sidecar, "V-common.identity-"
    model_id = s.get("model_id")
    if not is_text(model_id):
        view.fail(rule + "1", "model_id must be a non-empty string")
    elif view.relative_path is not None and PurePosixPath(view.relative_path).name != f"{model_id}.yaml":
        view.fail(rule + "1", f"model_id {model_id!r} does not match the file name of {view.relative_path}")
    role = as_texts(s.get("role"))
    if not (role and set(role) <= set(ROLES) and len(set(role)) == len(role)):
        view.fail(rule + "2", f"role must be a non-empty subset of {list(ROLES)}")
    if not is_text(s.get("display_name")):
        view.fail(rule + "3", "display_name must be a non-empty string")
    if not is_text(view.input.get("name")):
        view.fail(rule + "3", "the sidecar must have input, with name")
    outputs = s.get("outputs")
    if not (isinstance(outputs, list) and outputs and all(is_text(as_dict(o).get("name")) for o in outputs)):
        view.fail(rule + "3", "outputs must be a non-empty array, and each entry must have name")
    source = s.get("source")
    if not (isinstance(source, dict) and set(source) == {"name", "version"}):
        view.fail(rule + "4", "source must be a mapping with exactly the keys name and version")
    if isinstance(source, dict):
        if not (is_text(source.get("name")) and is_text(source.get("version"))):
            view.fail(rule + "5", "source.name and source.version must be non-empty strings; write a version such as \"1.0\" in quotes")
        if isinstance(source.get("name"), str) and not TOKENS.fullmatch(source["name"]):
            view.fail(rule + "6", f"source.name {source['name']!r} must match ^[a-z0-9]+(-[a-z0-9]+)*$")


def check_keypoint_folder(view: SidecarView) -> None:
    """V-common.identity-7 and -8: the folder of a sidecar under `detectors/keypoint_detectors/`."""
    model_id = view.sidecar.get("model_id")
    if view.relative_path is None or not isinstance(model_id, str):
        return
    parts = PurePosixPath(view.relative_path).parts
    if parts[:2] != _KEYPOINT_BRANCH:
        return
    if len(parts) != 5:
        view.fail("V-common.identity-7", f"{view.relative_path} is not in detectors/keypoint_detectors/{{family}}/{{group}}/")
        return
    family, group = parts[2], parts[3]
    stem = f"{family}-{group}"
    variant = model_id[len(stem) + 1:] if model_id.startswith(stem + "-") else None
    if not (TOKENS.fullmatch(family) and (model_id == stem or (variant and TOKENS.fullmatch(variant)))):
        view.fail("V-common.identity-7", f"model_id {model_id!r} must be {stem!r} or {stem + '-{variant}'!r}")
    keypoint_set = _KEYPOINT_SET.fullmatch(group)
    if group in BODY_REGIONS:
        return
    if keypoint_set is None:
        view.fail("V-common.identity-8", f"the group folder {group!r} must be one of {list(BODY_REGIONS)} or match ^[a-z]+[1-9][0-9]*$")
    elif view.point_names is not None and int(keypoint_set.group(1)) != len(view.point_names):
        view.fail("V-common.identity-8", f"the group folder {group!r} gives {keypoint_set.group(1)} keypoints, but keypoint.point_names has {len(view.point_names)}")


def check_sizes(view: SidecarView) -> None:
    rule = "V-common.sizes_and_artifacts-"
    sizes = view.sidecar.get("sizes")
    if not (isinstance(sizes, dict) and sizes):
        view.fail(rule + "1", "sizes must be present, with one size or more")
    for name, entry in as_dict(sizes).items():
        where = f"sizes.{name}"
        if not isinstance(entry, dict):
            view.fail(rule + "3", f"{where} must be a mapping")
            continue
        view.only(entry, {"input", "onnx", "score_map"}, where, rule + "3")
        check_score_map(view, where, entry)
        size_input = as_dict(entry.get("input"))
        view.only(size_input, {"shape", "resize"}, f"{where}.input", rule + "3")
        shape = as_shape(size_input.get("shape"))
        if not (shape and len(shape) == 4 and shape[0] == -1 and -1 not in shape[1:]):
            view.fail(rule + "2", f"{where}.input.shape must be [-1, channels, height, width], with -1 only as the batch axis")
            shape = None
        if "resize" in size_input:
            size_resize = size_input["resize"]
            if not isinstance(size_resize, dict):
                view.fail(rule + "3", f"{where}.input.resize must be a mapping")
                size_resize = {}
            view.only(size_resize, {"target_size"}, f"{where}.input.resize", rule + "3")
            if "target_size" in size_resize:
                target = size_resize["target_size"]
                if not (isinstance(target, list) and len(target) == 2 and all(is_positive_int(v) for v in target)):
                    view.fail("V-common.input-1", f"{where}.input.resize.target_size must be [height, width]")
                elif shape and shape[2:4] != target:
                    view.fail(rule + "4", f"{where}: input.shape[2:4] {shape[2:4]} is not target_size {target}")
        _check_onnx(view, where, as_dict(entry.get("onnx")))


def _check_onnx(view: SidecarView, where: str, onnx: dict[Any, Any]) -> None:
    rule = "V-common.sizes_and_artifacts-"
    view.only(onnx, {"precision_artifacts", "output_shapes"}, f"{where}.onnx", rule + "3")
    artifacts = onnx.get("precision_artifacts")
    if not (isinstance(artifacts, dict) and artifacts):
        view.fail(rule + "5", f"{where}.onnx.precision_artifacts must list one precision or more")
    for precision, artifact in as_dict(artifacts).items():
        at = f"{where}.onnx.precision_artifacts.{precision}"
        if precision not in PRECISIONS:
            view.fail(rule + "6", f"{at}: the precision keys are {list(PRECISIONS)}")
        if not isinstance(artifact, dict):
            view.fail(rule + "7", f"{at} must be a mapping with filename")
            continue
        view.only(artifact, field_names(ArtifactSpec), at)
        filename = artifact.get("filename")
        parts = PurePosixPath(filename.replace("\\", "/")).parts if is_text(filename) else ("..",)
        if ".." in parts or len(parts) != 1 or ":" in parts[0]:
            view.fail(rule + "7", f"{at}.filename must be a file name in the folder of the sidecar")
        if "url" in artifact and not (is_text(artifact["url"]) and is_hash(artifact.get("url_sha256"))):
            view.fail(rule + "7", f"{at}: url must be a string, with url_sha256 in lowercase hex (64 characters)")
        if not is_hash(artifact.get("sha256")):
            view.fail(rule + "9", f"{at}.sha256 must be a string of 64 lowercase hexadecimal characters, in quotes")
        elif artifact["sha256"] == PLACEHOLDER_SHA256 and not view.in_examples:
            view.fail(rule + "11", f"{at}.sha256 is the placeholder; it is valid only under model-sidecars/examples/")
    _check_output_shapes(view, where, onnx)


def _check_output_shapes(view: SidecarView, where: str, onnx: dict[Any, Any]) -> None:
    rule, at = "V-common.sizes_and_artifacts-8", f"{where}.onnx.output_shapes"
    shapes, outputs = onnx.get("output_shapes"), view.sidecar.get("outputs")
    if not isinstance(shapes, list):
        view.fail(rule, f"{at} must be an array with one shape for each output")
        return
    if not isinstance(outputs, list):
        return
    if len(shapes) != len(outputs):
        view.fail(rule, f"{at} has {len(shapes)} entries for {len(outputs)} outputs")
        return
    # A batch that is not valid fails V-common.sizes_and_artifacts-12, not this rule.
    dim0 = -1 if view.batch == "dynamic" else view.batch if is_int(view.batch) and view.batch in (1, 3) else None
    for index, (entry, output) in enumerate(zip(shapes, outputs, strict=True)):
        shape = as_shape(entry)
        if shape is None:
            view.fail(rule, f"{at}[{index}] must be an array of dims; a dim is -1 or a positive int")
            continue
        if dim0 is not None and shape[0] != dim0:
            view.fail(rule, f"{at}[{index}]: dim 0 is {shape[0]}, but batching.batch gives {dim0}")
        family = as_shape(as_dict(output).get("shape"))
        if family is None:
            continue
        if len(shape) != len(family):
            view.fail(rule, f"{at}[{index}] has {len(shape)} dims, but outputs[{index}].shape has {len(family)}")
        elif any(f != -1 and d not in (f, -1) for f, d in zip(family, shape, strict=True)):
            view.fail(rule, f"{at}[{index}] {shape} does not agree with outputs[{index}].shape {family}")


def check_batching(view: SidecarView) -> None:
    batching = view.sidecar.get("batching")
    if not isinstance(batching, dict):
        view.fail("V-common.sizes_and_artifacts-12", "batching.batch must be present")
        return
    view.only(batching, {"batch", "batch_conversion"}, "batching")
    batch = batching.get("batch")
    is_three = is_int(batch) and batch == 3
    if not (is_three or (is_int(batch) and batch == 1) or is_one_of(batch, ("dynamic",))):
        view.fail("V-common.sizes_and_artifacts-12", f"batching.batch {batch!r} must be the int 3, the int 1 or the string dynamic")
    elif is_three and "batch_conversion" not in batching:
        view.fail("V-common.sizes_and_artifacts-12", "batching.batch 3 is valid only with batching.batch_conversion")
    if "batch_conversion" not in batching:
        return
    conversion = batching["batch_conversion"]
    if not (isinstance(conversion, dict) and set(conversion) == {"profile_id"}):
        view.fail("V-common.batch_conversion-1", "batching.batch_conversion must have profile_id and no other key")
    if isinstance(conversion, dict) and "profile_id" in conversion and not is_one_of(conversion["profile_id"], BATCH_CONVERSION_PROFILES):
        view.fail("V-common.batch_conversion-2", f"profile_id {conversion['profile_id']!r} is not one of {list(BATCH_CONVERSION_PROFILES)}")
    if not is_three:
        view.fail("V-common.batch_conversion-3", "batching.batch_conversion is valid only with batching.batch 3")


def dtype_problem(view: SidecarView, dtype: Any, allowed: tuple[str, ...]) -> str | None:
    if not (isinstance(dtype, dict) and dtype):
        return "dtype must be a map of precision to element type"
    if not set(dtype) <= set(PRECISIONS):
        return f"the keys of dtype must be precision keys {list(PRECISIONS)}"
    if missing := sorted(view.declared_precisions & set(PRECISIONS) - set(dtype)):
        return f"dtype does not cover the precisions {missing} that precision_artifacts declares"
    if not all(is_one_of(value, allowed) for value in dtype.values()):
        return f"each value of dtype must be one of {list(allowed)}"
    return None


def check_outputs(view: SidecarView) -> None:
    rule = "V-common.outputs-"
    names = [output.get("name") for output in view.outputs if is_text(output.get("name"))]
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        view.fail(rule + "1", f"the output names {repeated} are not unique")
    for index, output in enumerate(view.outputs):
        where = f"outputs[{index}]"
        view.only(output, field_names(OutputSpec), where)
        if problem := dtype_problem(view, output.get("dtype"), OUTPUT_DTYPES):
            view.fail(rule + "2", f"{where}: {problem}")
        semantic = output.get("semantic")
        if not is_one_of(semantic, DETECTION_SEMANTICS + KEYPOINT_SEMANTICS):
            view.fail(rule + "3", f"{where}.semantic must be one of {list(DETECTION_SEMANTICS + KEYPOINT_SEMANTICS)}")
        elif semantic in DETECTION_SEMANTICS and "object_detector" not in view.roles:
            view.fail(rule + "3", f"{where}.semantic {semantic} needs the role object_detector")
        elif semantic in KEYPOINT_SEMANTICS and "keypoint_detector" not in view.roles:
            view.fail(rule + "3", f"{where}.semantic {semantic} needs the role keypoint_detector")


def check_license(view: SidecarView) -> None:
    rule, block = "V-common.license-", view.sidecar.get("license")
    if not isinstance(block, dict):
        view.fail(rule + "1", "the sidecar must have the license mapping")
        return
    data = block.get("training_data")
    unknown = is_one_of(data, ("unknown",))
    allowed = {"model", "training_data"} | ({"training_data_unknown_reason"} if unknown else set())
    if not {"model", "training_data"} <= set(block) or set(block) - allowed:
        view.fail(rule + "1", "license must have model and training_data, and training_data_unknown_reason only when training_data is unknown")
    if "model" in block:
        _check_license_object(view, block["model"], "license.model")
        if as_dict(block["model"]).get("id") == "unknown":
            view.fail(rule + "5", "license.model.id must not be unknown")
    if "training_data" not in block:
        return
    if unknown:
        if not is_text(block.get("training_data_unknown_reason")):
            view.fail(rule + "6", "training_data: unknown needs training_data_unknown_reason")
    elif not (isinstance(data, list) and data):
        view.fail(rule + "6", "license.training_data must be unknown or a non-empty array")
    for index, entry in enumerate(as_list(data)):
        where = f"license.training_data[{index}]"
        good = (
            isinstance(entry, dict)
            and is_text(entry.get("name"))
            and is_one_of(entry.get("use"), ("pretraining", "training"))
            and "license" in entry
            and not set(entry) - {"name", "url", "use", "license"}
        )
        if not good:
            view.fail(rule + "7", f"{where} must have name, use (pretraining or training) and license; its only other key can be url")
        if "license" in as_dict(entry):
            _check_license_object(view, entry["license"], f"{where}.license")


def _check_license_object(view: SidecarView, value: Any, where: str) -> None:
    rule = "V-common.license-"
    if not (isinstance(value, dict) and is_text(value.get("id")) and not set(value) - {"id", "url", "unknown_reason"}):
        view.fail(rule + "2", f"{where} must have a non-empty string id, and only the keys id, url and unknown_reason")
    if not (isinstance(value, dict) and is_text(value.get("id"))):
        return
    if value["id"] == "unknown":
        if not is_text(value.get("unknown_reason")):
            view.fail(rule + "4", f"{where}: id unknown needs unknown_reason")
        return
    if "unknown_reason" in value:
        view.fail(rule + "4", f"{where}: unknown_reason is valid only with id: unknown")
    if not is_spdx_expression(value["id"]):
        view.fail(rule + "3", f"{where}.id {value['id']!r} is not a valid SPDX license expression")
    elif has_license_ref(value["id"]) and not is_text(value.get("url")):
        view.fail(rule + "3", f"{where}: a LicenseRef- id needs url")