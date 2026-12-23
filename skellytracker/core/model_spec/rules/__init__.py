"""The validation rules of the sidecar spec, checked on a resolved sidecar.

`check_sidecar` takes the tree that `resolve_sidecar_composition` returns and gives one `Failure`
for each failed check, with the rule ID `V-<section-id>-<n>` of the spec. It reads each field in its
one place of the current spec text. A rule that reads a block checks only a block that is present,
so the function can also check a part of a sidecar, as the data-only cases of the vector files do.
The rule that makes a block required fails when the block is absent.

These rules are not here:

- `V-format.composition-1` to `-4` and `-6`: `resolution.py` checks them on the files.
- `V-common.sizes_and_artifacts-10`: the catalog checks the bytes of an ONNX file.
- `V-post.keypoint.landmark_schema-1` to `-4` and `V-post.keypoint.canonical_mapping-1`:
  `landmark_schemas.py` checks them on the schema files.
- `V-common.outputs-4`: a size entry cannot hold an output (`V-common.sizes_and_artifacts-3`), and
  `V-common.sizes_and_artifacts-8` gives each size one shape for each output.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from skellytracker.core.model_spec.errors import Failure
from skellytracker.core.model_spec.landmark_schemas import LandmarkSchema
from skellytracker.core.model_spec.model import SidecarModel
from skellytracker.core.model_spec.rules.common import (
    check_batching,
    check_identity,
    check_keypoint_folder,
    check_license,
    check_nulls,
    check_outputs,
    check_sizes,
)
from skellytracker.core.model_spec.rules.keypoint import (
    check_keypoint_outputs,
    check_keypoint_schema,
)
from skellytracker.core.model_spec.rules.object_detector import (
    check_object_decode,
    check_object_outputs,
    check_selection,
)
from skellytracker.core.model_spec.rules.overlay import check_overlay
from skellytracker.core.model_spec.rules.preprocess import (
    check_input,
    check_normalization,
    check_resize,
)
from skellytracker.core.model_spec.rules.view import SidecarView, field_names
from skellytracker.core.model_spec.versioning import check_schema_version


def check_sidecar(
    sidecar: dict[Any, Any],
    *,
    relative_path: str | None = None,
    landmark_schemas: Mapping[str, LandmarkSchema] | None = None,
    in_examples: bool = False,
) -> list[Failure]:
    """Return the failed rules of a resolved sidecar. An empty list means that the sidecar is valid.

    Implements: format.composition
    Implements: format.file_layout
    Implements: common.identity
    Implements: common.sizes_and_artifacts
    Implements: common.batching
    Implements: common.batch_conversion
    Implements: common.input
    Implements: common.outputs
    Implements: common.license
    Implements: pre.resize.letterbox
    Implements: pre.resize.stretch
    Implements: pre.resize.fit
    Implements: pre.resize.none
    Implements: pre.resize.affine_crop
    Implements: pre.resize.interpolation
    Implements: pre.normalize
    Implements: post.object.outputs
    Implements: post.object.decode
    Implements: post.object.selection.none
    Implements: post.object.selection.top_k
    Implements: post.object.selection.nms
    Implements: post.keypoint.schema
    Implements: post.keypoint.decode.simcc
    Implements: post.keypoint.score_map
    Implements: post.keypoint.decode.coordinate
    Implements: post.keypoint.bottom_up
    Implements: post.keypoint.overlay
    Implements: post.unprojection

    `relative_path` is the path of the sidecar under its sidecar root, with `/`. With it, the
    function checks V-common.identity-1, -7 and -8. `landmark_schemas` is the registry. With it, the
    function checks V-post.keypoint.schema-10 and the group names of V-post.keypoint.score_map-4.
    `in_examples` is True for a file under
    `model-sidecars/examples/`, where the placeholder `sha256` is valid.
    """
    view = SidecarView(sidecar, relative_path, landmark_schemas, in_examples)
    check_nulls(view, view.sidecar, ())
    view.only(view.sidecar, field_names(SidecarModel), "the sidecar")
    if failure := check_schema_version(view.sidecar.get("schema_version")):
        view.failures.append(failure)
    check_identity(view)
    check_keypoint_folder(view)
    check_sizes(view)
    check_batching(view)
    check_input(view)
    check_resize(view)
    check_normalization(view)
    check_outputs(view)
    check_license(view)
    if "object_detector" in view.roles or "object" in view.sidecar:
        check_object_outputs(view)
        check_object_decode(view)
        check_selection(view)
    if "keypoint_detector" in view.roles or "keypoint" in view.sidecar:
        check_keypoint_schema(view)
        check_keypoint_outputs(view)
        check_overlay(view)
    return view.failures
