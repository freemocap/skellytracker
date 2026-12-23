"""The state of one check of a resolved sidecar."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from skellytracker.core.model_spec.derived_points import expand_derived_points
from skellytracker.core.model_spec.errors import Failure
from skellytracker.core.model_spec.landmark_schemas import LandmarkSchema
from skellytracker.core.model_spec.rules.values import (
    PRIMARY_SEMANTICS,
    as_dict,
    as_list,
    as_texts,
    is_one_of,
)

_COMPOSITION_5 = "V-format.composition-5"


def field_names(model: type[BaseModel]) -> set[str]:
    """Return the keys that the spec defines for a block: the fields of its model."""
    return set(model.model_fields)


def _derived_names(derived: Any) -> set[str]:
    """Return the names of the derived points. A map that is not valid gives none: V-post.keypoint.schema-6 refuses it."""
    try:
        return set(expand_derived_points(derived)) if isinstance(derived, dict) else set()
    except ValueError:
        return set()


class SidecarView:
    """One resolved sidecar, its parts, and the failures that the checks add. A check changes only `failures`."""

    def __init__(
        self,
        sidecar: dict[Any, Any],
        relative_path: str | None,
        landmark_schemas: Mapping[str, LandmarkSchema] | None,
        in_examples: bool,
    ) -> None:
        self.sidecar = sidecar
        self.relative_path = relative_path
        self.landmark_schemas = landmark_schemas
        self.in_examples = in_examples
        self.failures: list[Failure] = []

        self.roles = as_texts(sidecar.get("role")) or []
        self.input = as_dict(sidecar.get("input"))
        self.resize = as_dict(self.input.get("resize"))
        # An absent `input.resize` has the effect of `method: none`.
        self.method = self.resize.get("method") if "resize" in self.input else "none"
        self.sizes = {name: entry for name, entry in as_dict(sidecar.get("sizes")).items() if isinstance(entry, dict)}
        self.outputs = [output for output in as_list(sidecar.get("outputs")) if isinstance(output, dict)]
        self.batch = as_dict(sidecar.get("batching")).get("batch")
        self.object = as_dict(sidecar.get("object"))
        self.object_decode = as_dict(self.object.get("decode"))
        self.keypoint = as_dict(sidecar.get("keypoint"))
        self.keypoint_decode = as_dict(self.keypoint.get("decode"))
        self.point_names = as_texts(self.keypoint.get("point_names"))
        self.primaries = self.with_semantic(*PRIMARY_SEMANTICS)
        self.primary = self.primaries[0] if len(self.primaries) == 1 else None
        self.derived_names = _derived_names(self.keypoint.get("derived_points"))
        self.declared_precisions = {
            precision
            for entry in self.sizes.values()
            for precision in as_dict(as_dict(entry.get("onnx")).get("precision_artifacts"))
        }

    def fail(self, rule: str, message: str) -> None:
        self.failures.append(Failure(rule, message))

    def only(self, mapping: dict[Any, Any], allowed: set[str], where: str, rule: str = _COMPOSITION_5) -> None:
        for key in mapping:
            if key not in allowed:
                self.fail(rule, f"{where}: the spec does not define the key {key!r}")

    def with_semantic(self, *semantics: str) -> list[dict[Any, Any]]:
        return [output for output in self.outputs if is_one_of(output.get("semantic"), semantics)]
