"""What the resolver and the executor need to know of each node type.

`NODE_KINDS` has one `NodeKind` for each node type. The module of a node type has its functions
(`output_info`, `prepare`, `run`), and a subclass of `NodeKind` adds what differs. The resolver and the
executor ask the kind, and they do not test the name of a type.
"""
from __future__ import annotations

from types import ModuleType
from typing import Any

from skellytracker.core.model_spec.landmark_schemas import (
    LandmarkSchema,
    has_bad_point_character,
)
from skellytracker.core.model_spec.model import KeypointSpec
from skellytracker.core.pipelines._runtime import (
    mediapipe_tasks,
    node_assign_keypoints,
    node_associate,
    node_boxes_from_points,
    node_first_of,
    node_flag_when,
    node_gate,
    node_hold_boxes,
    node_merge,
    node_redetect_trigger,
    node_smooth_boxes,
    node_smooth_keypoints,
)
from skellytracker.core.pipelines._runtime.context import FrameContext
from skellytracker.core.pipelines.values import Group, PortInfo

RUNNING_MODES = ("image", "video", "live")
Registry = dict[str, LandmarkSchema]
Facts = tuple[dict[str, PortInfo], list[dict[str, Any]]]
"""The facts of the output ports of a node, and its load warnings."""


def keypoint_port_info(node_id: str, keypoint: KeypointSpec, schema: LandmarkSchema, boxes: PortInfo) -> PortInfo:
    """Return the facts of the port `keypoints` of a top-down keypoint model (pipeline.graph, Behaviour items 7 and 8).

    A schema with one group gives the group the id of the node. The rows and the instance source
    come from the `boxes` input. An edge with a derived point name is not in `edges`.
    """
    from skellytracker.core.detectors.generic.overlay import (
        overlay_edges,  # the package `generic` imports the detectors
    )

    bad = [name for name in keypoint.point_names if has_bad_point_character(name)]
    if bad:
        raise ValueError(f"V-pipeline.graph-8: {node_id}: the point name {bad[0]!r} of the sidecar has `/` or whitespace")
    if list(schema.point_names) != keypoint.point_names:
        raise ValueError(f"{node_id}: the point names of the sidecar are not the point names of the landmark schema {schema.name}")
    names: list[str] = []
    groups: list[Group] = []
    group_of: dict[str, str] = {}
    for part in schema.groups:
        name = node_id if len(schema.groups) == 1 else part.name
        groups.append(Group(name, len(names), len(part.points), schema.name))
        names += [f"{name}/{point}" for point in part.points]
        group_of.update(dict.fromkeys(part.points, name))
    edges = tuple(
        (f"{group_of[a]}/{a}", f"{group_of[b]}/{b}") for a, b in overlay_edges(keypoint) if a in group_of and b in group_of
    )
    return PortInfo(
        "keypoints", max_instances=boxes.max_instances, instance_source=boxes.instance_source, point_names=tuple(names),
        groups=tuple(groups), geometry=keypoint.geometry, depth_unit=keypoint.decode.depth_unit if keypoint.geometry == "3d" else None,
        edges=edges, tracked=boxes.tracked,
    )


def canonical_point_names(infos: list[PortInfo], registry: Registry) -> dict[str, str]:
    """Return point name -> canonical point name of the points of `infos` (node.assign_keypoints step 5, node.merge step 3).

    The canonical name of a point is the name of the first passthrough entry whose source is that
    point, in the region of the group of the point in its schema file.
    """
    found: dict[str, str] = {}
    for info in infos:
        for group in info.groups:
            schema = registry.get(group.landmark_schema or "")
            if schema is None:
                continue
            parts = schema.groups if len(schema.groups) == 1 else [part for part in schema.groups if part.name == group.name]
            for part in parts:
                column = {point: group.start + position for position, point in enumerate(part.points)}
                for canonical_name, source in schema.canonical_mapping.get(part.name, {}).items():
                    if isinstance(source, str) and source in column:
                        found.setdefault(info.point_names[column[source]], canonical_name)
    return found


class NodeKind:
    """One node type. This class is a glue node: `run` works on one frame of one camera."""

    runs_inference = False

    def __init__(self, module: ModuleType, temporal_in: tuple[str, ...] = (), one_row: bool = False) -> None:
        self.module = module
        self.temporal_in = temporal_in
        """The running modes in which the node keeps a state from frame to frame."""
        self.one_row = one_row
        """True when each instance input must have I = 1 (V-pipeline.graph-11)."""

    @property
    def reads_empty(self) -> frozenset[str]:
        """The required inputs that do not stop the node when they are empty."""
        return self.module.READS_EMPTY

    def output_info(self, node: Any, inputs: Any, registry: Registry, model: Any) -> Facts:
        """Do the load checks of the node that need the ports. `model` is the `ResolvedModel` of an `onnx_model` node."""
        return self.module.output_info(node.id, node.params, inputs)

    def prepare(self, node: Any, inputs: Any, outputs: dict[str, PortInfo], registry: Registry) -> Any:
        """Return what `run` gets as `infos`: the facts that need no work for each frame."""
        return None

    def made_groups(self, node: Any, inputs: Any, outputs: dict[str, PortInfo]) -> list[str]:
        """Return the names of the keypoint groups that the node makes (V-pipeline.graph-10)."""
        return []

    def make_state(self, params: Any, running_mode: str, node_id: str) -> Any:
        """Return the state of one camera before its first frame."""
        return None

    def close_state(self, state: Any) -> None:
        """Free what the state of one camera holds."""

    def run(self, params: Any, inputs: Any, state: Any, frame: FrameContext, infos: Any) -> tuple[dict[str, Any], Any]:
        """Run the node on one frame of one camera. Return the outputs and the new state."""
        return self.module.run(params, inputs, state, frame, infos)


class PreparedNode(NodeKind):
    """A glue node with a `prepare` function."""

    def prepare(self, node: Any, inputs: Any, outputs: dict[str, PortInfo], registry: Registry) -> Any:
        return self.module.prepare(node.id, node.params, inputs, outputs)


class AssignKeypointsNode(NodeKind):
    """`assign_keypoints` also needs the canonical names of its points."""

    def output_info(self, node: Any, inputs: Any, registry: Registry, model: Any) -> Facts:
        return self.module.output_info(node.id, node.params, inputs, canonical_point_names(list(inputs.values()), registry))

    def prepare(self, node: Any, inputs: Any, outputs: dict[str, PortInfo], registry: Registry) -> Any:
        return self.module.prepare(node.id, node.params, inputs, outputs, canonical_point_names(list(inputs.values()), registry))

    def made_groups(self, node: Any, inputs: Any, outputs: dict[str, PortInfo]) -> list[str]:
        target = {group.name for group in inputs["target"].groups}
        return [slot for slot in node.params.slots if slot not in target]


class MergeNode(AssignKeypointsNode):
    """`merge` also needs the layout of its format and the regions of each landmark schema."""

    def output_info(self, node: Any, inputs: Any, registry: Registry, model: Any) -> Facts:
        return self.module.output_info(
            node.id, node.params, inputs, canonical_point_names(list(inputs.values()), registry),
            self.module.layout(node.params.format, registry),
            {name: tuple(group.name for group in schema.groups) for name, schema in registry.items()},
        )

    def made_groups(self, node: Any, inputs: Any, outputs: dict[str, PortInfo]) -> list[str]:
        return []  # each part gets the group of its input name


class MediapipeNode(NodeKind):
    """`mediapipe_tasks`: the state of a camera is its landmarker."""

    runs_inference = True

    def made_groups(self, node: Any, inputs: Any, outputs: dict[str, PortInfo]) -> list[str]:
        return [group.name for info in outputs.values() for group in info.groups]

    def make_state(self, params: Any, running_mode: str, node_id: str) -> Any:
        return self.module.make_state(params, running_mode, node_id)

    def close_state(self, state: Any) -> None:
        self.module.close_state(state)


class OnnxModelNode(NodeKind):
    """`onnx_model`: the executor runs it for all cameras of a call together (`onnx_model.OnnxModelRunner`), and not with `run`."""

    runs_inference = True
    reads_empty: frozenset[str] = frozenset()

    def __init__(self) -> None:
        self.temporal_in, self.one_row = (), False

    def output_info(self, node: Any, inputs: Any, registry: Registry, model: Any) -> Facts:
        if model.kind == "object":
            return {"boxes": PortInfo(
                "boxes", max_instances=node.params.max_instances, instance_source=node.id, class_names=tuple(model.sidecar.object.classes),
            )}, []
        keypoint = model.sidecar.keypoint
        if keypoint.landmark_schema not in registry:
            raise ValueError(f"{node.id}: the landmark schema {keypoint.landmark_schema!r} is not in the registry")
        return {"keypoints": keypoint_port_info(node.id, keypoint, registry[keypoint.landmark_schema], inputs["boxes"])}, []

    made_groups = MediapipeNode.made_groups


NODE_KINDS: dict[str, NodeKind] = {
    "onnx_model": OnnxModelNode(),
    "mediapipe_tasks": MediapipeNode(mediapipe_tasks, temporal_in=mediapipe_tasks.TEMPORAL_IN),
    "boxes_from_points": PreparedNode(node_boxes_from_points),
    "hold_boxes": NodeKind(node_hold_boxes),
    "gate": PreparedNode(node_gate),
    "first_of": PreparedNode(node_first_of),
    "assign_keypoints": AssignKeypointsNode(node_assign_keypoints),
    "merge": MergeNode(node_merge),
    "flag_when": PreparedNode(node_flag_when),
    "smooth_keypoints": NodeKind(node_smooth_keypoints, temporal_in=RUNNING_MODES, one_row=True),
    "smooth_boxes": NodeKind(node_smooth_boxes, temporal_in=RUNNING_MODES, one_row=True),
    "redetect_trigger": NodeKind(node_redetect_trigger, temporal_in=RUNNING_MODES, one_row=True),
    # `associate` keeps a state, but its input can have I > 1 (V-pipeline.graph-11).
    "associate": NodeKind(node_associate, temporal_in=RUNNING_MODES),
}
