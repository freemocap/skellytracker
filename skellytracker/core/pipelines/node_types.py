"""The node types: the fixed facts of each one, and its config model.

Implements: pipeline.graph

``NODE_TYPES`` has one class for each node type, with ``type``, ``section``, ``Params``, ``inputs`` and ``outputs``
(port name to port type) and ``timing_spans``. ``NodeConfig`` is the union of the config models.
"""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, Field

from skellytracker.core.pipelines.params import (
    INSTANCE_TYPES,
    MERGE_PARTS,
    NAME,
    VARIADIC,
    AssignKeypointsParams,
    AssociateParams,
    BoxesFromPointsParams,
    FlagWhenParams,
    GateParams,
    HoldBoxesParams,
    MediapipeTasksParams,
    MergeParams,
    NoParams,
    OnnxModelParams,
    RedetectTriggerParams,
    SmoothBoxesParams,
    SmoothKeypointsParams,
    Strict,
)


class NodeType:
    """The fixed facts of one node type."""

    type: ClassVar[str]
    section: ClassVar[str]
    Params: ClassVar[type[BaseModel]]
    # Port name -> the port types that an input accepts, or that an output can give.
    inputs: ClassVar[dict[str, tuple[str, ...]]]
    outputs: ClassVar[dict[str, tuple[str, ...]]]
    required_inputs: ClassVar[tuple[str, ...]] = ()
    # The inputs that give an output with more than one port type its type (pipeline.graph, Behaviour item 4).
    any_from: ClassVar[tuple[str, ...]] = ()
    timing_spans: ClassVar[tuple[str, ...]] = ("run",)
    # The param that names a model of the detector catalog, the param that names its size, and the params that belong to that one model.
    model_param: ClassVar[str | None] = None
    model_size_param: ClassVar[str | None] = None
    model_dependent_params: ClassVar[tuple[str, ...]] = ()


class OnnxModel(NodeType):
    type = "onnx_model"
    section = "node.onnx_model"
    Params = OnnxModelParams
    # `boxes` is for a top-down keypoint model only; the role of the sidecar decides the ports that it uses.
    # `run_if` is optional: when it is false, the node does not run (V-node.onnx_model-6).
    inputs = {"image": ("image",), "boxes": ("boxes",), "run_if": ("flag",)}
    outputs = {"boxes": ("boxes",), "keypoints": ("keypoints",)}
    required_inputs = ("image",)
    timing_spans = ("preprocess", "inference", "postprocess")
    model_param = "key"
    model_size_param = "size"
    model_dependent_params = ("sidecar_sha256", "size", "precision", "object_decode")


class MediapipeTasks(NodeType):
    type = "mediapipe_tasks"
    section = "node.mediapipe_tasks"
    Params = MediapipeTasksParams
    # `run_if` is optional, and not for the variant `holistic` (V-node.mediapipe_tasks-3).
    inputs = {"image": ("image",), "run_if": ("flag",)}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("image",)


class BoxesFromPoints(NodeType):
    type = "boxes_from_points"
    section = "node.boxes_from_points"
    Params = BoxesFromPointsParams
    # `previous_boxes` and `reference_boxes` are optional: they give the sizes of two size floors.
    inputs = {"keypoints": ("keypoints",), "previous_boxes": ("boxes",), "reference_boxes": ("boxes",)}
    outputs = {"boxes": ("boxes",)}
    required_inputs = ("keypoints",)


class HoldBoxes(NodeType):
    type = "hold_boxes"
    section = "node.hold_boxes"
    Params = HoldBoxesParams
    inputs = {"previous": ("boxes",), "current": ("boxes",), "previous_keypoints": ("keypoints",)}
    outputs = {"boxes": ("boxes",)}
    required_inputs = ("previous", "current")


class Gate(NodeType):
    type = "gate"
    section = "node.gate"
    Params = GateParams
    inputs = {"value": INSTANCE_TYPES, "condition": (*INSTANCE_TYPES, "flag")}
    outputs = {"value": INSTANCE_TYPES}
    required_inputs = ("value", "condition")
    any_from = ("value",)


class FirstOf(NodeType):
    type = "first_of"
    section = "node.first_of"
    Params = NoParams
    inputs = {VARIADIC: INSTANCE_TYPES}
    outputs = {"value": INSTANCE_TYPES}
    any_from = (VARIADIC,)


class AssignKeypoints(NodeType):
    type = "assign_keypoints"
    section = "node.assign_keypoints"
    Params = AssignKeypointsParams
    inputs = {"target": ("keypoints",), "source": ("keypoints",)}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("target", "source")


class Associate(NodeType):
    type = "associate"
    section = "node.associate"
    Params = AssociateParams
    # The input can have `I` > 1: the node is not in the list of V-pipeline.graph-11.
    inputs = {"keypoints": ("keypoints",)}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("keypoints",)


class Merge(NodeType):
    type = "merge"
    section = "node.merge"
    Params = MergeParams
    # `body` is required. Each part is optional and joins `body` row for row (ADR-9HTX item 11).
    inputs = {"body": ("keypoints",), **dict.fromkeys(MERGE_PARTS, ("keypoints",))}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("body",)


class FlagWhen(NodeType):
    type = "flag_when"
    section = "node.flag_when"
    Params = FlagWhenParams
    # The node runs on each frame: an empty `value` does not stop it. The output is true or false.
    inputs = {"value": INSTANCE_TYPES}
    outputs = {"flag": ("flag",)}
    required_inputs = ("value",)


class SmoothKeypoints(NodeType):
    type = "smooth_keypoints"
    section = "node.smooth_keypoints"
    Params = SmoothKeypointsParams
    inputs = {"keypoints": ("keypoints",)}
    outputs = {"keypoints": ("keypoints",)}
    required_inputs = ("keypoints",)


class SmoothBoxes(NodeType):
    type = "smooth_boxes"
    section = "node.smooth_boxes"
    Params = SmoothBoxesParams
    inputs = {"boxes": ("boxes",)}
    outputs = {"boxes": ("boxes",)}
    required_inputs = ("boxes",)


class RedetectTrigger(NodeType):
    type = "redetect_trigger"
    section = "node.redetect_trigger"
    Params = RedetectTriggerParams
    # The output is true when a new detection is needed, else false. Both inputs are optional, so the node runs on each frame.
    inputs = {"previous_keypoints": ("keypoints",), "previous_boxes": ("boxes",)}
    outputs = {"redetect": ("flag",)}


NODE_TYPES: tuple[type[NodeType], ...] = (
    OnnxModel, MediapipeTasks, BoxesFromPoints, HoldBoxes, Gate, FirstOf, AssignKeypoints, Associate, Merge, FlagWhen, SmoothKeypoints, SmoothBoxes,
    RedetectTrigger,
)
BY_TYPE: dict[str, type[NodeType]] = {node.type: node for node in NODE_TYPES}


class NodeBase(Strict):
    id: str = Field(description="The node id. `pipeline` and `frame` are reserved.", pattern=NAME)
    description: str = Field("", description="Text for people about the node. It can have more than one line.")
    inputs: dict[str, str] = Field(
        default_factory=dict, description="Input name to `<node>.<port>`, with an optional `@prev`."
    )


class VariadicNodeBase(NodeBase):
    inputs: list[str] = Field(  # type: ignore[assignment]
        default_factory=list,
        description="A list of `<node>.<port>`, each with an optional `@prev`. At least one item.",
        json_schema_extra={"minItems": 1},
    )


class OnnxModelNode(NodeBase):
    type: Literal["onnx_model"]
    params: OnnxModelParams


class MediapipeTasksNode(NodeBase):
    type: Literal["mediapipe_tasks"]
    params: MediapipeTasksParams


class BoxesFromPointsNode(NodeBase):
    type: Literal["boxes_from_points"]
    params: BoxesFromPointsParams = Field(default_factory=BoxesFromPointsParams)


class HoldBoxesNode(NodeBase):
    type: Literal["hold_boxes"]
    params: HoldBoxesParams = Field(default_factory=HoldBoxesParams)


class GateNode(NodeBase):
    type: Literal["gate"]
    params: GateParams


class FirstOfNode(VariadicNodeBase):
    type: Literal["first_of"]
    params: NoParams = Field(default_factory=NoParams)


class AssignKeypointsNode(NodeBase):
    type: Literal["assign_keypoints"]
    params: AssignKeypointsParams


class AssociateNode(NodeBase):
    type: Literal["associate"]
    params: AssociateParams = Field(default_factory=AssociateParams)


class MergeNode(NodeBase):
    type: Literal["merge"]
    params: MergeParams


class FlagWhenNode(NodeBase):
    type: Literal["flag_when"]
    params: FlagWhenParams


class SmoothKeypointsNode(NodeBase):
    type: Literal["smooth_keypoints"]
    params: SmoothKeypointsParams = Field(default_factory=SmoothKeypointsParams)


class SmoothBoxesNode(NodeBase):
    type: Literal["smooth_boxes"]
    params: SmoothBoxesParams = Field(default_factory=SmoothBoxesParams)


class RedetectTriggerNode(NodeBase):
    type: Literal["redetect_trigger"]
    params: RedetectTriggerParams


NodeConfig = Annotated[
    OnnxModelNode | MediapipeTasksNode | BoxesFromPointsNode | HoldBoxesNode | GateNode | FirstOfNode
    | AssignKeypointsNode | AssociateNode | MergeNode | FlagWhenNode | SmoothKeypointsNode | SmoothBoxesNode | RedetectTriggerNode,
    Field(discriminator="type"),
]


def input_items(node: Any) -> list[tuple[str, str]]:
    """Return (input name, port reference) of each input. A variadic input has the name `*`."""
    if isinstance(node.inputs, list):
        return [(VARIADIC, ref) for ref in node.inputs]
    return list(node.inputs.items())
