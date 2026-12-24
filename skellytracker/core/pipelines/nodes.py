"""The node catalog: the fixed facts of each node type (ADR-V7GZ item 9).

    list_node_types()   # one `NodeTypeInfo` for each class of `config.NODE_TYPES`

The texts of a param are the texts of the node tables of the pipeline spec
(`tracker-pipelines/nodes/<type>.md`). A doc test compares them with the committed tables.

`NodeTypeInfo.params_schema` is `Params.model_json_schema()` of the node type. It gives the same
params as `params`, in the same order. A param group, for example `filter`, is one object of the
schema. In `params`, the params of the group follow it, with the names `<group>.<param>`. `params`
keeps the texts of the node tables.
`params_schema` gives the types, the enums, the bounds and the defaults as data, so that an editor
makes its param fields from it. `NodeTypeInfo.any_from` holds the names of `NodeType.any_from`: the
inputs that give an output with two or more port types its type (ADR-4WR9).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import UnionType
from typing import Annotated, Any, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from skellytracker.core.pipelines.node_types import NODE_TYPES
from skellytracker.core.pipelines.params import VARIADIC

# The constraint attributes of the metadata of a field, and their text in the column "Range".
_BOUNDS = (
    ("ge", ">="),
    ("gt", ">"),
    ("le", "<="),
    ("lt", "<"),
    ("min_length", "length >="),
    ("max_length", "length <="),
    ("multiple_of", "multiple of"),
)


@dataclass(frozen=True)
class NodePort:
    """One port of a node type. The input `*` is the list of a variadic node. `required` is false for an output.

    `port_types` are the port types that an input accepts, or that an output can give. An output
    with two or more port types takes the type of the inputs that `any_from` of its node type names.
    """

    name: str
    direction: str
    port_types: tuple[str, ...]
    required: bool


@dataclass(frozen=True)
class NodeParam:
    """One param of a node type.

    `type` and `range` are the texts of the columns "Type" and "Range" of the node table.
    The name of a param of a group is `<group>.<param>`, for example `filter.min_cutoff`.
    `default` is the default as plain JSON data. It is None for a required param: read `required`.
    """

    name: str
    type: str
    range: str
    default: Any
    required: bool
    set_during_run: bool
    description: str
    source: str


@dataclass(frozen=True)
class NodeTypeInfo:
    """One node type: its section ID, its ports (the inputs, then the outputs), its timing spans and its params.

    `any_from` names the inputs that give an output with two or more port types its type
    (pipeline.graph, Behaviour item 4). `params_schema` is the JSON Schema of the params model of the node type. An editor makes
    its param fields from it (ADR-4WR9). `model_param` names the param that takes a key of `list_pipeline_models`, and
    `model_size_param` the one that takes a size of that model. `model_dependent_params` are the params that an editor removes
    when the model changes. They are empty for a node type with no such model.
    """

    type: str
    section: str
    inputs: tuple[NodePort, ...]
    outputs: tuple[NodePort, ...]
    any_from: tuple[str, ...]
    timing_spans: tuple[str, ...]
    params: tuple[NodeParam, ...]
    params_schema: dict[str, Any]
    model_param: str | None = None
    model_size_param: str | None = None
    model_dependent_params: tuple[str, ...] = ()


def _type_text(annotation: Any, module: str) -> str:
    """Return the Python text of a type, without the prefixes `typing.` and `<module>.`."""
    if get_origin(annotation) is Annotated:
        return _type_text(get_args(annotation)[0], module)
    if get_origin(annotation) is list:
        return f"list[{_type_text(get_args(annotation)[0], module)}]"
    if isinstance(annotation, type) and not getattr(annotation, "__args__", None):
        return annotation.__name__
    return str(annotation).replace("typing.", "").replace(f"{module}.", "")


def _fields(fields: dict[str, Any], prefix: str = "") -> list[tuple[str, Any, list[Any]]]:
    """Return the name, the field and the types of each param. The params of a group follow the group."""
    rows = []
    for name, field in fields.items():
        rows.append((prefix + name, field, [field.annotation]))
        nested: dict[str, tuple[str, Any, list[Any]]] = {}
        for kind in field.annotation.__args__ if isinstance(field.annotation, UnionType) else (field.annotation,):
            if isinstance(kind, type) and issubclass(kind, BaseModel):
                for row in _fields(kind.model_fields, f"{prefix}{name}."):
                    nested.setdefault(row[0], (row[0], row[1], []))[2].extend(row[2])
        rows += nested.values()
    return rows


def _param(name: str, field: Any, types: list[Any], module: str) -> NodeParam:
    extra = field.json_schema_extra if isinstance(field.json_schema_extra, dict) else {}
    bounds = [
        f"{text} {getattr(item, attr)}" for item in field.metadata for attr, text in _BOUNDS if getattr(item, attr, None) is not None
    ]
    required = field.is_required()
    return NodeParam(
        name=name,
        type=" | ".join(_type_text(kind, module) for kind in types),
        range=", ".join(bounds),
        default=None if required else to_jsonable_python(field.get_default(call_default_factory=True)),
        required=required,
        set_during_run=bool(extra.get("set_during_run")),
        description=field.description or "",
        source=str(extra.get("source", "")),
    )


def list_node_types() -> list[NodeTypeInfo]:
    """Return the facts of each node type, in the order of the pipeline spec."""
    return [
        NodeTypeInfo(
            type=node.type,
            section=node.section,
            inputs=tuple(
                NodePort(name, "input", kind, name == VARIADIC or name in node.required_inputs) for name, kind in node.inputs.items()
            ),
            outputs=tuple(NodePort(name, "output", kind, False) for name, kind in node.outputs.items()),
            any_from=tuple(node.any_from),
            timing_spans=tuple(node.timing_spans),
            params=tuple(_param(name, field, types, node.Params.__module__) for name, field, types in _fields(node.Params.model_fields)),
            params_schema=node.Params.model_json_schema(),
            model_param=node.model_param,
            model_size_param=node.model_size_param,
            model_dependent_params=node.model_dependent_params,
        )
        for node in NODE_TYPES
    ]


__all__ = ["NodeParam", "NodePort", "NodeTypeInfo", "list_node_types"]
