"""The structural load checks of a pipeline config: the checks that need no sidecar and no installed model.

Implements: pipeline.graph

``structure_problems`` gives each problem, for an editor. ``check_structure`` raises ``ValueError`` for the first one, with
a message that starts with its rule ID. ``PipelineConfig`` runs ``check_structure`` on each validation, so this module does
not import it: the parameter ``config`` is a ``PipelineConfig``, or an object with its fields.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from skellytracker.core.pipelines.node_types import (
    BY_TYPE,
    input_items,
)
from skellytracker.core.pipelines.params import (
    FRAME,
    FRAME_PORTS,
    INSTANCE_TYPES,
    OUTPUT_TYPES,
    PASSES_BOXES,
    POINT_NAME,
    PORT_REF,
    RESERVED_NODE_ID,
    VARIADIC,
    derivation_sources,
)

_MISSING_INPUT = "V-pipeline.graph-6"


@dataclass(frozen=True)
class PipelineProblem:
    """One reason why a pipeline does not load, for an editor. `rule` and `node_id` are None when no rule or no node applies."""

    message: str
    rule: str | None = None
    node_id: str | None = None

    def __str__(self) -> str:
        return f"{self.rule}: {self.message}" if self.rule else self.message


def _reference_problem(ref: str, nodes: dict[str, Any], *, graph_input: bool = True) -> str | None:
    """Return why `ref` names no output port, or None.

    An output or a tap (`graph_input` false) must name an output port of a node, with no `@prev`.
    """
    match = PORT_REF.match(ref)
    if match is None:
        return f"{ref!r} is not `<node>.<port>` with an optional `@prev`"
    node_id, port, prev = match["node"], match["port"], match["prev"] is not None
    if not graph_input and (prev or node_id == FRAME):
        return f"{ref!r}: an output or a tap must not be `@prev` or the frame"
    if node_id == FRAME:
        return f"{ref!r}: the frame has only the port `image`, with no `@prev`" if port not in FRAME_PORTS or prev else None
    if node_id not in nodes:
        return f"{ref!r} names no node"
    if port not in BY_TYPE[nodes[node_id].type].outputs:
        return f"{ref!r} names no output port of a {nodes[node_id].type} node"
    return None


def ref_type(ref: str, nodes: dict[str, Any]) -> str | None:
    """Return the port type of a valid port reference. `x@prev` has the type of `x`.

    An output with more than one port type takes the type of its `any_from` inputs that are not
    `@prev` (pipeline.graph, Behaviour item 4). The result is None when these inputs give no type
    or more than one: the load then refuses the file with V-pipeline.graph-9 or V-node.first_of-1.
    Call it only after the cycle check: it follows only same-frame edges.
    """
    match = PORT_REF.match(ref)
    assert match is not None  # noqa: S101 (`_port` checked the reference)
    node_id, port = match["node"], match["port"]
    if node_id == FRAME:
        return FRAME_PORTS[port]
    kinds = BY_TYPE[nodes[node_id].type].outputs[port]
    if len(kinds) == 1:
        return kinds[0]
    types = {ref_type(ref, nodes) for ref in _type_refs(nodes[node_id])} - {None}
    return types.pop() if len(types) == 1 else None


def _type_refs(node: Any) -> list[str]:
    """Return the inputs that give the output of `node` its type: the `any_from` inputs that are not `@prev`."""
    names = BY_TYPE[node.type].any_from
    return [ref for name, ref in input_items(node) if name in names and not ref.endswith("@prev")]


def check_structure(config: Any) -> None:
    """Run the structural load checks of the pipeline spec on `config`. Raise `ValueError` for the first problem."""
    problem = next(structure_problems(config), None)
    if problem is not None:
        raise ValueError(str(problem))


def structure_problems(config: Any) -> Iterator[PipelineProblem]:
    """Give each structural problem of `config`.

    A bad reference or a cycle ends the checks, because the later checks follow the references. A missing input does
    not: each new node of an editor has one. A node whose `params` are None gets no check of its params.
    """
    nodes: dict[str, Any] = {}
    followable = True
    for problem in _node_problems(config, nodes):
        followable = followable and problem.rule == _MISSING_INPUT
        yield problem
    if not followable:
        return
    if (cycle := _cycle(config)) is not None:
        yield PipelineProblem(f"the same-frame edges make a cycle: {' -> '.join(cycle)}", "V-pipeline.graph-4", cycle[0])
        return
    for node in config.nodes:
        yield from _type_problems(node, nodes)
    yield from _point_name_problems(config)
    yield from _optional_input_problems(config)
    yield from _output_problems(config, nodes)
    yield from _instrumentation_problems(config, nodes)


def _node_problems(config: Any, nodes: dict[str, Any]) -> Iterator[PipelineProblem]:
    """Check the ids, the input names and the references, and put each node in `nodes`."""
    for node in config.nodes:
        if node.id in (RESERVED_NODE_ID, FRAME):
            yield PipelineProblem(f"the node id {node.id!r} is reserved", "V-pipeline.graph-1", node.id)
        elif node.id in nodes:
            yield PipelineProblem(f"the node id {node.id!r} is not unique", "V-pipeline.graph-1", node.id)
        nodes[node.id] = node
    for node in config.nodes:
        kind = BY_TYPE[node.type]
        for name, ref in input_items(node):
            if name not in kind.inputs:
                yield PipelineProblem(f"{node.id}: a {node.type} node has no input {name!r}", "V-pipeline.graph-5", node.id)
            elif (reason := _reference_problem(ref, nodes)) is not None:
                yield PipelineProblem(reason, "V-pipeline.graph-2", node.id)
        missing = [name for name in kind.required_inputs if name not in node.inputs]
        if VARIADIC in kind.inputs and not node.inputs:
            missing = [VARIADIC]
        for name in missing:
            yield PipelineProblem(f"{node.id}: missing input {name!r}", _MISSING_INPUT, node.id)


def _type_problems(node: Any, nodes: dict[str, Any]) -> Iterator[PipelineProblem]:
    """Check the port type of each input of a node."""
    kind = BY_TYPE[node.type]
    if "run_if" in kind.inputs:
        yield from _run_if_problems(node, nodes)
    for name, ref in input_items(node):
        accepted, given = kind.inputs[name], ref_type(ref, nodes)
        if given is None or name == "run_if":
            continue  # V-pipeline.graph-9 or V-node.first_of-1 refuses the node that gives a port with no type
        if ref.endswith("@prev") and given not in INSTANCE_TYPES:
            yield PipelineProblem(f"{node.id}.{name}: {ref!r} has the type {given}; `@prev` names only a boxes or a keypoints port", "V-pipeline.graph-12", node.id)
        elif given not in accepted:
            yield PipelineProblem(f"{node.id}.{name} takes {' or '.join(accepted)}, but {ref!r} gives {given}", "V-pipeline.graph-3", node.id)
    if any(name in kind.any_from for name, _ in input_items(node)) and not _type_refs(node):
        yield PipelineProblem(f"{node.id}: each input that gives the output its type is `@prev`", "V-pipeline.graph-9", node.id)
    # V-node.first_of-1 compares each item, also an `@prev` item.
    if node.type == "first_of" and len(types := {ref_type(ref, nodes) for _, ref in input_items(node)} - {None}) > 1:
        yield PipelineProblem(f"{node.id}: the inputs have the port types {sorted(types)}", "V-node.first_of-1", node.id)


def _run_if_problems(node: Any, nodes: dict[str, Any]) -> Iterator[PipelineProblem]:
    """Check the input `run_if` of an inference node (V-node.onnx_model-6, V-node.mediapipe_tasks-3)."""
    ref = node.inputs.get("run_if")
    if ref is None:
        return
    rule = "V-node.onnx_model-6" if node.type == "onnx_model" else "V-node.mediapipe_tasks-3"
    if node.type == "mediapipe_tasks" and node.params is not None and node.params.variant == "holistic":
        yield PipelineProblem(f"{node.id}: the variant holistic takes no run_if", rule, node.id)
        return
    given = ref_type(ref, nodes)
    if given is not None and given != "flag":
        yield PipelineProblem(f"{node.id}: run_if must name a flag port, but {ref!r} gives {given}", rule, node.id)
    elif given is not None and ref.endswith("@prev"):
        yield PipelineProblem(f"{node.id}.run_if: {ref!r} has the type {given}; `@prev` names only a boxes or a keypoints port", "V-pipeline.graph-12", node.id)


def _output_problems(config: Any, nodes: dict[str, Any]) -> Iterator[PipelineProblem]:
    for name, ref in config.outputs.items():
        if name not in OUTPUT_TYPES:
            yield PipelineProblem(f"the output key {name!r} is not one of {list(OUTPUT_TYPES)}", "V-pipeline.outputs-1")
            continue
        if (reason := _reference_problem(ref, nodes, graph_input=False)) is not None:
            yield PipelineProblem(reason, "V-pipeline.outputs-1")
            continue
        node_id, given = PORT_REF.match(ref)["node"], ref_type(ref, nodes)
        if given is not None and given != OUTPUT_TYPES[name]:
            yield PipelineProblem(f"the output {name} must name a {OUTPUT_TYPES[name]} port, but {ref!r} gives {given}", "V-pipeline.outputs-4", node_id)
        elif name == "boxes" and (rotated := _rotated_source(ref, nodes)) is not None:
            yield PipelineProblem(f"the output boxes can hold a rotated box of the node {rotated} (target_rotation_deg)", "V-pipeline.outputs-5", rotated)


def _instrumentation_problems(config: Any, nodes: dict[str, Any]) -> Iterator[PipelineProblem]:
    for span in config.instrumentation.timing_spans:
        node_id, _, span_name = span.partition(".")
        if (node_id, span_name) in ((RESERVED_NODE_ID, "run"), (FRAME, "decode"), (FRAME, "upload")):
            continue
        if node_id not in nodes or span_name not in BY_TYPE[nodes[node_id].type].timing_spans:
            yield PipelineProblem(f"{span!r} names no timing span", "V-pipeline.timing-1")
    tap_names: set[str] = set()
    for tap in config.instrumentation.taps:
        if tap.name in tap_names:
            yield PipelineProblem(f"the tap name {tap.name!r} is not unique", "V-pipeline.taps-1")
        tap_names.add(tap.name)
        if (reason := _reference_problem(tap.port, nodes, graph_input=False)) is not None:
            yield PipelineProblem(reason, "V-pipeline.taps-1")


def _rotated_source(ref: str, nodes: dict[str, Any]) -> str | None:
    """Return the node that can put a rotated box in the output `boxes`, or None (V-pipeline.outputs-5).

    The walk follows each box that a node passes, also through `@prev`, to the node that makes
    the box. Only `boxes_from_points` with `target_rotation_deg` makes a rotated box.
    """
    todo, seen = [ref], set()
    while todo:
        node_id = PORT_REF.match(todo.pop())["node"]
        if node_id in seen or node_id == FRAME:
            continue
        seen.add(node_id)
        node = nodes[node_id]
        if node.type == "boxes_from_points" and node.params is not None and node.params.target_rotation_deg is not None:
            return node_id
        todo += [item for name, item in input_items(node) if name in PASSES_BOXES.get(node.type, ())]
    return None


def _point_name_problems(config: Any) -> Iterator[PipelineProblem]:
    """Check that each point name of a param is `<group>/<point>` (V-pipeline.graph-8).

    The host checks at load that each name is a point of the input port, because the groups come
    from the sidecars and the registry.
    """
    for node in config.nodes:
        if node.params is None:
            continue
        local: set[str] = set()
        if node.type == "boxes_from_points":
            params = node.params
            local = set(params.derived_points)
            names = [name for entry in params.points or [] for name in ([entry] if isinstance(entry, str) else entry)]
            names += [name for name in (params.alignment_start, params.alignment_end) if name is not None]
            sources = [name for derivation in params.derived_points.values() for name in derivation_sources(derivation)]
            names = [name for name in names if name not in local] + sources
        elif node.type == "assign_keypoints":
            names = [*node.params.slots.values(), node.params.source_anchor, *node.params.map]
        elif node.type == "merge":
            names = list(node.params.map)
        elif node.type in ("gate", "flag_when"):
            names = node.params.points or []
        else:
            continue
        for name in names:
            if POINT_NAME.match(name) is None:
                yield PipelineProblem(f"{node.id}: the point name {name!r} is not `<group>/<point>`", "V-pipeline.graph-8", node.id)


def _optional_input_problems(config: Any) -> Iterator[PipelineProblem]:
    """Check the optional inputs that a param or a check needs (V-node.boxes_from_points-6, V-node.redetect_trigger-2)."""
    for node in config.nodes:
        if node.params is None:
            continue
        if node.type == "boxes_from_points":
            for name, port in (("min_previous_ratio", "previous_boxes"), ("min_reference_ratio", "reference_boxes")):
                if getattr(node.params, name) is not None and port not in node.inputs:
                    yield PipelineProblem(f"{node.id}: {name} needs the input {port}", "V-node.boxes_from_points-6", node.id)
        elif node.type == "redetect_trigger":
            checks = {check.check for check in node.params.fitness_checks}
            if "box_missing" in checks and "previous_boxes" not in node.inputs:
                yield PipelineProblem(f"{node.id}: the check box_missing needs the input previous_boxes", "V-node.redetect_trigger-2", node.id)


def _cycle(config: Any) -> list[str] | None:
    """Return the nodes of a cycle of same-frame edges, or None (`@prev` edges do not count)."""
    edges: dict[str, set[str]] = {}
    for node in config.nodes:
        matches = [PORT_REF.match(ref) for _, ref in input_items(node)]
        edges[node.id] = {match["node"] for match in matches if match["prev"] is None and match["node"] != FRAME}
    state: dict[str, int] = {}

    def visit(node_id: str, path: tuple[str, ...]) -> list[str] | None:
        if state.get(node_id) == 2:
            return None
        if state.get(node_id) == 1:
            return [*path[path.index(node_id):], node_id]
        state[node_id] = 1
        for source_id in sorted(edges[node_id]):
            if (cycle := visit(source_id, (*path, node_id))) is not None:
                return cycle
        state[node_id] = 2
        return None

    return next((cycle for node_id in sorted(edges) if (cycle := visit(node_id, ())) is not None), None)
