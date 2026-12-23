"""The structural load checks of a pipeline config: the checks that need no sidecar and no installed model.

Implements: pipeline.graph

Each check raises ``ValueError`` with a message that starts with its rule ID. ``PipelineConfig`` runs
``check_structure`` on each validation, so this module does not import it: the parameter ``config`` is a
``PipelineConfig``.
"""

from __future__ import annotations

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


def _port(ref: str, nodes: dict[str, Any], rule: str, *, graph_input: bool = True) -> tuple[str, str, bool]:
    """Return the node id, the port and the `@prev` flag of `ref`, or raise.

    An output or a tap (`graph_input` false) must name an output port of a node, with no `@prev`.
    """
    match = PORT_REF.match(ref)
    if match is None:
        raise ValueError(f"{rule}: {ref!r} is not `<node>.<port>` with an optional `@prev`")
    node_id, port, prev = match["node"], match["port"], match["prev"] is not None
    if not graph_input and (prev or node_id == FRAME):
        raise ValueError(f"{rule}: {ref!r}: an output or a tap must not be `@prev` or the frame")
    if node_id == FRAME:
        if port not in FRAME_PORTS or prev:
            raise ValueError(f"{rule}: {ref!r}: the frame has only the port `image`, with no `@prev`")
        return node_id, port, prev
    if node_id not in nodes:
        raise ValueError(f"{rule}: {ref!r} names no node")
    if port not in BY_TYPE[nodes[node_id].type].outputs:
        raise ValueError(f"{rule}: {ref!r} names no output port of a {nodes[node_id].type} node")
    return node_id, port, prev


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
    """Run the structural load checks of the pipeline spec on `config`."""
    nodes: dict[str, Any] = {}
    for node in config.nodes:
        if node.id in (RESERVED_NODE_ID, FRAME):
            raise ValueError(f"V-pipeline.graph-1: the node id {node.id!r} is reserved")
        if node.id in nodes:
            raise ValueError(f"V-pipeline.graph-1: the node id {node.id!r} is not unique")
        nodes[node.id] = node
    edges: dict[str, set[str]] = {node_id: set() for node_id in nodes}
    for node in config.nodes:
        kind = BY_TYPE[node.type]
        for name, ref in input_items(node):
            expected = kind.inputs.get(name)
            if expected is None:
                raise ValueError(f"V-pipeline.graph-5: {node.id}: a {node.type} node has no input {name!r}")
            source_id, _, prev = _port(ref, nodes, "V-pipeline.graph-2")
            if not prev and source_id != FRAME:
                edges[node.id].add(source_id)
        missing = [name for name in kind.required_inputs if name not in node.inputs]
        if VARIADIC in kind.inputs and not node.inputs:
            missing = [VARIADIC]
        if missing:
            raise ValueError(f"V-pipeline.graph-6: {node.id}: missing input {missing[0]!r}")
    _check_acyclic(edges)
    for node in config.nodes:
        kind = BY_TYPE[node.type]
        if "run_if" in kind.inputs:
            _check_run_if(node, nodes)
        for name, ref in input_items(node):
            accepted, given = kind.inputs[name], ref_type(ref, nodes)
            if given is None:
                continue  # V-pipeline.graph-9 or V-node.first_of-1 refuses the node that gives this port
            if ref.endswith("@prev") and given not in INSTANCE_TYPES:
                raise ValueError(f"V-pipeline.graph-12: {node.id}.{name}: {ref!r} has the type {given}; `@prev` names only a boxes or a keypoints port")
            if given not in accepted:
                raise ValueError(f"V-pipeline.graph-3: {node.id}.{name} takes {' or '.join(accepted)}, but {ref!r} gives {given}")
        if kind.any_from and not _type_refs(node):
            raise ValueError(f"V-pipeline.graph-9: {node.id}: each input that gives the output its type is `@prev`")
        # V-node.first_of-1 compares each item, also an `@prev` item.
        if node.type == "first_of" and len(types := {ref_type(ref, nodes) for _, ref in input_items(node)} - {None}) > 1:
            raise ValueError(f"V-node.first_of-1: {node.id}: the inputs have the port types {sorted(types)}")
    _check_point_names(config)
    _check_optional_inputs(config)
    for name, ref in config.outputs.items():
        if name not in OUTPUT_TYPES:
            raise ValueError(f"V-pipeline.outputs-1: the output key {name!r} is not one of {list(OUTPUT_TYPES)}")
        _port(ref, nodes, "V-pipeline.outputs-1", graph_input=False)
        given = ref_type(ref, nodes)
        if given is not None and given != OUTPUT_TYPES[name]:
            raise ValueError(f"V-pipeline.outputs-4: the output {name} must name a {OUTPUT_TYPES[name]} port, but {ref!r} gives {given}")
    if "boxes" in config.outputs:
        _check_upright(config.outputs["boxes"], nodes)
    for span in config.instrumentation.timing_spans:
        node_id, _, span_name = span.partition(".")
        if (node_id, span_name) in ((RESERVED_NODE_ID, "run"), (FRAME, "decode"), (FRAME, "upload")):
            continue
        if node_id not in nodes or span_name not in BY_TYPE[nodes[node_id].type].timing_spans:
            raise ValueError(f"V-pipeline.timing-1: {span!r} names no timing span")
    tap_names: set[str] = set()
    for tap in config.instrumentation.taps:
        if tap.name in tap_names:
            raise ValueError(f"V-pipeline.taps-1: the tap name {tap.name!r} is not unique")
        tap_names.add(tap.name)
        _port(tap.port, nodes, "V-pipeline.taps-1", graph_input=False)


def _check_run_if(node: Any, nodes: dict[str, Any]) -> None:
    """Check the input `run_if` of an inference node (V-node.onnx_model-6, V-node.mediapipe_tasks-3)."""
    ref = node.inputs.get("run_if")
    if ref is None:
        return
    rule = "V-node.onnx_model-6" if node.type == "onnx_model" else "V-node.mediapipe_tasks-3"
    if node.type == "mediapipe_tasks" and node.params.variant == "holistic":
        raise ValueError(f"{rule}: {node.id}: the variant holistic takes no run_if")
    given = ref_type(ref, nodes)
    if given is not None and given != "flag":
        raise ValueError(f"{rule}: {node.id}: run_if must name a flag port, but {ref!r} gives {given}")


def _check_upright(ref: str, nodes: dict[str, Any]) -> None:
    """Refuse an output `boxes` that can hold a rotated box (V-pipeline.outputs-5).

    The walk follows each box that a node passes, also through `@prev`, to the node that makes
    the box. Only `boxes_from_points` with `target_rotation_deg` makes a rotated box.
    """
    todo, seen = [ref], set()
    while todo:
        node_id = PORT_REF.match(todo.pop())["node"]
        if node_id in seen:
            continue
        seen.add(node_id)
        node = nodes[node_id]
        if node.type == "boxes_from_points" and node.params.target_rotation_deg is not None:
            raise ValueError(f"V-pipeline.outputs-5: the output boxes can hold a rotated box of the node {node_id} (target_rotation_deg)")
        todo += [item for name, item in input_items(node) if name in PASSES_BOXES.get(node.type, ())]


def _check_point_names(config: Any) -> None:
    """Check that each point name of a param is `<group>/<point>` (V-pipeline.graph-8).

    The host checks at load that each name is a point of the input port, because the groups come
    from the sidecars and the registry.
    """
    for node in config.nodes:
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
                raise ValueError(f"V-pipeline.graph-8: {node.id}: the point name {name!r} is not `<group>/<point>`")


def _check_optional_inputs(config: Any) -> None:
    """Check the optional inputs that a param or a check needs (V-node.boxes_from_points-6, V-node.redetect_trigger-2)."""
    for node in config.nodes:
        if node.type == "boxes_from_points":
            for name, port in (("min_previous_ratio", "previous_boxes"), ("min_reference_ratio", "reference_boxes")):
                if getattr(node.params, name) is not None and port not in node.inputs:
                    raise ValueError(f"V-node.boxes_from_points-6: {node.id}: {name} needs the input {port}")
        elif node.type == "redetect_trigger":
            checks = {check.check for check in node.params.fitness_checks}
            if "box_missing" in checks and "previous_boxes" not in node.inputs:
                raise ValueError(f"V-node.redetect_trigger-2: {node.id}: the check box_missing needs the input previous_boxes")


def _check_acyclic(edges: dict[str, set[str]]) -> None:
    """Raise when the same-frame edges make a cycle (`@prev` edges do not count)."""
    state: dict[str, int] = {}

    def visit(node_id: str, path: tuple[str, ...]) -> None:
        if state.get(node_id) == 2:
            return
        if state.get(node_id) == 1:
            cycle = " -> ".join((*path[path.index(node_id):], node_id))
            raise ValueError(f"V-pipeline.graph-4: the same-frame edges make a cycle: {cycle}")
        state[node_id] = 1
        for source_id in sorted(edges[node_id]):
            visit(source_id, (*path, node_id))
        state[node_id] = 2

    for node_id in sorted(edges):
        visit(node_id, ())
