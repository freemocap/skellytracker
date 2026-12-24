"""The rules of `keypoint.overlay`."""
from __future__ import annotations

from skellytracker.core.model_spec.model import OverlayPartSpec, OverlaySpec
from skellytracker.core.model_spec.rules.values import (
    as_dict,
    as_edge,
    as_list,
    is_color,
    is_positive_int,
    is_text,
)
from skellytracker.core.model_spec.rules.view import SidecarView, field_names


def check_overlay(view: SidecarView) -> None:
    rule, keypoint = "V-post.keypoint.overlay-", view.keypoint
    if "overlay" not in keypoint:
        return
    overlay = as_dict(keypoint["overlay"])
    if not isinstance(keypoint["overlay"], dict):
        view.fail(rule + "2", "keypoint.overlay must be a mapping")
    view.only(overlay, field_names(OverlaySpec), "keypoint.overlay")
    named = {
        entry["name"]: {as_edge(edge) for edge in as_list(entry.get("edges"))}
        for entry in as_list(keypoint.get("skeletons"))
        if isinstance(entry, dict) and is_text(entry.get("name"))
    }
    known = set(view.point_names or []) | view.derived_names
    selected: set[frozenset[str] | None] = next(iter(named.values()), set())
    if "skeleton" in overlay:
        skeleton = overlay["skeleton"]
        inline = {as_edge(edge) for edge in skeleton} if isinstance(skeleton, list) else None
        if isinstance(skeleton, str) and skeleton in named:
            selected = named[skeleton]
        elif inline is not None and all(edge is not None and edge <= known for edge in inline):
            selected = inline
        else:
            view.fail(rule + "1", "keypoint.overlay.skeleton must name an entry of keypoint.skeletons, or be an edge list of declared points")
    if "keypoint_color" in overlay and not is_color(overlay["keypoint_color"]):
        view.fail(rule + "5", "keypoint.overlay.keypoint_color must be a length-3 array")
    if "parts" not in overlay:
        return
    parts = overlay["parts"]
    if not isinstance(parts, dict):
        view.fail(rule + "2", "keypoint.overlay.parts must be a map of part name to part")
        return
    defaults = 0
    for name, part in parts.items():
        where = f"keypoint.overlay.parts.{name}"
        if not isinstance(part, dict):
            view.fail(rule + "2", f"{where} must be a mapping with edge_color")
            continue
        view.only(part, field_names(OverlayPartSpec), where)
        defaults += "edges" not in part and "prefix" not in part
        if "edge_color" not in part or ("edges" in part and "prefix" in part) or ("prefix" in part and not is_text(part["prefix"])):
            view.fail(rule + "2", f"{where} must declare edge_color, and use edges or prefix, but not both")
        if "edge_thickness" in part and not is_positive_int(part["edge_thickness"]):
            view.fail(rule + "3", f"{where}.edge_thickness must be a positive integer")
        if "edges" in part and not (isinstance(part["edges"], list) and all(as_edge(e) is not None and as_edge(e) in selected for e in part["edges"])):
            view.fail(rule + "4", f"each edge of {where}.edges must be an edge of the selected skeleton")
        for key in ("edge_color", "keypoint_color"):
            if key in part and not is_color(part[key]):
                view.fail(rule + "5", f"{where}.{key} must be a length-3 array")
    if defaults > 1:
        view.fail(rule + "2", "keypoint.overlay.parts can have at most one part with neither edges nor prefix")