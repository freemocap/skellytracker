"""File composition: read a sidecar file and resolve its `$ref` directives.

    read the bytes -> check the bytes -> parse (no duplicate key) -> resolve each `$ref`

The resolver checks the `sha256` of each `$ref` target against the bytes of the target before it
parses the target. Validation never sees `$ref` or the `sha256` of a directive. This module does
not validate the resolved tree.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import yaml

from skellytracker.core.model_spec.errors import SidecarParseError, SidecarRefError

HEX64 = re.compile(r"[0-9a-f]{64}")
_REF = "$ref"
_BOM = b"\xef\xbb\xbf"
# The libyaml parser of the PyYAML wheel, about 9 times faster than the Python parser (ADR-PX16)
SAFE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
MAX_DEPTH = 64
MAX_NODES = 100_000
"""The limits of one YAML file: the nested levels, and the nodes with the target of each alias counted again."""


class _UniqueKeyLoader(SAFE_LOADER):
    """A safe loader that refuses a mapping with a duplicate key. It uses `SAFE_LOADER`."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: list[Any] = []
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"V-format.composition-6: duplicate key {key!r}", key_node.start_mark
                )
            seen.append(key)
        return super().construct_mapping(node, deep=deep)


def lexical_path(path: Path | str) -> Path:
    """Return the absolute form of `path`, with `..` removed. It does not follow a symlink.

    A file of a Hugging Face snapshot is a symlink into `blobs/`. `Path.resolve()` leaves the
    snapshot, so the root check and the `$ref` paths fail.
    """
    return Path(os.path.abspath(path))


def read_yaml(data: bytes | str, path: Path, loader: type = SAFE_LOADER) -> Any:
    """Parse the content of one YAML file with a safe loader. Raise `SidecarParseError` for each parse failure."""
    try:
        _check_growth(data)
        return yaml.load(data, Loader=loader)  # noqa: S506 (`SAFE_LOADER` or a subclass)
    except Exception as exc:  # a value that does not fit its tag raises ValueError, KeyError, IndexError or AttributeError
        message = " ".join(str(exc).split())
        rules = ("V-format.composition-6",) if "V-format.composition-6" in message else ()
        raise SidecarParseError(f"cannot parse the YAML: {message}", path, rules) from exc


def _check_growth(data: bytes | str) -> None:
    """Refuse a file that is over `MAX_DEPTH` or `MAX_NODES`.

    `yaml.load` is too late for this check: libyaml overflows the C stack of the process on a deep
    file, and a merge key copies its target for each alias.
    """
    done: dict[str | None, tuple[int, int]] = {}  # anchor -> the nodes and the levels of its complete node
    stack: list[list[Any]] = [[None, 0, 0]]  # the file, then each open node: the anchor, the nodes and the levels
    for event in yaml.parse(data, Loader=SAFE_LOADER):
        nodes = levels = 0
        if isinstance(event, yaml.CollectionStartEvent):
            stack.append([event.anchor, 1, 1])
        elif isinstance(event, yaml.CollectionEndEvent):
            anchor, nodes, levels = stack.pop()
            done[anchor] = nodes, levels
        elif isinstance(event, yaml.ScalarEvent):
            nodes = 1
            done[event.anchor] = 1, 0
        elif isinstance(event, yaml.AliasEvent):
            if event.anchor not in done:
                raise ValueError(f"the alias *{event.anchor} names a node that contains it, or no node")
            nodes, levels = done[event.anchor]
        parent = stack[-1]
        parent[1:] = parent[1] + nodes, max(parent[2], levels + 1)
        if len(stack) - 1 + levels > MAX_DEPTH or parent[1] > MAX_NODES:
            raise ValueError(f"the file has more than {MAX_DEPTH} nested levels, or more than {MAX_NODES} nodes with each alias as a copy of its target")


def parse_yaml_bytes(data: bytes, path: Path) -> Any:
    """Check the bytes of one file and parse them.

    Implements: format.composition

    The file must be UTF-8 without a BOM, with LF line endings (V-format.composition-3). A mapping
    must not repeat a key (V-format.composition-6).
    """
    rule = "V-format.composition-3"
    if data.startswith(_BOM):
        raise SidecarParseError(f"{rule}: the file starts with a byte order mark", path, (rule,))
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SidecarParseError(f"{rule}: the file is not valid UTF-8: {exc}", path, (rule,)) from exc
    if "\r" in text:
        raise SidecarParseError(f"{rule}: the file has CRLF line endings; it must have LF line endings", path, (rule,))
    return read_yaml(text, path, _UniqueKeyLoader)


def resolve_sidecar_composition(path: Path | str, sidecar_root: Path | str) -> Any:
    """Read the file at `path` and replace each `$ref` directive with the content of its target.

    Implements: format.composition

    `sidecar_root` is the root of the file. Each target must stay inside it. The result has no
    `$ref` and no directive `sha256`.
    """
    path, root = lexical_path(path), lexical_path(sidecar_root)
    if not path.is_relative_to(root):
        raise SidecarRefError(f"the file is outside the sidecar root {root}", path)
    if not path.is_file():
        raise SidecarParseError("file not found", path)
    try:
        return _resolve(read_file(path), path, root, (path,))
    except RecursionError as exc:
        raise SidecarRefError("the `$ref` files of the sidecar nest too deep", path) from exc


def read_file(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SidecarParseError(f"cannot read the file: {exc}", path) from exc


def _resolve(data: bytes, path: Path, root: Path, stack: tuple[Path, ...]) -> Any:
    return _resolve_node(parse_yaml_bytes(data, path), path, root, stack)


def _resolve_node(node: Any, path: Path, root: Path, stack: tuple[Path, ...]) -> Any:
    if isinstance(node, list):
        return [_resolve_node(item, path, root, stack) for item in node]
    if not isinstance(node, dict):
        return node
    if _REF not in node:
        return {key: _resolve_node(value, path, root, stack) for key, value in node.items()}

    def refuse(rule: str, message: str) -> SidecarRefError:
        return SidecarRefError(f"{rule}: `$ref` {node[_REF]!r}: {message}", path, (rule,))

    if set(node) != {_REF, "sha256"}:
        raise refuse("V-format.composition-1", f"a directive must have exactly the keys `$ref` and `sha256`, found {sorted(map(str, node))}")
    reference, expected = node[_REF], node["sha256"]
    if not isinstance(reference, str) or not reference:
        raise refuse("V-format.composition-1", "the value of `$ref` must be a file path string")
    if not isinstance(expected, str) or not HEX64.fullmatch(expected):
        raise refuse("V-format.composition-2", "`sha256` must be a string of 64 lowercase hexadecimal characters")
    target = lexical_path(path.parent / reference)
    if not target.is_relative_to(root):
        raise refuse("V-format.composition-4", f"the target is outside the sidecar root {root}")
    if target in stack:
        cycle = " -> ".join(str(item) for item in (*stack, target))
        raise refuse("V-format.composition-1", f"cycle in the composition: {cycle}")
    if not target.is_file():
        raise refuse("V-format.composition-1", f"the target {target} does not exist")
    data = read_file(target)
    found = hashlib.sha256(data).hexdigest()
    if found != expected:
        raise refuse("V-format.composition-2", f"`sha256` does not match the target {target} (the file has {found}, the directive has {expected})")
    return _resolve(data, target, root, (*stack, target))
