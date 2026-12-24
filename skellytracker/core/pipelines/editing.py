"""What an editor of pipeline files needs: the facts of the format, each problem of a config, and a safe save.

    pipeline_format()                    # what a new or edited pipeline can hold
    pipeline_problems(config)            # each reason why the config cannot be saved
    open_pipeline_for_edit(key)          # the config of a file of the user, or a copy of an other pipeline
    save_pipeline(config, replaces=...)  # `<user root>/pipelines/<pipeline_id>.pipeline.yaml`

A save writes only directly in the folder `pipelines/` of the user root, so no pipeline of the package or of a model
source can change. It does each check itself, whatever the editor checked before.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml
from packaging.version import InvalidVersion, Version
from pydantic import ValidationError

from skellytracker.core.detectors import sources
from skellytracker.core.detectors.catalog import (
    DEFAULT_CHANNELS,
    RESERVED_SOURCE,
    list_detectors,
    resolve_user_root,
)
from skellytracker.core.errors import EpRequestError
from skellytracker.core.pipelines._runtime.resolve import resolve
from skellytracker.core.pipelines.catalog import (
    PIPELINES_FOLDER,
    PipelineEntry,
    PipelineNotFoundError,
    scan_pipelines,
)
from skellytracker.core.pipelines.config import PipelineConfig
from skellytracker.core.pipelines.loading import (
    IMPLEMENTED_VERSIONS,
    export_pipeline,
    load_pipeline,
    read_pipeline_file,
)
from skellytracker.core.pipelines.node_types import BY_TYPE
from skellytracker.core.pipelines.params import (
    FRAME,
    FRAME_PORTS,
    INSTANCE_TYPES,
    NAME,
    OUTPUT_TYPES,
    RESERVED_NODE_ID,
    SOURCE_NAME,
    VARIADIC,
)
from skellytracker.core.pipelines.structure import PipelineProblem, structure_problems

FIRST_VERSION = "0.1.0"
MAX_ID_LENGTH = 100
"""The file name and its folder must stay under the path limit of Windows (260 characters)."""
_DEVICE_NAMES = {"con", "prn", "aux", "nul", *(f"{port}{number}" for port in ("com", "lpt") for number in range(1, 10))}
VERSION_PATTERN = r"^[0-9]+(\.[0-9]+)*(-?(a|b|rc|alpha|beta)\.?[0-9]+)?$"
"""The version numbers that an editor accepts. Each one is a PEP 440 version, which is what the catalog compares."""
_RULE = re.compile(r"(V-[a-z_.]+-\d+): (.*)", re.DOTALL)
_NODE = re.compile(r"([a-z][a-z0-9_-]*)[:.]")
_SAVE_LOCK = threading.Lock()


@dataclass(frozen=True)
class PipelineFormat:
    """The facts that an editor needs before it can ask for a check. `new_pipeline` is an empty pipeline of the user."""

    frame: str = FRAME
    frame_ports: dict[str, str] = field(default_factory=lambda: dict(FRAME_PORTS))
    output_types: dict[str, str] = field(default_factory=lambda: dict(OUTPUT_TYPES))
    previous_frame_types: tuple[str, ...] = INSTANCE_TYPES
    reserved_node_ids: tuple[str, ...] = (RESERVED_NODE_ID, FRAME)
    name_pattern: str = NAME
    source_name_pattern: str = SOURCE_NAME
    reserved_source_names: tuple[str, ...] = (RESERVED_SOURCE,)
    version_pattern: str = VERSION_PATTERN
    new_pipeline: dict[str, Any] = field(default_factory=lambda: {
        "schema_version": IMPLEMENTED_VERSIONS[-1], "pipeline_id": "new-pipeline",
        "source": {"name": sources.USER_SOURCE, "version": FIRST_VERSION}, "nodes": [], "outputs": {}})


def pipeline_format() -> PipelineFormat:
    return PipelineFormat()


@dataclass(frozen=True)
class PipelineModel:
    """A model that a node can use. `key` has a version pin when a key with no pin does not select the model."""

    key: str
    name: str
    sizes: tuple[str, ...]


def list_pipeline_models(user_root: Path | str | None = None) -> list[PipelineModel]:
    """Return the models for the `model_param` of a node type (`NodeTypeInfo`), also those that a run must download first."""
    return [
        PipelineModel(entry.key if entry.channel in DEFAULT_CHANNELS else f"{entry.key}=={entry.version}", entry.display_name,
                      tuple(dict.fromkeys(artifact.size for artifact in entry.artifacts)))
        for entry in list_detectors(user_root) if entry.artifacts and not entry.superseded
    ]


# ---------------------------------------------------------------------------------------------
# The problems
# ---------------------------------------------------------------------------------------------


def pipeline_problems(data: Mapping[str, Any], *, user_root: Path | str | None = None) -> list[PipelineProblem]:
    """Return each problem that stops a save of `data`. A load stops at the first one; this function does not.

    The checks that need the sidecars run only when no other problem is there, and give one problem.
    """
    try:
        config = PipelineConfig.model_validate(dict(data))
    except ValidationError as exc:
        fields = [_field_problem(error, data) for error in exc.errors(include_url=False, include_context=False) if error["loc"]]
        return fields + _graph_problems(data)
    problems = _file_problems(config, user_root)
    if not problems:
        try:
            resolve(config, user_root)
        except (ValueError, OSError) as exc:
            problems.append(_problem(" ".join(str(exc).split()), config))
    return problems


def _field_problem(error: Any, data: Mapping[str, Any]) -> PipelineProblem:
    location = list(error["loc"])
    node_id = None
    if location[0] == "nodes" and len(location) > 1:
        node = data["nodes"][location[1]]
        node_id = node.get("id") if isinstance(node, Mapping) and isinstance(node.get("id"), str) else None
        # pydantic puts the node type after the index, and `params` is a word of the file and not of the editor
        location = [part for part in location[2:] if part != "params" and part not in BY_TYPE]
    where = ".".join(str(part) for part in location)
    prefix = f"{node_id}: " if node_id else ""
    return PipelineProblem(f"{prefix}{where}{': ' if where else ''}{error['msg']}", None, node_id)


def _graph_problems(data: Mapping[str, Any]) -> list[PipelineProblem]:
    """The structural problems of a config that the model refuses. A node with a refused param has no `params` in these checks."""
    nodes = []
    for raw in data["nodes"] if isinstance(data.get("nodes"), list) else ():
        kind = BY_TYPE.get(raw.get("type")) if isinstance(raw, Mapping) and isinstance(raw.get("type"), str) else None
        if kind is None or not isinstance(raw.get("id"), str):
            return []
        items = list if VARIADIC in kind.inputs else dict
        inputs = raw.get("inputs", items())
        if not isinstance(inputs, items) or not all(isinstance(ref, str) for ref in (inputs if items is list else inputs.values())):
            return []
        try:
            params = kind.Params.model_validate(raw.get("params") or {})
        except ValidationError:
            params = None
        nodes.append(SimpleNamespace(id=raw["id"], type=kind.type, inputs=inputs, params=params))
    outputs = data.get("outputs")
    outputs = {name: ref for name, ref in outputs.items() if isinstance(ref, str)} if isinstance(outputs, Mapping) else {}
    return list(structure_problems(SimpleNamespace(nodes=nodes, outputs=outputs, instrumentation=SimpleNamespace(timing_spans=(), taps=()))))


def _problem(text: str, config: PipelineConfig) -> PipelineProblem:
    """The problem of an error of a load check: its rule ID, and the node that the text names first."""
    match = _RULE.search(text)
    message = match[2] if match else text
    named = _NODE.match(message)
    node_id = named[1] if named and named[1] in {node.id for node in config.nodes} else None
    return PipelineProblem(message, match[1] if match else None, node_id)


def _file_problems(config: PipelineConfig, user_root: Path | str | None) -> list[PipelineProblem]:
    """The rules for a file of the user that a load by path does not check."""
    from skellytracker.core.eps import load_catalog

    found = []
    if config.schema_version not in IMPLEMENTED_VERSIONS:
        found.append(PipelineProblem(f"this release does not load schema_version {config.schema_version!r}; it loads {list(IMPLEMENTED_VERSIONS)}", "V-pipeline.file-1"))
    if config.pipeline_id in _DEVICE_NAMES:
        found.append(PipelineProblem(f"Windows does not allow a file with the name {config.pipeline_id!r}. Use an other pipeline_id."))
    if len(config.pipeline_id) > MAX_ID_LENGTH:
        found.append(PipelineProblem(f"the pipeline_id has {len(config.pipeline_id)} characters; the limit is {MAX_ID_LENGTH}"))
    if config.source.name == RESERVED_SOURCE:
        found.append(PipelineProblem(f"the source name {RESERVED_SOURCE!r} is reserved for the pipelines of SkellyTracker"))
    try:
        Version(config.source.version)
    except InvalidVersion:
        found.append(PipelineProblem(f"the source version {config.source.version!r} is not a version number, for example {FIRST_VERSION}"))
    key, folder = f"{config.pipeline_id}@{config.source.name}", _folder(user_root)
    for other in scan_pipelines(user_root):
        if other.key == key and other.path.parent != folder and other.channel != "builtin":
            found.append(PipelineProblem(f"the model source {other.source!r} has a pipeline with the key {key}. Use an other pipeline_id or source name."))
            break
    for node in config.nodes:
        if node.type == "onnx_model" and node.params.execution_provider is not None:
            try:
                load_catalog().check_options(node.params.execution_provider, node.params.ep_options)
            except EpRequestError as exc:
                found.append(PipelineProblem(f"{node.id}: {exc}", None, node.id))
    return found


# ---------------------------------------------------------------------------------------------
# Open and save
# ---------------------------------------------------------------------------------------------


class PipelineInvalidError(ValueError):
    """The pipeline has problems, so it was not saved."""

    def __init__(self, problems: list[PipelineProblem]) -> None:
        super().__init__("; ".join(map(str, problems)))
        self.problems = problems


class PipelineExistsError(FileExistsError):
    """The user has a file with this `pipeline_id`, and the caller did not name its content. `sha256` is the hash of that file."""

    def __init__(self, file_name: str, sha256: str) -> None:
        super().__init__(f"{file_name} is already in your pipelines")
        self.file_name, self.sha256 = file_name, sha256


@dataclass(frozen=True)
class EditablePipeline:
    """A config for an editor. `file_sha256` is the hash of the file of the user, or None for a copy of an other pipeline."""

    config: dict[str, Any]
    file_sha256: str | None
    has_comments: bool = False
    """The file of the user has comments. A save writes the file again without them."""


@dataclass(frozen=True)
class SavedPipeline:
    key: str
    version: str
    path: Path
    sha256: str
    """The next `save_pipeline(replaces=...)` of the same editor gives it."""


def _folder(user_root: Path | str | None) -> Path:
    return resolve_user_root(user_root) / PIPELINES_FOLDER


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def open_pipeline_for_edit(key: str, *, user_root: Path | str | None = None) -> EditablePipeline:
    """Return the config of the pipeline `<key>` or `<key>==<version>` for an editor.

    A file directly in the folder of the user opens as it is, also when it does not load, so that the user can repair it.
    Each other pipeline opens as a copy with a free `pipeline_id`, the source `user` and the version `0.1.0`.
    """
    entries = scan_pipelines(user_root)
    entry = find_entry(key, entries)
    if entry.path.parent == _folder(user_root):
        sha256 = _sha256(entry.path)
        data = read_pipeline_file(entry.path)
        if not isinstance(data.get("nodes"), list):
            raise ValueError(f"{entry.path.name} has no list of nodes")
        # shortcut: a ` #` inside a quoted text also counts; the warning is then a false alarm.
        has_comments = re.search(r"(^|\s)#", entry.path.read_text(encoding="utf-8"), re.MULTILINE) is not None
        return EditablePipeline(data, sha256, has_comments)
    data = export_pipeline(load_pipeline(entry.path, user_root=user_root), user_root=user_root)
    taken = {other.key.partition("@")[0] for other in entries}
    base = f"{data['pipeline_id'][:MAX_ID_LENGTH - 8]}-copy"
    data["pipeline_id"] = next(name for name in (base, *(f"{base}-{number}" for number in range(2, len(taken) + 3))) if name not in taken)
    data["name"] = f"{data.get('name') or entry.key.partition('@')[0]} (copy)"
    data["source"] = {"name": sources.USER_SOURCE, "version": FIRST_VERSION}
    return EditablePipeline(data, None)


def find_entry(key: str, entries: list[PipelineEntry]) -> PipelineEntry:
    """Return the entry of `<key>==<version>`, or the entry of `<key>` that is not superseded, in each channel.

    `get_pipeline` finds a file of the user only by its version (pipeline.file, Behaviour item 6). An application that shows
    the pipelines to its user follows the choice by its key, because the version changes when the user edits the file.
    """
    name, _, version = key.partition("==")
    for entry in entries:
        if entry.key == name and (entry.version == version if version else not entry.superseded):
            return entry
    raise PipelineNotFoundError(f"the pipeline {key} is not on this computer")


def save_pipeline(data: Mapping[str, Any], *, replaces: str | None = None, user_root: Path | str | None = None) -> SavedPipeline:
    """Save `data` as a pipeline file of the user. An error leaves each file as it was.

    `replaces` is the hash of the file that the caller means to replace. Raise `PipelineExistsError` when the file has an
    other content: the caller then asks its user. Raise `PipelineInvalidError` when the pipeline has problems.
    """
    if problems := pipeline_problems(data, user_root=user_root):
        raise PipelineInvalidError(problems)
    config = load_pipeline(data, user_root=user_root)
    text = yaml.safe_dump(export_pipeline(config, user_root=user_root), sort_keys=False, allow_unicode=True, width=1000).encode()
    name, folder = f"{config.pipeline_id}.pipeline.yaml", _folder(user_root)
    with _SAVE_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        current = _sha256(folder / name)
        if current is not None and current != replaces:
            raise PipelineExistsError(name, current)
        # The catalog does not read a sub-folder, so no other program sees the file before its load checks passed.
        with tempfile.TemporaryDirectory(dir=folder, prefix=".saving-") as temporary:
            candidate = Path(temporary) / name
            with candidate.open("wb") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            load_pipeline(candidate, user_root=user_root)
            os.replace(candidate, folder / name)
    return SavedPipeline(f"{config.pipeline_id}@{config.source.name}", config.source.version, folder / name, hashlib.sha256(text).hexdigest())


__all__ = [
    "EditablePipeline",
    "PipelineExistsError",
    "PipelineFormat",
    "PipelineInvalidError",
    "PipelineModel",
    "PipelineProblem",
    "SavedPipeline",
    "find_entry",
    "list_pipeline_models",
    "open_pipeline_for_edit",
    "pipeline_format",
    "pipeline_problems",
    "save_pipeline",
]
