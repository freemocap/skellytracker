"""The catalog of the pipeline files (pipeline.file, Behaviour items 6 and 7).

    list_pipelines()      # each pipeline file of the two roots
    get_pipeline(key)    # the entry of `<key>` or of the pin `<key>==<version>`

The roots are the package root `core/model_zoo/pipelines/`, `<user root>/pipelines/` and the folder
`pipelines/` of the root of each model source (`list_model_sources` of the detector catalog). The user
root is the user root of the detector catalog. The catalog takes each file `*.pipeline.yaml`
directly in a root. It does not read a sub-folder.

The key of a file is `<pipeline_id>@<source.name>`. The catalog reads the key with a plain YAML
parse, so it also lists a file that does not load, with the reason. It does not list a file with no
plain parse or with no `pipeline_id`: it writes one log line for that file.

The key rules are the rules of the detector catalog, with its helpers: the newest `source.version`
of a key wins in PEP 440 order, `<key>==<version>` pins a version, and the source name
`skellytracker` is reserved for the package root. When two files have the same key and the same
version, the list shows both files, and `get_pipeline` raises an error that names both paths.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

from skellytracker.core.detectors import sources
from skellytracker.core.detectors.catalog import (
    DEFAULT_CHANNELS,
    RESERVED_SOURCE,
    DetectorNotFoundError,
    resolve_user_root,
    select_entry,
    text_or,
)
from skellytracker.core.model_spec.errors import SidecarParseError
from skellytracker.core.model_spec.landmark_schemas import PACKAGE_SIDECAR_ROOT
from skellytracker.core.model_spec.resolution import lexical_path, read_yaml
from skellytracker.core.pipelines._runtime.resolve import MISSING_DEPENDENCY, resolve
from skellytracker.core.pipelines.loading import load_pipeline_file
from skellytracker.core.pipelines.warnings import PipelineWarning

logger = logging.getLogger(__name__)

PIPELINES_FOLDER = "pipelines"
PACKAGE_PIPELINE_ROOT = PACKAGE_SIDECAR_ROOT / PIPELINES_FOLDER
PATTERN = "*.pipeline.yaml"


class PipelineNotFoundError(KeyError):
    """The catalog has no pipeline with this key, or no pipeline with the pinned version."""


class PipelineUnavailableError(RuntimeError):
    """The pipeline file of the key does not load, or two files have the key and the version."""


@dataclass(frozen=True)
class PipelineEntry:
    """One pipeline file of the catalog.

    An entry is available when its file passes each load check, and each ONNX file and each extra
    that its nodes need is present. `superseded` is true when the catalog has a newer
    `source.version` of the key. `warnings` holds the warnings that are known before a start. An
    entry that is unavailable only because of a `missing_dependency` warning still loads.
    """

    key: str
    version: str
    path: Path
    description: str
    available: bool
    unavailable_reason: str | None = None
    superseded: bool = False
    warnings: tuple[PipelineWarning, ...] = ()
    source: str = sources.BUILTIN_SOURCE
    """The name of the model source that holds the file: `skellytracker` (the package), `user` (the user root) or a name of `list_model_sources`."""
    name: str = ""
    """The name of the pipeline for people. It is empty when the file gives none."""
    channel: str = "builtin"
    """`builtin`, `prod`, `experimental` or `user`: the kind of the source."""
    needs_execution_provider: bool | None = None
    """True when a run must give `execution_provider` (`V-pipeline.running-8`): an `onnx_model` node of the file has none.

    False when a run needs no `execution_provider`: each `onnx_model` node has its own, or the file
    has no `onnx_model` node. None when the file does not pass the load checks. `check_pipeline`
    gives the same flag in `PipelineCheck.needs_execution_provider`.
    """


def _version_order(entry: PipelineEntry) -> tuple[int, Version]:
    """The order of the detector catalog. Its helper takes only a sidecar, so this module has a copy."""
    try:
        return 1, Version(entry.version)
    except InvalidVersion:
        return 0, Version("0")


def _read(path: Path, is_package_root: bool) -> PipelineEntry | None:
    """Return the entry of a file from a plain parse, before its load checks (`_check`), or None for a file with no `pipeline_id`."""
    try:
        top = read_yaml(path.read_bytes(), path)
    except (OSError, SidecarParseError) as exc:
        top = exc
    if not isinstance(top, dict) or not isinstance(top.get("pipeline_id"), str):
        logger.warning("the pipeline catalog does not list %s: it has no plain parse with a `pipeline_id`", path)
        return None
    source: dict[Any, Any] = top["source"] if isinstance(top.get("source"), dict) else {}
    source_name, version = text_or(source.get("name"), "unknown"), text_or(source.get("version"), "unknown")
    reason = None
    if source_name == RESERVED_SOURCE and not is_package_root:
        reason = f"the source name `{RESERVED_SOURCE}` is reserved for the package root; this file is in {path.parent}"
    return PipelineEntry(f"{top['pipeline_id']}@{source_name}", version, path, text_or(top.get("description"), ""), reason is None, reason, name=text_or(top.get("name"), ""))


def _check(entry: PipelineEntry, user_root: Path) -> PipelineEntry:
    """Do the load checks of the file of an entry of `_read`, and return the entry with their result."""
    if not entry.available:
        return entry
    try:
        resolved = resolve(load_pipeline_file(entry.path), user_root)
    except (ValueError, OSError) as exc:  # a `pydantic.ValidationError` is a `ValueError`
        return replace(entry, available=False, unavailable_reason=" ".join(str(exc).split()))
    if _version_order(entry)[0] == 0:
        return replace(entry, available=False, unavailable_reason=f"source.version {entry.version!r} is not a PEP 440 version")
    # A pipeline with a file or an extra that is absent is unavailable, but it loads (ADR-V7GZ item 7).
    missing = [warning.message for warning in resolved.warnings if warning.code == MISSING_DEPENDENCY]
    return replace(
        entry, warnings=resolved.warnings, needs_execution_provider=resolved.needs_execution_provider,
        available=not missing, unavailable_reason="; ".join(missing) or None,
    )


def list_pipelines(user_root: Path | str | None = None) -> list[PipelineEntry]:
    """Return each pipeline file of the roots, sorted by key, with the newest version of a key first.

    `user_root` is the user root, as for `list_detectors`. An older version of a key is in the list,
    with `superseded=True`.
    """
    user = resolve_user_root(user_root)
    return [_check(entry, user) for entry in scan_pipelines(user_root)]


def scan_pipelines(user_root: Path | str | None) -> list[PipelineEntry]:
    """Return the entries of `list_pipelines` before the load checks of the files."""
    package_root, user = lexical_path(PACKAGE_PIPELINE_ROOT), resolve_user_root(user_root)
    places = {package_root: (sources.BUILTIN_SOURCE, "builtin"), user / PIPELINES_FOLDER: (sources.USER_SOURCE, "user")}
    for source in sources.list_model_sources(user_root):
        places.setdefault(source.root / PIPELINES_FOLDER, (source.name, source.channel))
    by_key: dict[str, list[PipelineEntry]] = {}
    for root, (source_name, channel) in places.items():
        for path in sorted(root.glob(PATTERN)) if root.is_dir() else ():
            if (entry := _read(path, is_package_root=root == package_root)) is not None:
                by_key.setdefault(entry.key, []).append(replace(entry, source=source_name, channel=channel))
    result: list[PipelineEntry] = []
    for key in sorted(by_key):
        versions = sorted(by_key[key], key=_version_order, reverse=True)  # a stable sort: the package root is first
        default = next((entry for entry in versions if entry.channel in DEFAULT_CHANNELS), versions[0])  # pipeline.file, Behaviour item 6
        # two files of the selected version both show, so that a load by the key names both paths
        result.extend(replace(entry, superseded=_version_order(entry) != _version_order(default)) for entry in versions)
    return result


def get_pipeline(key: str, user_root: Path | str | None = None) -> PipelineEntry:
    """Return the entry of `<key>` (the newest version of the channels `builtin` and `prod`) or of the pin `<key>==<version>`.

    Raise `PipelineNotFoundError` when the catalog does not have it. Raise
    `PipelineUnavailableError` when two files have the key and the version, or when the file does
    not load. An entry that is unavailable only because of a `missing_dependency` warning comes
    back: a load gives the warning, and a start fails (pipeline.running, Behaviour item 8). A load
    by path does not use this function, so it always works.
    """
    entries = scan_pipelines(user_root)
    try:
        found: PipelineEntry = select_entry(key, entries)
    except DetectorNotFoundError as exc:
        raise PipelineNotFoundError(*exc.args) from None
    same = [entry for entry in entries if (entry.key, entry.version) == (found.key, found.version)]
    if len(same) > 1:
        paths = " and ".join(str(entry.path) for entry in same)
        raise PipelineUnavailableError(f"two pipeline files have the key {found.key} and the version {found.version}: {paths}")
    found = _check(found, resolve_user_root(user_root))
    if not found.available and not any(warning.code == MISSING_DEPENDENCY for warning in found.warnings):
        raise PipelineUnavailableError(f"{found.key} is unavailable: {found.unavailable_reason}")
    return found


__all__ = [
    "PACKAGE_PIPELINE_ROOT",
    "PipelineEntry",
    "PipelineNotFoundError",
    "PipelineUnavailableError",
    "get_pipeline",
    "list_pipelines",
    "scan_pipelines",
]
