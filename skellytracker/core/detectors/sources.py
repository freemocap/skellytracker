"""The model sources: the places that hold sidecars, pipeline files and ONNX files (decision T0C1).

    list_model_sources()                          # the sources of the project, then the sources of the user
    add_model_source("lab", folder="D:/models")   # a local folder
    add_model_source("lab-hf", repository="owner/name")   # a Hugging Face model repository, or its address
    remove_model_source("lab")

The sources of the project are in the package file `core/model_zoo/model_sources.yaml`: `prod` and
`experimental`. The sources of the user are in the file `sources.yaml` beside the user root. A person
can also edit that file. These functions use no network.

Each source has a root: a local folder in the storage layout, with a folder `pipelines/` for its
pipeline files. The root of a `folder` source is that folder. The root of a `repository` source is
`sources/<name>/` beside the user root: it holds the files of the repository that a download wrote
(`refresh_model_source` of `source_refresh.py` writes its `.yaml` files).
The detector catalog and the pipeline catalog scan each root that exists. `channel` is `prod`,
`experimental` or `user`. The catalogs give `builtin` for the package root and `user` for the user root.

The rules of the sources (decision T0C1):

- The package holds only the sidecars and the pipeline files of the built-in pipelines. Each other
  sidecar, pipeline file and ONNX file is in a repository.
- A source is a local folder or a Hugging Face repository. No other web address is a source.
- A repository holds no index file and no hash file: its list comes from the file-list API, at one
  commit. The package does not use `huggingface_hub`.
- The start of an application uses no network.
- The place of a file gives its channel. A sidecar has no channel field.
- A source holds pipeline files in the same way as sidecars. A refresh gets each sidecar that a
  pipeline of the source pins, and the download plan of the pipeline gives the ONNX files of these
  sidecars.
- `model_sources.yaml` gives one commit of `prod`, as `revision`. The ONNX files of the built-in
  pipelines download from that commit. The list of each repository reads the head commit. The
  history of `prod` must not be squashed. `files` of `prod` gives the size of each of these files, for the
  download plan. The sidecars hold their hashes (decision 6NEN).
- The landmark schema registry does not read the root of a source. For now, a sidecar of a source
  can use only a landmark schema of the package. A sidecar with an other schema is not usable.
- The model manager of MediaPipe downloads a task file as before, with no hash check, no prompt and
  no row in `model_sources.yaml`.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from skellytracker.core.model_spec.landmark_schemas import PACKAGE_SIDECAR_ROOT
from skellytracker.core.model_spec.resolution import lexical_path

PROJECT_SOURCES_FILE = PACKAGE_SIDECAR_ROOT / "model_sources.yaml"
USER_SOURCES_FILE = "sources.yaml"
SOURCES_FOLDER = "sources"
STATE_FILE = "source.json"
HUGGING_FACE = "https://huggingface.co/"
BUILTIN_SOURCE = "skellytracker"
USER_SOURCE = "user"
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_REVISION = re.compile(r"[0-9a-f]{40}")


class ModelSourceError(ValueError):
    """A model source is not valid: its name, its folder, its repository or its file."""


@dataclass(frozen=True)
class ModelSourceEntry:
    """One model source. Exactly one of `folder` and `repository` is given.

    `revision` is the pinned commit of a repository, or None. `root` is the local folder that the
    catalogs scan. It can be absent: a repository with no download has no root folder yet.
    `commit` and `fetched_at` are the commit and the UTC time of the last refresh of a repository
    (`refresh_model_source`). They are None for a folder, and for a repository that is not fetched.
    `files` is the size of each ONNX file at `revision` by its path, only for a source of the project.
    """

    name: str
    channel: str
    root: Path
    folder: Path | None = None
    repository: str | None = None
    revision: str | None = None
    commit: str | None = None
    fetched_at: str | None = None
    files: dict[str, int] = field(default_factory=dict)


def _beside_user_root(user_root: Path | str | None) -> Path:
    from skellytracker.core.detectors.catalog import (
        resolve_user_root,  # the catalog imports this module
    )

    return resolve_user_root(user_root).parent


def _rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ModelSourceError(f"the sources file {path} does not parse: {exc}") from None
    rows = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(rows, dict) or not all(isinstance(name, str) and isinstance(row, dict) for name, row in rows.items()):
        raise ModelSourceError(f"the sources file {path} must hold a mapping `sources` of a name to a mapping")
    return rows


def _source(name: str, row: dict[str, Any], channel: str, beside: Path) -> ModelSourceEntry:
    folder, repository, revision = row.get("folder"), row.get("repository"), row.get("revision")
    if not _NAME.fullmatch(name):
        raise ModelSourceError(f"the source name {name!r} must be lower-case letters, digits and `-`")
    if (folder is None) == (repository is None):
        raise ModelSourceError(f"the source {name!r} must give exactly one of `folder` and `repository`")
    if unknown := set(row) - {"folder", "repository", "revision"} - ({"files"} if channel != USER_SOURCE else set()):
        raise ModelSourceError(f"the source {name!r} has unknown fields: {sorted(unknown)}")
    if repository is not None:
        if isinstance(repository, str) and repository.startswith(HUGGING_FACE):  # the address form
            repository = repository[len(HUGGING_FACE) :].rstrip("/")
        if not isinstance(repository, str) or not _REPOSITORY.fullmatch(repository):
            raise ModelSourceError(f"the repository of the source {name!r} must be `<owner>/<name>` of Hugging Face; it is {repository!r}")
        if revision is not None and not (isinstance(revision, str) and _REVISION.fullmatch(revision)):
            raise ModelSourceError(f"the revision of the source {name!r} must be a full commit id of 40 hex digits")
        root = beside / SOURCES_FOLDER / name
        try:
            state = json.loads((root / STATE_FILE).read_text(encoding="utf-8"))
            commit, fetched_at = str(state["commit"]), str(state["fetched_at"])
        except (OSError, ValueError, KeyError, TypeError):
            commit = fetched_at = None  # not fetched
        return ModelSourceEntry(name, channel, root, None, repository, revision, commit, fetched_at, row.get("files") or {})
    if not isinstance(folder, str) or not Path(folder).is_absolute() or revision is not None:
        raise ModelSourceError(f"the folder of the source {name!r} must be an absolute path, with no `revision`; it is {folder!r}")
    return ModelSourceEntry(name, channel, lexical_path(folder), lexical_path(folder))


def list_model_sources(user_root: Path | str | None = None) -> list[ModelSourceEntry]:
    """Return the sources of the project, then the sources of the user in the order of their file.

    `user_root` is the user root, as for `list_detectors`. Raise `ModelSourceError` when a file is
    not valid. A source of the user cannot have the name of a source of the project.
    """
    beside = _beside_user_root(user_root)
    project = _rows(PROJECT_SOURCES_FILE)
    found = [_source(name, row, name, beside) for name, row in project.items()]
    for name, row in _rows(beside / USER_SOURCES_FILE).items():
        if name in project or name in (BUILTIN_SOURCE, USER_SOURCE):
            raise ModelSourceError(f"the source name {name!r} is reserved")
        found.append(_source(name, row, "user", beside))
    return found


def _write(beside: Path, rows: dict[str, dict[str, Any]]) -> None:
    beside.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=beside, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump({"sources": rows}, stream, sort_keys=False)
    os.replace(temporary, beside / USER_SOURCES_FILE)


def add_model_source(
    name: str, *, folder: Path | str | None = None, repository: str | None = None, user_root: Path | str | None = None
) -> ModelSourceEntry:
    """Add a source of the user to `sources.yaml` and return it. Give a local folder or a Hugging Face repository.

    Raise `ModelSourceError` for a name that a source has, for a reserved name, for a folder that
    is not an existing folder, and for a repository that is not `<owner>/<name>`. It uses no network.
    """
    beside = _beside_user_root(user_root)
    if name in {source.name for source in list_model_sources(user_root)} | {BUILTIN_SOURCE, USER_SOURCE}:
        raise ModelSourceError(f"a source has the name {name!r}, or the name is reserved")
    row: dict[str, Any] = {"repository": repository} if folder is None else {"folder": str(Path(folder).absolute()), "repository": repository}
    row = {field: value for field, value in row.items() if value is not None}
    source = _source(name, row, "user", beside)
    if source.folder is not None and not source.folder.is_dir():
        raise ModelSourceError(f"the folder of the source {name!r} is not an existing folder: {source.folder}")
    _write(beside, _rows(beside / USER_SOURCES_FILE) | {name: row})
    return source


def remove_model_source(name: str, user_root: Path | str | None = None) -> None:
    """Remove a source of the user from `sources.yaml`. It deletes no model file. An unknown name is a `ModelSourceError`."""
    beside = _beside_user_root(user_root)
    rows = _rows(beside / USER_SOURCES_FILE)
    if name not in rows:
        raise ModelSourceError(f"the user has no source {name!r}; the sources of the user are {sorted(rows)}")
    del rows[name]
    _write(beside, rows)


__all__ = ["ModelSourceEntry", "ModelSourceError", "add_model_source", "list_model_sources", "remove_model_source"]
