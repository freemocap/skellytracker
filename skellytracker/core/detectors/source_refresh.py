"""The refresh of a repository source: the list and the YAML files of a Hugging Face repository (decision T0C1 items 3 and 4).

    refresh_model_source("prod")    # the one call of this module, and the only one that uses the network

A refresh reads the head commit of the repository and the file list of that commit. It downloads
each `.yaml` file that the root of the source does not hold with the same content: the sidecars,
their fragments and the pipeline files. It checks each file against the id of the list: the git
blob id, or the SHA-256 of a file in LFS. It deletes a `.yaml` file of the root that the list no
longer has, and the folders that are then empty. It downloads no ONNX file. It writes the commit, the time and the size of each `.onnx`
file of the list (`files`, for the download plan) to `source.json` of the root: a repository source with no such file is "not fetched" (`ModelSourceEntry.commit` is None).

An application calls it only after its user accepts the refresh. Nothing else in the package calls
it. The addresses are https only, and the module uses the standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from skellytracker.core.detectors import sources
from skellytracker.core.detectors.sources import ModelSourceEntry, ModelSourceError
from skellytracker.core.eps._download import DownloadError, https_opener

MAX_FILE_BYTES = 1 << 20
"""A `.yaml` file of a repository that is larger is refused: no sidecar and no pipeline file is that large."""
MAX_FILES = 5000
_NEXT = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
_HEX = {40: re.compile(r"[0-9a-f]{40}"), 64: re.compile(r"[0-9a-f]{64}")}

Get = Callable[[str], tuple[bytes, str | None]]


@dataclass(frozen=True)
class SourceRefreshResult:
    """The result of `refresh_model_source`: the commit, and the paths of the root that changed."""

    source: str
    commit: str
    downloaded: tuple[str, ...]
    deleted: tuple[str, ...]
    unchanged: int


def http_get(url: str) -> tuple[bytes, str | None]:
    """Return the body of an https address and the address of the next page of a list, or None."""
    if not url.startswith(sources.HUGGING_FACE):
        raise ModelSourceError(f"not an address of Hugging Face: {url}")
    try:
        with https_opener().open(url, timeout=60) as response:
            following = _NEXT.search(response.headers.get("Link") or "")
            return response.read(MAX_FILE_BYTES * 8 + 1), following.group(1) if following else None
    except DownloadError as error:  # a redirect to an address that is not https
        raise ModelSourceError(str(error)) from error


def blob_id(data: bytes) -> str:
    """The git blob id of the bytes of a file."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _safe(path: object, suffix: str = ".yaml") -> bool:
    if not isinstance(path, str) or not path.endswith(suffix) or "\\" in path or ":" in path:
        return False
    parts = PurePosixPath(path).parts
    return bool(parts) and not PurePosixPath(path).is_absolute() and all(part not in ("", ".", "..") and not part.startswith(".") for part in parts)


def _listed(repository: str, commit: str, get: Get) -> tuple[dict[str, tuple[int, str]], dict[str, int]]:
    """Each safe `.yaml` path of the commit, with the length of its id (40: git blob id, 64: SHA-256 of LFS) and the id.

    The second value is the size in bytes of each safe `.onnx` path of the commit.
    """
    found: dict[str, tuple[int, str]] = {}
    models: dict[str, int] = {}
    url: str | None = f"{sources.HUGGING_FACE}api/models/{repository}/tree/{commit}?recursive=true&limit=1000"
    while url is not None:
        body, url = get(url)
        rows = json.loads(body)
        if not isinstance(rows, list):
            raise ModelSourceError(f"the file list of {repository} is not a list")
        for row in rows:
            if not isinstance(row, dict) or row.get("type") != "file":
                continue
            if _safe(row.get("path"), ".onnx") and isinstance(row.get("size"), int) and len(models) < MAX_FILES:
                models[row["path"]] = row["size"]
            if not _safe(row.get("path")):
                continue
            if not isinstance(row.get("size"), int) or row["size"] > MAX_FILE_BYTES:
                raise ModelSourceError(f"the file {row['path']} of {repository} is larger than {MAX_FILE_BYTES} bytes")
            lfs = row.get("lfs") if isinstance(row.get("lfs"), dict) else {}
            identity = lfs.get("oid") or row.get("oid")
            if not isinstance(identity, str) or len(identity) not in _HEX or not _HEX[len(identity)].fullmatch(identity):
                raise ModelSourceError(f"the file {row['path']} of {repository} has no content id in the list")
            found[row["path"]] = (len(identity), identity)
        if len(found) > MAX_FILES:
            raise ModelSourceError(f"{repository} has more than {MAX_FILES} `.yaml` files")
    return found, models


def _identity(data: bytes, length: int) -> str:
    return blob_id(data) if length == 40 else hashlib.sha256(data).hexdigest()


def _write(file: Path, data: bytes) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=file.parent, suffix=".tmp")
    with os.fdopen(handle, "wb") as stream:
        stream.write(data)
    os.replace(temporary, file)


def refresh_model_source(name: str, user_root: Path | str | None = None, *, get: Get = http_get) -> SourceRefreshResult:
    """Make the root of a repository source hold the `.yaml` files of the head commit of its repository.

    `name` is a name of `list_model_sources`. Raise `ModelSourceError` for an unknown name, for a
    `folder` source, and for a list or a file that is not valid. A file with a wrong content id
    stops the refresh before a write: the root then keeps each file and `source.json` of the
    refresh before. An `OSError` of the network also leaves the root as it was.
    """
    found = {source.name: source for source in sources.list_model_sources(user_root)}
    if name not in found or found[name].repository is None:
        raise ModelSourceError(f"{name!r} is not a repository source; the repository sources are {sorted(n for n, s in found.items() if s.repository)}")
    source: ModelSourceEntry = found[name]
    head = json.loads(get(f"{sources.HUGGING_FACE}api/models/{source.repository}/revision/main")[0])
    commit = head.get("sha") if isinstance(head, dict) else None
    if not isinstance(commit, str) or not _HEX[40].fullmatch(commit):
        raise ModelSourceError(f"{source.repository} gives no head commit")
    listed, models = _listed(source.repository, commit, get)

    # The names on the disk. A file system that ignores the case also finds a file by an old name (`Model.yaml` for `model.yaml`).
    present = {file.relative_to(source.root).as_posix(): file for file in source.root.rglob("*.yaml")} if source.root.is_dir() else {}
    new: dict[str, bytes] = {}
    unchanged = 0
    for path, (length, identity) in listed.items():
        local = present.get(path)
        if local is not None and local.is_file() and local.stat().st_size <= MAX_FILE_BYTES and _identity(local.read_bytes(), length) == identity:
            unchanged += 1
            continue
        data = get(f"{sources.HUGGING_FACE}{source.repository}/resolve/{commit}/{urllib.parse.quote(path)}")[0]
        if _identity(data, length) != identity:
            raise ModelSourceError(f"the file {path} of {source.repository} does not have the content id {identity} of the list")
        new[path] = data
    stale = sorted(present.keys() - listed.keys())

    for path in stale:  # before the writes: the old name can be the name of a new file in an other case
        file = present[path]
        file.unlink()
        for folder in file.parents:
            if folder == source.root or any(folder.iterdir()):
                break
            folder.rmdir()
    for path, data in new.items():
        _write(source.root / path, data)
    state = {"repository": source.repository, "commit": commit, "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"), "files": models}
    _write(source.root / sources.STATE_FILE, json.dumps(state, indent=2).encode())
    return SourceRefreshResult(name, commit, tuple(sorted(new)), tuple(stale), unchanged)


__all__ = ["SourceRefreshResult", "refresh_model_source"]
