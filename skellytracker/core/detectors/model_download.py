"""The download of ONNX files for an application: the plan, then the download (decision T0C1 items 8 and 9).

    plan = plan_model_download(["yolox-person@openmmlab-exporter"])   # no network
    ...the application shows `plan.items`, `plan.total_bytes`, `plan.hosts` and `plan.licenses`...
    download_models(plan, progress=..., cancel=...)                    # only after its user accepts

The plan holds each ONNX file of the named models that is not on this system and that has an
address. The address of a file is the `url` of its artifact, else the place of its sidecar in a
repository: a sidecar of the package is in the repository `prod` at its pinned commit `revision`,
and a sidecar of a repository source is at the commit of the last refresh. A sidecar of a folder
has no address. `download_models` writes each file to the download folder
(`artifacts.download_path`) and checks it against the `sha256` of its sidecar. Nothing else in the
package calls it: a session downloads no file of a source.
"""
from __future__ import annotations

import json
import urllib.parse
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skellytracker.core.detectors import sources
from skellytracker.core.detectors.catalog import (
    DetectorEntry,
    get_detector,
    load_detector_sidecar,
)


class ArtifactDownloadError(RuntimeError):
    """The download of an ONNX artifact failed, or its bytes do not have the hash of the sidecar.

    `code` is the code of the failed download (`offline`, `http-error`, `hash-mismatch` or `disk-full`), or None
    for an other cause, for example an archive with no ONNX file.
    """

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class DownloadCancelledError(RuntimeError):
    """The caller set the `cancel` of `download_models`. The partial file stays, and the next call resumes it."""


ModelRequest = str | tuple[str, str | None, str | None]
"""A key or a pin `<key>==<version>`: each file of the model. Or `(key, size, precision)`, where None is each one."""


@dataclass(frozen=True)
class ModelDownloadItem:
    """One ONNX file to download. `bytes` is None when no list gives the size. `path` is the file that the download writes."""

    key: str
    version: str
    size: str
    precision: str
    filename: str
    url: str
    url_sha256: str
    sha256: str
    bytes: int | None
    path: Path


@dataclass(frozen=True)
class ModelDownloadPlan:
    """The files to download, and the facts for the prompt of an application.

    `total_bytes` is None when the size of an item is not known. `hosts` are the host names of the
    addresses. `licenses` gives `(key, id of the model license)` for each model with an item.
    `no_address` names each file that is not present and has no address, as `<key>:<filename>`.
    """

    items: tuple[ModelDownloadItem, ...]
    total_bytes: int | None
    hosts: tuple[str, ...]
    licenses: tuple[tuple[str, str], ...]
    no_address: tuple[str, ...]


def _place(entry: DetectorEntry, found: dict[str, sources.ModelSourceEntry]) -> tuple[str, dict[str, Any]] | None:
    """The address of the root of the sidecar in a repository, and the size of each ONNX file there by its path."""
    if entry.source == sources.BUILTIN_SOURCE:
        from skellytracker.core.eps.catalog import load_catalog

        prod = found.get("prod")
        if prod is None or prod.revision is None:
            return None
        sizes = {row["path"]: row["bytes"] for row in load_catalog().data["models"]}
        return f"{sources.HUGGING_FACE}{prod.repository}/resolve/{prod.revision}/", sizes
    source = found.get(entry.source)
    if source is None or source.repository is None or source.commit is None:
        return None
    try:
        sizes = json.loads((source.root / sources.STATE_FILE).read_text(encoding="utf-8")).get("files") or {}
    except (OSError, ValueError, AttributeError):
        sizes = {}
    return f"{sources.HUGGING_FACE}{source.repository}/resolve/{source.commit}/", sizes if isinstance(sizes, dict) else {}


def plan_model_download(models: Iterable[ModelRequest], user_root: Path | str | None = None) -> ModelDownloadPlan:
    """Return the plan for the ONNX files of `models` that are not on this system. It uses no network.

    Raise `DetectorNotFoundError` for an unknown key and `DetectorUnavailableError` for a sidecar
    that does not load. A file beside its sidecar with a wrong hash is in no list: the catalog
    gives its reason.
    """
    found = {source.name: source for source in sources.list_model_sources(user_root)}
    items: dict[Path, ModelDownloadItem] = {}
    licenses: dict[str, str] = {}
    no_address: list[str] = []
    for request in models:
        key, size, precision = (request, None, None) if isinstance(request, str) else request
        entry = get_detector(key, user_root)
        sidecar = load_detector_sidecar(key, user_root)
        place = _place(entry, found)
        for artifact in entry.artifacts:
            if artifact.downloaded or size not in (None, artifact.size) or precision not in (None, artifact.precision):
                continue
            spec = sidecar.sizes[artifact.size].onnx.precision_artifacts[artifact.precision]
            if spec.url is not None and spec.url_sha256 is not None:
                url, url_sha256, known = spec.url, spec.url_sha256, None
            elif place is not None and artifact.path.parent != entry.sidecar_path.parent:  # not a bad file beside the sidecar
                relative = (entry.sidecar_path.parent / artifact.filename).relative_to(entry.sidecar_root).as_posix()
                url, url_sha256, known = place[0] + urllib.parse.quote(relative), artifact.sha256, place[1].get(relative)
            else:
                if artifact.path.parent != entry.sidecar_path.parent:
                    no_address.append(f"{entry.key}:{artifact.filename}")
                continue
            items[artifact.path] = ModelDownloadItem(
                entry.key, entry.version, artifact.size, artifact.precision, artifact.filename, url, url_sha256,
                artifact.sha256, known if isinstance(known, int) else None, artifact.path,
            )
            licenses[entry.key] = sidecar.license.model.id
    rows = tuple(items.values())
    total = None if any(item.bytes is None for item in rows) else sum(item.bytes for item in rows)
    hosts = tuple(sorted({urllib.parse.urlsplit(item.url).hostname or "" for item in rows}))
    return ModelDownloadPlan(rows, total, hosts, tuple(sorted(licenses.items())), tuple(no_address))


def download_models(
    plan: ModelDownloadPlan,
    *,
    progress: Callable[[ModelDownloadItem, int], None] | None = None,
    cancel: Any = None,
    opener: Any = None,
) -> tuple[Path, ...]:
    """Download each item of `plan`. Return the files. Call it only after the user of the application accepts the plan.

    `progress(item, bytes_of_the_item)` runs after each chunk. `cancel` is an object with `is_set()`,
    for example a `threading.Event`: when it is set, the download raises `DownloadCancelledError`,
    and the partial file stays for the next call. The download checks `cancel` between two chunks,
    in a wait before a new attempt, in the hash check of the downloaded bytes and in the wait for a
    download of an other thread or process. A failure raises `ArtifactDownloadError`: its `code` is
    `offline`, `http-error`, `hash-mismatch` or `disk-full`, or None. Each file before the failure
    stays. A file that an other process downloaded is not downloaded again. `plan.items` is the
    only part of the plan that it reads: a copy of a plan with some of its items downloads those.
    """
    from skellytracker.core.detectors.generic.download import (
        download_artifact,
        download_lock,
    )
    from skellytracker.core.eps._download import CancelledError
    from skellytracker.core.model_spec import artifacts
    from skellytracker.core.model_spec.model import ArtifactSpec

    done = []
    for item in plan.items:
        try:
            with download_lock(item.path, cancel):
                if not (item.path.is_file() and artifacts.file_sha256(item.path) == item.sha256):
                    spec = ArtifactSpec(filename=item.filename, sha256=item.sha256, url=item.url, url_sha256=item.url_sha256)
                    download_artifact(spec, item.path, opener=opener, cancel=cancel, progress=None if progress is None else lambda have, item=item: progress(item, have))
        except CancelledError as error:
            raise DownloadCancelledError(f"the download of {item.filename} was cancelled") from error
        done.append(item.path)
    return tuple(done)


__all__ = ["ArtifactDownloadError", "DownloadCancelledError", "ModelDownloadItem", "ModelDownloadPlan", "ModelRequest", "download_models", "plan_model_download"]
