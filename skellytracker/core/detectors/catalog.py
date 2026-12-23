"""The catalog of the `detectors` entry point: the models that this host can list.

    list_detectors()        # each sidecar of the sidecar roots, and the entries with no sidecar
    describe_detector(key)  # the sizes, the ports, the params and the point names of one entry

The sidecar roots are the package root `core/model_zoo/` and the user root. Each root has the
storage layout of the sidecar spec. Each folder name of the layout is lower case, also on a file
system that ignores the case. The catalog finds the sidecars of a root with the discovery rule of
the spec. It does not follow a symlink out of a root, so a Hugging Face snapshot folder is a root.

The key of a sidecar is `<model_id>@<source.name>`. A model with no sidecar has the key
`<detector_type>@skellytracker`. `<key>==<version>` pins a version, in each channel. A key with no
version gives the newest version, in PEP 440 order, of the channels `builtin` and `prod` only: a
sidecar of the channel `experimental` or `user` needs a pin, or the `sidecar_sha256` of a pipeline
node. The other versions are superseded (format.file_layout, Selection; decision T0C1 items 6 and 7).

An artifact of a sidecar is available when its ONNX file is present with the `sha256` of the
sidecar, and also when it has a `url` and no file: the host downloads it when a session needs it.
`ArtifactEntry.downloaded` tells the two cases apart. An artifact with no `url` and no file is
unavailable. An `onnx` entry is available when one artifact or more is available.

This module imports no detector module. A static table names the classes with no sidecar.
"""
from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

import platformdirs
from packaging.version import InvalidVersion, Version

from skellytracker.core.detectors import sources
from skellytracker.core.model_spec import artifacts
from skellytracker.core.model_spec.artifacts import HashCache, check_artifact_hash
from skellytracker.core.model_spec.errors import SidecarError
from skellytracker.core.model_spec.landmark_schemas import (
    PACKAGE_SIDECAR_ROOT,
    LandmarkSchemaRegistry,
    load_landmark_schema_registry,
)
from skellytracker.core.model_spec.loader import load_sidecar
from skellytracker.core.model_spec.model import SidecarModel
from skellytracker.core.model_spec.resolution import (
    lexical_path,
    read_file,
    read_yaml,
)
from skellytracker.core.model_spec.sections import unimplemented_sections

logger = logging.getLogger(__name__)

USER_ROOT_VARIABLE = "SKELLYTRACKER_USER_ROOT"
RESERVED_SOURCE = "skellytracker"
"""The `source.name` of the package root. A sidecar with this name in another root is unavailable."""

Category = Literal["onnx", "mediapipe", "calibration"]


class DetectorNotFoundError(KeyError):
    """The catalog has no entry with this key, or no entry with the pinned version."""


class DetectorUnavailableError(RuntimeError):
    """The sidecar of the entry cannot load. The message names the section, the version or the rule."""


@dataclass(frozen=True)
class ArtifactEntry:
    """One ONNX file of a model: one size and one precision.

    `downloaded` is true when the file is present with the `sha256` of the sidecar, beside the
    sidecar or in the download folder. An artifact is available when it is downloaded, and also
    when it has a `url` and no file: the host downloads it when a session needs it. `path` is then
    the file in the download folder that the download writes. An artifact with no `url` and no
    file is unavailable. A file beside the sidecar with a different hash is unavailable.
    """

    size: str
    precision: str
    filename: str
    sha256: str
    path: Path
    available: bool
    unavailable_reason: str | None = None
    downloaded: bool = False


@dataclass(frozen=True)
class DetectorEntry:
    """One entry of the `detectors` list.

    An `onnx` entry is available when its sidecar loads, the package runs each spec section that it
    uses, and one or more of its artifacts are available (`ArtifactEntry`). `key`,
    `version` and `sidecar_sha256` are the three values that a run records in its output metadata.
    `role` selects the generic detector of the entry.
    """

    key: str
    category: Category
    display_name: str
    available: bool
    unavailable_reason: str | None = None
    version: str | None = None
    superseded: bool = False
    role: tuple[str, ...] = ()
    sidecar_path: Path | None = None
    sidecar_root: Path | None = None
    sidecar_sha256: str | None = None
    artifacts: tuple[ArtifactEntry, ...] = ()
    source: str = sources.BUILTIN_SOURCE
    """The name of the model source that holds the sidecar: `skellytracker` (the package), `user` (the user root) or a name of `list_model_sources`."""
    channel: str = "builtin"
    """`builtin`, `prod`, `experimental` or `user`: the kind of the source. The place of the file gives it, not the sidecar."""

    def artifact(self, size: str, precision: str) -> ArtifactEntry:
        """Return the artifact of one size and one precision. An unknown size is an error, not a fallback."""
        for artifact in self.artifacts:
            if (artifact.size, artifact.precision) == (size, precision):
                return artifact
        found = [f"{artifact.size}/{artifact.precision}" for artifact in self.artifacts]
        raise ValueError(f"no artifact {size}/{precision} in {self.key!r}; it has {found}")


@dataclass(frozen=True)
class Port:
    name: str
    direction: Literal["input", "output"]
    port_type: str


@dataclass(frozen=True)
class DetectorDescription:
    """The details of one entry. An entry with no sidecar, or with a sidecar that does not load, has only `entry`.

    `sizes` maps each size to its precisions. The first size is the default. `ports` are the ports
    of an `onnx_model` node of this model. `params` holds the node params whose defaults come from
    the sidecar: `size`, and `object_decode` for an object detector.
    """

    entry: DetectorEntry
    sizes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    ports: tuple[Port, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    point_names: tuple[str, ...] = ()


# ---------------------------------------------------------------------------------------------
# The entries with no sidecar
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticDetector:
    """A model with no sidecar. `module` and `class_name` name its class. The catalog does not import it."""

    detector_type: str
    category: Category
    display_name: str
    module: str
    class_name: str

    @property
    def key(self) -> str:
        return f"{self.detector_type}@{RESERVED_SOURCE}"


_MEDIAPIPE = "skellytracker.core.detectors.keypoint_detectors.mediapipe"
_CALIBRATION = "skellytracker.core.detectors.keypoint_detectors"
STATIC_DETECTORS: tuple[StaticDetector, ...] = (
    StaticDetector("mediapipe_pose", "mediapipe", "MediaPipe Pose", f"{_MEDIAPIPE}.body.mediapipe_pose_detector", "MediapipePoseKeypointDetector"),
    StaticDetector("mediapipe_hand", "mediapipe", "MediaPipe Hands", f"{_MEDIAPIPE}.hands.mediapipe_hand_detector", "MediapipeHandKeypointDetector"),
    StaticDetector("mediapipe_face", "mediapipe", "MediaPipe Face", f"{_MEDIAPIPE}.face.mediapipe_face_detector", "MediapipeFaceKeypointDetector"),
    StaticDetector("charuco", "calibration", "Charuco board", f"{_CALIBRATION}.charuco.charuco_detector", "CharucoDetector"),
    StaticDetector("aruco", "calibration", "ArUco markers", f"{_CALIBRATION}.aruco.aruco_detector", "ArucoDetector"),
)


def _missing_extra(category: Category) -> str | None:
    """Return why the Python package of a category is not installed, else None.

    Each `find_spec` call has a literal name, so a frozen build finds the name.
    """
    if category == "mediapipe" and find_spec("mediapipe") is None:
        return "the extra `mediapipe` is not installed (`pip install skellytracker[mediapipe]`)"
    if category == "calibration" and find_spec("cv2") is None:
        return "the package `opencv-contrib-python` is not installed"
    if category == "onnx" and find_spec("onnxruntime") is None:
        return "the package `onnxruntime` is not installed"
    return None


def static_entries() -> list[DetectorEntry]:
    """Return the entries with no sidecar."""
    entries = []
    for static in STATIC_DETECTORS:
        reason = _missing_extra(static.category)
        entries.append(DetectorEntry(static.key, static.category, static.display_name, reason is None, reason))
    return entries


# ---------------------------------------------------------------------------------------------
# Roots and discovery
# ---------------------------------------------------------------------------------------------


def resolve_user_root(user_root: Path | str | None = None) -> Path:
    """Return the user root: the argument, then `SKELLYTRACKER_USER_ROOT`, then the default.

    The default is `platformdirs.user_data_dir("skellytracker", appauthor=False)` + `/models`.
    """
    if user_root is not None:
        return lexical_path(user_root)
    if from_environment := os.environ.get(USER_ROOT_VARIABLE):
        return lexical_path(from_environment)
    return Path(platformdirs.user_data_dir("skellytracker", appauthor=False)) / "models"


def discover_sidecars(sidecar_root: Path) -> list[tuple[Path, dict[Any, Any], bytes]]:
    """Return the path, the top-level mapping and the bytes of each sidecar in a root.

    Implements: format.file_layout

    A `.yaml` file is a sidecar when its top level has `schema_version` and a `model_id` that is
    equal to the file name without `.yaml`. This function reads each file with a plain YAML parse,
    so the catalog also lists a sidecar that the loader refuses, with the reason.
    """
    found = []
    for path in sorted(sidecar_root.rglob("*.yaml")):
        try:
            data = read_file(path)
            top = read_yaml(data, path)
        except SidecarError:
            continue
        if isinstance(top, dict) and "schema_version" in top and top.get("model_id") == path.stem:
            found.append((path, top, data))
    return found


@dataclass
class _Sidecar:
    """One discovered sidecar file. `reason` tells why the sidecar itself is not usable."""

    path: Path
    root: Path
    key: str
    version: str
    display_name: str
    sha256: str
    model: SidecarModel | None = None
    reason: str | None = None
    superseded: bool = False
    source: str = sources.BUILTIN_SOURCE
    channel: str = "builtin"


def text_or(value: Any, default: str) -> str:
    """Return a field of a file that no rule checked yet, or `default` when it is not a text."""
    return value if isinstance(value, str) and value else default


def _read_sidecar(path: Path, top: dict[Any, Any], data: bytes, root: Path, schemas: LandmarkSchemaRegistry, is_package_root: bool) -> _Sidecar:
    source = top.get("source") if isinstance(top.get("source"), dict) else {}
    source_name = text_or(source.get("name"), "unknown")
    found = _Sidecar(
        path=path,
        root=root,
        key=f"{top['model_id']}@{source_name}",
        version=text_or(source.get("version"), "unknown"),
        display_name=text_or(top.get("display_name"), str(top["model_id"])),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    if source_name == RESERVED_SOURCE and not is_package_root:
        found.reason = f"the source name `{RESERVED_SOURCE}` is reserved for the package root; this sidecar is in {root}"
        return found
    try:
        found.model = load_sidecar(path, root, landmark_schemas=schemas)
    except SidecarError as exc:
        found.reason = str(exc)
        return found
    if missing := unimplemented_sections(found.model):
        found.reason = f"the sidecar uses spec sections that this release does not implement: {', '.join(missing)}"
    elif extra := _missing_extra("onnx"):
        found.reason = extra
    return found


def _version_order(found: _Sidecar) -> tuple[int, Version]:
    try:
        return 1, Version(found.version)
    except InvalidVersion:
        return 0, Version("0")


def scan_sidecar_roots(
    user_root: Path | str | None = None,
    *,
    package_root: Path = PACKAGE_SIDECAR_ROOT,
    other_roots: Sequence[Path] = (),
) -> list[_Sidecar]:
    """Return each sidecar of the roots, sorted by key, with the newest version of a key first.

    The root order is the package root, the user root, the root of each model source
    (`sources.list_model_sources`), then `other_roots`. An item of `other_roots` is a local folder or
    the top folder of a Hugging Face snapshot. Each sidecar gets the `source` and the `channel` of
    its root: `skellytracker` and `builtin` for the package root, `user` and `user` for the user root
    and for an item of `other_roots`.

    The result stays in a cache of the process. Its key holds the roots and the path, the time and the size of each
    `.yaml` file of each root, so a new, changed or removed file gives a new scan (ADR-MH5F). A caller must not change
    the items of the list.
    """
    user = resolve_user_root(user_root)
    places = {lexical_path(package_root): (sources.BUILTIN_SOURCE, "builtin"), user: (sources.USER_SOURCE, "user")}
    for source in sources.list_model_sources(user_root):
        places.setdefault(source.root, (source.name, source.channel))
    for other in other_roots:
        places.setdefault(lexical_path(other), (sources.USER_SOURCE, "user"))
    cache_key = (user, lexical_path(package_root), _missing_extra("onnx"),
                 tuple((root, place, _yaml_stats(root)) for root, place in places.items()))
    if (cached := _SCANS.get(cache_key)) is not None:
        return list(cached)
    schemas = load_landmark_schema_registry(user)
    by_version: dict[tuple[str, str], list[_Sidecar]] = {}
    for root, (source_name, channel) in places.items():
        if not root.is_dir():
            continue
        for path, top, data in discover_sidecars(root):
            found = _read_sidecar(path, top, data, root, schemas, is_package_root=root == lexical_path(package_root))
            found.source, found.channel = source_name, channel
            by_version.setdefault((found.key, found.version), []).append(found)

    by_key: dict[str, list[_Sidecar]] = {}
    for (key, version), group in by_version.items():
        first = group[0]
        if len({found.sha256 for found in group}) > 1:
            paths = " and ".join(str(found.path) for found in group)
            first.reason = f"two sidecars have the key {key} and the version {version}, with different bytes: {paths}"
        if first.reason is None and _version_order(first)[0] == 0:
            first.reason = f"source.version {version!r} is not a PEP 440 version"
        by_key.setdefault(key, []).append(first)

    result: list[_Sidecar] = []
    for key in sorted(by_key):
        versions = sorted(by_key[key], key=_version_order, reverse=True)
        default = next((found for found in versions if found.channel in DEFAULT_CHANNELS), versions[0])
        for found in versions:
            found.superseded = found is not default
        if len({found.root for group_key, group in by_version.items() if group_key[0] == key for found in group}) > 1:
            logger.info("the key %s is in more than one sidecar root; the catalog uses %s", key, versions[0].path)
        result.extend(versions)
    if len(_SCANS) >= _SCAN_CACHE_SIZE:
        _SCANS.pop(next(iter(_SCANS)))
    _SCANS[cache_key] = result
    return list(result)


_SCAN_CACHE_SIZE = 8  # the scans of the last roots; a test makes a new root for each test
_SCANS: dict[tuple[Any, ...], list[_Sidecar]] = {}


def _yaml_stats(root: Path) -> tuple[tuple[str, int, int], ...]:
    """The path, the modification time in ns and the size of each `.yaml` file of a root, but not of a link with no target."""
    if not root.is_dir():
        return ()
    return tuple(sorted((str(path), stat.st_mtime_ns, stat.st_size) for path in root.rglob("*.yaml") if path.exists() for stat in (path.stat(),)))


# ---------------------------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------------------------


def _artifacts(found: _Sidecar, cache: HashCache) -> tuple[ArtifactEntry, ...]:
    """Return the capability of each artifact. A user can copy only some sizes or precisions.

    The file of an artifact is beside its sidecar. With no file there, it is the file of the bundled
    folder (`artifacts.bundled_path`). With no file there, it is the file of the download folder
    (`artifacts.download_path`): the host writes a `url` artifact there, and `download_models` writes
    each file there.
    """
    entries = []
    for size, size_spec in found.model.sizes.items():
        for precision, artifact in size_spec.onnx.precision_artifacts.items():
            file, root = found.path.parent / artifact.filename, found.root
            beside = file.is_file()
            if not beside and (bundled := artifacts.bundled_path(found.key, found.version, artifact.filename)) is not None:
                file, root, beside = bundled, artifacts.bundled_root(), True  # read only, as a file beside the sidecar
            elif not beside:
                file, root = artifacts.download_path(found.key, found.version, artifact.filename), artifacts.download_root()
            reason, downloaded = found.reason, False
            if reason is not None:
                pass
            elif file.is_file():
                failure = check_artifact_hash(file, root, artifact.sha256, cache)
                downloaded = failure is None
                if failure is not None and (beside or artifact.url is None):  # the host downloads a bad file of a `url` artifact again
                    reason = str(failure)
            elif artifact.url is None:
                reason = (f"the ONNX file {artifact.filename} is not on this system. `plan_model_download` gives its address "
                          "when a model source has the file")
            entries.append(ArtifactEntry(size, precision, artifact.filename, artifact.sha256, file, reason is None, reason, downloaded))
    return tuple(entries)


def sidecar_entry(found: _Sidecar, cache: HashCache) -> DetectorEntry:
    """Return the entry of a sidecar of `scan_sidecar_roots`. It checks the hash of each ONNX file that is present."""
    artifacts = () if found.model is None else _artifacts(found, cache)
    reason = found.reason
    if reason is None and not any(artifact.available for artifact in artifacts):
        first = artifacts[0]
        reason = f"no ONNX file of this model is available; {first.size}/{first.precision}: {first.unavailable_reason}"
    return DetectorEntry(
        key=found.key,
        category="onnx",
        display_name=found.display_name,
        available=reason is None,
        unavailable_reason=reason,
        version=found.version,
        superseded=found.superseded,
        role=() if found.model is None else tuple(found.model.role),
        sidecar_path=found.path,
        sidecar_root=found.root,
        sidecar_sha256=found.sha256,
        artifacts=artifacts,
        source=found.source,
        channel=found.channel,
    )


def list_detectors(user_root: Path | str | None = None, *, full_hash: bool = False) -> list[DetectorEntry]:
    """Return each entry of the catalog: the sidecars of the roots, then the entries with no sidecar.

    `user_root` is the user root. With None, the root is `SKELLYTRACKER_USER_ROOT`, else the
    default of `resolve_user_root`. `full_hash=True` hashes each ONNX file again and does not use
    the hash check cache. A superseded version of a key is in the list, with `superseded=True`.
    """
    cache = HashCache(full_hash=full_hash)
    entries = [sidecar_entry(found, cache) for found in scan_sidecar_roots(user_root)]
    cache.save()
    return entries + static_entries()


def split_key(key: str) -> tuple[str, str | None]:
    """Split `<key>==<version>` into the key and the pinned version, or None with no pin."""
    name, separator, version = key.partition("==")
    return name, (version if separator else None)


def _same_version(left: str, right: str) -> bool:
    try:
        return Version(left) == Version(right)
    except InvalidVersion:
        return left == right


DEFAULT_CHANNELS = ("builtin", "prod")
"""The channels of a reference with no version and no hash (format.file_layout, Selection step 3)."""


def select_entry(key: str, candidates: Sequence[Any], sha256: str | None = None) -> Any:
    """Return the item of `candidates` that a reference names (format.file_layout, Selection).

    An item has `key`, `version` and `channel`, and the items of one key are in the order newest
    version first. `sha256` is the hash of a reference, for example `sidecar_sha256` of a pipeline
    node: an item gives its hash as `sha256` or `sidecar_sha256`. The order is: the hash, in each
    version and each channel, or in the pinned version; else the pinned version, in each channel;
    else the newest version of the channels `builtin` and `prod`. Raise `DetectorNotFoundError`
    when no item is selected.
    """
    name, pin = split_key(key)
    with_key = [item for item in candidates if item.key == name]
    if not with_key:
        raise DetectorNotFoundError(f"the catalog has no entry {name!r}; it has {sorted({item.key for item in candidates})}")
    pool = with_key if pin is None else [item for item in with_key if item.version is not None and _same_version(item.version, pin)]
    if sha256 is not None:
        for item in pool:
            if sha256 in (getattr(item, "sha256", None), getattr(item, "sidecar_sha256", None)):
                return item
        raise DetectorNotFoundError(f"no sidecar of {key!r} has the SHA-256 {sha256}; the catalog has the versions {[item.version for item in with_key]}")
    if pin is not None:
        if pool:
            return pool[0]
        raise DetectorNotFoundError(f"the catalog has no version {pin!r} of {name!r}; it has {[item.version for item in with_key]}")
    for item in with_key:
        if getattr(item, "channel", "builtin") in DEFAULT_CHANNELS:
            return item
    found = [f"{item.version} ({item.channel})" for item in with_key]
    raise DetectorNotFoundError(
        f"the catalog has no version of {name!r} in the channels `builtin` and `prod`; it has {found}. "
        f"Pin a version, for example {name}=={with_key[0].version}"
    )


def _selected(key: str, user_root: Path | str | None, full_hash: bool) -> tuple[DetectorEntry, SidecarModel | None]:
    """Return the entry of a reference and its sidecar model. It builds only this entry, so it hashes only the files of this model."""
    found = select_entry(key, [*scan_sidecar_roots(user_root), *static_entries()])
    if isinstance(found, DetectorEntry):
        return found, None
    cache = HashCache(full_hash=full_hash)
    entry = sidecar_entry(found, cache)
    cache.save()
    return entry, found.model


def get_detector(key: str, user_root: Path | str | None = None, *, full_hash: bool = False) -> DetectorEntry:
    """Return the entry of `<key>` (the newest version of the channels `builtin` and `prod`) or of the pin `<key>==<version>`.

    Raise `DetectorNotFoundError` when the catalog does not have it.
    """
    return _selected(key, user_root, full_hash)[0]


def load_detector_sidecar(key: str, user_root: Path | str | None = None) -> SidecarModel:
    """Return the spec model of an `onnx` entry. This function does not read an ONNX file.

    Raise `DetectorUnavailableError` when the sidecar is not usable. The message names the section,
    the version or the rule. Raise `DetectorNotFoundError` when no sidecar has the key.
    """
    found = select_entry(key, scan_sidecar_roots(user_root))
    if found.reason is not None:
        raise DetectorUnavailableError(f"{found.key} is unavailable: {found.reason}")
    return found.model


# ---------------------------------------------------------------------------------------------
# describe_detector
# ---------------------------------------------------------------------------------------------

_IMAGE = Port("image", "input", "image")
_BOXES_IN = Port("boxes", "input", "boxes")
_BOXES_OUT = Port("boxes", "output", "boxes")
_KEYPOINTS = Port("keypoints", "output", "keypoints")


def model_ports(model: SidecarModel) -> tuple[Port, ...]:
    """Return the ports that an `onnx_model` node of this model uses, from its `role`."""
    if "object_detector" in model.role:
        keypoints = (_KEYPOINTS,) if "keypoint_detector" in model.role else ()
        return (_IMAGE, _BOXES_OUT, *keypoints)
    if model.keypoint.estimator_type == "bottom_up":
        return (_IMAGE, _KEYPOINTS)
    return (_IMAGE, _BOXES_IN, _KEYPOINTS)


def describe_detector(key: str, user_root: Path | str | None = None, *, full_hash: bool = False) -> DetectorDescription:
    """Return the sizes, the precisions, the ports, the params and the point names of one entry.

    `key` is `<key>` or the pin `<key>==<version>`. `entry.sidecar_sha256` is the SHA-256 of the
    sidecar file. Raise `DetectorNotFoundError` when the catalog does not have the key.
    """
    entry, model = _selected(key, user_root, full_hash)
    if model is None:
        return DetectorDescription(entry)
    params: dict[str, Any] = {"size": model.default_size}
    if model.object is not None:
        params["object_decode"] = model.object.decode.model_dump(exclude_none=True)
    return DetectorDescription(
        entry=entry,
        sizes={size: tuple(spec.onnx.precision_artifacts) for size, spec in model.sizes.items()},
        ports=model_ports(model),
        params=params,
        point_names=() if model.keypoint is None else tuple(model.keypoint.point_names),
    )


__all__ = [
    "STATIC_DETECTORS",
    "ArtifactEntry",
    "DetectorDescription",
    "DetectorEntry",
    "DetectorNotFoundError",
    "DetectorUnavailableError",
    "Port",
    "StaticDetector",
    "describe_detector",
    "get_detector",
    "list_detectors",
    "load_detector_sidecar",
    "resolve_user_root",
    "scan_sidecar_roots",
    "select_entry",
    "sidecar_entry",
    "static_entries",
    "text_or",
]
