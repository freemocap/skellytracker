#!/usr/bin/env python3
"""Check the EP catalog of ``skellytracker/core/eps/``, and write its lock.

Usage::

    uv run --locked python tools/ep_catalog.py --check
    uv run python tools/ep_catalog.py --refresh [--cache DIR]

``--check`` uses no network. It fails when:

- ``ort_core.version`` of ``ep_lock.yaml`` is not the ``onnxruntime`` pin of ``pyproject.toml`` and
  of ``uv.lock``, or ``ort_core.windows`` is not the pin of its distribution;
- the three OSes do not have one exact ONNX Runtime release (``X.Y.Z``, without the build number of Windows), or
  an ONNX Runtime entry of ``override-dependencies`` is not the same as the entry of ``dependencies``;
- a package of the ``ep-`` groups has two versions, on two OSes or in two groups;
- the ``ort`` claim of a ``ready`` pack does not hold this ONNX Runtime version. A ``field-test`` pack can be behind;
- ``content_sha256`` of ``ep_lock.yaml`` is not the hash of the other content: a person edited the file;
- ``catalog_revision`` of ``ep_lock.yaml`` is not the revision of ``ep_catalog.yaml``: run
  ``--refresh`` after each change of the catalog;
- ``ep_catalog.yaml`` holds ``ort_core`` or ``indexes``, or a pack row holds ``package``, ``version``,
  ``index`` or ``dependency_wheels``: the versions are only in ``pyproject.toml`` (ADR-J6N5 item 3);
- a pack names no ``group``, or its ``group`` is not a dependency group of ``pyproject.toml`` whose name
  starts with ``ep-``, or an entry of the group is not one exact pin (``name==version``; a local version such
  as ``1.0.0+rocm10.2.0`` is exact), or an ``ep-`` group has no pack;
- ``ep_lock.yaml`` does not agree with ``uv.lock``: ``uv.lock`` has no wheel for an entry of a group, or a
  lock row does not hold the wheels of its group in the order of the group, each with the package, the
  version, the file name, the URL and the index of ``uv.lock``, and its sha256 when ``uv.lock`` gives one.
  Then run ``uv lock`` and ``--refresh`` (the skill ``change-ep-versions``);
- the lock has no row for a pack on a platform of the catalog that its ``library`` map names;
- a row of ``newer_versions`` (the claim for a newer pack version) has no
  exact version above the pack version or no ``ort`` claim, or it has a key other than ``version``,
  ``ort`` and ``dependency_wheels``, or a dependency package that the pack does not have;
- a wheel of the lock has no ``https`` URL, no sha256 of 64 hex characters or no sizes, or a lock row
  has no library path;
- two packs with one ``ep_name`` have different ``exclusive_group`` values, or a pack has none;
- a platform of the catalog is a macOS platform: macOS has no pack;
- a reserved EP key has a user pack row (``packs``), or an EP key that is not reserved has no
  ``options.allowed`` map;
- a plugin EP key has no pack and no ``windows_ml`` platform, or a ``windows_ml`` row has no ``ep_name``
  (ADR-XSE7);
- a ``status`` of an EP row or a pack row is not ``ready``, ``test`` or ``field-test`` (ADR-Z5X7);
- an allow-list holds ``device_id``, or an allowed value is not a list of strings or ``positive-int``;
- a hardware class has no ``id``, no ``ranking_evidence`` or a candidate that is not an EP key that a
  request can name, or two hardware classes have one ``id``;
- a successor of a key of ``legacy_keys`` is not an EP key that a request can name.

``--refresh`` uses the network. Only this mode writes ``ep_lock.yaml``. It reads ``pyproject.toml`` and
``uv.lock``. Run ``uv lock`` first. For each pack and each platform of the catalog that the
``library`` map of the pack names, it takes each entry of the ``group`` of the pack whose marker fits the
platform, in the order of the group, and the wheel of that entry in ``uv.lock`` (the ``cp313`` wheel when
``uv.lock`` has one for each Python). A pack holds only the entries of its group, not their dependencies.
When ``uv.lock`` gives the sha256 and the size of a wheel, the tool reads only the file list of the wheel,
with HTTP range requests. When ``uv.lock`` gives no sha256 (an index that gives none), the tool downloads
the wheel to the cache folder (default: a temporary folder) and writes the sha256 of the bytes. It refuses
a URL that is not ``https`` and a downloaded file whose sha256 is not the sha256 of ``uv.lock``. It also
writes ``ort_core`` (the ONNX Runtime pins of ``uv.lock``) and ``indexes`` (the indexes of ``pyproject.toml``).
It also writes the path of the EP library in the pack, the folders of the Windows DLLs of the
dependency wheels, and the Linux libraries to preload: the ``preload_own`` libraries of the plugin wheel,
then the libraries of the dependency wheels. A ``preload_dependencies`` list of the pack replaces the second
part: only those libraries of the dependency wheels, in order (an empty list: none). The Linux preload
list is not verified.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import tempfile
import tomllib
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path

import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from skellytracker.core.eps.catalog import EpCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]
EPS = REPO_ROOT / "skellytracker" / "core" / "eps"
PLATFORM_PATTERNS = {"win_amd64": r"win_amd64", "manylinux_x86_64": r"(?:(?:manylinux[0-9_]+_x86_64\.)*manylinux_\d+_\d+_x86_64|linux_x86_64)"}
# A wheel of this package name is for one GPU architecture of AMD: its lock row gets `device`, and an install takes only one of them
DEVICE_WHEEL = re.compile(r"rocm-sdk-device-(gfx[0-9a-z]+)")
PYTHON_TAG = "cp313"  # the Python of `requires-python`; a page with one wheel for each Python gives this one
EXACT_VERSION = r"\d+(\.\d+)+(\+[a-z0-9]+(\.[a-z0-9]+)*)?"
PYPI = "https://pypi.org/simple/"
VERSION_FIELDS = ("package", "version", "index", "dependency_wheels")  # of a pack row: they are only in pyproject.toml
# The marker environment of each platform of the catalog, for the markers of the `ep-*` groups of pyproject.toml
PLATFORM_ENVIRONMENTS = {"win_amd64": {"sys_platform": "win32", "platform_machine": "AMD64", "platform_system": "Windows"},
                         "manylinux_x86_64": {"sys_platform": "linux", "platform_machine": "x86_64", "platform_system": "Linux"}}
OSES = ("win32", "linux", "darwin")
LOCK_HEADER = "# Written by `tools/ep_catalog.py --refresh`. Do not edit this file by hand.\n"


class Anchors(HTMLParser):
    """The `(href, text)` of each anchor of a PEP 503 page. An attribute value can hold `>`."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.found: list[tuple[str, str]] = []
        self._href: str | None = None
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href")

    def handle_data(self, data):
        if self._href and data.strip():
            self.found.append((self._href, data.strip()))
            self._href = None


def revision_of(catalog_text: str) -> str:
    return hashlib.sha256(catalog_text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def content_sha256(lock: dict) -> str:
    """The hash of the lock without its own `content_sha256`. It finds an edit by hand of a value that uv.lock does not hold."""
    content = {name: value for name, value in lock.items() if name != "content_sha256"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def lockstep_problems(catalog: dict, lock: dict, pyproject: dict) -> list[str]:
    """The versions that are not the same on each OS, and the `ready` packs that are not tested with this ONNX Runtime."""
    problems = []
    core = [entry for entry in map(Requirement, pyproject["project"]["dependencies"])
            if canonicalize_name(entry.name).startswith("onnxruntime")]
    releases = {}
    for system in OSES:
        found = [str(entry.specifier) for entry in core if entry.marker is None or entry.marker.evaluate({"sys_platform": system})]
        exact = re.fullmatch(r"==(\d+\.\d+\.\d+)(\.\d+)*", found[0]) if len(found) == 1 else None
        releases[system] = exact.group(1) if exact else None
    if len(set(releases.values())) != 1 or None in releases.values():
        problems.append(f"ONNX Runtime is not one exact release on each OS (None: no exact pin, or more than one): {releases}")
        return problems
    for override in map(Requirement, pyproject["tool"]["uv"].get("override-dependencies", ())):
        if canonicalize_name(override.name).startswith("onnxruntime") and override not in core:
            problems.append(f"override-dependencies: {override} is not the same as the entry of `dependencies`")
    versions: dict[str, set[str]] = {}
    for group, entries in pyproject.get("dependency-groups", {}).items():
        for entry in map(Requirement, entries if group.startswith("ep-") else ()):
            versions.setdefault(canonicalize_name(entry.name), set()).add(str(entry.specifier))
    problems += [f"{package}: the `ep-` groups have two versions: {sorted(found)}" for package, found in versions.items() if len(found) > 1]
    loaded = EpCatalog(catalog, lock, "")
    problems += [f"{key}/{pack['id']}: the `ort` claim of this `ready` pack does not hold ONNX Runtime {releases['linux']}"
                 for key, row in catalog["eps"].items() for pack in row.get("packs", ())
                 if pack.get("status", "ready") == "ready" and loaded.ort_untested(pack, releases["linux"])]
    return problems


def pack_rows(catalog: dict) -> list[tuple[str, dict]]:
    """Each pack row with its EP key: the user packs and the test packs."""
    return [(key, pack) for key, row in catalog["eps"].items() for pack in [*row.get("packs", ()), *row.get("test_packs", ())]]


def pack_platforms(pack: dict, platforms: list[str]) -> list[str]:
    """The platforms of the catalog that a pack has: the platforms that its `library` map names."""
    return [platform for platform in platforms if platform in pack.get("library", {})]


def group_pins(pack: dict, pyproject: dict, platform: str | None = None) -> list[tuple[str, str]]:
    """`(package, version)` of each entry of the `group` of a pack, in the order of the group: the plugin wheel first.

    With a platform, only the entries whose marker fits it. An entry that is not one exact pin raises `ValueError`.
    """
    found = []
    for text in pyproject.get("dependency-groups", {}).get(pack.get("group"), ()):
        requirement = Requirement(text) if isinstance(text, str) else None
        pins = [] if requirement is None else list(requirement.specifier)
        if len(pins) != 1 or pins[0].operator != "==" or not re.fullmatch(EXACT_VERSION, pins[0].version):
            raise ValueError(f"the entry {text!r} of the group {pack.get('group')} is not one exact pin")
        if platform is None or requirement.marker is None or requirement.marker.evaluate(PLATFORM_ENVIRONMENTS[platform]):
            found.append((requirement.name, pins[0].version))
    return found


def index_names(pyproject: dict) -> dict[str, str]:
    """The name and the URL of each index: PyPI and each `[[tool.uv.index]]` of pyproject.toml."""
    return {"pypi": PYPI} | {row["name"]: row["url"] for row in pyproject.get("tool", {}).get("uv", {}).get("index", ())}


def check(catalog: dict, lock: dict, catalog_text: str, pyproject_text: str, uv_lock_text: str) -> list[str]:
    """The problems of the catalog and its lock. An empty list is a pass."""
    problems: list[str] = []
    pyproject, uv_lock = tomllib.loads(pyproject_text), tomllib.loads(uv_lock_text)
    problems += [f"ep_catalog.yaml: {name} is not a part of the catalog: the lock holds it" for name in ("ort_core", "indexes") if name in catalog]
    core = lock.get("ort_core") or {}
    for row in (core, core.get("windows") or {}):
        package, version = re.escape(str(row.get("package"))), re.escape(str(row.get("version")))
        if not re.search(rf'"{package}=={version}[" ]', pyproject_text):
            problems.append(f"ort_core: {row.get('version')} is not the {row.get('package')} pin of pyproject.toml")
        if not re.search(rf'name = "{package}"\r?\nversion = "{version}"', uv_lock_text):
            problems.append(f"ort_core: {row.get('version')} is not the {row.get('package')} version of uv.lock")
    problems += lockstep_problems(catalog, lock, pyproject)
    if lock.get("content_sha256") != content_sha256(lock):
        problems.append("ep_lock.yaml was edited by hand: run tools/ep_catalog.py --refresh")
    if lock.get("catalog_revision") != revision_of(catalog_text):
        problems.append("ep_lock.yaml is not made from this ep_catalog.yaml: run tools/ep_catalog.py --refresh")
    platforms = catalog.get("platforms", [])
    problems += [f"platform {name}: macOS has no pack" for name in platforms if "mac" in name or "darwin" in name]
    groups: dict[str, str] = {}
    for key, row in catalog["eps"].items():
        statuses = {item.get("status", "ready") for item in [row, *row.get("packs", ()), *row.get("test_packs", ())]}
        if not statuses <= {"ready", "test", "field-test"}:  # a typo must not turn off the opt-in of a field-test EP
            problems.append(f"{key}: a status is not ready, test or field-test")
        if row["kind"] == "reserved" and row.get("packs"):
            problems.append(f"{key}: a reserved key has a user pack row")
        if row["kind"] == "reserved":
            continue
        if row["kind"] == "plugin" and not row.get("packs") and not row.get("windows_ml"):
            problems.append(f"{key}: a plugin EP key has no pack and no windows_ml platform")
        if row.get("windows_ml") and not row.get("ep_name"):
            problems.append(f"{key}: a windows_ml row has no ep_name")
        allowed = row.get("options", {}).get("allowed")
        if not isinstance(allowed, dict):
            problems.append(f"{key}: no options.allowed map")
            continue
        for name, rule in allowed.items():
            if name == "device_id":
                problems.append(f"{key}: device_id is not an allowed option")
            if rule != "positive-int" and not (isinstance(rule, list) and all(isinstance(v, str) for v in rule)):
                problems.append(f"{key}: the values of {name} are not a list of strings or positive-int")
    for key, pack in pack_rows(catalog):
        name = f"{key}/{pack.get('id')}"
        problems += [f"{name}: {field} is not a field of a pack row: the version is only in pyproject.toml" for field in VERSION_FIELDS if field in pack]
        try:
            pins = group_pins(pack, pyproject)
        except ValueError as error:
            problems.append(f"{name}: {error}")
            continue
        if not str(pack.get("group", "")).startswith("ep-") or not pins:
            problems.append(f"{name}: the pack names no `ep-` dependency group of pyproject.toml")
            continue
        version, dependencies = pins[0][1], {package for package, _ in pins[1:]}
        for claim in pack.get("newer_versions") or ():
            claim = claim if isinstance(claim, dict) else {}
            exact = [re.fullmatch(r"\d+(\.\d+)+", str(v)) and tuple(map(int, str(v).split("."))) for v in (claim.get("version"), version)]
            pins = claim.get("dependency_wheels") or {}
            if not (exact[0] and exact[1] and exact[0] > exact[1] and isinstance(claim.get("ort"), dict) and isinstance(pins, dict)
                    and set(claim) <= {"version", "ort", "dependency_wheels"} and set(pins) <= dependencies):
                problems.append(f"{name}: the newer_versions row {claim.get('version')} needs an exact version above {version}, "
                                "an ort claim, and only dependency_wheels of the pack")
        group = pack.get("exclusive_group")
        if not group or groups.setdefault(pack["ep_name"], group) != group:
            problems.append(f"{name}: no exclusive_group, or a group that differs for the EP name {pack['ep_name']}")
        for platform in pack_platforms(pack, platforms):
            row = lock.get("packs", {}).get(pack["id"], {}).get(platform)
            if row is None:
                problems.append(f"{name}: the lock has no row for {platform}")
                continue
            if not row.get("library"):
                problems.append(f"{name} {platform}: the lock has no library path")
            for wheel in row.get("wheels", ()):
                if not str(wheel.get("url", "")).startswith("https://"):
                    problems.append(f"{name} {platform}: the URL of {wheel.get('filename')} is not https")
                if not re.fullmatch(r"[0-9a-f]{64}", str(wheel.get("sha256", ""))):
                    problems.append(f"{name} {platform}: {wheel.get('filename')} has no sha256")
                if not (isinstance(wheel.get("download_bytes"), int) and isinstance(wheel.get("unpacked_bytes"), int)):
                    problems.append(f"{name} {platform}: {wheel.get('filename')} has no sizes")
            try:
                wanted = group_wheels(pack, platform, pyproject, uv_lock)
            except LookupError as error:
                problems.append(f"{name} {platform}: {error}: run `uv lock`")
                continue
            held = [tuple(wheel.get(field) for field in ("package", "version", "filename", "url", "index")) for wheel in row.get("wheels", ())]
            shas = [(wheel.get("sha256"), sha) for wheel, (*_, sha, _) in zip(row.get("wheels", ()), wanted, strict=False) if sha is not None]
            if held != [wheel[:5] for wheel in wanted] or any(mine != theirs for mine, theirs in shas):
                problems.append(f"{name} {platform}: ep_lock.yaml does not agree with uv.lock: run `uv lock` and "
                                "tools/ep_catalog.py --refresh (the skill change-ep-versions)")
    used = {pack.get("group") for _, pack in pack_rows(catalog)}
    problems += [f"pyproject.toml: the group {group} has no pack in ep_catalog.yaml"
                 for group in pyproject.get("dependency-groups", {}) if group.startswith("ep-") and group not in used]
    if lock.get("indexes") != index_names(pyproject):
        problems.append("ep_lock.yaml: `indexes` is not the indexes of pyproject.toml: run tools/ep_catalog.py --refresh")
    usable = {key for key, row in catalog["eps"].items() if row["kind"] != "reserved"}
    ids: set[str] = set()
    for row in catalog.get("hardware_classes", ()):
        row_id = row.get("id")
        if not row_id or row_id in ids:
            problems.append(f"hardware class {row_id}: no id, or an id that is used two times")
        ids.add(row_id)
        if not row.get("ranking_evidence"):
            problems.append(f"hardware class {row_id}: no ranking_evidence")
        problems += [f"hardware class {row_id}: the candidate {c} is not an EP key" for c in row.get("candidates", ()) if c not in usable]
    for old, successors in catalog.get("legacy_keys", {}).items():
        problems += [f"legacy key {old}: the successor {s} is not an EP key" for s in successors if s not in usable]
    return problems


def http_get(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"not an https URL: {url}")
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - https only, checked above
        return response.read()


def pick_wheel(names: list[str], package: str, version: str, platform: str) -> int | None:
    """The position in `names` of the wheel file name of a version and a platform (the `cp313` wheel first); else `None`."""
    wanted = re.compile(rf"{re.escape(package.replace('-', '_'))}-{re.escape(version)}-[^-]+-[^-]+-{PLATFORM_PATTERNS[platform]}\.whl", re.IGNORECASE)
    found = [position for position, name in enumerate(names) if wanted.fullmatch(name)]
    found.sort(key=lambda position: f"-{PYTHON_TAG}-" not in names[position])  # stable: the first match when no wheel names the tag
    return found[0] if found else None


def http_range(url: str, start: int, end: int) -> bytes:
    """The bytes `start` to `end` (inclusive) of an https file. A server that ignores the range raises."""
    if not url.startswith("https://"):
        raise ValueError(f"not an https URL: {url}")
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "ep-catalog-tool"})  # noqa: S310 - https only
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - https only, checked above
        if response.status != 206:
            raise ValueError(f"{url}: the server did not give a part of the file (HTTP {response.status})")
        return response.read()


class RangeFile(io.RawIOBase):
    """A read-only file over HTTP range requests, so that `zipfile` reads only the central directory of a wheel."""

    def __init__(self, url: str, size: int, get_range: Callable[[str, int, int], bytes]) -> None:
        super().__init__()
        self.url, self.size, self.get_range, self.position = url, size, get_range, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        data = self.get_range(self.url, self.position, end - 1)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def group_wheels(pack: dict, platform: str, pyproject: dict, uv_lock: dict) -> list[tuple[str, str, str, str, str, str | None, int | None]]:
    """`(package, version, filename, URL, index, sha256 or None, size or None)` of each wheel of a pack on a platform.

    The `group` of the pack in pyproject.toml gives the entries and their order. uv.lock gives the file of each entry.
    Only the entries of the group are in the pack: a dependency that only uv.lock holds (NVRTC) is not.
    """
    rows = []
    indexes = {url.rstrip("/"): name for name, url in index_names(pyproject).items()}
    for package, version in group_pins(pack, pyproject, platform):
        entry = next((item for item in uv_lock.get("package", ())
                      if canonicalize_name(item["name"]) == canonicalize_name(package) and item.get("version") == version), None)
        files = [] if entry is None else entry.get("wheels", [])
        names = [urllib.parse.unquote(wheel["url"].rsplit("/", 1)[1]) for wheel in files]
        position = pick_wheel(names, package, version, platform)
        if position is None:
            raise LookupError(f"uv.lock has no wheel of {package}=={version} for {platform}")
        wheel, index = files[position], indexes.get(str(entry.get("source", {}).get("registry", "")).rstrip("/"))
        if index is None:
            raise LookupError(f"uv.lock has {package} from a source that is not an index of pyproject.toml")
        if not wheel["url"].startswith("https://"):
            raise ValueError(f"{names[position]}: the URL is not https")
        sha = wheel["hash"].removeprefix("sha256:") if str(wheel.get("hash", "")).startswith("sha256:") else None
        rows.append((entry["name"], version, names[position], wheel["url"], index, sha, wheel.get("size")))
    return rows


def lock_row(pack: dict, platform: str, cache: Path, get: Callable[[str], bytes], pyproject: dict, uv_lock: dict,
             get_range: Callable[[str, int, int], bytes] = http_range) -> dict:
    wheels, members, dependency_members = [], [], []
    for position, (package, version, filename, url, index, page_sha, size) in enumerate(group_wheels(pack, platform, pyproject, uv_lock)):
        path = cache / filename
        if page_sha is not None and size is not None and not path.exists():
            # uv.lock gives the sha256 and the size: read only the file list of the wheel, with no download
            with zipfile.ZipFile(io.BufferedReader(RangeFile(url, size, get_range), 1 << 20)) as archive:
                infos = [info for info in archive.infolist() if not info.is_dir()]
            sha256, download_bytes = page_sha, size
        else:
            if not path.exists():
                path.write_bytes(get(url))
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if page_sha is not None and page_sha != sha256:
                path.unlink()
                raise ValueError(f"{filename}: the sha256 of the file is not the sha256 of uv.lock")
            with zipfile.ZipFile(path) as archive:
                infos = [info for info in archive.infolist() if not info.is_dir()]
            download_bytes = path.stat().st_size
        names = [info.filename for info in infos]
        members += names
        dependency_members += names if position else []
        wheels.append({"package": package, "version": version, "index": index, "filename": filename, "url": url, "sha256": sha256,
                       "index_hash": "sha256" if page_sha else "none", "download_bytes": download_bytes,
                       "unpacked_bytes": sum(info.file_size for info in infos)})
        if (device := DEVICE_WHEEL.fullmatch(canonicalize_name(package))) is not None:
            wheels[-1]["device"] = device.group(1)
    library_name = pack["library"][platform]
    library = next((name for name in members if name.rsplit("/", 1)[-1] == library_name), None)
    if library is None:
        raise LookupError(f"{pack['id']} {platform}: no wheel holds {library_name}")
    row = {"library": library, "download_bytes": sum(w["download_bytes"] for w in wheels),
           "unpacked_bytes": sum(w["unpacked_bytes"] for w in wheels), "wheels": wheels}
    if platform.startswith("win"):
        row["path_dirs"] = sorted({name.rsplit("/", 1)[0] for name in dependency_members if name.lower().endswith(".dll")})
    else:
        own = []
        for stem in pack.get("preload_own", ()):
            found = [name for name in members if name not in dependency_members and name.rsplit("/", 1)[-1].startswith(stem + ".")]
            if len(found) != 1:
                raise LookupError(f"{pack['id']} {platform}: {len(found)} libraries of the plugin wheel match {stem}")
            own += found
        if "preload_dependencies" in pack:  # an explicit list: the plugin library finds the rest itself (RUNPATH)
            listed = []
            for stem in pack["preload_dependencies"]:
                found = [name for name in dependency_members if name.rsplit("/", 1)[-1].startswith(stem + ".")]
                if len(found) != 1:
                    raise LookupError(f"{pack['id']} {platform}: {len(found)} libraries of the dependency wheels match {stem}")
                listed += found
            row["preload"] = own + listed
            return row
        libraries = [name for name in dependency_members if re.search(r"\.so(\.\d+)*$", name) and "nvblas" not in name]
        order = ("cudart", "cublasLt", "cublas")  # a library loads after each library that it needs
        row["preload"] = own + sorted(libraries, key=lambda name: (next((i for i, part in enumerate(order) if part in name), len(order)), name))
    return row


def ort_core_of(uv_lock: dict) -> dict:
    """The `ort_core` row from the ONNX Runtime pins of uv.lock, in the form of `ort_core` of the catalog."""
    versions = {entry["name"]: entry.get("version") for entry in uv_lock["package"]}
    return {"package": "onnxruntime", "version": versions["onnxruntime"],
            "windows": {"package": "onnxruntime-windowsml", "version": versions["onnxruntime-windowsml"]}}


def refresh(catalog: dict, catalog_text: str, cache: Path, pyproject: dict, uv_lock: dict, get: Callable[[str], bytes] = http_get,
            get_range: Callable[[str, int, int], bytes] = http_range) -> dict:
    """The lock of `catalog`: `ort_core`, `indexes`, and one row for each pack and each platform, from pyproject.toml and uv.lock."""
    packs = {pack["id"]: {platform: lock_row(pack, platform, cache, get, pyproject, uv_lock, get_range)
                          for platform in pack_platforms(pack, catalog["platforms"])}
             for _, pack in pack_rows(catalog)}
    lock = {"catalog_revision": revision_of(catalog_text), "ort_core": ort_core_of(uv_lock), "indexes": index_names(pyproject), "packs": packs}
    return {"content_sha256": content_sha256(lock), **lock}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--refresh", action="store_true")
    parser.add_argument("--cache", type=Path, help="the folder for the downloaded wheels of --refresh")
    args = parser.parse_args(argv)
    catalog_text = (EPS / "ep_catalog.yaml").read_text(encoding="utf-8")
    catalog = yaml.safe_load(catalog_text)
    if args.refresh:
        with tempfile.TemporaryDirectory() as temporary:
            cache = args.cache or Path(temporary)
            cache.mkdir(parents=True, exist_ok=True)
            lock = refresh(catalog, catalog_text, cache, tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")),
                           tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8")))
        (EPS / "ep_lock.yaml").write_text(LOCK_HEADER + yaml.safe_dump(lock, sort_keys=False), encoding="utf-8", newline="\n")
        print("ep_lock.yaml: written")
        return 0
    lock = yaml.safe_load((EPS / "ep_lock.yaml").read_text(encoding="utf-8")) or {}
    problems = check(catalog, lock, catalog_text, (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"),
                     (REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    for problem in problems:
        print(problem)
    print("EP catalog: pass" if not problems else f"EP catalog: {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
