"""The EP store: its root, its layout, its lock, the verdict file and the state of each pack.

The store is `platformdirs.user_data_dir("skellytracker", appauthor=False)/eps`, or the folder of
`SKELLYTRACKER_EP_STORE`. The EP caches (`cache_root()`) are in the user cache folder, or in the
folder of `SKELLYTRACKER_EP_CACHE`. One store serves each checkout and each application of the user. A pack
folder `<pack_id>/<pack_ver>/` does not change after its install.

    <root>/<pack_id>/<pack_ver>/pack.json   the manifest
    <root>/<pack_id>/<pack_ver>/...         the unpacked wheels, and licenses/
    <root>/refs/<consumer_id>.json          one file for each consumer; the input of gc()
    <root>/verdicts.json                    the verification results
    <root>/field-test.json                  the opt-in to each `field-test` EP key (ADR-Z5X7)
    <root>/quick-checks.json                the EPs that failed on this PC (`local_results.py`)
    <root>/unclean-exits.json               the number of unclean exits in a row of each EP (`local_results.py`)
    <root>/windows-ml.json                  each EP key that this store installed from the Windows ML catalog (ADR-XSE7)
    <root>/.lock                            the lock between processes; it is held only for a short time
    <root>/.install.lock                    held by one `install()` from its first download to its last file
    <root>/.partial/                        downloads that are not complete, kept for a resume
    <root>/.staging/, <root>/.trash/        an install in progress, and deletes that wait

The bundled folder is a second place for packs: the folder of `SKELLYTRACKER_EP_BUNDLE_DIR`, for example `eps/`
of an offline installer (ADR-S4T7 item 6). It holds only pack folders `<pack_id>/<pack_ver>/`, in the form of the
store. `pack_dir()` gives a pack of the bundled folder before a pack of the store. Nothing writes to the bundled
folder: `install()` leaves a pack that it holds, and `remove()` and `gc()` read only the store. Each other file
of the list above stays in the store. `use_bundled_resources()` sets the variable, so each child process gets it.

The last use of a pack is the modification time of its folder `<pack_id>/<pack_ver>/` in the store. Each process
that registers the pack sets it one time, and `gc()` reads it. A registration never writes `verdicts.json`:
only `write_verdict()` does, and it holds the lock (ADR-8YE2). `gc()` does not know a package of the Windows ML catalog.

A key of `verdicts.json` holds the ONNX Runtime distribution version, the pack id, the pack version,
the driver version, the PCI ids of the GPU, the device key, the OS build and `entry_digest()`
(ADR-YPH2). `entry_digest()` is the sha256 of the EP row with no `packs` and no `test_packs`, the
pack row and the lock row of the pack for the platform. For a built-in EP and an EP of the Windows
ML catalog, it is the sha256 of the EP row. A stored verdict stops matching only when one of these
parts changes. A YAML comment, the row of another EP, another pack of the same EP and the other
blocks of the catalog keep it.
"""

import contextlib
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import platformdirs

from skellytracker.core.eps.catalog import EpCatalog
from skellytracker.core.eps.records import PackState, ReasonCode

PATH_LIMIT = 240  # a longer DLL path fails registration on Windows, also with long paths enabled
STORE_VARIABLE = "SKELLYTRACKER_EP_STORE"
CACHE_VARIABLE = "SKELLYTRACKER_EP_CACHE"
BUNDLE_VARIABLE = "SKELLYTRACKER_EP_BUNDLE_DIR"
logger = logging.getLogger(__name__)
_warned: set[str] = set()


def store_root() -> Path:
    override = os.environ.get(STORE_VARIABLE)
    return Path(override) if override else Path(platformdirs.user_data_dir("skellytracker", appauthor=False)) / "eps"


def cache_root() -> Path:
    """The folder of the EP caches, for example the TensorRT RTX runtime cache, or the folder of `SKELLYTRACKER_EP_CACHE`.

    A test sets the two variables, so that it uses and changes nothing of the user.
    """
    override = os.environ.get(CACHE_VARIABLE)
    return Path(override) if override else Path(platformdirs.user_cache_dir("skellytracker", appauthor=False)) / "ep-cache"


def bundle_root() -> Path | None:
    """The bundled folder of packs: the folder of `SKELLYTRACKER_EP_BUNDLE_DIR`, or `None`. It is read only."""
    override = os.environ.get(BUNDLE_VARIABLE)
    return Path(override) if override else None


def use_bundled_resources(eps_dir: str | os.PathLike | None = None, models_dir: str | os.PathLike | None = None) -> None:
    """Tell skellytracker the folders that an installed application holds: its folder of EP packs and its folder of model files.

    An application calls it one time at its start, before each other call of `eps` and of the catalogs. It sets
    `SKELLYTRACKER_EP_BUNDLE_DIR` and `SKELLYTRACKER_MODELS_DIR` of this process, so each child process gets the
    folders too. An application can also set the variables itself. `None` changes nothing.
    """
    from skellytracker.core.model_spec import (
        artifacts,  # not at import: `eps` must load without the spec loader
    )

    if eps_dir is not None:
        os.environ[BUNDLE_VARIABLE] = str(Path(eps_dir).resolve())
    if models_dir is not None:
        os.environ[artifacts.BUNDLE_VARIABLE] = str(Path(models_dir).resolve())


def pack_place(pack_id: str, version: str) -> str | None:
    """Where a pack is: `bundled` (the bundled folder), `store`, or `None` when no place has its manifest."""
    bundle = bundle_root()
    if bundle is not None and (bundle / pack_id / version / "pack.json").is_file():
        return "bundled"
    return "store" if (store_root() / pack_id / version / "pack.json").is_file() else None


def pack_dir(pack_id: str, version: str) -> Path:
    """The folder of a pack: in the bundled folder when it holds the pack, else in the store."""
    bundle = bundle_root()
    return (bundle if bundle is not None and pack_place(pack_id, version) == "bundled" else store_root()) / pack_id / version


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: dict) -> None:
    """Write a JSON file with one `os.replace`, so a reader never sees a part of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def read_manifest(pack_id: str, version: str) -> dict | None:
    return read_json(pack_dir(pack_id, version) / "pack.json")



def path_guard(folder: Path, relative_paths) -> str | None:
    """The reason when a file path of a pack in `folder` has `PATH_LIMIT` characters or more; else `None`."""
    longest = max((len(str(folder / path)) for path in relative_paths), default=len(str(folder)))
    if longest < PATH_LIMIT:
        return None
    return (f"a file path of the pack has {longest} characters, and the limit is {PATH_LIMIT - 1}. "
            f"Set {STORE_VARIABLE} to a shorter folder.")


@contextlib.contextmanager
def store_lock():
    """The lock between processes on `<root>/.lock`. It waits until the lock is free."""
    root = store_root()
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "a+b") as handle:
        if sys.platform == "win32":
            import msvcrt

            while True:  # LK_LOCK stops after 10 s
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def entry_digest(catalog: EpCatalog, pack: dict) -> str:
    """The sha256 of the catalog entry of a pack: its EP row with no pack list, its own pack row and its lock row.

    For a built-in EP and an EP of the Windows ML catalog, `pack["id"]` is the EP key, and the entry is the EP row.
    A YAML comment, an other EP, an other pack and the other blocks of the catalog are not in it (ADR-YPH2).
    """
    found = catalog.pack_by_id(pack["id"])
    key, row = found if found else (pack["id"], None)
    ep_row = {name: value for name, value in catalog.data["eps"][key].items() if name not in ("packs", "test_packs")}
    entry = [ep_row, row, catalog.pack_lock(pack["id"]) if row else None]
    return hashlib.sha256(json.dumps(entry, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def verdict_key(catalog: EpCatalog, pack: dict, gpu, device_key: str | None, os_build) -> str:
    """The key of a verification result. A new driver, ONNX Runtime distribution, pack, device, OS build or catalog
    entry of the pack (`entry_digest()`) gives a new key.
    """
    ids = "none" if gpu is None else f"{gpu.pci_vendor_id}:{gpu.pci_device_id}:{gpu.pci_subsys_id}"
    driver = None if gpu is None else gpu.driver_version
    ort = catalog.ort_distribution[1]
    return "|".join(str(part) for part in (ort, pack["id"], pack["version"], driver, ids, device_key,
                                           os_build, entry_digest(catalog, pack)))


def read_verdicts() -> dict:
    return read_json(store_root() / "verdicts.json") or {}


def write_verdict(key: str, record: dict) -> None:
    with store_lock():
        verdicts = read_verdicts()
        verdicts[key] = record
        write_json(store_root() / "verdicts.json", verdicts)


def field_test_opt_ins() -> dict:
    """The opt-in of each `field-test` EP key of this store: EP key -> `{"opted_in_at": <Unix time>}`."""
    return read_json(store_root() / "field-test.json") or {}


def opt_in_field_test(key: str) -> None:
    """Record the opt-in to a `field-test` EP key in this store. Only an explicit user action calls it."""
    with store_lock():
        write_json(store_root() / "field-test.json", {**field_test_opt_ins(), key: {"opted_in_at": int(time.time())}})


def drop_field_test_opt_in(key: str) -> None:
    """Remove the opt-in of `key`. Only a quick check calls it: for the opt-in that it wrote and that its result did not keep."""
    with store_lock():
        write_json(store_root() / "field-test.json", {name: value for name, value in field_test_opt_ins().items() if name != key})


def field_test_reason(catalog: EpCatalog, key: str) -> str | None:
    """The reason when an EP key is a `field-test` EP with no opt-in in this store; else `None`."""
    if catalog.ep_status(key) != "field-test" or key in field_test_opt_ins():
        return None
    return f"the EP '{key}' is in a field test, and this EP store has no opt-in for it"


def windows_ml_installs() -> dict:
    """The record of each EP key that this store installed from the Windows ML catalog (`windows_ml.install()`)."""
    return read_json(store_root() / "windows-ml.json") or {}


def _verdict_state(catalog: EpCatalog, pack: dict, gpu, device_key, os_build) -> tuple[PackState, ReasonCode | None, str | None]:
    """The state of an installed EP from its stored verification result and its ONNX Runtime claim."""
    verdict = read_verdicts().get(verdict_key(catalog, pack, gpu, device_key, os_build))
    if verdict is not None and not verdict["ok"] and verdict["level"] == "L2":
        return "not_ready", "verify-failed", verdict.get("reason")
    if catalog.ort_untested(pack):
        return "untested-ort", "untested-ort", (f"the pack {pack['id']} {pack['version']} is not tested with "
                                                f"ONNX Runtime {catalog.ort_version}")
    if verdict is not None and verdict["ok"] and verdict["level"] == "L3":
        return "ready", None, None
    reason = "no trial session ran yet" if verdict is None or verdict["ok"] else verdict.get("reason")
    return "installed_unverified", None, reason


def pack_row(catalog: EpCatalog, key: str) -> dict:
    """The pack row of an EP. For an EP with no pack, it is a stand-in with the EP key as its `id`.

    Its `version` is the package version of the Windows ML record, or `builtin`. For Windows ML, `ort` claims the ONNX Runtime
    of the catalog, because Windows ML gives the EP for its own ONNX Runtime.
    """
    if not catalog.windows_ml(key):
        return catalog.pack(key) or {"id": key, "version": "builtin"}
    release = ".".join(catalog.ort_version.split(".")[:2])
    return {"id": key, "version": (windows_ml_installs().get(key) or {}).get("version") or "windows-ml",
            "ort": {"vendor_tested": [release, release]}}


def warn_once(key: str, text: str) -> None:
    """Log one warning line for each process and each key."""
    if key not in _warned:
        _warned.add(key)
        logger.warning(text)


def files_reason(folder: Path, manifest: dict, pack_id: str) -> tuple[ReasonCode, str] | None:
    """`(reason code, reason)` when a file of an installed pack is too long, missing or changed; else `None`."""
    files = manifest.get("files", [])
    guard = path_guard(folder, [entry[0] for entry in files])
    if guard is not None:
        return "path-guard", guard
    for name, size, *_ in files:
        try:
            if (folder / name).stat().st_size != size:
                raise OSError
        except OSError:
            return "files", f"the file {name} of the pack {pack_id} is missing or changed; install the pack again"
    return None


def pack_state(catalog: EpCatalog, key: str, gpu=None, device_key: str | None = None,
               os_build=None) -> tuple[PackState, ReasonCode | None, str | None]:
    """The state of an EP key for one GPU of this host: `(state, reason code, reason)`.

    It loads no library and uses no network. `gpu` is the `GpuInfo` of the device, or `None` when
    no GPU of the host passes the floors of the pack. A state in `USABLE_STATES` is ready.
    A built-in EP with `selects_gpu` takes `gpu` as a pack does. A `field-test` EP with no opt-in
    in this store is `field_test` (ADR-Z5X7). An EP of the Windows ML catalog takes `gpu` as a pack
    does. It is `not_installed` until `windows_ml.install()` records it in this store (ADR-XSE7).
    """
    row = catalog.ep(key)
    windows_ml = catalog.windows_ml(key)
    if row["kind"] == "builtin" or windows_ml:
        if not catalog.on_platform(key):
            return "unsupported", "os", f"the EP '{key}' is only for {', '.join(row['platforms'])}"
        if (row.get("selects_gpu") or windows_ml) and gpu is None:
            return "unsupported", "no-device", f"no GPU of this host can run the EP '{key}'"
        field_test = field_test_reason(catalog, key)
        if field_test:
            return "field_test", "field-test", field_test
        if not windows_ml:
            return "builtin", None, None
        if (windows_ml_installs().get(key) or {"pending": True}).get("pending"):  # an install that did not end is not one
            return "not_installed", None, f"the Windows ML package of the EP '{key}' is not installed"
        return _verdict_state(catalog, pack_row(catalog, key), gpu, device_key, os_build)
    pack = catalog.pack(key)
    if pack is None or catalog.pack_lock(pack["id"]) is None:
        return "unsupported", "os", f"the EP '{key}' has no pack for this platform"
    if gpu is None:
        return "unsupported", "no-device", f"no GPU of this host can run the EP '{key}'"
    floors = catalog.floors_reason(pack, gpu)
    if floors is not None:
        return "unsupported", floors[0], floors[1]
    field_test = field_test_reason(catalog, key)
    if field_test:
        return "field_test", "field-test", field_test
    folder = pack_dir(pack["id"], pack["version"])
    manifest = read_json(folder / "pack.json")
    if manifest is None:
        other = folder.parent.is_dir() and any(child.is_dir() for child in folder.parent.iterdir())
        if other:
            return "stale", "stale", f"the store has an other version of the pack {pack['id']}, not {pack['version']}"
        return "not_installed", None, f"the pack {pack['id']} is not installed"
    damage = files_reason(folder, manifest, pack["id"])
    if damage is not None:
        return "not_ready", *damage
    return _verdict_state(catalog, pack, gpu, device_key, os_build)


def reason_code(state: tuple[PackState, ReasonCode | None, str | None]) -> ReasonCode:
    """The reason code of a result of `pack_state()` that is not usable: its own code, else its state as a code."""
    return state[1] or state[0].replace("_", "-")
