"""`status()`, `check_start()` and `suggest_execution_provider()`: the EP state of this host, with no `onnxruntime` import and no network.

The entries of the `detectors` list and of the `pipelines` list carry no EP state. `status()` and
`recommend()` give it. A pack can change after a list call, so a run checks the EP at its start.
"""

import os
import shutil
import sys
from collections.abc import Mapping, Sequence

from skellytracker.core.eps import catalog as catalog_module
from skellytracker.core.eps import exits, gate, store
from skellytracker.core.eps.catalog import load_catalog
from skellytracker.core.eps.installer import core_mismatch, installed_ort
from skellytracker.core.eps.recommendation import install_hint, recommend, run_devices
from skellytracker.core.eps.records import (
    USABLE_STATES,
    DeviceCheck,
    EpStatus,
    PackStatus,
    RunDevice,
)
from skellytracker.core.eps.targets import target_of, targets
from skellytracker.core.errors import EpUnavailableError
from skellytracker.core.system.host import probe_host


def check_start(execution_provider: str, ep_options: Mapping[str, str] | None = None,
                device: str | Sequence[str] | None = None) -> tuple[RunDevice, ...]:
    """The start check of a run: the EP is a key of the EP catalog that is ready, and the catalog allows each option.

    It raises `EpRequestError` for a reserved or unknown key and for a refused option, and
    `EpUnavailableError` with the install command for an EP that is not ready or a `device` that the
    EP cannot use. It returns the GPUs of the run: `run_devices(execution_provider, device)`.
    A pack with no trial session yet, or with an ONNX Runtime that is not tested, is ready. A
    `field-test` EP with no opt-in raises `EpUnavailableError` with the opt-in command (ADR-Z5X7).

    The check rule (`gate.py`, ADR-ER5X): an EP that failed on a GPU of this PC does not run on it. With no `device`, the result
    holds only the GPUs that pass the rule, and no such GPU raises `EpUnavailableError` with the command
    that lets the EP run again. A `device` that does not pass the rule raises it too.
    """
    catalog = load_catalog()
    catalog.check_options(execution_provider, ep_options)
    devices = run_devices(execution_provider, device)
    host = probe_host()
    chosen = [target_of(catalog, execution_provider, host, item.device_key) for item in devices] or [target_of(catalog, execution_provider, host)]
    for target in chosen:
        state, _, reason = target.state()
        if state not in USABLE_STATES:
            hint = None if catalog.device_row(execution_provider) is None else install_hint(execution_provider)
            raise EpUnavailableError(f"The EP '{execution_provider}' is not available: {reason}.", hint)
    if device is None:  # the GPUs that the rule lets run; with none, `require()` raises for the first GPU
        chosen = [target for target in chosen if gate.rule_passes(target)] or chosen[:1]
    for target in chosen:
        gate.require(target)
    allowed = {target.device_key for target in chosen}
    return tuple(item for item in devices if item.device_key in allowed)


def local_failure(execution_provider: str) -> str | None:
    """Why the EP is stopped on the default GPU of this host after a failure on this PC, with the commands that help; else None."""
    target = target_of(load_catalog(), execution_provider, probe_host())
    code = gate.check_reason(target)
    if code not in gate.FAILED_CODES:
        return None
    return f"The EP '{execution_provider}' cannot run on '{target.unit.name}': {gate.REASONS[code]}. {gate.check_hint(execution_provider, code)}"


REPAIRABLE_STATES = ("not_installed", "stale", "not_ready")  # the states that `skellytracker-eps install` repairs
SOURCES = {"pypi": "pypi", "ort-cuda-13": "azure", "amd-ort": "amd"}  # the index of a pack -> `PackStatus.source`


def _device_checks(catalog, key: str, host) -> tuple[DeviceCheck, ...]:
    found = []
    for target in targets(catalog, key, host):
        state = target.state()
        ready = state[0] in USABLE_STATES
        result, cause = target.local_result()
        code = gate.check_reason(target) if ready else store.reason_code(state)
        found.append(DeviceCheck(target.check_key, target.unit.name, target.certified(), result, ready and code is None, cause, code))
    return tuple(found)


def _pack_status(catalog, key: str, host) -> PackStatus | None:
    """The row of an EP in `status()`, with the check rule of `gate.py` (ADR-ER5X). None for an EP that is not for this platform."""
    row, pack, windows_ml = catalog.ep(key), catalog.pack(key) or {}, catalog.windows_ml(key)
    lock = catalog.pack_lock(pack["id"]) if pack else None
    builtin = row["kind"] == "builtin"
    if not (catalog.on_platform(key) if builtin else windows_ml or lock):
        return None  # for example `coreml` off macOS, or a pack on macOS
    target = target_of(catalog, key, host)
    state, code, reason = target.state()
    if target.unit is None and host.gpus and not builtin:  # give the floor that the best GPU of the vendor does not pass
        code, reason = min((catalog.floors_reason(catalog.device_row(key), g) for g in host.gpus), key=lambda floor: floor[0] == "no-device")
    checks = _device_checks(catalog, key, host)
    usable = state in USABLE_STATES
    hint = install_hint(key) if state in REPAIRABLE_STATES else None
    if usable and checks and not any(check.usable for check in checks):  # the check rule lets the EP run on no GPU
        usable, code = False, checks[0].reason_code
        reason, hint = gate.REASONS[code], gate.check_hint(key, code)
    allowed = {check.device_key for check in checks if check.usable}
    trial, facts = target.failed_trial() or {}, {}
    if pack:
        facts = {"source": SOURCES[pack["index"]], "download_bytes": lock["download_bytes"], "disk_bytes": lock["unpacked_bytes"],
                 "pack_id": pack["id"], "pack_version": pack["version"], "exclusive_group": pack["exclusive_group"],
                 "licences": tuple((licence["name"], licence["url"]) for licence in pack.get("licences", ())),
                 "installed": store.read_manifest(pack["id"], pack["version"]) is not None, "place": store.pack_place(pack["id"], pack["version"])}
    elif windows_ml:
        facts = {"source": "windows-ml", "installed": not (store.windows_ml_installs().get(key) or {"pending": True}).get("pending")}
    return PackStatus(
        key, row["display_name"], state, catalog_status=catalog.ep_status(key), reason_code=code, reason=reason, usable=usable, install_hint=hint,
        uses_gpu=row["gpu"], description=row["description"], checks=checks,
        devices=tuple(device for device in run_devices(key) if device.device_key in allowed) if usable else (),
        certified=None if builtin or target.unit is None else target.certified(),
        failed_trial=trial.get("cause"), failed_trial_detail=trial.get("detail"), **facts)


def status() -> EpStatus:
    """The state of each EP key of this platform, the recommendations and the store. It loads no library.

    `eps` of the result is in the order of the EP catalog: `trt-rtx`, `cuda`, `coreml`, `amdgpu`,
    `migraphx`, `directml`, `cpu` (`EpStatus`). An application shows the EPs from this result and
    holds no EP fact of its own.
    """
    catalog, host = load_catalog(), probe_host()
    exits.collect()  # the unclean exits of earlier processes, before the rows read the local results
    installed = installed_ort()
    root = store.store_root()
    existing = next((path for path in (root, *root.parents) if path.exists()), None)
    warnings = [text for text in (core_mismatch(catalog),) if text]
    virtual_env = os.environ.get("VIRTUAL_ENV")
    if virtual_env and os.path.normcase(os.path.abspath(virtual_env)) != os.path.normcase(os.path.abspath(sys.prefix)):
        warnings.append("VIRTUAL_ENV is not the environment of this Python. The EP store serves the environment of this Python.")
    rows = [_pack_status(catalog, key, host) for key in catalog.keys()]
    return EpStatus(
        ort_version=None if installed is None else installed[1], catalog_revision=catalog.revision,
        core_matches_pin=installed == catalog.ort_distribution,
        platform_tag=catalog_module.platform_tag(), store_root=str(root),
        store_free_bytes=None if existing is None else shutil.disk_usage(existing).free, host=host,
        performance=recommend("performance", host), accuracy=recommend("accuracy", host),
        eps=tuple(row for row in rows if row is not None), warnings=tuple(warnings),
    )


def suggest_execution_provider(saved_execution_provider: str) -> str | None:
    """The EP key to use on this host for an EP key that a setting of an older release holds, or None.

    An application calls it only for a setting that an older release saved. A choice of this release
    stays as chosen. None means: use the recommendation, `status().performance`.

    This host supports an EP key when `status().eps` has a row for the key and the `state` of that
    row is not `unsupported`. Thus a built-in EP on its platform is supported. A plugin EP is
    supported when a GPU of this host passes the floors of its pack: the vendor, the compute
    capability and the driver branch. The pack does not need to be installed. A driver that is too
    old fails a floor: `status().performance` then holds the `update-driver` offer.

    1. A key of `legacy_keys` of the EP catalog gives its first successor that this host supports,
       else None. `trt` and `cuda` have the successors `trt-rtx`, then `cuda`. `directml` has no
       successor.
    2. Each other EP key of the catalog on this platform gives that key when this host supports it,
       else None.
    3. Each other string gives None: a reserved key with no row in `legacy_keys`, an unknown key and
       the empty string. The function raises for no string. The match is exact and case-sensitive.

    The returned EP can be not usable yet, for example when its pack is not installed. The
    application reads `PackStatus.usable` and `PackStatus.install_hint` of the returned key in
    `status().eps`. Until the install, `check_start()` of the key raises `EpUnavailableError` with
    the install hint.

    It uses the state of `status()`: it loads no library and uses no network. A request does not
    change: `check_start("cuda")` starts `cuda`, and `check_start("trt")` raises `EpRequestError`.
    """
    catalog, host = load_catalog(), probe_host()
    for key in catalog.data["legacy_keys"].get(saved_execution_provider, (saved_execution_provider,)):
        row = _pack_status(catalog, key, host) if key in catalog.keys() else None
        if row is not None and row.state != "unsupported":
            return key
    return None
