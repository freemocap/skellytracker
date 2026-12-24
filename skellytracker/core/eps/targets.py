"""The targets of an EP: one `EpTarget` for each EP and device of a host.

A target answers each question that depends on the kind of the EP (a pack, an EP of the Windows ML catalog or a
built-in EP), so its callers do not ask for the kind. This module loads no library and uses no network.
"""

import re
from dataclasses import dataclass

from skellytracker.core.eps import evidence, local_results, store
from skellytracker.core.eps.catalog import EpCatalog
from skellytracker.core.eps.records import PackState, ReasonCode
from skellytracker.core.system.host import gpu_device_keys
from skellytracker.core.system.records import GpuInfo, HostInfo

OS_LABELS = {"Darwin": "macOS"}  # `HostInfo.os_name` -> the `os` of a row of `ep_evidence.yaml`


@dataclass(frozen=True)
class Chip:
    """The stand-in for the GPU of an EP that runs on the chip of the host and selects no GPU: `coreml`.

    `chip_id` is the key of its results, for example `chip:apple-m2-pro`. A Mac gives no PCI ids.
    """

    name: str
    chip_id: str


@dataclass(frozen=True)
class EpTarget:
    """One EP on one device of a host.

    `unit` is the GPU, or the chip for `coreml`. It is None for `cpu`, and for an EP that no device of the host can run.
    `device_key` is the key of the GPU. It is None for a chip, which a run cannot select.
    """

    catalog: EpCatalog
    key: str
    unit: GpuInfo | Chip | None = None
    device_key: str | None = None
    os_name: str | None = None
    os_build: int | str | None = None

    @property
    def gpu(self) -> GpuInfo | None:
        return None if isinstance(self.unit, Chip) else self.unit

    @property
    def check_key(self) -> str | None:
        """The `device_key` of the `DeviceCheck` of this target: the id of the chip, or the key of the GPU."""
        return self.unit.chip_id if isinstance(self.unit, Chip) else self.device_key

    @property
    def pair(self) -> str:
        """The key of the local results of this target."""
        return local_results.pair_key(self.catalog, self.key, self.unit, self.os_name)

    @property
    def driver(self) -> str | None:
        return None if self.gpu is None else self.gpu.driver_version

    @property
    def verdict_key(self) -> str:
        return store.verdict_key(self.catalog, store.pack_row(self.catalog, self.key), self.gpu, self.device_key, self.os_build)

    def state(self) -> tuple[PackState, ReasonCode | None, str | None]:
        return store.pack_state(self.catalog, self.key, self.gpu, self.device_key, self.os_build)

    def certified(self) -> bool:
        return evidence.certified(self.key, self.unit, OS_LABELS.get(self.os_name, self.os_name))

    def local_result(self, trials: bool = True) -> tuple[str | None, str | None]:
        """`local_results.read_result()` of this target. With `trials`, also `failed` with its cause after a failed trial run that stops it."""
        if self.unit is None:
            return None, None
        result, cause = local_results.read_result(self.pair)
        trial = local_results.trial_cause(self.pair, self.driver) if trials and result != "failed" else None
        return ("failed", trial) if trial else (result, cause)

    def failed_trial(self) -> dict | None:
        """`local_results.read_trial()` of this target."""
        return None if self.unit is None else local_results.read_trial(self.pair)


def ep_gpus(catalog: EpCatalog, key: str, host: HostInfo) -> list[tuple[str, GpuInfo]]:
    """The `(device_key, GpuInfo)` of each GPU that passes the floors of the pack of a plugin EP, in the default order.

    The GPU with the most VRAM is first; on a tie, the GPU with the lowest PCI bus id.
    A built-in EP with `selects_gpu` (`directml`) can use each GPU of the host on its platforms.
    """
    row = catalog.device_row(key)
    if row is None or not catalog.on_platform(key):
        return []
    usable = [(device_key, gpu) for device_key, gpu in gpu_device_keys(host) if catalog.floors_reason(row, gpu) is None]
    return sorted(usable, key=lambda item: (-(item[1].vram_total_bytes or 0), item[1].pci_bus_id or "~", item[0]))


def targets(catalog: EpCatalog, key: str, host: HostInfo) -> list[EpTarget]:
    """The targets of an EP on a host, the default one first: its GPUs in the order of `ep_gpus()`, or the chip for `coreml`. `cpu` has none."""
    row = catalog.ep(key)
    units = [(gpu, device_key) for device_key, gpu in ep_gpus(catalog, key, host)]
    if row["kind"] == "builtin" and row["gpu"] and not row.get("selects_gpu") and catalog.on_platform(key):
        name = host.cpu_name or "unknown chip"
        units = [(Chip(name, "chip:" + (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "unknown")), None)]
    return [EpTarget(catalog, key, unit, device_key, host.os_name, host.os_build) for unit, device_key in units]


def target_of(catalog: EpCatalog, key: str, host: HostInfo, device_key: str | None = None) -> EpTarget:
    """The target of an EP for `device_key`, or its default target for None. With no such target, `unit` of the result is None."""
    return next((target for target in targets(catalog, key, host) if device_key in (None, target.device_key)),
                EpTarget(catalog, key, None, device_key, host.os_name, host.os_build))
