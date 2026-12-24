"""`probe_host()` and the device keys of the GPUs.

`probe_host()` makes no CUDA call, loads no EP library and imports no `onnxruntime`. It does not
raise for missing hardware: the field is `None`, with one line in `probe_errors`.
On macOS, it runs no external command: `sysctlbyname` and IOKit, through `ctypes`, give the values.
"""

import dataclasses
import functools
import os
import platform
import re
import sys
import threading

from skellytracker.core._hardware import nvml
from skellytracker.core._hardware.sanitize import error_line
from skellytracker.core.system.records import (
    GpuInfo,
    HostInfo,
    NvidiaGpuInfo,
    VirtualizationInfo,
)

_lock = threading.Lock()
_cached: HostInfo | None = None


def _new_lock() -> None:
    global _lock
    _lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_new_lock)


def probe_host() -> HostInfo:
    """The host facts. The first call reads them; each later call of the process gives the same record."""
    global _cached
    with _lock:
        if _cached is None:
            _cached = _probe()
        return _cached


def physical_cores() -> int | None:
    """The physical CPU cores of the host, or None when the OS does not give them.

    It reads the value as `probe_host()` does, but it makes no NVML call, so it does not wake the
    GPU of a hybrid laptop. After a `probe_host()` call, it gives the value of that record.
    """
    if _cached is not None:
        return _cached.cpu_physical_cores
    if sys.platform == "win32":
        from skellytracker.core._hardware import windows as reader
    elif sys.platform == "darwin":
        from skellytracker.core._hardware import darwin as reader
    else:
        from skellytracker.core._hardware import linux as reader
    try:
        return reader.cores_and_memory()[0]
    except Exception:  # noqa: BLE001 - a missing source gives None, as in `probe_host()`
        return None


ROCM_VERSION_FILE = "/opt/rocm/.info/version"


@functools.cache
def rocm_version(path: str = ROCM_VERSION_FILE) -> str | None:
    """The ROCm release of a Linux host, for example `10.2.0`, from `/opt/rocm/.info/version`; else None.

    It reads one file and makes no GPU call. The file holds for example `10.2.0-15`.
    shortcut: only the default ROCm folder; read `ROCM_PATH` when a supported host installs ROCm elsewhere.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            match = re.match(r"\s*(\d+\.\d+(?:\.\d+)?)", handle.read(64))
    except OSError:
        return None
    return match.group(1) if match else None


# the form of `driver_version` of each stack
DRIVER_FORMS = {"nvidia": r"\d{3}\.\d{1,3}(\.\d{1,2})?", "wddm": r"\d{1,5}(\.\d{1,5}){3}", "rocm": r"\d{1,3}\.\d{1,3}(\.\d{1,3})?",
                "apple": r"\d{1,3}(\.\d{1,3}){0,2}"}


def nvidia_driver_version(version: str) -> str:
    """The NVIDIA form of a Windows driver version: `32.0.16.1088` -> `610.88`. Each other text does not change."""
    match = re.fullmatch(r"\d+\.\d+\.(\d{2})\.(\d{4})", version)
    if match is None:
        return version
    digits = (match[1] + match[2])[-5:]
    return f"{digits[:3]}.{digits[3:]}"


def with_driver_stack(gpu: GpuInfo, os_name: str, macos: str | None = None, rocm: str | None = None) -> GpuInfo:
    """`gpu` with `driver_stack`, and with `driver_version` of that stack (`GpuInfo`)."""
    version = gpu.driver_version
    if os_name == "Darwin":
        stack, version = "apple", macos
    elif gpu.vendor == "nvidia":
        stack, version = "nvidia", version and nvidia_driver_version(version)
    elif os_name == "Windows":
        stack = "wddm"
    elif gpu.vendor == "amd" and rocm:
        stack, version = "rocm", rocm
    else:
        return gpu
    known = version is not None and re.fullmatch(DRIVER_FORMS[stack], version)
    return dataclasses.replace(gpu, driver_version=version, driver_stack=stack if known else None)


def merge_gpus(nvml_gpus: list, os_gpus: list[GpuInfo]) -> tuple[GpuInfo, ...]:
    """The NVML GPUs first, each with the OS facts of its PCI bus id, then each other OS GPU."""
    by_bus = {gpu.pci_bus_id: gpu for gpu in os_gpus if gpu.pci_bus_id is not None}
    merged = []
    for gpu in nvml_gpus:
        os_gpu = by_bus.get(gpu.pci_bus_id)
        merged.append(GpuInfo(
            key=gpu.pci_bus_id or f"nvml:{gpu.uuid}", vendor="nvidia", name=gpu.name, pci_bus_id=gpu.pci_bus_id,
            pci_vendor_id=gpu.pci_vendor_id, pci_device_id=gpu.pci_device_id, pci_subsys_id=gpu.pci_subsys_id,
            is_integrated=None if os_gpu is None else os_gpu.is_integrated, is_software=False,
            luid=None if os_gpu is None else os_gpu.luid, driver_version=gpu.driver_version,
            vram_total_bytes=gpu.vram_total_bytes, shared_memory_bytes=None if os_gpu is None else os_gpu.shared_memory_bytes,
            nvidia=NvidiaGpuInfo(uuid=gpu.uuid, compute_capability=gpu.compute_capability, brand=gpu.brand),
        ))
    nvml_buses = {gpu.pci_bus_id for gpu in nvml_gpus}
    nvml_names = {gpu.name for gpu in nvml_gpus}
    for gpu in os_gpus:
        same_device = gpu.pci_bus_id in nvml_buses if gpu.pci_bus_id else (gpu.vendor == "nvidia" and gpu.name in nvml_names)
        if not same_device:
            merged.append(gpu)
    return tuple(sorted(merged, key=lambda gpu: gpu.key))


def gpu_device_keys(host: HostInfo | None = None) -> tuple[tuple[str, GpuInfo], ...]:
    """Each GPU with its `device_key`: `gpu:<pci_vendor>:<pci_device>:<n>`.

    `n` is the rank by PCI bus id among the GPUs with the same vendor id and device id. A GPU with
    no bus id ranks after the GPUs with one. A GPU with no PCI ids has no device key.
    """
    host = probe_host() if host is None else host
    ranks: dict[tuple[int, int], int] = {}
    result = []
    for gpu in sorted(host.gpus, key=lambda g: (g.pci_bus_id is None, g.pci_bus_id or "", g.key)):
        if gpu.pci_vendor_id is None or gpu.pci_device_id is None:
            continue
        ids = (gpu.pci_vendor_id, gpu.pci_device_id)
        rank = ranks.get(ids, 0)
        ranks[ids] = rank + 1
        result.append((f"gpu:{ids[0]:04x}:{ids[1]:04x}:{rank}", gpu))
    return tuple(result)


def _probe() -> HostInfo:
    errors: list[str] = []

    def read(source: str, call, default=None):
        try:
            return call()
        except Exception as error:  # noqa: BLE001 - a missing source is a `probe_errors` line, not a raise
            errors.append(error_line(source, error))
            return default

    os_build, native_arch, container, os_label = None, platform.machine(), None, None
    os_release: dict = {}
    if sys.platform == "win32":
        from skellytracker.core._hardware import windows as reader

        os_build = read("RtlGetVersion", reader.os_build)
        os_label = read("registry", lambda: reader.os_label(platform.release()))
        native_arch = read("IsWow64Process2", reader.native_arch)
        container = read("registry", reader.container)
    elif sys.platform == "darwin":
        from skellytracker.core._hardware import darwin as reader

        os_build = platform.mac_ver()[0] or None
        os_label = f"macOS {os_build}" if os_build else None
        native_arch = read("sysctl", lambda: reader.native_arch(platform.machine()), platform.machine())
    else:
        from skellytracker.core._hardware import linux as reader

        os_build = platform.release() or None
        os_release = read("os-release", platform.freedesktop_os_release, {})
        os_label = os_release.get("PRETTY_NAME")
        container = read("container", reader.container)
    physical, logical, memory = read("cpu and memory", reader.cores_and_memory, (None, os.cpu_count(), 0))
    merged = merge_gpus(read("nvml", nvml.read_gpus, []), read("os gpus", reader.gpus, []))
    gpus = tuple(with_driver_stack(gpu, platform.system(), platform.mac_ver()[0] or None, rocm_version()) for gpu in merged)
    return HostInfo(
        os_name=platform.system(), os_release=platform.release(), os_version=platform.version(),
        arch=platform.machine(), memory_total_bytes=memory, os_platform=platform.platform() or None,
        os_build=os_build, os_label=os_label, os_release_id=os_release.get("ID"),
        os_release_version_id=os_release.get("VERSION_ID"), native_arch=native_arch, cpu_name=read("cpu name", reader.cpu_name),
        cpu_physical_cores=physical, cpu_logical_cores=logical,
        cpu_max_frequency_hz=read("cpu frequency", reader.cpu_max_frequency_hz),
        gpus=gpus,
        virtualization=read("virtualization", reader.virtualization, VirtualizationInfo()),
        container=container, probe_errors=tuple(errors),
    )
