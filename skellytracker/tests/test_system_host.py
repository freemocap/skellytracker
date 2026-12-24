"""The host readers on fakes, and `probe_host()`."""

import dataclasses
import os
import platform
import sys
import threading
from typing import ClassVar

import pytest

from skellytracker.core._hardware import darwin, linux, nvml, pci
from skellytracker.core.system import host as host_module
from skellytracker.core.system.records import GpuInfo
from skellytracker.tests.hw_fakes import FakeNvml, install_nvml, nvml_gpu
from skellytracker.tests.hw_fakes import host as fake_host


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("00000000:01:00.0", "0000:01:00.0"),
        ("0000:01:00.0", "0000:01:00.0"),
        ("@System32\\drivers\\pci.sys,#65536;PCI bus %1, device %2, function %3;(1,0,0)", "0000:01:00.0"),
        ("PCI bus 1, device 0, function 0", "0000:01:00.0"),
        ("00010000:00:00.0", "10000:00:00.0"),
        ("../../devices/pci0000:00/0000:00:02.0", "0000:00:02.0"),
        ("slot 4", None),
    ],
)
def test_normalize_bus_id(text, expected):
    assert pci.normalize_bus_id(text) == expected


def adapter(bus, vendor_id=0x10DE, device_id=0x2484, software=False, luid=1, name="NVIDIA GeForce RTX 3070"):
    return GpuInfo(key=bus or f"luid:{luid:#x}", vendor=pci.vendor_of(vendor_id), name=name, pci_bus_id=bus,
                   pci_vendor_id=vendor_id, pci_device_id=device_id, pci_subsys_id=7, is_software=software, luid=luid,
                   driver_version="32.0.16.1088")


def test_second_adapter_and_software_adapter_are_dropped():
    adapters = [adapter("0000:01:00.0", luid=1), adapter("0000:00:02.0", 0x8086, 0xA780, luid=2, name="UHD 770"),
                adapter(None, luid=3), adapter(None, 0x1414, 0x8C, software=True, luid=4, name="Basic Render")]
    assert [a.luid for a in pci.drop_second_adapters(adapters)] == [1, 2]


def test_merge_keeps_the_os_facts_and_other_vendors(monkeypatch):
    install_nvml(monkeypatch, FakeNvml([nvml_gpu()]))
    amd = adapter("0000:03:00.0", 0x1002, 0x73BF, luid=9, name="Radeon RX 6800")
    shared = dataclasses.replace(adapter("0000:01:00.0", luid=5), shared_memory_bytes=32 * 2**30)  # DXGI `SharedSystemMemory`
    merged = host_module.merge_gpus(nvml.read_gpus(), [shared, amd])
    assert [g.key for g in merged] == ["0000:01:00.0", "0000:03:00.0"]
    nvidia, other = merged
    assert nvidia.luid == 5 and nvidia.driver_version == "610.88" and nvidia.vram_total_bytes == 8 * 2**30
    assert nvidia.shared_memory_bytes == 32 * 2**30 and other.shared_memory_bytes is None
    assert nvidia.nvidia.compute_capability == "8.6" and nvidia.nvidia.brand == "geforce"
    assert nvidia.pci_vendor_id == 0x10DE and nvidia.pci_device_id == 0x2484
    assert other.vendor == "amd" and other.driver_version == "32.0.16.1088" and other.nvidia is None


@pytest.mark.parametrize(("vendor", "version", "os_name", "expected"), [
    ("nvidia", "610.88", "Windows", ("nvidia", "610.88")),
    ("nvidia", "32.0.16.1088", "Windows", ("nvidia", "610.88")),  # the DXGI value, when NVML gives nothing
    ("nvidia", "580.95.05", "Linux", ("nvidia", "580.95.05")),
    ("nvidia", "535.104.05", "Linux", ("nvidia", "535.104.05")),
    ("nvidia", "570.169", "Linux", ("nvidia", "570.169")),
    ("nvidia", "570.133.07", "Linux", ("nvidia", "570.133.07")),
    ("nvidia", None, "Linux", (None, None)),  # for example the `nouveau` driver
    ("intel", "32.0.101.7088", "Windows", ("wddm", "32.0.101.7088")),
    ("amd", "32.0.21025.1024", "Windows", ("wddm", "32.0.21025.1024")),
    ("amd", "6.8.5", "Linux", ("rocm", "10.2.0")),
    ("intel", None, "Linux", (None, None)),
    ("amd", None, "Darwin", ("apple", "26.1")),
    ("apple", None, "Darwin", ("apple", "26.1")),
])
def test_the_driver_stack_names_the_stack_of_the_driver_version(vendor, version, os_name, expected):
    gpu = host_module.with_driver_stack(GpuInfo(key="x", vendor=vendor, driver_version=version), os_name, macos="26.1", rocm="10.2.0")
    assert (gpu.driver_stack, gpu.driver_version) == expected


def test_an_amd_gpu_on_linux_with_no_rocm_keeps_the_version_of_the_kernel_module():
    gpu = host_module.with_driver_stack(GpuInfo(key="x", vendor="amd", driver_version="6.8.5"), "Linux")
    assert (gpu.driver_stack, gpu.driver_version) == (None, "6.8.5")


def test_the_nvidia_form_of_a_windows_driver_version():
    assert host_module.nvidia_driver_version("31.0.15.5222") == "552.22"
    assert host_module.nvidia_driver_version("32.0.101.7088") == "32.0.101.7088"  # an Intel version has other part lengths


def test_merge_keeps_is_integrated_of_the_os_gpu(monkeypatch):
    install_nvml(monkeypatch, FakeNvml([nvml_gpu()]))
    dedicated = dataclasses.replace(adapter("0000:01:00.0", luid=5), is_integrated=False)  # DXCore `IsIntegrated` on Windows
    intel = dataclasses.replace(adapter("0000:00:02.0", 0x8086, 0xA780, luid=2, name="UHD 770"), is_integrated=True)
    merged = {gpu.key: gpu.is_integrated for gpu in host_module.merge_gpus(nvml.read_gpus(), [dedicated, intel])}
    assert merged == {"0000:01:00.0": False, "0000:00:02.0": True}
    assert host_module.merge_gpus(nvml.read_gpus(), [])[0].is_integrated is None  # no OS fact: not known


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows readers")
def test_with_no_dxcore_is_integrated_stays_none(monkeypatch):
    from skellytracker.core._hardware import windows

    real = windows.ctypes.WinDLL

    def no_dxcore(name, *args, **kwargs):
        if name == "dxcore":
            raise OSError("dxcore.dll is not on this system")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(windows.ctypes, "WinDLL", no_dxcore)
    assert windows.dxcore_factory() is None
    assert windows.is_integrated(None, windows._Luid(1, 0)) is None  # no heuristic
    assert {gpu.is_integrated for gpu in windows.dxgi_adapters()} <= {None}  # DXGI still gives each adapter


def test_two_identical_gpus_get_two_device_keys(monkeypatch):
    fake = FakeNvml([nvml_gpu(bus="00000000:02:00.0", uuid="GPU-b"), nvml_gpu(bus="00000000:01:00.0", uuid="GPU-a")])
    install_nvml(monkeypatch, fake)
    gpus = host_module.merge_gpus(nvml.read_gpus(), [])
    host = dataclasses.replace(host_module.probe_host(), gpus=gpus)
    keys = host_module.gpu_device_keys(host)
    assert [(key, gpu.pci_bus_id) for key, gpu in keys] == [("gpu:10de:2484:0", "0000:01:00.0"), ("gpu:10de:2484:1", "0000:02:00.0")]


def test_nvml_failure_is_cached_for_the_process_id(monkeypatch):
    fake = install_nvml(monkeypatch, FakeNvml(fail="NVML Shared Library Not Found"))
    for _ in range(2):
        with pytest.raises(nvml.NvmlUnavailableError, match="Not Found"):
            nvml.read_gpus()
    assert fake.init_calls == 1
    assert nvml.free_bytes("0000:01:00.0") is None
    monkeypatch.setattr(os, "getpid", lambda: -5)
    fake.fail = None
    assert nvml.read_gpus() == [] and fake.init_calls == 2


def test_probe_host_does_not_raise_with_no_nvml(monkeypatch):
    install_nvml(monkeypatch, FakeNvml(fail="no driver"))
    info = host_module.probe_host()
    assert any(line.startswith("nvml: ") for line in info.probe_errors)
    assert all(gpu.nvidia is None for gpu in info.gpus)
    assert host_module.probe_host() is info  # cached for the process


def test_probe_host_has_no_hostname(monkeypatch):
    install_nvml(monkeypatch, FakeNvml([nvml_gpu()]))
    info = host_module.probe_host()
    node = platform.node().lower()
    assert info.memory_total_bytes > 0 and info.cpu_logical_cores
    assert info.cpu_max_frequency_hz is None or 2e8 < info.cpu_max_frequency_hz < 1e10
    assert node and node not in repr(dataclasses.asdict(info)).lower()
    assert next(g for g in info.gpus if g.nvidia).nvidia.uuid.startswith("GPU-")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is POSIX only")
def test_nvml_read_works_in_a_fork_child_while_a_thread_holds_the_locks(monkeypatch):
    fake = install_nvml(monkeypatch, FakeNvml([nvml_gpu()]))
    held, release = threading.Event(), threading.Event()

    def hold():
        with nvml.lock(), fake.libLoadLock:
            held.set()
            release.wait(20)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(5)
    pid = os.fork()
    if pid == 0:  # the child: a read must not wait for a lock that the parent thread holds
        ok = len(nvml.read_gpus()) == 1 and fake.shutdown_calls == 0 and not fake.libLoadLock.locked()
        os._exit(0 if ok else 1)
    release.set()
    thread.join()
    assert os.waitpid(pid, 0)[1] == 0


def linux_root(tmp_path):
    for path, text in {
        "proc/cpuinfo": "processor\t: 0\nmodel name\t: AMD Ryzen 7 5800X\nphysical id\t: 0\ncore id\t: 0\n"
                        "flags\t\t: fpu hypervisor\n\nprocessor\t: 1\nmodel name\t: AMD Ryzen 7 5800X\n"
                        "physical id\t: 0\ncore id\t: 1\nflags\t\t: fpu hypervisor\n",
        "proc/meminfo": "MemTotal:       32768000 kB\nMemFree:  100 kB\n",
        "proc/sys/kernel/osrelease": "6.8.0-generic\n",
        "proc/1/cgroup": "0::/docker/abc\n",
        "sys/class/drm/card0/device/uevent": "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n",
        "sys/class/drm/card0/device/vendor": "0x1002\n",
        "sys/class/drm/card0/device/device": "0x73bf\n",
        "sys/class/drm/card0/device/subsystem_device": "0x0e3a\n",
        "sys/class/drm/card0/device/boot_vga": "1\n",
        "sys/class/drm/card0/device/board_info": "type : cem\n",  # the kernel hides this file on an APU
        "sys/class/drm/card0/device/mem_info_vram_total": "17163091968\n",
        "sys/class/drm/card0-HDMI-A-1/status": "connected\n",
        "sys/module/amdgpu/version": "6.8.5\n",
        "sys/fs/cgroup/cpu.max": "150000 100000\n",
        "sys/fs/cgroup/memory.max": "max\n",
        "etc/os-release": 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04 LTS"\n',
    }.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
    return tmp_path


def test_linux_readers_on_fake_files(tmp_path):
    root = linux_root(tmp_path)
    assert linux.cpu_name(root) == "AMD Ryzen 7 5800X" and linux.cpu_max_frequency_hz(root) is None
    (root / "sys/devices/system/cpu/cpu0/cpufreq").mkdir(parents=True)
    (root / "sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq").write_text("4850195\n", encoding="utf-8")
    assert linux.cpu_max_frequency_hz(root) == 4_850_195_000
    physical, _, memory = linux.cores_and_memory(root)
    assert (physical, memory) == (2, 32768000 * 1024)
    (gpu,) = linux.gpus(root)
    assert (gpu.key, gpu.vendor, gpu.pci_device_id, gpu.driver_version) == ("0000:03:00.0", "amd", 0x73BF, "6.8.5")
    assert gpu.vram_total_bytes == 17163091968 and gpu.is_integrated is False  # `board_info`, not the boot GPU
    virtualization = linux.virtualization(root, detect_virt=False)
    assert (virtualization.is_wsl, virtualization.is_vm, virtualization.hypervisor) == (False, True, "unknown")
    container = linux.container(root, environ={"NVIDIA_VISIBLE_DEVICES": "all", "CUDA_VERSION": "13.0"})
    assert (container.runtime, container.cpu_quota_cores, container.memory_limit_bytes) == ("docker", 1.5, None)
    assert container.base_os == "Ubuntu 24.04 LTS" and container.nvidia.visible_devices == "all"


def test_linux_wsl_and_no_container(tmp_path):
    (tmp_path / "proc/sys/kernel").mkdir(parents=True)
    (tmp_path / "proc/sys/kernel/osrelease").write_text("5.15.167.4-microsoft-standard-WSL2\n", encoding="utf-8")
    assert linux.virtualization(tmp_path, detect_virt=False).is_wsl is True
    assert linux.container(tmp_path, environ={}) is None and linux.gpus(tmp_path) == []


PCI_IDS = ("# a comment line\n"
           "1002  Advanced Micro Devices, Inc. [AMD/ATI]\n"
           "\t73bf  Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]\n"
           "\t\t1002 0e3a  Radeon RX 6900 XT\n"
           "8086  Intel Corporation\n"
           "\t4680  AlderLake-S GT1\n"
           "\t\t8086 73bf  A subsystem line\n"
           "C 03  Display controller\n"
           "\t00  VGA compatible controller\n"
           "8086  A line after the start of the class section\n"
           "\t9999  Not a device\n")


def test_pci_ids_device_name():
    assert pci.device_name(PCI_IDS, 0x8086, 0x4680) == "AlderLake-S GT1"
    assert pci.device_name(PCI_IDS, 0x1002, 0x73BF) == "Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]"
    assert pci.device_name(PCI_IDS, 0x8086, 0x73BF) is None  # a device of an other vendor, and a subsystem line
    assert pci.device_name(PCI_IDS, 0x1002, 0x0E3A) is None  # a subsystem id is not a device id
    assert pci.device_name(PCI_IDS, 0x8086, 0x9999) is None  # after the start of the class section
    assert pci.device_name(PCI_IDS, 0x10DE, 0x2484) is None and pci.device_name("", 0x8086, 0x4680) is None


def test_linux_gpu_name_from_pci_ids(tmp_path):
    root = linux_root(tmp_path)
    assert linux.gpus(root)[0].name is None  # no `pci.ids` file
    for path, text in {"usr/share/misc/pci.ids": PCI_IDS, "sys/class/drm/card1/device/vendor": "0x8086\n",
                       "sys/class/drm/card1/device/device": "0x4680\n",
                       "sys/class/drm/card1/device/uevent": "DRIVER=i915\nPCI_SLOT_NAME=0000:00:02.0\n"}.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    assert {gpu.key: gpu.name for gpu in linux.gpus(root)} == {
        "0000:00:02.0": "AlderLake-S GT1", "0000:03:00.0": "Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]"}
    (root / "usr/share/hwdata").mkdir(parents=True)
    (root / "usr/share/hwdata/pci.ids").write_text("8086  Intel Corporation\n\t4680  The hwdata name\n", encoding="utf-8")
    (root / "sys/class/drm/card0/device/product_name").write_text("AMD Radeon RX 6900 XT\n", encoding="utf-8")
    assert {gpu.key: gpu.name for gpu in linux.gpus(root)} == {  # `hwdata` first; `product_name` before `pci.ids`
        "0000:00:02.0": "The hwdata name", "0000:03:00.0": "AMD Radeon RX 6900 XT"}


def test_darwin_gpus_from_registry_entries():
    # The keys are the IORegistry key names. `ioreg -l -w0 -r -c IOAccelerator` and `-c IOPCIDevice` show them.
    (gpu,) = darwin.gpus_from_registry([{"model": "Apple M2", "vendor-id": bytes.fromhex("6b100000")}])  # Apple Silicon
    assert (gpu.key, gpu.vendor, gpu.name, gpu.pci_bus_id) == ("apple:0:Apple M2", "apple", "Apple M2", None)
    assert gpu.vram_total_bytes is None  # unified memory: no VRAM property
    assert darwin.gpus_from_registry([{"model": "Apple M1 Pro"}])[0].vendor == "apple"
    integrated, discrete = darwin.gpus_from_registry([  # an Intel Mac with a discrete GPU
        {"model": b"Intel UHD Graphics 630\x00", "vendor-id": bytes.fromhex("86800000"), "VRAM,totalMB": bytes.fromhex("00060000")},
        {"model": b"AMD Radeon Pro 5500M\x00", "vendor-id": bytes.fromhex("02100000"), "VRAM,totalMB": 8192},
    ])
    assert (integrated.vendor, integrated.name, integrated.vram_total_bytes) == ("intel", "Intel UHD Graphics 630", 1536 * 2**20)
    assert (discrete.key, discrete.vendor, discrete.vram_total_bytes) == ("apple:1:AMD Radeon Pro 5500M", "amd", 8 * 2**30)
    (unknown,) = darwin.gpus_from_registry([{"model": None, "vendor-id": "wrong type", "VRAM,totalMB": None}])
    assert (unknown.vendor, unknown.name, unknown.vram_total_bytes) == ("other", None, None)


def test_darwin_cpu_max_frequency():
    assert darwin.cpu_max_frequency_hz({"hw.cpufrequency_max": 2_600_000_000, "hw.cpufrequency": 2_400_000_000}.get) == 2_600_000_000
    assert darwin.cpu_max_frequency_hz({"hw.cpufrequency": 2_400_000_000}.get) == 2_400_000_000
    assert darwin.cpu_max_frequency_hz({}.get) is None  # Apple Silicon


@pytest.mark.skipif(sys.platform == "darwin", reason="a host with no IOKit")
def test_darwin_registry_reader_gives_no_entry_with_no_iokit():
    assert darwin.gpu_registry_entries() == [] and darwin.gpus() == []


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows readers")
def test_windows_registry_readers_on_a_fake_registry():
    from skellytracker.core._hardware import windows

    class FakeRegistry:
        HKEY_LOCAL_MACHINE = 0
        values: ClassVar[dict] = {("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "ProcessorNameString"): "Intel(R) Core(TM) i7 ",
                  ("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "~MHz"): 3408,
                  ("HARDWARE\\DESCRIPTION\\System\\BIOS", "SystemManufacturer"): "VMware, Inc.",
                  ("HARDWARE\\DESCRIPTION\\System\\BIOS", "SystemProductName"): "VMware Virtual Platform"}

        class OpenKey:
            def __init__(self, _root, key):
                self.key = key

            def __enter__(self):
                return self.key

            def __exit__(self, *_):
                return False

        @classmethod
        def QueryValueEx(cls, key, name):
            if (key, name) not in cls.values:
                raise FileNotFoundError(name)
            return cls.values[(key, name)], 1

    assert windows.cpu_name(FakeRegistry) == "Intel(R) Core(TM) i7"
    assert windows.cpu_max_frequency_hz(FakeRegistry) == 3_408_000_000
    assert windows.cpu_max_frequency_hz(type("NoValue", (FakeRegistry,), {"values": {}})) is None
    assert windows.virtualization(FakeRegistry).hypervisor == "vmware"
    assert windows.container(FakeRegistry) is None
    key = "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion"
    full = type("Full", (FakeRegistry,), {"values": {(key, "ProductName"): "Windows 10 Home", (key, "DisplayVersion"): "26H2"}})
    assert windows.os_label("11", full) == "Windows 11 Home 26H2"
    only_name = type("Name", (FakeRegistry,), {"values": {(key, "ProductName"): "Windows 10 Pro"}})
    assert windows.os_label("11", only_name) == "Windows 11 Pro"
    assert windows.os_label("11", type("NoValue", (FakeRegistry,), {"values": {}})) is None


def test_physical_cores_reads_no_gpu_and_gives_the_value_of_a_probed_host(monkeypatch):
    monkeypatch.setattr(host_module, "_cached", None)
    monkeypatch.setattr(nvml, "read_gpus", lambda: pytest.fail("physical_cores() must make no NVML call"))
    found = host_module.physical_cores()
    assert found is None or found >= 1
    monkeypatch.setattr(host_module, "_cached", dataclasses.replace(fake_host(), cpu_physical_cores=8))
    assert host_module.physical_cores() == 8


def drm_device(tmp_path, driver, status="active"):
    device = tmp_path / "sys/class/drm/card0/device"
    (device / "drm/renderD128").mkdir(parents=True)
    (device / "power").mkdir()
    (device / "power/runtime_status").write_text(status + "\n", encoding="utf-8")
    return device, driver


@pytest.mark.parametrize(("flags", "expected"), [(0x1, True), (0x0, False), (None, None)])
def test_linux_amdgpu_is_integrated_is_the_fusion_flag_of_the_kernel(tmp_path, monkeypatch, flags, expected):
    import ctypes

    monkeypatch.setattr(linux.platform, "machine", lambda: "x86_64")
    calls = []

    def ioctl(node, request, argument, keep=()):
        calls.append((node, request, argument.query, argument.return_size))
        if flags is None:
            return False  # an error or a timeout
        ctypes.memmove(argument.return_pointer + 136, flags.to_bytes(8, "little"), 8)  # `ids_flags`
        return True

    device, driver = drm_device(tmp_path, "amdgpu")
    assert linux.integrated(device, driver, tmp_path, ioctl) is expected
    assert calls == [(tmp_path / "dev/dri/renderD128", 0x40206445, 0x16, 144)]
    (device / "board_info").write_text("type : cem\n", encoding="utf-8")
    assert linux.integrated(device, driver, tmp_path, ioctl) is False and len(calls) == 1  # the file answers, with no ioctl


def test_linux_intel_is_integrated_is_the_memory_fact_of_the_kernel(tmp_path, monkeypatch):
    import ctypes

    monkeypatch.setattr(linux.platform, "machine", lambda: "x86_64")
    device, _ = drm_device(tmp_path, "i915")

    def i915(classes):
        answer = len(classes).to_bytes(4, "little") + bytes(12) + b"".join(c.to_bytes(2, "little") + bytes(86) for c in classes)

        def ioctl(node, request, argument, keep=()):
            assert request == 0xC0106479 and argument.num_items == 1
            item = linux._I915Item.from_address(argument.items_ptr)
            assert item.query_id == 4
            if item.data_ptr:
                ctypes.memmove(item.data_ptr, answer, len(answer))
            item.length = len(answer)
            return True
        return ioctl

    assert linux.integrated(device, "i915", tmp_path, i915([0])) is True  # system memory only
    assert linux.integrated(device, "i915", tmp_path, i915([0, 1])) is False  # a region of the class `device`
    assert linux.integrated(device, "i915", tmp_path, i915([])) is None

    def xe(flags, params=2):
        answer = params.to_bytes(4, "little") + bytes(12) + flags.to_bytes(8, "little")

        def ioctl(node, request, argument, keep=()):
            assert request == 0xC0286440 and argument.query == 2
            if argument.data:
                ctypes.memmove(argument.data, answer, len(answer))
            argument.size = len(answer)
            return True
        return ioctl

    assert linux.integrated(device, "xe", tmp_path, xe(0)) is True
    assert linux.integrated(device, "xe", tmp_path, xe(1)) is False  # `HAS_VRAM`
    assert linux.integrated(device, "xe", tmp_path, xe(1, params=1)) is None


def test_linux_is_integrated_is_none_when_no_driver_states_it(tmp_path, monkeypatch):
    def never(*_args, **_kwargs):
        raise AssertionError("no ioctl")

    monkeypatch.setattr(linux.platform, "machine", lambda: "x86_64")
    device, _ = drm_device(tmp_path, "amdgpu", status="suspended")
    assert linux.integrated(device, "amdgpu", tmp_path, never) is None  # an open resumes a GPU that sleeps
    (device / "power/runtime_status").write_text("active\n", encoding="utf-8")
    for driver in ("nvidia", "nouveau", "radeon", None):
        assert linux.integrated(device, driver, tmp_path, never) is None
    monkeypatch.setattr(linux.platform, "machine", lambda: "ppc64le")
    assert linux.integrated(device, "amdgpu", tmp_path, never) is None  # an other ioctl encoding
    monkeypatch.setattr(linux.platform, "machine", lambda: "x86_64")
    (device / "drm/renderD129").mkdir()
    assert linux.integrated(device, "amdgpu", tmp_path, never) is None  # not one render node
    assert linux._drm_ioctl(tmp_path / "dev/dri/renderD128", linux.AMDGPU_INFO, linux._AmdgpuInfo()) is False  # no such node


def test_the_rocm_target_of_an_amd_gpu_comes_from_the_kfd_topology(tmp_path):
    """`gfx_target_version` is `major * 10000 + minor * 100 + stepping`; a node with no SIMD is a CPU."""
    root = linux_root(tmp_path)
    assert linux.gfx_targets(root) == {} and linux.gpus(root)[0].amd_gfx_target is None  # no KFD topology
    nodes = root / "sys/class/kfd/kfd/topology/nodes"
    for node, lines in {
        "0": ["cpu_cores_count 16", "simd_count 0", "gfx_target_version 0", "device_id 0"],
        "1": ["cpu_cores_count 0", "simd_count 80", "gfx_target_version 100300", f"device_id {0x73BF}"],
        "2": ["simd_count 2", "gfx_target_version 90010", f"device_id {0x7408}", "sdma_fw_version 8"],
        "3": ["simd_count 2", "gfx_target_version 110501", f"device_id {0x1586}"],
    }.items():
        (nodes / node).mkdir(parents=True)
        (nodes / node / "properties").write_text("".join(line + chr(10) for line in lines), encoding="utf-8")
    assert linux.gfx_targets(root) == {0x73BF: "gfx1030", 0x7408: "gfx90a", 0x1586: "gfx1151"}
    assert linux.gpus(root)[0].amd_gfx_target == "gfx1030"
