"""The loader of the EP catalog (`ep_catalog.yaml`) and of its lock (`ep_lock.yaml`).

The catalog owns the EP keys, the allowed EP options, the packs and the hardware
classes. It holds no version. The lock holds the ONNX Runtime pins (`ort_core`), the indexes, and the
version, the URL, the sha256 and the sizes of each wheel of each pack. The versions
of the lock come from the `ep-` dependency groups of `pyproject.toml` (ADR-J6N5). Both files are package
data.
"""

import functools
import hashlib
import importlib.resources
import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass

import yaml

from skellytracker.core.eps.records import Options, ReasonCode
from skellytracker.core.errors import EpRequestError

POSITIVE_INT = "positive-int"


def revision_of(catalog_text: str) -> str:
    """The catalog revision: the sha256 of the catalog text with `\\n` line ends."""
    return hashlib.sha256(catalog_text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def platform_tag() -> str:
    """The pack platform of this process: `win_amd64`, `manylinux_x86_64`, `macosx_arm64`, or an other tag."""
    machine = platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "win_amd64"
    if sys.platform == "linux" and machine in ("x86_64", "amd64"):
        return "manylinux_x86_64"
    if sys.platform == "darwin" and machine == "arm64":
        return "macosx_arm64"
    return f"{sys.platform}_{machine}"


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(".") if part.isdigit())


def driver_branch(driver_version: str | None) -> int | None:
    """The NVIDIA driver branch: the major version, down to a multiple of 5. `582.78` is R580."""
    major = (driver_version or "").split(".")[0]
    return int(major) // 5 * 5 if major.isdigit() else None


@dataclass(frozen=True)
class EpCatalog:
    data: dict
    lock: dict
    revision: str

    @property
    def ort_version(self) -> str:
        return self.data["ort_core"]["version"]

    @property
    def ort_distribution(self) -> tuple[str, str]:
        """The name and the version of the ONNX Runtime distribution of this platform."""
        core = self.data["ort_core"]
        row = core["windows"] if sys.platform == "win32" else core
        return row["package"], row["version"]

    def keys(self) -> tuple[str, ...]:
        """The EP keys that a request can name, in catalog order. A reserved key is not one of them."""
        return tuple(key for key, row in self.data["eps"].items() if row["kind"] != "reserved")

    def ep(self, key: str) -> dict:
        """The row of an EP key. A reserved key or an unknown key raises `EpRequestError` with the reason."""
        row = self.data["eps"].get(key) if isinstance(key, str) else None
        if row is None:
            raise EpRequestError(f"'{key}' is not an EP key. The EP keys are: {', '.join(self.keys())}.")
        if row["kind"] == "reserved":
            raise EpRequestError(f"The EP key '{key}' is reserved: {row['reason']}.")
        return row

    def on_platform(self, key: str) -> bool:
        """False when `platforms` of a built-in EP does not name this platform."""
        return platform_tag() in self.ep(key).get("platforms", (platform_tag(),))

    def windows_ml(self, key: str) -> bool:
        """True when this platform takes the EP from the Windows ML catalog: a platform of `windows_ml` of the EP row."""
        return platform_tag() in self.ep(key).get("windows_ml", ())

    def pack(self, key: str) -> dict | None:
        """The pack row of a plugin EP key on this platform; `None` for a built-in EP and for an EP of the Windows ML catalog.

        It is the first pack whose `library` map names this platform. With no such pack, it is the first pack: the
        lock has no row for it.
        """
        packs = self.ep(key).get("packs")
        if not packs or self.windows_ml(key):
            return None
        return next((pack for pack in packs if platform_tag() in pack.get("library", {})), packs[0])

    def ep_status(self, key: str) -> str:
        """The catalog status of an EP key: `ready`, `test` or `field-test`, from its pack row or else its EP row."""
        return (self.pack(key) or self.ep(key)).get("status", "ready")

    def device_row(self, key: str) -> dict | None:
        """The row with the GPU floors of an EP that runs on one GPU: the pack row, a built-in row with `selects_gpu`, or
        the EP row of an EP of the Windows ML catalog."""
        row = self.ep(key)
        return self.pack(key) or (row if row.get("selects_gpu") or self.windows_ml(key) else None)

    def pack_by_id(self, pack_id: str) -> tuple[str, dict] | None:
        """The EP key and the row of a pack id, also for a test pack."""
        for key, row in self.data["eps"].items():
            for pack in [*row.get("packs", ()), *row.get("test_packs", ())]:
                if pack["id"] == pack_id:
                    return key, pack
        return None

    def pack_lock(self, pack_id: str, tag: str | None = None) -> dict | None:
        """The lock row of a pack for a platform tag; `None` when the platform has no such pack."""
        return self.lock.get("packs", {}).get(pack_id, {}).get(tag or platform_tag())

    def pack_devices(self, pack_id: str, tag: str | None = None) -> tuple[str, ...]:
        """The GPU architectures that the pack has a device wheel for, for example `gfx1100`; empty for a pack with no such wheel."""
        wheels = (self.pack_lock(pack_id, tag) or {}).get("wheels", ())
        return tuple(sorted({wheel["device"] for wheel in wheels if "device" in wheel}))

    def check_options(self, key: str, options: Mapping | None) -> Options:
        """The options as a sorted tuple. A name or a value that the catalog does not list raises `EpRequestError`."""
        allowed = self.ep(key)["options"]["allowed"]
        for name, value in (options or {}).items():
            if name not in allowed:
                raise EpRequestError(
                    f"The EP '{key}' has no option '{name}'. The allowed options are: {', '.join(allowed) or 'none'}.")
            rule = allowed[name]
            ok = isinstance(value, str) and (
                (value.isascii() and value.isdigit() and int(value) > 0) if rule == POSITIVE_INT else value in rule)
            if not ok:
                wanted = "a positive integer" if rule == POSITIVE_INT else " or ".join(rule)
                raise EpRequestError(f"The option '{name}' of the EP '{key}' must be {wanted}, as a string, not {value!r}.")
        return tuple(sorted((options or {}).items()))

    def default_options(self, key: str, precision: str | None = None) -> Options:
        """The performance options of an EP for a precision. A caller passes them as `ep_options`."""
        return tuple(sorted(self.ep(key)["options"].get("defaults", {}).get(precision, {}).items()))

    def ort_untested(self, pack: dict, ort_version: str | None = None) -> bool:
        """True when ONNX Runtime `ort_version` is outside the versions that the pack was tested with."""
        core = ort_version or self.ort_version
        ort = pack.get("ort", {})
        if "vendor_tested" in ort:
            low, high = (version_tuple(text) for text in ort["vendor_tested"])
            return not low <= version_tuple(core)[: len(high)] <= high
        return core not in ort.get("verified_by_us", ())

    def floors_reason(self, pack: dict, gpu) -> tuple[ReasonCode, str] | None:
        """Why a GPU (`GpuInfo`) does not pass the floors of a pack: `(reason code, reason)`, or `None`."""
        requires = pack.get("requires", {})
        if requires.get("vendor") and gpu.vendor != requires["vendor"]:
            return "no-device", f"the pack needs a GPU of the vendor {requires['vendor']}"
        capability = None if gpu.nvidia is None else gpu.nvidia.compute_capability
        if "cc_min" in requires and (capability is None or version_tuple(capability) < version_tuple(requires["cc_min"])):
            return "cc-too-low", f"the pack needs compute capability {requires['cc_min']} or higher, the GPU has {capability}"
        branch, floor = driver_branch(gpu.driver_version), requires.get("driver_branch_min")
        if isinstance(floor, dict):
            floor = floor.get(platform_tag())
        if floor is not None and (branch is None or branch < floor):
            return "driver-too-old", (f"the pack needs an NVIDIA driver of R{floor} or later, "
                                      f"the driver is {gpu.driver_version}")
        devices = self.pack_devices(pack.get("id", ""))
        if devices and gpu.amd_gfx_target not in devices:  # the pack holds ROCm: one device wheel for each GPU architecture
            if gpu.amd_gfx_target is None:
                return "gfx-target-unknown", "the pack needs the ROCm target of the GPU, and the kernel driver does not give it"
            return "gfx-target-unsupported", f"the pack has no ROCm wheel for the GPU architecture {gpu.amd_gfx_target}"
        return None


def fill_from_lock(data: dict, lock: dict) -> dict:
    """`data` with the values that only the lock holds: `ort_core`, `indexes`, and for each pack row
    `package`, `version` and `index` (of its plugin wheel) and `dependency_wheels` (each other wheel).

    A `dependency_wheels` version is a string when each platform of the pack has the wheel at one version, else a map
    from a platform to a version. A pack with no lock row stays as it is. It changes `data` and gives it back.
    """
    data["ort_core"], data["indexes"] = lock.get("ort_core"), lock.get("indexes", {})
    packs = [pack for row in data["eps"].values() for pack in (*row.get("packs", ()), *row.get("test_packs", ()))]
    for pack in packs:
        rows = lock.get("packs", {}).get(pack["id"]) or {}
        if not rows:
            continue
        plugin = next(iter(rows.values()))["wheels"][0]
        pack.update({name: plugin[name] for name in ("package", "version", "index")})
        found: dict[str, dict] = {}
        for tag, row in rows.items():
            for wheel in row["wheels"][1:]:
                found.setdefault(wheel["package"], {"package": wheel["package"], "index": wheel["index"], "version": {}})["version"][tag] = wheel["version"]
        for wheel in found.values():
            versions = wheel["version"]
            if set(versions) == set(rows) and len(set(versions.values())) == 1:
                wheel["version"] = next(iter(versions.values()))
        if found:
            pack["dependency_wheels"] = list(found.values())
    return data


@functools.cache
def load_catalog() -> EpCatalog:
    """The EP catalog of this package. It is read one time for each process."""
    files = importlib.resources.files("skellytracker.core.eps")
    text = files.joinpath("ep_catalog.yaml").read_text(encoding="utf-8")
    lock = yaml.safe_load(files.joinpath("ep_lock.yaml").read_text(encoding="utf-8")) or {}
    return EpCatalog(data=fill_from_lock(yaml.safe_load(text), lock), lock=lock, revision=revision_of(text))
