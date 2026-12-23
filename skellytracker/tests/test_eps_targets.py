"""The targets of each EP on a host: its GPUs, the chip for `coreml`, or none."""

import dataclasses

import pytest

from skellytracker.core import eps
from skellytracker.core.eps import catalog as catalog_module
from skellytracker.core.eps.targets import target_of, targets
from skellytracker.tests.hw_fakes import GIB, gpu, host

SMALL, LARGE = gpu(), gpu(vram=24 * GIB, bus="0000:02:00.0", device_id=0x2684)
INTEL = gpu("intel", cc=None, vram=None, bus="0000:00:02.0", device_id=0xA780)
PC = host(SMALL, LARGE, INTEL)
MAC = dataclasses.replace(host(os_name="Darwin", arch="arm64"), cpu_name="Apple M2 Pro")


@pytest.mark.parametrize(("tag", "system", "key", "expected"), [
    ("win_amd64", PC, "cuda", ["gpu:10de:2684:0", "gpu:10de:2484:0"]),  # the most VRAM first
    ("win_amd64", PC, "directml", ["gpu:10de:2684:0", "gpu:10de:2484:0", "gpu:8086:a780:0"]),
    ("win_amd64", PC, "amdgpu", []),
    ("win_amd64", PC, "coreml", []),
    ("win_amd64", PC, "cpu", []),
    ("macosx_arm64", MAC, "coreml", ["chip:apple-m2-pro"]),
    ("macosx_arm64", MAC, "amdgpu", []),  # an EP with no pack on this platform does not run on the chip
    ("macosx_arm64", MAC, "directml", []),
])
def test_the_targets_of_an_ep(monkeypatch, tag, system, key, expected):
    monkeypatch.setattr(catalog_module, "platform_tag", lambda: tag)
    assert [target.check_key for target in targets(eps.load_catalog(), key, system)] == expected


def test_the_target_of_a_device_key(monkeypatch):
    monkeypatch.setattr(catalog_module, "platform_tag", lambda: "win_amd64")
    catalog = eps.load_catalog()
    assert target_of(catalog, "cuda", PC).unit == LARGE and target_of(catalog, "cuda", PC, "gpu:10de:2484:0").unit == SMALL
    unknown = target_of(catalog, "cuda", PC, "gpu:10de:ffff:0")
    assert unknown.unit is None and unknown.state()[:2] == ("unsupported", "no-device")
