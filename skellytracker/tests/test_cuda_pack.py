"""The `cuda` choice of the old `Tracker`: the probe of the CUDA pack and the warning when the CPU takes its place."""

import logging

import pytest

from skellytracker.core.eps import catalog as catalog_module
from skellytracker.core.eps import recommendation, registration, state, store
from skellytracker.core.sessions import cuda_pack, ort_session_utils
from skellytracker.tests.hw_fakes import fake_pack, gpu, host


@pytest.fixture(autouse=True)
def pack_build(tmp_path, monkeypatch):
    """A Windows PC whose ONNX Runtime has no built-in CUDA EP, with an empty EP store."""
    monkeypatch.setenv(store.STORE_VARIABLE, str(tmp_path / "eps"))
    monkeypatch.setattr(catalog_module, "platform_tag", lambda: "win_amd64")
    monkeypatch.setattr(ort_session_utils.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(registration, "_registered", {})
    monkeypatch.setattr(registration, "core_mismatch", lambda catalog: None)
    monkeypatch.setattr(store, "_warned", set())


def on_host(monkeypatch, *gpus):
    for module in (cuda_pack, recommendation, state):
        monkeypatch.setattr(module, "probe_host", lambda: host(*gpus))


@pytest.mark.parametrize(("nvidia", "text"), [
    (gpu(), "Run `skellytracker-eps install cuda`"),
    (gpu(driver="560.1"), "Update the driver, then run `skellytracker-eps install cuda`"),
    (gpu(cc="6.1"), "the GPU has 6.1"),
], ids=["no pack", "old driver", "old GPU"])
def test_a_tracker_on_the_cpu_with_an_nvidia_gpu_gives_one_warning(monkeypatch, caplog, nvidia, text):
    on_host(monkeypatch, nvidia)
    with caplog.at_level(logging.WARNING):
        assert [ort_session_utils.auto_detect_provider() for _ in range(2)] == ["cpu", "cpu"]
    (record,) = caplog.records
    assert "this system has an NVIDIA GPU" in record.message and text in record.message


@pytest.mark.parametrize("gpus", [(), (gpu("intel", cc=None),)], ids=["no GPU", "Intel"])
def test_a_tracker_on_a_system_with_no_nvidia_gpu_gives_no_warning(monkeypatch, caplog, gpus):
    on_host(monkeypatch, *gpus)
    with caplog.at_level(logging.WARNING):
        assert ort_session_utils.auto_detect_provider() == "cpu"
    assert caplog.records == []


def test_a_pack_that_does_not_register_is_not_chosen(monkeypatch, caplog):
    on_host(monkeypatch, gpu())
    fake_pack("cuda")  # a manifest with no library: the start check passes, and the registration fails
    with caplog.at_level(logging.WARNING):
        assert ort_session_utils.auto_detect_provider() == "cpu"
    assert "does not register" in caplog.text
