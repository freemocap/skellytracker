"""The `cuda` choice of `OnnxSession` runs on the CUDA pack of the EP store when ONNX Runtime has no built-in CUDA EP."""

from unittest.mock import MagicMock, patch

import onnxruntime as ort
import pytest

from skellytracker.core.eps import registration
from skellytracker.core.eps.records import RegisteredEp
from skellytracker.core.errors import EpUnavailableError
from skellytracker.core.sessions import ort_session_utils
from skellytracker.core.sessions.model_registry import ModelSource
from skellytracker.core.sessions.onnx_session import (
    OnnxModelSpec,
    OnnxSession,
    OnnxSessionConfig,
    SessionCreationError,
)

MODULE = "skellytracker.core.sessions.onnx_session"


@pytest.fixture(autouse=True, params=["not registered", "registered"])
def pack_build(monkeypatch, request):
    """ONNX Runtime also lists the CUDA EP after the process registered the pack: the pack is still the one to use."""
    listed, packs = ["DmlExecutionProvider", "CPUExecutionProvider"], {}
    if request.param == "registered":
        listed, packs = ["CUDAExecutionProvider", *listed], {"cuda-cu13": RegisteredEp("cuda", "CUDAExecutionProvider", "cuda-cu13", "0", "x.dll")}
    monkeypatch.setattr(ort_session_utils.ort, "get_available_providers", lambda: listed)
    monkeypatch.setattr(registration, "_registered", packs)
    monkeypatch.setattr("skellytracker.core.eps.ensure_registered", lambda key: None)


def _config(tmp_path, **changes):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"not-a-real-onnx-model")
    spec = OnnxModelSpec(name="m", source=ModelSource(local_path=str(model)), input_size=(64, 48), cuda_use_tf32=False)
    return OnnxSessionConfig(batch_size=1, models=[spec], execution_provider="cuda", **changes), model


def _create(config, model, **build):
    with (
        patch(f"{MODULE}.resolve_model_path", return_value=model),
        patch(f"{MODULE}.ensure_cuda_dlls_loaded") as old_dlls,
        patch(f"{MODULE}.select_best_cuda_device") as old_device,
        patch("skellytracker.core.eps.build_session", **build) as build_session,
    ):
        session = OnnxSession.create(config)
    old_dlls.assert_not_called()
    old_device.assert_not_called()
    return session, build_session


@pytest.mark.parametrize(("limit", "arena"), [({}, {}), ({"gpu_mem_limit": 5}, {"arena.max_mem": "5"})])
def test_cuda_builds_each_model_with_the_pack(tmp_path, monkeypatch, limit, arena):
    monkeypatch.setattr("skellytracker.core.eps.check_start", lambda key: ())
    config, model = _config(tmp_path, **limit)
    fake = MagicMock(spec=ort.InferenceSession)
    session, build = _create(config, model, return_value=(fake, object()))
    build.assert_called_once_with(str(model), execution_provider="cuda", ep_options={"use_tf32": "0", **arena}, intra_op_num_threads=None)
    assert session.get_session("m") is fake


def test_a_missing_pack_is_a_session_creation_error_with_the_reason(tmp_path, monkeypatch):
    def refuse(key):
        raise EpUnavailableError("The pack cuda-cu13 is not installed.")

    monkeypatch.setattr("skellytracker.core.eps.check_start", refuse)
    config, model = _config(tmp_path)
    with pytest.raises(SessionCreationError, match="cuda-cu13 is not installed"):
        _create(config, model)
    assert not ort_session_utils.provider_loads("cuda")


@pytest.mark.parametrize("device_id", [0, 1])
def test_a_device_id_is_refused_and_not_ignored(tmp_path, monkeypatch, device_id):
    monkeypatch.setattr("skellytracker.core.eps.check_start", lambda key: ())
    config, model = _config(tmp_path, device_id=device_id)
    with pytest.raises(SessionCreationError, match="takes no device_id"):
        _create(config, model)
