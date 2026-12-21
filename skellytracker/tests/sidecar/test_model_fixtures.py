"""Regression tests for cached_model_spec digest handling."""

from __future__ import annotations

import hashlib

import pytest

from skellytracker.core.sessions.model_registry import (
    ModelIntegrityError,
    ModelSource,
    resolve_model_path,
)
from skellytracker.core.sessions.onnx_model_spec import OnnxModelSpec
from skellytracker.tests.sidecar.model_fixtures import cached_model_spec


def test_cached_model_spec_clears_archive_sha256_for_extracted_zip_model(
    tmp_path, monkeypatch
):
    cached = tmp_path / "model.onnx"
    cached.write_bytes(b"extracted-onnx-bytes")
    monkeypatch.setenv("SKELLYTRACKER_TEST_MODEL_CACHE", str(tmp_path))

    spec = OnnxModelSpec(
        name="zip-model",
        source=ModelSource(url="https://example.invalid/model.zip"),
        input_size=(192, 256),
        expected_filename="model.onnx",
        expected_sha256=hashlib.sha256(b"original-zip-bytes").hexdigest(),
    )

    resolved_spec = cached_model_spec(spec)
    assert resolved_spec.source.local_path == str(cached)
    assert resolved_spec.expected_sha256 is None
    assert (
        resolve_model_path(
            resolved_spec.source,
            expected_filename=resolved_spec.expected_filename,
            expected_sha256=resolved_spec.expected_sha256,
        )
        == cached
    )


def test_cached_model_spec_preserves_sha256_for_direct_onnx_url(
    tmp_path, monkeypatch
):
    payload = b"direct-onnx-bytes"
    cached = tmp_path / "direct.onnx"
    cached.write_bytes(payload)
    monkeypatch.setenv("SKELLYTRACKER_TEST_MODEL_CACHE", str(tmp_path))

    digest = hashlib.sha256(payload).hexdigest()
    spec = OnnxModelSpec(
        name="direct-model",
        source=ModelSource(url="https://example.invalid/direct.onnx"),
        input_size=(192, 256),
        expected_filename="direct.onnx",
        expected_sha256=digest,
    )

    resolved_spec = cached_model_spec(spec)
    assert resolved_spec.expected_sha256 == digest
    assert (
        resolve_model_path(
            resolved_spec.source,
            expected_filename=resolved_spec.expected_filename,
            expected_sha256=resolved_spec.expected_sha256,
        )
        == cached
    )

    cached.write_bytes(b"corrupted-onnx-bytes")
    with pytest.raises(ModelIntegrityError):
        resolve_model_path(
            resolved_spec.source,
            expected_filename=resolved_spec.expected_filename,
            expected_sha256=resolved_spec.expected_sha256,
        )
