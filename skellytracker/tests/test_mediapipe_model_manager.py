"""The place of a MediaPipe model file: the bundled folder of an application goes before the cache and the download."""
import pytest

from skellytracker.core.detectors.keypoint_detectors.mediapipe import (
    mediapipe_model_manager as manager,
)
from skellytracker.core.model_spec import artifacts

URL = "https://example.invalid/models/some_model.task"
NAME = manager._filename_from_url(URL)


@pytest.fixture(autouse=True)
def _folders(tmp_path, monkeypatch):
    monkeypatch.setenv(artifacts.BUNDLE_VARIABLE, str(tmp_path / "bundled"))
    monkeypatch.setattr(manager, "CACHE_DIR", tmp_path / "cache")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / NAME).write_bytes(b"cache")


def test_a_bundled_model_goes_before_the_cache(tmp_path):
    bundled = tmp_path / "bundled" / "mediapipe" / NAME
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"bundled")
    assert manager.get_model_path(URL) == bundled


def test_the_cache_is_used_when_no_model_is_bundled(tmp_path):
    assert manager.get_model_path(URL) == tmp_path / "cache" / NAME
