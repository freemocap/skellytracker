"""The built-in pipelines of `core/model_zoo/pipelines/` and the schema file of the package."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from skellytracker.core.detectors.catalog import USER_ROOT_VARIABLE, scan_sidecar_roots
from skellytracker.core.pipelines import config as config_module
from skellytracker.core.pipelines.catalog import PACKAGE_PIPELINE_ROOT, list_pipelines
from skellytracker.core.pipelines.config import PipelineConfig
from skellytracker.core.pipelines.loading import export_pipeline, load_pipeline

BUILT_INS = ("mediapipe-hands-tasks", "mediapipe-holistic-tasks", "yolox-rtmw-wholebody-high-res", "yolox-rtmw-wholebody")
HASH_LINE = "sidecar_sha256:"


@pytest.fixture(autouse=True)
def no_user_root_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(USER_ROOT_VARIABLE, raising=False)


def test_the_package_root_holds_the_built_ins() -> None:
    assert sorted(path.name for path in PACKAGE_PIPELINE_ROOT.iterdir()) == [f"{name}.pipeline.yaml" for name in BUILT_INS]


@pytest.mark.parametrize("name", BUILT_INS)
def test_a_built_in_loads_by_its_key_and_its_export_is_the_file(name: str, tmp_path: Path) -> None:
    (entry,) = [entry for entry in list_pipelines(tmp_path) if entry.key == f"{name}@skellytracker"]
    # The ONNX files of the package root are not in git: a built-in is then unavailable, and it loads.
    assert entry.available or {warning.code for warning in entry.warnings} == {"missing_dependency"}, entry
    assert not entry.superseded and entry.version == "2.0.0", entry
    config = load_pipeline(entry.key, user_root=tmp_path)
    assert config == load_pipeline(entry.path)
    written = export_pipeline(config)
    assert written == yaml.safe_load(entry.path.read_text(encoding="utf-8"))
    assert load_pipeline(written) == config


@pytest.mark.parametrize("name", BUILT_INS)
def test_the_resolved_export_of_a_built_in_loads_again_and_does_not_change(name: str, tmp_path: Path) -> None:
    """skellyspecs ADR-1YZ5."""
    resolved = export_pipeline(load_pipeline(f"{name}@skellytracker", user_root=tmp_path), resolved=True)
    assert export_pipeline(load_pipeline(resolved), resolved=True) == resolved


def test_each_sidecar_sha256_of_a_built_in_is_the_hash_of_its_package_sidecar(tmp_path: Path) -> None:
    sidecars = {found.key: found.sha256 for found in scan_sidecar_roots(tmp_path)}
    nodes = [
        node
        for name in BUILT_INS
        for node in load_pipeline(PACKAGE_PIPELINE_ROOT / f"{name}.pipeline.yaml").nodes
        if node.type == "onnx_model"
    ]
    assert len(nodes) == 4
    for node in nodes:  # a shipped file must give the hash (ADR-7NY2 item 10)
        assert node.params.sidecar_sha256 == sidecars[node.params.key], node.id


def test_the_schema_file_of_the_package_is_the_schema_of_the_model() -> None:
    schema = json.loads(Path(config_module.__file__).with_name("pipeline.schema.json").read_text(encoding="utf-8"))
    assert schema == PipelineConfig.model_json_schema()


@pytest.mark.parametrize(("name", "size"), [("yolox-rtmw-wholebody", "l-256"), ("yolox-rtmw-wholebody-high-res", "l-384")])
def test_the_download_plan_of_a_built_in_onnx_pipeline_uses_the_pinned_commit_of_prod(name: str, size: str) -> None:
    """Decision T0C1 items 8 and 9. The plan has only the files of the sizes of the pipeline. With each of them on this system, it has no item."""
    from skellytracker.core.detectors import get_detector, list_model_sources
    from skellytracker.core.pipelines import plan_pipeline_download

    plan = plan_pipeline_download(f"{name}@skellytracker")
    (prod,) = [source for source in list_model_sources() if source.name == "prod"]
    assert plan.no_address == ()
    assert all(item.url.startswith(f"https://huggingface.co/{prod.repository}/resolve/{prod.revision}/detectors/") and item.bytes and item.size in ("m", size) for item in plan.items)
    wanted = (("yolox-person@openmmlab-exporter", "m"), ("rtmw-wholebody133@openmmlab-exporter", size))
    present = sum(artifact.downloaded for key, model_size in wanted for artifact in get_detector(key).artifacts if artifact.size == model_size)
    assert len(plan.items) + present == 4
