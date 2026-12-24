"""The save of an editor: it accepts only a pipeline that loads, and it never damages a file."""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import pytest
from packaging.version import Version

from skellytracker.core.detectors.sources import add_model_source
from skellytracker.core.pipelines import (
    PipelineExistsError,
    PipelineInvalidError,
    editing,
    export_pipeline,
    list_node_types,
    list_pipeline_models,
    list_pipeline_offers,
    load_offered_pipeline,
    load_pipeline,
    open_pipeline_for_edit,
    pipeline_format,
    pipeline_problems,
    save_pipeline,
)
from skellytracker.tests.pipelines.test_loading import BASE, changed, write

BUILT_IN = "yolox-rtmw-wholebody@skellytracker"
MINE = changed(source={"name": "user", "version": "0.1.0"})


def rules(data: dict[str, Any], root: Path) -> list[str | None]:
    return [problem.rule for problem in pipeline_problems(data, user_root=root)]


def files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_a_built_in_opens_as_a_copy_that_saves_and_loads_as_a_pipeline_of_the_user(tmp_path: Path) -> None:
    opened = open_pipeline_for_edit(BUILT_IN, user_root=tmp_path)
    assert opened.file_sha256 is None and opened.config["name"] == "YOLOX+RTMW (copy)"
    saved = save_pipeline(opened.config, user_root=tmp_path)
    assert list(files(tmp_path)) == ["pipelines/yolox-rtmw-wholebody-copy.pipeline.yaml"]
    assert export_pipeline(load_offered_pipeline(saved.key, tmp_path)) == opened.config
    offer = next(offer for offer in list_pipeline_offers(tmp_path) if offer.key == saved.key)
    assert offer.made_by_user and offer.problem is None and offer.layout.gives == ("body", "hands", "face")
    again = open_pipeline_for_edit(saved.key, user_root=tmp_path)
    assert (again.file_sha256, again.has_comments) == (saved.sha256, False)
    with saved.path.open("a", encoding="utf-8") as stream:
        stream.write("# a note of the user\n")
    assert open_pipeline_for_edit(saved.key, user_root=tmp_path).has_comments
    assert open_pipeline_for_edit(BUILT_IN, user_root=tmp_path).config["pipeline_id"] == "yolox-rtmw-wholebody-copy-2"


def test_a_save_replaces_only_the_file_that_the_caller_names(tmp_path: Path) -> None:
    first = save_pipeline(MINE, user_root=tmp_path)
    newer = {**MINE, "name": "Newer"}
    for replaces in (None, "an older hash"):
        with pytest.raises(PipelineExistsError) as caught:
            save_pipeline(newer, replaces=replaces, user_root=tmp_path)
        assert caught.value.sha256 == first.sha256
    assert open_pipeline_for_edit(first.key, user_root=tmp_path).config == MINE
    save_pipeline(newer, replaces=first.sha256, user_root=tmp_path)
    assert load_offered_pipeline(first.key, tmp_path).name == "Newer"


def test_a_failed_write_keeps_the_old_file_and_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = save_pipeline(MINE, user_root=tmp_path)
    before = files(tmp_path)

    def fail(*_: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(editing.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        save_pipeline({**MINE, "name": "Newer"}, replaces=saved.sha256, user_root=tmp_path)
    assert files(tmp_path) == before and len(list((tmp_path / "pipelines").iterdir())) == 1


@pytest.mark.parametrize(("change", "reason"), [
    ({"pipeline_id": "../outside"}, "pipeline_id"), ({"pipeline_id": "con"}, "Windows"), ({"pipeline_id": "a" * 101}, "limit"),
    ({"source": {"name": "skellytracker", "version": "0.1.0"}}, "reserved"), ({"source": {"name": "user", "version": "one"}}, "version number"),
    ({"schema_version": "9.0.0"}, "V-pipeline.file-1"), ({"nodes": []}, "nodes")])
def test_a_bad_file_name_source_or_version_is_refused_and_nothing_is_written(tmp_path: Path, change: dict[str, Any], reason: str) -> None:
    with pytest.raises(PipelineInvalidError, match=reason):
        save_pipeline({**MINE, **change}, user_root=tmp_path)
    assert files(tmp_path) == {}


def test_a_key_of_a_model_source_is_refused(tmp_path: Path) -> None:
    write(tmp_path / "lab" / "pipelines", MINE)
    add_model_source("lab", folder=tmp_path / "lab", user_root=tmp_path / "models")
    with pytest.raises(PipelineInvalidError, match="model source 'lab'"):
        save_pipeline(MINE, user_root=tmp_path / "models")


def test_each_problem_is_in_the_list_with_its_node(tmp_path: Path) -> None:
    data = open_pipeline_for_edit(BUILT_IN, user_root=tmp_path).config
    data["nodes"] += [{"id": "new-gate", "type": "gate", "inputs": {}}, {"id": "new-box", "type": "smooth_boxes", "inputs": {}}]
    problems = pipeline_problems(data, user_root=tmp_path)
    assert {"new-gate", "new-box"} <= {problem.node_id for problem in problems}
    assert {"V-pipeline.graph-6"} <= {problem.rule for problem in problems}


def test_a_problem_of_the_sidecars_names_its_node(tmp_path: Path) -> None:
    data = open_pipeline_for_edit(BUILT_IN, user_root=tmp_path).config
    node = next(node for node in data["nodes"] if node["type"] == "onnx_model")
    unknown = copy.deepcopy(data)
    next(item for item in unknown["nodes"] if item["id"] == node["id"])["params"] = {"key": "nothing@nowhere"}
    assert pipeline_problems(unknown, user_root=tmp_path) and not pipeline_problems(data, user_root=tmp_path)


def test_a_broken_file_of_the_user_stays_in_the_list_with_its_reason_and_opens_for_repair(tmp_path: Path) -> None:
    write(tmp_path / "pipelines", {**MINE, "outputs": {"holistic": "nothing.keypoints"}})
    offer = next(offer for offer in list_pipeline_offers(tmp_path) if offer.made_by_user)
    assert "names no node" in offer.problem and "\n" not in offer.problem and "pydantic" not in offer.problem and offer.layout is None
    assert open_pipeline_for_edit(offer.key, user_root=tmp_path).config["outputs"] == {"holistic": "nothing.keypoints"}


def test_the_offers_have_one_default_and_the_files_of_the_user_come_last(tmp_path: Path) -> None:
    save_pipeline(MINE, user_root=tmp_path)
    offers = list_pipeline_offers(tmp_path)
    assert [offer.key for offer in offers if offer.is_default] == [offers[0].key]
    assert offers[-1].made_by_user and all(offer.description for offer in offers[:-1])


def test_the_format_and_the_models_are_what_an_editor_needs(tmp_path: Path) -> None:
    new = {**pipeline_format().new_pipeline, "nodes": BASE["nodes"], "outputs": BASE["outputs"]}
    assert rules(new, tmp_path) == []
    for version in ("0.1.0", "2.0.0-alpha.2", "1.0rc1", "3"):  # an editor accepts no version that a save refuses
        assert re.search(pipeline_format().version_pattern, version) and Version(version)
    node = next(info for info in list_node_types() if info.model_param is not None)
    fields = set(node.params_schema["properties"])
    assert {node.model_param, node.model_size_param, *node.model_dependent_params} <= fields
    data = open_pipeline_for_edit(BUILT_IN, user_root=tmp_path).config
    keys = {model.key for model in list_pipeline_models(tmp_path)}
    assert {item["params"][node.model_param] for item in load_pipeline(data).model_dump()["nodes"] if item["type"] == node.type} <= keys
