"""What a run owns: its results, its sessions, its config, the facts in its files, and one thread for each GPU."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from skellytracker.core.eps.records import RunDevice
from skellytracker.core.errors import SetParamsRefusedError
from skellytracker.core.pipelines import (
    Frame,
    check_pipeline,
    load_pipeline,
    start_pipeline,
    timing,
)
from skellytracker.core.pipelines._runtime import sessions
from skellytracker.core.pipelines.run import _start
from skellytracker.tests.pipelines.pipeline_models import (
    detector_pipeline,
    image,
    isolate,
    tracking_pipeline,
    write_models,
)
from skellytracker.tests.pipelines.test_sessions import pipeline


@pytest.fixture(autouse=True)
def private_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolate(monkeypatch, tmp_path)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return write_models(tmp_path / "user", graphs=True)


def start(root: Path, data: dict[str, Any], **parameters: Any) -> Any:
    parameters.setdefault("camera_ids", [0])
    parameters.setdefault("running_mode", "video")
    return _start(load_pipeline(data, user_root=root), user_root=root, **parameters)


def box_pipeline(**instrumentation: Any) -> dict[str, Any]:
    """`detector_pipeline` with a `boxes_from_points` node `box` after `body`: `expand_ratio` can change during a run."""
    data = detector_pipeline()
    data["nodes"] = [*data["nodes"], {"id": "box", "type": "boxes_from_points", "inputs": {"keypoints": "body.keypoints"}}]
    return {**data, "outputs": {**data["outputs"], "boxes": "box.boxes"}, "instrumentation": instrumentation}


def test_a_caller_that_writes_to_a_result_does_not_change_the_tracking(root: Path) -> None:
    def frames_with_detector(write: bool) -> list[int]:
        with start(root, tracking_pipeline()) as run:
            found = []
            for index in range(6):
                result = run.process(Frame(image(1), index))
                if result["node_ran"]["person"]:
                    found.append(index)
                if write:
                    for name in ("boxes", "wholebody"):
                        result[name].present[:] = False
            return found

    assert frames_with_detector(write=True) == frames_with_detector(write=False) != list(range(6))


def test_close_frees_the_sessions_when_a_tap_cannot_be_written(root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = start(root, box_pipeline(taps=[{"action": "record", "port": "box.boxes", "name": "box"}]), tap_dir=tmp_path / "taps")
    executor = run._executor

    def full(manifest: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(executor.records[0], "close", full)
    with pytest.raises(OSError, match="disk full"):
        run.close()
    assert executor.sessions.opened == {} and executor.models == {}


def test_a_warning_receiver_that_raises_fails_the_start_and_leaves_no_session(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[int] = []
    close = sessions.RunSessions.close
    monkeypatch.setattr(sessions.RunSessions, "close", lambda self: (held.append(len(self.opened)), close(self))[1])

    def receiver(warning: Any) -> None:
        raise RuntimeError("the receiver failed")

    with pytest.raises(RuntimeError, match="the receiver failed"):
        start(root, tracking_pipeline(), on_warning=receiver)
    assert held == [2]  # the two sessions existed, and the start freed them


def test_a_change_of_the_config_of_the_caller_does_not_change_a_run(root: Path) -> None:
    config = load_pipeline(box_pipeline(), user_root=root)
    with start_pipeline(config, user_root=root, camera_ids=[0], running_mode="video") as run:
        before = run.process(Frame(image(1), 0))["boxes"].xyxy
        config.nodes[2].params.expand_ratio = 3.0
        np.testing.assert_array_equal(run.process(Frame(image(1), 1))["boxes"].xyxy, before)


def test_a_config_that_changed_after_its_load_goes_through_the_checks_again(root: Path) -> None:
    config = load_pipeline(box_pipeline(), user_root=root)
    config.nodes[2].params.expand_ratio = -5.0
    with pytest.raises(ValueError, match="expand_ratio"):
        check_pipeline(config, user_root=root)
    config = load_pipeline(box_pipeline(), user_root=root)
    config.outputs["boxes"] = "absent.boxes"
    with pytest.raises(ValueError, match="V-pipeline.outputs-1"):
        check_pipeline(config, user_root=root)


def test_the_tap_manifest_and_the_timing_header_have_the_hashes_of_the_params_that_ran(root: Path, tmp_path: Path) -> None:
    data = box_pipeline(taps=[{"action": "record", "port": "box.boxes", "name": "box"}], timing_spans=["box.run"])
    lines: list[dict] = []
    with start(root, data, tap_dir=tmp_path / "taps", timing_sink=lines.append) as run:
        run.set_params("box", {"expand_ratio": 2.0})
        run.process(Frame(image(1), 0))
        used = run._executor.config
    manifest = json.loads((tmp_path / "taps" / "box" / "tap.json").read_text(encoding="utf-8"))
    assert manifest["upstream_sha256"] == timing.upstream_sha256(used, "box") != timing.upstream_sha256(load_pipeline(data, user_root=root), "box")
    assert manifest["pipeline_sha256"] == timing.pipeline_sha256(used)
    assert ["schema" in line for line in lines] == [True, True, False]  # a header applies to the events after it
    assert lines[1]["pipeline_sha256"] == timing.pipeline_sha256(used)


def test_set_params_refuses_a_node_whose_data_comes_from_a_replay_tap(root: Path, tmp_path: Path) -> None:
    tap = {"port": "box.boxes", "name": "box"}
    with start(root, box_pipeline(taps=[{"action": "record", **tap}]), image_ids=[7], tap_dir=tmp_path) as run:
        run.process(Frame(image(1), 0))
    replay = start(root, box_pipeline(taps=[{"action": "replay", **tap}]), image_ids=[7], tap_dir=tmp_path)
    with replay, pytest.raises(SetParamsRefusedError, match="V-pipeline.running-10"):
        replay.set_params("box", {"expand_ratio": 2.0})


def on_two_gpus(monkeypatch: pytest.MonkeyPatch, model_run: Any) -> None:
    """Give the run two GPUs. The test models run on the CPU EP, and `model_run(session, *arguments)` is their session call."""
    from skellytracker.core.detectors.generic import inference
    from skellytracker.core.detectors.generic import session as generic_session

    gpus = (RunDevice("gpu:0", "0000:01:00.0"), RunDevice("gpu:1", "0000:02:00.0"))
    monkeypatch.setattr(sessions, "check_start", lambda ep, options, device: gpus)
    monkeypatch.setattr(sessions, "free_vram", lambda key: None)
    build = generic_session.open_session
    monkeypatch.setattr(
        generic_session, "open_session",
        lambda *arguments, **parameters: build(*arguments, **{**parameters, "execution_provider": "cpu", "device_key": None}),
    )
    monkeypatch.setattr(inference, "run_session", model_run)


def test_two_gpus_work_at_the_same_time_each_on_its_own_thread(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skellytracker.core.eps.session import run_session

    both = threading.Barrier(2, timeout=10)  # breaks when one GPU waits for the other
    threads: list[str] = []

    def model_run(*arguments: Any) -> Any:
        both.wait()
        threads.append(threading.current_thread().name)
        return run_session(*arguments)

    on_two_gpus(monkeypatch, model_run)
    events: list[dict] = []
    data = {**pipeline(), "instrumentation": {"timing_spans": ["person.inference", "body.inference"]}}
    with start(root, data, execution_provider="cuda", camera_ids=["a", "b"], timing_sink=events.append) as run:
        results = run.process_batch({"a": Frame(image(1), 0), "b": Frame(image(1), 0)})
    assert sorted(threads) == ["skellytracker-gpu:0_0"] * 2 + ["skellytracker-gpu:1_0"] * 2
    np.testing.assert_array_equal(results["a"]["wholebody"].xy, results["b"]["wholebody"].xy)
    assert [(event["node_id"], event["images"][0]["camera_id"]) for event in events[1:]] == [("person", "a"), ("person", "b"), ("body", "a"), ("body", "b")]


def test_an_error_on_one_gpu_waits_for_the_other_gpu_and_changes_no_state(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skellytracker.core.eps.session import run_session

    failed, ended = threading.Event(), threading.Event()

    def model_run(*arguments: Any) -> Any:
        if "gpu:0" in threading.current_thread().name and not failed.is_set():
            failed.set()
            raise RuntimeError("the first GPU failed")
        found = run_session(*arguments)
        ended.set()
        return found

    on_two_gpus(monkeypatch, model_run)
    frames = {"a": Frame(image(1), 0), "b": Frame(image(1), 0)}
    with start(root, pipeline(), execution_provider="cuda", camera_ids=["a", "b"]) as run:
        with pytest.raises(RuntimeError, match="the first GPU failed"):
            run.process_batch(frames)
        assert ended.is_set() and run._executor.calls == 0
        assert list(run.process_batch(frames)) == ["a", "b"]  # the run accepts the next call
