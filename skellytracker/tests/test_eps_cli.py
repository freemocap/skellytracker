"""The start check, `status()` and the CLI `skellytracker-eps` with each exit code."""

import importlib.metadata
import json
import os
import subprocess
import sys

import pytest

from skellytracker.core import eps, errors
from skellytracker.core.eps import catalog as catalog_module
from skellytracker.core.eps import cli, installer, recommendation, state
from skellytracker.core.eps.records import InstallResult
from skellytracker.core.errors import (
    EpRequestError,
    EpUnavailableError,
    SessionCreationError,
    VRAMExhaustionError,
)
from skellytracker.tests import hw_fakes
from skellytracker.tests.hw_fakes import GIB, gpu, host
from skellytracker.tests.test_eps_store import (  # noqa: F401 - fixtures
    ep_store,
    fake_pack,
    lock_urls_to,
    server,
)

RTX = gpu()
OLD = gpu(cc="6.1", vram=11 * GIB, bus="0000:03:00.0", device_id=0x1B06, name="GTX 1080 Ti")


def set_host(monkeypatch, fake_host):
    for module in (state, recommendation, installer, cli.state):
        monkeypatch.setattr(module, "probe_host", lambda: fake_host)


@pytest.fixture
def rtx_host(monkeypatch, ep_store):  # noqa: F811
    set_host(monkeypatch, host(RTX, OLD))


def test_start_check(rtx_host):
    with pytest.raises(EpUnavailableError, match="skellytracker-eps install cuda"):
        eps.check_start("cuda")
    hw_fakes.fake_pack("cuda")
    (device,) = eps.check_start("cuda", {"prefer_nhwc": "1"})  # no trial session yet: ready, with a warning at the build
    assert device.device_key == "gpu:10de:2484:0" and eps.check_start("cuda", device="gpu:10de:2484:0") == (device,)
    assert eps.check_start("cpu") == ()
    for key, options in (("cuda", {"device_id": "0"}), ("cuda", {"use_tf32": "2"}), ("openvino", None), ("gpu", None)):
        with pytest.raises(EpRequestError):
            eps.check_start(key, options)
    for key, device_key in (("cuda", "gpu:10de:1b06:0"), ("trt-rtx", None), ("cpu", "gpu:10de:2484:0"), ("coreml", None)):
        with pytest.raises(EpUnavailableError):
            eps.check_start(key, device=device_key)


TURING = gpu(cc="7.5", vram=6 * GIB, device_id=0x2184, name="GTX 1660")  # passes the `cuda` floors, not the `trt-rtx` floors
INTEL = gpu(vendor="intel", cc=None, device_id=0x9A49, name="Intel Iris Xe")
OLD_DRIVER = gpu(driver="566.36")  # an RTX 3070 with a driver before R580


@pytest.mark.parametrize(("gpus", "installed", "saved", "expected"), [
    ((RTX, OLD), (), "trt", "trt-rtx"), ((RTX, OLD), (), "cuda", "trt-rtx"),  # supported, not installed
    ((RTX, OLD), ("trt-rtx", "cuda"), "trt", "trt-rtx"), ((RTX, OLD), ("cuda",), "cuda", "trt-rtx"),
    ((TURING,), (), "trt", "cuda"), ((TURING,), (), "cuda", "cuda"),
    ((INTEL,), (), "trt", None), ((INTEL,), (), "cuda", None), ((), (), "cuda", None),
    ((OLD_DRIVER,), (), "trt", None), ((OLD_DRIVER,), (), "cuda", None),  # `status().performance` offers the driver update
    ((RTX, OLD), ("trt-rtx", "cuda"), "directml", None), ((RTX, OLD), (), "cpu", "cpu"),
    ((RTX, OLD), (), "coreml", None),  # this platform has no `coreml`
    ((RTX, OLD), (), "trt-rtx", "trt-rtx"), ((TURING,), (), "trt-rtx", None),  # a key of this release has no successor
    ((RTX, OLD), ("trt-rtx", "cuda"), "tensorrt", None), ((RTX, OLD), ("trt-rtx", "cuda"), "openvino", None),
    ((RTX, OLD), ("trt-rtx", "cuda"), "", None), ((RTX, OLD), ("trt-rtx", "cuda"), "CUDA", None),
])
def test_suggest_execution_provider_for_a_key_of_an_older_release(monkeypatch, ep_store, gpus, installed, saved,  # noqa: F811
                                                                   expected):
    set_host(monkeypatch, host(*gpus))
    for key in installed:
        hw_fakes.fake_pack(key)
    assert eps.suggest_execution_provider(saved) == expected


def test_a_suggested_ep_that_is_not_installed_gives_the_install_hint(rtx_host):
    assert eps.suggest_execution_provider("cuda") == "trt-rtx"
    (row,) = [row for row in eps.status().eps if row.key == "trt-rtx"]
    assert not row.usable and row.install_hint == "Run `skellytracker-eps install trt-rtx`."
    with pytest.raises(EpUnavailableError) as raised:
        eps.check_start("trt-rtx")
    assert raised.value.hint == row.install_hint


def test_the_legacy_keys_do_not_change_a_request(rtx_host):
    hw_fakes.fake_pack("trt-rtx")
    hw_fakes.fake_pack("cuda")
    assert eps.suggest_execution_provider("cuda") == "trt-rtx"
    assert [device.device_key for device in eps.check_start("cuda")] == ["gpu:10de:2484:0"]  # a request for `cuda` runs on `cuda`
    with pytest.raises(EpRequestError, match="reserved"):
        eps.check_start("trt")
    with pytest.raises(EpUnavailableError, match="field test") as raised:  # no silent fallback to an other EP (ADR-Z5X7)
        eps.check_start("directml")
    assert raised.value.hint == "Run `skellytracker-eps install directml --field-test`."


def test_status_json(rtx_host, capsys):
    hw_fakes.fake_pack("cuda")
    assert cli.main(["status", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema"] == "skellytracker.eps.status/1" and set(data) == {"schema", "core", "host", "recommended", "eps", "warnings"}
    assert data["core"]["ort_version"] == installer.installed_ort()[1] and data["core"]["core_matches_pin"] is True
    assert [row["key"] for row in data["eps"]] == ["trt-rtx", "cuda", "amdgpu", "directml", "cpu"]
    assert [(row["state"], row["reason_code"]) for row in data["eps"]] == [
        ("not_installed", None), ("installed_unverified", None), ("unsupported", "no-device"),
        ("field_test", "field-test"), ("builtin", None)]
    assert [(row["usable"], row["install_hint"], row["uses_gpu"]) for row in data["eps"]] == [
        (False, "Run `skellytracker-eps install trt-rtx`.", True), (True, None, True), (False, None, True),
        (False, None, True), (True, None, False)]
    assert [row["catalog_status"] for row in data["eps"]] == ["ready", "ready", "field-test", "field-test", "ready"]
    assert [row["source"] for row in data["eps"]] == ["pypi", "azure", "windows-ml", "builtin", "builtin"]
    catalog = catalog_module.load_catalog()
    assert data["eps"][0]["download_bytes"] == catalog.pack_lock("trt-rtx-cu13")["download_bytes"]
    assert [[device["device_key"] for device in row["devices"]] for row in data["eps"]] == [[], ["gpu:10de:2484:0"], [], [], []]
    assert data["eps"][1]["devices"][0] == {"device_key": "gpu:10de:2484:0", "gpu_key": "0000:01:00.0", "name": "NVIDIA GeForce RTX 3070",
                                            "pci_bus_id": "0000:01:00.0", "vram_total_bytes": 8 * GIB}
    assert all(row["description"].startswith("Runs on ") and len(row["description"]) <= 120 for row in data["eps"])
    assert data["eps"][0]["download_bytes"] > 100_000_000 and data["eps"][1]["source"] == "azure" and data["eps"][0]["licences"][0]["url"]
    performance = data["recommended"]["performance"]
    assert (performance["key"], performance["device_key"], performance["skipped"][0]["key"]) == ("cuda", "gpu:10de:2484:0", "trt-rtx")
    assert performance["source"] == {"kind": "hardware-table", "catalog_revision": data["core"]["catalog_revision"],
                                     "row": "nvidia-cc80-r580", "ranking_evidence": "MWY9"}
    assert data["recommended"]["accuracy"]["key"] == "cpu" and data["host"]["gpus"][0]["vram_mb"] == 8192
    assert "decision" not in json.dumps(data) and "accept" not in json.dumps(data)


def test_the_order_of_status_eps_is_the_catalog_order_and_each_hardware_class_keeps_it(rtx_host, monkeypatch):
    hw_fakes.reviewed_rows_for_each_gpu(monkeypatch)  # the subject is not the check rule of `gate.py`
    catalog = catalog_module.load_catalog()
    assert catalog.keys() == ("trt-rtx", "cuda", "coreml", "amdgpu", "migraphx", "directml", "cpu")
    assert [row.key for row in eps.status().eps] == ["trt-rtx", "cuda", "amdgpu", "directml", "cpu"]  # no `coreml` here
    for row in catalog.data["hardware_classes"]:
        assert row["candidates"] == sorted(row["candidates"], key=catalog.keys().index), row["id"]
    large = gpu(vram=24 * GIB, bus="0000:02:00.0", device_id=0x2684, name="RTX 4090")
    set_host(monkeypatch, host(RTX, large, OLD))
    hw_fakes.fake_pack("cuda")
    cuda = eps.status().eps[1]
    assert cuda.devices == eps.run_devices("cuda") and [d.device_key for d in cuda.devices] == ["gpu:10de:2684:0", "gpu:10de:2484:0"]


def test_status_reasons_and_no_gpu(monkeypatch, ep_store, capsys):  # noqa: F811
    set_host(monkeypatch, host(OLD))
    rows = {row.key: row for row in eps.status().eps}
    assert (rows["cuda"].state, rows["cuda"].reason_code) == ("unsupported", "cc-too-low")
    assert (rows["cuda"].usable, rows["cuda"].install_hint, rows["cuda"].devices) == (False, None, ())  # an install does not help
    set_host(monkeypatch, host(gpu(driver="576.88")))
    assert eps.status().eps[0].reason_code == "driver-too-old"
    set_host(monkeypatch, host())
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "Performance EP: cpu" in out and "trt-rtx: unsupported" in out and "single-ep" in out
    assert "install" not in out  # an install does not help an unsupported EP
    set_host(monkeypatch, host(gpu(cc="7.5")))
    assert cli.main(["recommend"]) == 0 and "none: order not measured" in capsys.readouterr().out
    assert cli.main(["recommend", "--form", "accuracy", "--json"]) == 0 and json.loads(capsys.readouterr().out)["key"] == "cpu"


def test_status_ini_is_utf16_with_a_bom(rtx_host, tmp_path):
    out = tmp_path / "status.ini"
    assert cli.main(["status", "--format", "ini", "--out", str(out)]) == 0
    raw = out.read_bytes()
    assert raw[:2] == b"\xff\xfe"
    lines = raw[2:].decode("utf-16-le").split("\r\n")
    assert lines[0] == "[status]" and "schema=skellytracker.eps.status/1" in lines and "count=5" in lines
    assert "recommended=trt-rtx" in lines and "recommended_download_mb=106" in lines and "recommended_row=nvidia-cc80-r580" in lines
    assert [line for line in lines if line.startswith("[ep.")] == [f"[ep.{n}]" for n in range(5)]
    assert lines[lines.index("[ep.4]") + 1] == "key=cpu" and "builtin=1" in lines[lines.index("[ep.4]"):]
    assert "state=field_test" in lines[lines.index("[ep.3]"):lines.index("[ep.4]")]  # `directml`
    assert all(len(line.partition("=")[2]) < 1024 for line in lines)


def test_status_in_a_new_process_imports_no_onnxruntime(tmp_path):
    code = ("import sys\nfrom skellytracker.core.eps.cli import main\ncode = main(['status', '--json'])\n"
            "sys.exit(code or (9 if 'onnxruntime' in sys.modules else 0))")
    run = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, SKELLYTRACKER_EP_STORE=str(tmp_path)),  # noqa: S603
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0 and json.loads(run.stdout)["schema"] == "skellytracker.eps.status/1"


def test_usage_errors_exit_2(rtx_host, ep_store, capsys):  # noqa: F811
    for argv in (["install", "openvino", "--dry-run"], ["install", "tensorrt"], ["no-such-command"], ["remove"], ["status", "--format", "xml"],
                 ["install", "cuda"], ["install", "--cuda", "--progress", "jsonl"], ["install", "--recommended", "--cpu-only"]):
        assert cli.main(argv) == errors.EXIT_USAGE, argv
    assert "EpRequestError" in capsys.readouterr().err
    assert cli.main(["install", "--cpu-only"]) == 0
    assert cli.main(["install", "--trt-rtx", "--dry-run"]) == 0 and "trt-rtx-cu13" in capsys.readouterr().out
    assert not ep_store.exists()  # a dry run writes nothing


@pytest.mark.parametrize(("error", "code"), [
    (EpRequestError("refused"), 2), (EpUnavailableError("no pack.", "Run `skellytracker-eps install cuda`."), 3),
    (SessionCreationError("no node"), 4), (VRAMExhaustionError("out of memory"), 5), (RuntimeError("defect"), 1),
])
def test_each_error_class_has_its_exit_code_and_one_stderr_line(monkeypatch, capsys, error, code):
    def fail():
        raise error

    monkeypatch.setattr(state, "status", fail)
    assert cli.main(["status"]) == code
    assert capsys.readouterr().err.count("\n") == 1


def test_install_with_progress_events(fake_pack, server, monkeypatch, capsys):  # noqa: F811
    lock_urls_to(server, monkeypatch)
    monkeypatch.setattr(installer, "_verify", lambda key, progress, cancel: None)
    assert cli.main(["install", "cuda", "--yes", "--progress", "jsonl"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]["event"] == "plan" and events[0]["keys"] == ["cuda"] and events[-1] == {
        "event": "summary", "ok": ["cuda"], "failed": [], "cancelled": [], "needs_worker_restart": False}
    assert events[-2] == {"event": "done", "key": "cuda", "result": "ok", "error_code": None, "message": ""}
    progress = [event for event in events if event["event"] == "progress"]
    assert {event["phase"] for event in progress} == {"download", "unpack"} and set(progress[0]) == {"event", "key", "phase", "bytes_done", "bytes_total", "fraction"}
    assert progress[0]["key"] == "cuda" and events[0]["download_bytes"] > 0


def test_install_with_no_answer_at_the_prompt_asks_for_yes(fake_pack, server, monkeypatch, capsys):  # noqa: F811
    lock_urls_to(server, monkeypatch)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)  # a stdin that reports a terminal and gives EOF
    monkeypatch.setattr("builtins.input", lambda prompt: (_ for _ in ()).throw(EOFError()))
    assert cli.main(["install", "cuda"]) == errors.EXIT_USAGE
    assert "use --yes" in capsys.readouterr().err


def test_install_failure_exits_1_and_cancel_exits_6(fake_pack, server, monkeypatch, tmp_path, capsys):  # noqa: F811
    lock_urls_to(server, monkeypatch)
    monkeypatch.setattr(installer, "_verify", lambda key, progress, cancel: "the EP lists no device")
    assert cli.main(["install", "cuda", "--yes"]) == errors.EXIT_FAILURE
    assert "verify-failed" in capsys.readouterr().out
    cancel_file = tmp_path / "cancel"
    cancel_file.write_text("", encoding="utf-8")

    def install_until_cancel(plan, *, progress=None, cancel=None, from_dir=None):
        assert cancel.wait(10), "the cancel file did not set the cancel event"
        return InstallResult(cancelled=("cuda",))

    monkeypatch.setattr(installer, "install", install_until_cancel)
    assert cli.main(["install", "cuda", "--yes", "--cancel-file", str(cancel_file)]) == errors.EXIT_CANCELLED


def test_gc_remove_and_the_console_script(rtx_host, ep_store, capsys):  # noqa: F811
    assert cli.main(["gc", "--force"]) == 0 and "Removed packs: none" in capsys.readouterr().out
    assert cli.main(["remove", "--consumer", "environment"]) == 0 and not list((ep_store / "refs").glob("*.json"))
    scripts = importlib.metadata.entry_points(group="console_scripts")
    assert scripts["skellytracker-eps"].value == "skellytracker.core.eps.cli:main"


def test_remove_takes_an_ep_key_or_a_pack_id_and_refuses_each_other_word(rtx_host, ep_store, capsys):  # noqa: F811
    """ADR-X08T: `remove KEY` removes the pack of an EP key; a word that is no key and no pack of the store is an error."""
    for pack_id in ("cuda-cu13", "trt-rtx-cu13", "openvino-test"):
        (ep_store / pack_id / "1.0").mkdir(parents=True)
    assert cli.main(["remove", "cuda"]) == 0 and "cuda: removed cuda-cu13" in capsys.readouterr().out
    assert not (ep_store / "cuda-cu13").exists() and (ep_store / "openvino-test").exists()
    assert eps.remove(execution_provider="cuda") == eps.RemoveResult()  # the store has no such pack now
    assert cli.main(["remove", "trt-rtx-cu13"]) == 0 and not (ep_store / "trt-rtx-cu13").exists()  # a pack id
    assert cli.main(["remove", "no-such-word"]) == errors.EXIT_USAGE and "not an EP key" in capsys.readouterr().err
    assert cli.main(["remove", "cpu"]) == errors.EXIT_USAGE and "has no pack" in capsys.readouterr().err
    assert (ep_store / "openvino-test").exists()


def test_install_field_test_is_the_opt_in_of_directml(rtx_host, ep_store, capsys, monkeypatch):  # noqa: F811
    hw_fakes.reviewed_rows_for_each_gpu(monkeypatch)  # the subject is not the check rule of `gate.py`
    """ADR-Z5X7: `install directml` is refused (exit 3); `--field-test` records the opt-in; the option needs field-test keys."""
    assert cli.main(["install", "directml", "--yes"]) == errors.EXIT_EP_UNAVAILABLE
    assert "field test" in capsys.readouterr().err and not (ep_store / "field-test.json").exists()
    assert cli.main(["install", "directml", "--field-test", "--dry-run"]) == 0 and not (ep_store / "field-test.json").exists()
    for argv in (["install", "--field-test"], ["install", "cuda", "--field-test"], ["install", "cuda", "directml", "--field-test"]):
        assert cli.main(argv) == errors.EXIT_USAGE
    assert cli.main(["install", "directml", "--field-test"]) == 0 and "opted in" in capsys.readouterr().out
    rows = {row.key: row for row in eps.status().eps}
    assert (rows["directml"].state, rows["directml"].usable, rows["directml"].catalog_status) == ("builtin", True, "field-test")
    assert [d.device_key for d in rows["directml"].devices] == ["gpu:10de:1b06:0", "gpu:10de:2484:0"]
    assert eps.recommend("performance").chosen.ep_key != "directml"


def test_each_ep_has_a_short_name():
    catalog = catalog_module.load_catalog()
    for key in catalog.keys():
        short = catalog.ep(key)["short_name"]
        assert isinstance(short, str) and short.strip() and len(short) <= 12, key
