"""An EP that fails its trial run on this system does not run until a trial run passes or the user allows it (ADR-V7NW)."""

import logging

import pytest

from skellytracker.core import eps
from skellytracker.core.eps import catalog as catalog_module
from skellytracker.core.eps import (
    cli,
    exits,
    gate,
    installer,
    local_results,
    recommendation,
    registration,
    session,
    state,
    store,
    verification,
)
from skellytracker.core.errors import (
    EXIT_EP_UNAVAILABLE,
    EXIT_OK,
    EpUnavailableError,
    SessionCreationError,
)
from skellytracker.core.sessions import cuda_pack, ort_session_utils
from skellytracker.tests.hw_fakes import (
    fake_pack,
    gpu,
    host,
    reviewed_rows_for_each_gpu,
)

PASS = {"level": "L3", "ok": True, "reason": None, "max_abs_diff": 1e-6}
WRONG = {"level": "L3", "ok": False, "reason": "the output differs", "max_abs_diff": 0.5, "reason_code": "wrong-results"}


def use_host(monkeypatch, *gpus, os_name="Windows"):
    for module in (cuda_pack, exits, recommendation, session, state, verification):
        monkeypatch.setattr(module, "probe_host", lambda: host(*gpus, os_name=os_name))


@pytest.fixture
def check(tmp_path, monkeypatch):
    """A Windows system with one NVIDIA GPU and the CUDA pack. `check(result)` runs `verify()` with this result of the child."""
    monkeypatch.setenv(store.STORE_VARIABLE, str(tmp_path / "eps"))
    monkeypatch.setattr(catalog_module, "platform_tag", lambda: "win_amd64")
    monkeypatch.setattr(registration, "_registered", {})
    monkeypatch.setattr(store, "_warned", set())
    monkeypatch.setattr(ort_session_utils.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    reviewed_rows_for_each_gpu(monkeypatch)
    use_host(monkeypatch, gpu())
    fake_pack("cuda")

    def run(result, key="cuda", **options):
        monkeypatch.setattr(verification, "run_child", lambda job, cancel=None, timeout=None: dict(result))
        return eps.verify([key], **options)[0]

    return run


def row(key="cuda"):
    return next(row for row in eps.status().eps if row.key == key)


@pytest.mark.parametrize(("result", "code"), [
    (WRONG, "wrong-results"),
    ({**WRONG, "reason_code": "no-nodes"}, "trial-error"),
    ({**WRONG, "reason_code": None}, "trial-error"),
    ({**WRONG, "reason_code": "crashed"}, "trial-crashed"),
    ({**WRONG, "reason_code": "timed-out"}, "trial-timed-out"),
], ids=["wrong", "no nodes", "error", "crash", "hang"])
def test_a_failed_trial_run_stops_the_ep_until_a_trial_run_passes(check, monkeypatch, result, code):
    check(result)
    for driver in ("610.88", "620.10"):  # a new driver does not end the stop
        use_host(monkeypatch, gpu(driver=driver))
        with pytest.raises(EpUnavailableError, match="skellytracker-eps verify cuda") as refusal:
            eps.check_start("cuda")
        assert refusal.value.reason_code == code
        with pytest.raises(EpUnavailableError):
            eps.build_session(b"model", execution_provider="cuda")
        assert (row().usable, row().reason_code, row().failed_trial) == (False, code, code)
        assert eps.recommend("performance").chosen.ep_key == "cpu"
    assert check(PASS).ok
    assert (row().usable, row().state, row().failed_trial) == (True, "ready", None)
    assert eps.recommend("performance").chosen.ep_key == "cuda"


def test_correct_results_with_a_part_on_the_cpu_give_only_a_warning(check, caplog):
    with caplog.at_level(logging.WARNING):
        check({**WRONG, "max_abs_diff": 0.0, "reason_code": "cpu-nodes", "reason": "nodes are on the CPU"})
    assert "correct results" in caplog.text and "nodes are on the CPU" in caplog.text
    assert row().usable and row().failed_trial is None and eps.check_start("cuda")


def test_a_check_that_was_cancelled_or_cut_changes_nothing(check):
    check({**WRONG, "reason_code": "cancelled"})
    check({**WRONG, "reason_code": "timed-out"}, timeout=5.0)
    assert row().usable
    check(WRONG)
    check({**WRONG, "reason_code": "cancelled"})
    check({**PASS, "level": "L2"}, level="L2", force=True)  # L2 compares no results
    assert row().reason_code == "wrong-results"


def test_the_user_can_allow_the_ep_and_the_warning_stays(check, monkeypatch, caplog):
    check(WRONG)
    assert cli.main(["retry", "cuda"]) == EXIT_OK
    assert (row().usable, row().failed_trial, row().failed_trial_detail) == (True, "wrong-results", "the output differs")
    monkeypatch.setattr(session, "open_session", lambda *args, **options: 1 / 0)  # the warning comes before the session opens
    with caplog.at_level(logging.WARNING), pytest.raises(SessionCreationError):
        eps.build_session(b"model", execution_provider="cuda")
    assert "it was allowed on this system, but it gave wrong results" in caplog.text
    check(PASS)
    assert row().failed_trial is None


def test_the_permission_ends_with_the_driver_and_when_the_user_ends_it(check, monkeypatch):
    check(WRONG)
    eps.clear_local_failure("cuda")
    use_host(monkeypatch, gpu(driver="620.10"))
    assert row().reason_code == "wrong-results"
    assert eps.clear_local_failure("cuda") == ("gpu:10de:2484:0",) and row().usable  # allowed again, with the new driver
    assert eps.end_local_permission("cuda") == ("gpu:10de:2484:0",) and row().reason_code == "wrong-results"
    assert eps.end_local_permission("cuda") == ()


def test_two_unclean_exits_stop_an_allowed_ep_and_the_warning_stays(check):
    check(WRONG)
    eps.clear_local_failure("cuda")
    pair = gate.EpTarget(eps.load_catalog(), "cuda", gpu(), "gpu:10de:2484:0", "Windows").pair
    with store.store_lock():
        assert [local_results.count_unclean_exits([pair]) for _ in range(2)] == [[], [pair]]
    assert (row().reason_code, row().failed_trial) == ("unclean-exits", "wrong-results")
    eps.clear_local_failure("cuda")
    assert (row().usable, row().failed_trial) == (True, "wrong-results")


def test_retry_says_that_an_ep_with_a_library_that_does_not_load_still_cannot_run(check, capsys):
    check({**WRONG, "level": "L2", "reason_code": None, "reason": "a library is missing"})
    assert cli.main(["retry", "cuda"]) == EXIT_EP_UNAVAILABLE
    assert "a library is missing" in capsys.readouterr().err


def test_an_install_reports_wrong_results_and_a_new_pack_version_starts_with_no_failure(check, monkeypatch):
    check(WRONG)
    assert installer._verify("cuda", None, None) == "the output differs"
    target = gate.EpTarget(eps.load_catalog(), "cuda", gpu(), "gpu:10de:2484:0", "Windows")
    assert target.failed_trial() is not None
    monkeypatch.setitem(eps.load_catalog().pack("cuda"), "version", "99.0")
    assert target.failed_trial() is None and gate.check_reason(target) is None


def test_the_old_tracker_ignores_a_failed_trial_run_and_obeys_two_unclean_exits(check, monkeypatch, caplog):
    monkeypatch.setattr(eps, "ensure_registered", lambda key: None)
    monkeypatch.setattr(session, "open_session", lambda *args, **options: 1 / 0)
    check(WRONG)
    ort_session_utils.require_provider("cuda")
    with caplog.at_level(logging.WARNING), pytest.raises(SessionCreationError, match="division"):  # it reached the build of the session
        cuda_pack.open_model("model.onnx", gpu_mem_limit=None, use_tf32=None, intra_op_num_threads=None)
    assert "the output differs" in caplog.text and "was allowed" not in caplog.text
    with pytest.raises(EpUnavailableError):
        eps.check_start("cuda")  # a pipeline stays stopped
    pair = gate.EpTarget(eps.load_catalog(), "cuda", gpu(), "gpu:10de:2484:0", "Windows").pair
    with store.store_lock():
        assert [local_results.count_unclean_exits([pair]) for _ in range(2)] == [[], [pair]]
    with pytest.raises(SessionCreationError, match="no clean exit"):
        ort_session_utils.require_provider("cuda")


def test_a_failed_check_also_stops_directml(check):
    eps.opt_in_field_test("directml")
    assert eps.check_start("directml")
    check(WRONG, key="directml")
    with pytest.raises(EpUnavailableError, match="wrong results"):
        eps.check_start("directml")
