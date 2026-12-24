"""The EP of a run for an application: what its user reads, and the test before the first use."""
from __future__ import annotations

import threading
from concurrent.futures import CancelledError
from types import SimpleNamespace

import pytest

from skellytracker.core.eps import choice
from skellytracker.core.eps.choice import (
    EpStoppedError,
    allowed_message,
    can_check_again,
    choose_execution_provider,
    stop_message,
)
from skellytracker.core.errors import EpRequestError


def row(key="directml", *, codes=(None,), failed_trial=None, installed=None):
    """A `PackStatus` with one graphics card for each reason code. None is a card that can run the EP."""
    checks = [SimpleNamespace(device_key=f"gpu:{n}", name=f"Card {n}", reason_code=code, usable=code is None) for n, code in enumerate(codes)]
    return SimpleNamespace(key=key, label=key.upper(), usable=any(check.usable for check in checks) or key == "cpu", checks=checks,
                           devices=[check for check in checks if check.usable], failed_trial=failed_trial, installed=installed, state="ready")


@pytest.fixture
def host(monkeypatch):
    """The status of the host, and the tests that ran. `result` is the reason code of a verdict."""
    host = SimpleNamespace(rows=[row(), row("cpu", codes=())], verified=[], result=None)

    def verify(keys, *, device_key=None, cancel=None, force=False):
        host.verified.append((keys[0], device_key))
        if host.result not in (None, "cancelled", "cpu-nodes"):
            host.rows[0] = row(codes=(host.result,), failed_trial=host.result)
        return (SimpleNamespace(ok=host.result is None, reason_code=host.result, reason=host.result),)

    monkeypatch.setattr(choice, "_row", lambda key: next((item for item in host.rows if item.key == key), None))
    monkeypatch.setattr(choice, "verify", verify)
    monkeypatch.setattr(choice, "_CORRECT_BUT_SLOW", set())
    return host


@pytest.mark.parametrize(("code", "text", "check"), [
    ("wrong-results", "CUDA gave wrong results in a test on this computer, so it is stopped.", True),
    ("trial-crashed", "CUDA crashed in a test on this computer, so it is stopped.", True),
    ("trial-timed-out", "CUDA did not finish a test on this computer, so it is stopped.", True),
    ("trial-error", "CUDA could not run a test on this computer, so it is stopped.", True),
    ("unclean-exits", ("CUDA is stopped on this computer, because the application closed unexpectedly two times in a row after it used CUDA. "
      "A forced close, for example in Task Manager, also counts."), False),
    ("not-installed", None, False)])
def test_each_failure_has_its_text_and_only_a_failed_test_can_be_repeated(code, text, check):
    stopped = row("cuda", codes=(code,))
    assert (stop_message(stopped), can_check_again(stopped), allowed_message(stopped)) == (text, check, None)


def test_a_stop_of_one_graphics_card_is_not_a_permission_of_the_user():
    other_card = row(codes=("wrong-results", None), failed_trial="wrong-results")
    assert "on Card 0, so it is stopped there" in stop_message(other_card) and allowed_message(other_card) is None
    allowed = row(failed_trial="wrong-results")
    assert stop_message(allowed) is None and "Tracking results may be wrong" in allowed_message(allowed) and can_check_again(allowed)


def test_an_ep_with_no_install_is_tested_before_its_first_use(host):
    choose_execution_provider("directml")
    host.rows[0] = row(installed=True)  # its install tested it
    choose_execution_provider("directml")
    host.rows[0] = row(failed_trial="wrong-results")  # the user allowed it
    assert "Tracking results may be wrong" in choose_execution_provider("directml").warning
    assert host.verified == [("directml", "gpu:0")]


def test_a_chosen_ep_runs_on_its_first_usable_graphics_card(host):
    host.rows[0] = row(codes=("wrong-results", None, None), installed=True)
    assert choose_execution_provider("directml").device == "gpu:1"
    assert choose_execution_provider("directml", device="gpu:2").device == "gpu:2"
    assert choose_execution_provider("cpu").device is None


def test_a_failed_first_test_stops_a_chosen_ep_with_the_reason(host):
    host.result = "wrong-results"
    with pytest.raises(EpStoppedError, match="gave wrong results in a test"):
        choose_execution_provider("directml")


def test_correct_but_slow_results_do_not_repeat_the_test_at_each_start(host):
    host.result = "cpu-nodes"
    choose_execution_provider("directml")
    choose_execution_provider("directml")
    assert len(host.verified) == 1


def test_a_stop_of_the_run_ends_the_first_test(host):
    host.result = "cancelled"
    with pytest.raises(CancelledError):
        choose_execution_provider("directml")


@pytest.mark.parametrize(("code", "remedy"), [("wrong-results", "check"), ("unclean-exits", "allow")])
def test_auto_says_what_is_stopped_and_what_it_uses(host, monkeypatch, code, remedy):
    host.rows[0] = row("cuda", codes=(code,), failed_trial="wrong-results")
    monkeypatch.setattr(choice, "recommend", lambda _: SimpleNamespace(
        chosen=SimpleNamespace(ep_key="cpu", device_key=None), options=(), offers=(),
        skipped=(SimpleNamespace(ep_key="cuda", failed_locally=True),)))
    chosen = choose_execution_provider(None)
    assert (chosen.execution_provider, chosen.remedy) == ("cpu", remedy)
    assert chosen.note == f"{stop_message(host.rows[0])} Tracking uses the CPU, which is slower but accurate."


@pytest.mark.parametrize(("result", "state", "error"), [
    ({"ok": ("cuda",)}, "done", None), ({"cancelled": ("cuda",)}, "cancelled", None),
    ({"failed": (("cuda", "offline", "no network"),)}, "failed", "no network"),
    ({"failed": (("cuda", "verify-failed", "difference 3"),)}, "done", None)])
def test_an_install_ends_with_a_result_for_the_user(host, monkeypatch, result, state, error):
    """After a failed test, the files are installed and the settings show the stop. An other failure is a failed install."""
    from skellytracker.core.eps import InstallResult
    host.rows[0] = SimpleNamespace(**{**vars(row("cuda", codes=("wrong-results",), installed=False)), "catalog_status": "ready", "download_bytes": 9})
    monkeypatch.setattr(choice, "plan_install", lambda keys, **_: keys)
    monkeypatch.setattr(choice, "install", lambda plan, **_: InstallResult(**result))
    ended = choice.install_job("cuda").run(threading.Event(), lambda _: None)
    assert (ended.state, ended.error) == (state, error)


def test_an_ep_with_nothing_to_install_and_nothing_to_repeat_is_refused(host):
    for job in (choice.install_job, choice.check_again_job):
        with pytest.raises(EpRequestError):
            job("cpu")
