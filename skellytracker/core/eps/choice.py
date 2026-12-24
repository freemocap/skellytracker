"""The execution provider (EP) of a run and the texts about it, for an application that shows them to its user.

    choice = choose_execution_provider(None)       # what Auto uses, with the EP options, the GPU and a note
    settings = execution_provider_settings()       # each EP of this computer, for a settings screen

An application holds no EP fact of its own. A text here names no screen of an application: `remedy` tells what its user can do.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal

from skellytracker.core.eps.catalog import load_catalog
from skellytracker.core.eps.exits import clear_local_failure
from skellytracker.core.eps.installer import install, plan_install
from skellytracker.core.eps.recommendation import recommend
from skellytracker.core.eps.records import RunDevice
from skellytracker.core.eps.state import status
from skellytracker.core.eps.store import opt_in_field_test
from skellytracker.core.eps.verification import verify
from skellytracker.core.errors import EpRequestError

FAILED_TESTS = {
    "wrong-results": "gave wrong results in a test",
    "trial-crashed": "crashed in a test",
    "trial-timed-out": "did not finish a test",
    "trial-error": "could not run a test",
}
UNCLEAN_EXITS = "unclean-exits"
OTHER_FAILURES = (UNCLEAN_EXITS, "quick-check-failed")
_CORRECT_BUT_SLOW: set[str] = set()
"""`verify()` repeats a test whose results were correct but partly from the CPU. One test for each process is enough."""


class EpStoppedError(RuntimeError):
    """The EP that the user chose failed its first test on this computer. The message is a sentence for the user."""


def _row(key: str) -> Any | None:
    """The `PackStatus` of an EP, or None for an unknown key."""
    return next((row for row in status().eps if row.key == key), None)


def _check(row: Any, device: str | None = None) -> Any | None:
    """A stop is for one graphics card: `row.usable` is still true while an other card can run the EP. No `device` is the default card."""
    return next((check for check in row.checks if device in (None, check.device_key)), None)


def stop_message(row: Any, device: str | None = None) -> str | None:
    """Why the EP is stopped on its graphics card, or None when no failure stops it."""
    check = _check(row, device)
    if check is None or check.reason_code not in (*FAILED_TESTS, *OTHER_FAILURES):
        return None
    if check.reason_code == UNCLEAN_EXITS:
        return (f"{row.label} is stopped on {check.name if row.usable else 'this computer'}, because the application closed unexpectedly "
                f"two times in a row after it used {row.label}. A forced close, for example in Task Manager, also counts.")
    failure = f"{FAILED_TESTS[check.reason_code]} on" if check.reason_code in FAILED_TESTS else "failed on"
    return f"{row.label} {failure} {f'{check.name}, so it is stopped there' if row.usable else 'this computer, so it is stopped'}."


def allowed_message(row: Any) -> str | None:
    """The warning for an EP that the user allowed after a failed test."""
    check = _check(row)
    if row.failed_trial is None or check is None or not check.usable:
        return None
    return f"{row.label} failed a test on this computer, and you chose to use it anyway. Tracking results may be wrong."


def can_check_again(row: Any) -> bool:
    """Only a failed test ends with a new test. After two crashes of the application, a passed test keeps the stop."""
    check = _check(row)
    return allowed_message(row) is not None or (check is not None and check.reason_code in FAILED_TESTS)


def _instead_message(row: Any) -> str:
    """What tracking uses in the place of a stopped EP. `row` is the EP that Auto selects."""
    return "Tracking uses the CPU, which is slower but accurate." if row.key == "cpu" else f"Tracking uses {row.label}."


def _stopped_before(recommendation: Any) -> str | None:
    """The key of the EP that Auto would select if a failure did not stop it."""
    return next((candidate.ep_key for candidate in recommendation.skipped if candidate.failed_locally), None)


# ---------------------------------------------------------------------------------------------
# The EP of a run
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EpChoice:
    execution_provider: str
    ep_options: dict[str, str] | None = None
    device: str | None = None
    note: str | None = None
    """Why the run does not use the best EP, as sentences for the user."""
    warning: str | None = None
    """The EP failed a test, and the user allowed it."""
    remedy: Literal["check", "allow", "install"] | None = None
    """What the user can do about `note`: test the EP again, allow it, or install the support for the graphics card."""


def choose_execution_provider(
    execution_provider: str | None, *, device: str | None = None, precision: str | None = None,
    progress: Callable[[str], None] = lambda _: None, stopped: Callable[[], bool] = lambda: False,
) -> EpChoice:
    """The EP of a run, for a key that the user chose or for None (Auto). It tests an EP before its first use.

    Raise `EpStoppedError` when a chosen EP fails its test, and `CancelledError` when `stopped` ends the test.
    """
    _test_before_first_use(execution_provider, device, progress, stopped)
    if execution_provider is not None:
        row = _row(execution_provider)
        moved = device is None and row is not None and row.usable and stop_message(row)
        # With no device, a run would divide the cameras between all graphics cards, and wait for the slowest one.
        device = device or (row.devices[0].device_key if row and row.devices else None)
        return EpChoice(execution_provider, None, device, f"{moved} Tracking uses it on {row.devices[0].name}." if moved else None,
                        allowed_message(row) if row else None)
    recommendation = recommend("performance")
    chosen = recommendation.chosen
    row = _row(chosen.ep_key)
    note = remedy = None
    if (key := _stopped_before(recommendation)) and (message := stop_message(failed := _row(key))):
        note, remedy = f"{message} {_instead_message(row)}", "check" if can_check_again(failed) else "allow"
    elif chosen.ep_key == "cpu" and any(offer.kind == "add-pack" for offer in recommendation.offers):
        note, remedy = "Tracking uses the CPU. Your graphics card needs its support software.", "install"
    # The best options of an EP depend on the precision.
    options = recommendation.options if precision is None else load_catalog().default_options(chosen.ep_key, precision)
    return EpChoice(chosen.ep_key, dict(options) or None, chosen.device_key, note, allowed_message(row) if row else None, remedy)


def _test_before_first_use(key: str | None, device: str | None, progress: Callable[[str], None], stopped: Callable[[], bool]) -> None:
    """Test an EP that needs no install, such as DirectML and Core ML: the install tests the others.

    A passed test stays until the graphics driver changes, so a later start does not wait.
    """
    row = _row(key or recommend("performance").chosen.ep_key)
    if row is None or row.key == "cpu" or row.installed is not None or not row.usable or row.key in _CORRECT_BUT_SLOW:
        return
    device = device or (row.devices[0].device_key if row.devices else None)
    # The user allowed it after a failed test, and only the user starts a new one.
    if row.failed_trial is not None and device in (None, row.checks[0].device_key):
        return
    progress(f"Testing {row.label} on this computer")
    verdict = verify([row.key], device_key=device, cancel=SimpleNamespace(is_set=stopped))[0]
    if verdict.reason_code == "cancelled":
        raise CancelledError("Pipeline stopped")
    if verdict.reason_code == "cpu-nodes":
        _CORRECT_BUT_SLOW.add(row.key)
    if key is not None and (message := stop_message(_row(row.key), device)):
        raise EpStoppedError(message)


# ---------------------------------------------------------------------------------------------
# The settings of an application
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EpSetting:
    """One EP that this computer can use, for a settings screen."""

    key: str
    label: str
    description: str
    usable: bool
    experimental: bool
    installed: bool | None
    """None for an EP that needs no download."""
    stopped: str | None
    """Why it is stopped after a failure on this computer. `allow_execution_provider` lets it run again."""
    warning: str | None
    """It failed a test, and the user allowed it. `end_local_permission` stops it again."""
    can_check: bool
    """A new test can end the stop or the warning."""
    reason: str | None
    """Why it is not usable."""
    download_bytes: int
    licences: tuple[tuple[str, str], ...]
    """The name and the address of each licence."""
    devices: tuple[RunDevice, ...]


@dataclass(frozen=True)
class EpSettings:
    execution_providers: tuple[EpSetting, ...]
    """In the order of preference."""
    auto: str
    """The key of the EP that Auto selects now."""
    auto_stopped: str | None
    """The key of the EP that Auto would select if a failure did not stop it."""
    auto_instead: str
    """What Auto uses now, as a sentence for the user."""
    auto_install: str | None
    """The key of a faster EP that Auto selects after its install."""
    auto_note: str | None
    """What else can make Auto faster, for example a driver update."""


def execution_provider_settings() -> EpSettings:
    state = status()
    offers, chosen = state.performance.offers, state.performance.chosen.ep_key
    return EpSettings(
        tuple(EpSetting(row.key, row.label, row.description, row.usable, row.catalog_status == "field-test", row.installed, stop_message(row),
                        allowed_message(row), can_check_again(row), row.reason, row.download_bytes, row.licences, row.devices)
              for row in state.eps if row.state != "unsupported"),
        auto=chosen,
        auto_stopped=_stopped_before(state.performance),
        auto_instead=_instead_message(next(row for row in state.eps if row.key == chosen)),
        auto_install=next((offer.ep_key for offer in offers if offer.kind == "add-pack"), None),
        auto_note=next((offer.note for offer in offers if offer.kind != "add-pack" and offer.note), None))


def allow_execution_provider(key: str) -> None:
    """The user chose an experimental EP, or one that failed on this computer before. Raise `EpRequestError` when it cannot run here."""
    row = _supported(key)
    if row.catalog_status == "field-test":
        opt_in_field_test(key)
    clear_local_failure(key)


def _supported(key: str) -> Any:
    row = _row(key)
    if row is None or row.state == "unsupported":
        raise EpRequestError(f"{row.label if row else key} cannot run on this computer.")
    return row


@dataclass(frozen=True)
class EpJob:
    """A long job on one EP that the user asked for. Call `run` on a thread."""

    download_bytes: int
    run: Callable[[threading.Event, Callable[[Any], None]], EpJobResult]
    """Takes the event that cancels the job, and a function that gets each `InstallProgress`."""


@dataclass(frozen=True)
class EpJobResult:
    state: Literal["done", "cancelled", "failed"]
    error: str | None = None


def install_job(key: str) -> EpJob:
    """The install of an EP. Raise `EpRequestError` or `EpUnavailableError`, with a sentence for the user, when there is nothing to install."""
    row = _supported(key)
    if row.installed is None:
        raise EpRequestError(f"{row.label} has no download for this computer.")
    if row.installed:
        raise EpRequestError(f"{row.label} is installed.")
    plan = plan_install([key], field_test=True)

    def run(cancel: threading.Event, progress: Callable[[Any], None]) -> EpJobResult:
        if row.catalog_status == "field-test":
            opt_in_field_test(key)
        result = install(plan, cancel=cancel, progress=progress)
        if key in result.ok:
            return EpJobResult("done")
        if key in result.cancelled:
            return EpJobResult("cancelled")
        if [code for _, code, _ in result.failed] == ["verify-failed"] and stop_message(_row(key)):
            return EpJobResult("done")  # the files are installed, and the settings show why the EP is stopped
        return EpJobResult("failed", "; ".join(message for _, _, message in result.failed) or "The install failed.")

    return EpJob(row.download_bytes, run)


def check_again_job(key: str) -> EpJob:
    """A new test of an EP that a failed test stopped. A passed test ends the stop. Raise `EpRequestError` when there is no such test."""
    row = _row(key)
    if row is None or not can_check_again(row):
        raise EpRequestError(f"{row.label if row else key} has no failed test to repeat.")

    def run(cancel: threading.Event, _: Callable[[Any], None]) -> EpJobResult:
        verdict = verify([key], force=True, cancel=cancel)[0]
        if verdict.reason_code == "cancelled":
            return EpJobResult("cancelled")
        if verdict.ok or verdict.reason_code == "cpu-nodes":
            return EpJobResult("done")
        return EpJobResult("failed", verdict.reason)

    return EpJob(0, run)


__all__ = [
    "EpChoice",
    "EpJob",
    "EpJobResult",
    "EpSetting",
    "EpSettings",
    "EpStoppedError",
    "allow_execution_provider",
    "check_again_job",
    "choose_execution_provider",
    "execution_provider_settings",
    "install_job",
]
