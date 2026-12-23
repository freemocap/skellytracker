"""The check rule of an EP on a GPU (ADR-21BK items 2 and 3, ADR-ER5X, ADR-8S4F).

An EP that failed on a GPU of this PC does not run on it: the reason `unclean-exits` or `quick-check-failed`.
`exits.clear_local_failure()` removes such a failure. `check_start()` and `build_session()` call `require()`, so
each run and each session obeys the rule. The rule has no environment variable.

`set_check_rule(True)` adds a second part, for a process that wants only reviewed systems: an EP on a GPU then also
needs a reviewed pass for the GPU model, the OS and the version set of this release (`ep_evidence.yaml`,
`evidence.certified()`), else the reason is `quick-check-needed`. The default is off. Each process that builds a
session calls it: a `spawn` child does not inherit it. The rule also applies to `coreml`, which runs on the chip of a
Mac and selects no GPU: `targets.Chip` is the stand-in for its GPU, and the key of its results is the chip name.

The probe of `verify()` runs an EP inside `probe_run()`, which switches the rule off for its process.

This module loads no library and uses no network. `local_results.py` reads the failures of this PC.
"""

import contextlib

from skellytracker.core.eps.records import ReasonCode
from skellytracker.core.eps.targets import EpTarget
from skellytracker.core.errors import EpUnavailableError

NEEDS_CHECK = "quick-check-needed"  # no reviewed row and no quick check on this PC
FAILED_CHECK = "quick-check-failed"  # the last quick check on this PC failed
UNCLEAN_EXITS = "unclean-exits"  # two unclean exits in a row marked the EP as failed on this PC (`exits.py`)
FAILED_CODES = (FAILED_CHECK, UNCLEAN_EXITS)  # the codes of an EP that failed on this PC
REASONS = {
    NEEDS_CHECK: "the project has no reviewed result for it on this GPU model, and no quick check passed on this system",
    FAILED_CHECK: "its last quick check failed on this system",
    UNCLEAN_EXITS: "the application ended two times in a row with no clean exit while it used this EP on this system",
}

_probe_runs = 0  # the depth of `probe_run()` in this process
_check_rule = False  # `set_check_rule()`


def set_check_rule(enabled: bool) -> None:
    """Switch the reason `quick-check-needed` on or off in this process (ADR-8S4F). The default is off.

    A local failure stops an EP in each case: `quick-check-failed` and `unclean-exits` stay. `exits.clear_local_failure()` removes such a failure.
    """
    global _check_rule  # one switch for the process, as `probe_run()`
    _check_rule = enabled


@contextlib.contextmanager
def probe_run():
    """Switch the check rule off in this process, for the probe of `verify()` only. A run of an application never uses it."""
    global _probe_runs  # one switch for the process: the sessions of a run have no common argument
    _probe_runs += 1
    try:
        yield
    finally:
        _probe_runs -= 1


def probe_active() -> bool:
    """True inside `probe_run()`."""
    return bool(_probe_runs)


def check_reason(target: EpTarget) -> ReasonCode | None:
    """None when the rule lets the EP run on the target, else `quick-check-failed`, `unclean-exits` or `quick-check-needed`.

    It does not read the state of the pack. A target with no GPU and no chip, for example `cpu`, has no rule.
    It gives `quick-check-needed` only after `set_check_rule(True)`.
    """
    result, cause = target.local_result()
    if result == "failed":
        return UNCLEAN_EXITS if cause else FAILED_CHECK
    if target.unit is None or result == "passed" or not _check_rule or target.certified():
        return None
    return NEEDS_CHECK


def rule_passes(target: EpTarget) -> bool:
    """True when `require()` does not raise for the target: the rule lets it run, or the rule is switched off."""
    return bool(_probe_runs) or check_reason(target) is None


def check_hint(key: str, code: ReasonCode) -> str:
    return "Use an other execution provider." if code == NEEDS_CHECK else f"To try it again, run `skellytracker-eps retry {key}`."


def require(target: EpTarget) -> None:
    """Raise `EpUnavailableError` with a hint when the rule does not let the EP run on the target.

    The error holds the EP key, the device key and the reason code as fields.
    """
    if _probe_runs:
        return
    code = check_reason(target)
    if code is not None:
        raise EpUnavailableError(f"The EP '{target.key}' cannot run on '{target.unit.name}': {REASONS[code]}.", check_hint(target.key, code),
                                 execution_provider=target.key, device_key=target.device_key, reason_code=code)
