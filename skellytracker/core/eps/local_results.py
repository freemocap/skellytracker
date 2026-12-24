"""The results of the EPs on this PC: `quick-checks.json`, `unclean-exits.json` and `failed-trials.json` of the EP store (ADR-21BK, ADR-ER5X, ADR-8S4F, ADR-V7NW).

A pair names an EP, its pack version, the OS and the GPU model. `quick-checks.json` holds the last result of a
pair, `passed` or `failed`, and `unclean-exits.json` holds the number of its unclean exits in a row.

`failed-trials.json` holds the `cause` and the `detail` of the last trial run of `verify()` that failed for a pair. The
pair holds no driver version, so the failure stays after a driver update, until a trial run passes. `allowed_driver` is
the driver version (null for a chip) with which the user allowed the EP with no new trial run.
This module loads no library and uses no network.
"""

import time
from collections.abc import Collection, Mapping
from pathlib import Path

from skellytracker.core.eps import evidence, store
from skellytracker.core.eps.catalog import EpCatalog

UNCLEAN_LIMIT = 2  # this many unclean exits in a row mark the EP as failed on this PC
CAUSE = "unclean-exits"
TRIAL_CAUSES = ("wrong-results", "trial-crashed", "trial-timed-out", "trial-error")  # why a trial run of `verify()` failed


def _checks_path() -> Path:
    return store.store_root() / "quick-checks.json"


def _counts_path() -> Path:
    return store.store_root() / "unclean-exits.json"


def pair_key(catalog: EpCatalog, key: str, gpu, os_name: str) -> str:
    """The pair of an EP on a GPU (`GpuInfo`) or a chip (`targets.Chip`). The pack version is in it, so a pack upgrade needs a new quick check."""
    return f"{key}|{store.pack_row(catalog, key)['version']}|{os_name}|{evidence.gpu_id(gpu)}"


def read_result(pair: str) -> tuple[str | None, str | None]:
    """`(result, cause)`: `passed`, `failed` or None with no quick check, and `unclean-exits` when such exits gave the result `failed`."""
    row = (store.read_json(_checks_path()) or {}).get(pair)
    if not isinstance(row, dict) or row.get("result") not in ("passed", "failed"):
        return None, None
    return row["result"], CAUSE if row["result"] == "failed" and row.get("cause") == CAUSE else None


def count_unclean_exits(pairs: Collection[str]) -> list[str]:
    """Add one unclean exit for each pair of `pairs`, and give the pairs that this call marked as failed. Call it inside `store.store_lock()`."""
    counts, checks, marked = store.read_json(_counts_path()) or {}, store.read_json(_checks_path()) or {}, []
    for pair in pairs:
        counts[pair] = int(counts.get(pair, 0)) + 1
        if counts[pair] >= UNCLEAN_LIMIT and (checks.get(pair) or {}).get("cause") != CAUSE:
            checks[pair] = {"result": "failed", "cause": CAUSE, "unclean_exits": counts[pair],
                            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            marked.append(pair)
    store.write_json(_counts_path(), counts)
    if marked:
        store.write_json(_checks_path(), checks)
    return marked


def reset_counts(pairs: Collection[str]) -> None:
    """Remove the count of unclean exits of each pair. Call it inside `store.store_lock()`."""
    counts = store.read_json(_counts_path()) or {}
    if counts.keys() & set(pairs):
        store.write_json(_counts_path(), {pair: count for pair, count in counts.items() if pair not in pairs})


def clear_failures(pairs: Collection[str]) -> set[str]:
    """Remove the result `failed` and the count of each pair, and give the pairs that had such a result."""
    with store.store_lock():
        checks = store.read_json(_checks_path()) or {}
        failed = {pair for pair in pairs if (checks.get(pair) or {}).get("result") == "failed"}
        if failed:
            store.write_json(_checks_path(), {pair: row for pair, row in checks.items() if pair not in failed})
        reset_counts(pairs)
    return failed


def _trials_path() -> Path:
    return store.store_root() / "failed-trials.json"


def read_trial(pair: str) -> dict | None:
    """The row of a failed trial run, also when the user allowed the EP; None when no trial run failed or a later one passed."""
    row = (store.read_json(_trials_path()) or {}).get(pair)
    return row if isinstance(row, dict) and row.get("cause") in TRIAL_CAUSES else None


def trial_cause(pair: str, driver: str | None) -> str | None:
    """The cause that stops the pair after a failed trial run; None with no failure, or when the user allowed the EP with this driver."""
    row = read_trial(pair)
    return None if row is None or row.get("allowed_driver", ...) == driver else row["cause"]


def note_trial(pair: str, cause: str | None, detail: str | None = None) -> None:
    """Keep the failure of a trial run, or remove it when the trial run passed (`cause` None)."""
    with store.store_lock():
        trials = store.read_json(_trials_path()) or {}
        if trials.pop(pair, None) is None and cause is None:
            return
        if cause is not None:
            trials[pair] = {"cause": cause, "detail": detail, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        store.write_json(_trials_path(), trials)


def allow_after_trial(drivers: Mapping[str, str | None]) -> set[str]:
    """Let each pair of `drivers` (pair -> driver version) run after its failed trial run, and give the pairs that were stopped."""
    with store.store_lock():
        trials = store.read_json(_trials_path()) or {}
        stopped = {pair for pair, driver in drivers.items() if trial_cause(pair, driver)}
        for pair in stopped:
            trials[pair]["allowed_driver"] = drivers[pair]
        if stopped:
            store.write_json(_trials_path(), trials)
    return stopped


def end_permission(pairs: Collection[str]) -> set[str]:
    """Stop each pair again that `allow_after_trial()` allowed, and give these pairs."""
    with store.store_lock():
        trials = store.read_json(_trials_path()) or {}
        allowed = {pair for pair in pairs if "allowed_driver" in (trials.get(pair) or {})}
        for pair in allowed:
            del trials[pair]["allowed_driver"]
        if allowed:
            store.write_json(_trials_path(), trials)
    return allowed
