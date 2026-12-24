"""The results of the EPs on this PC: `quick-checks.json` and `unclean-exits.json` of the EP store (ADR-21BK, ADR-ER5X, ADR-8S4F, ADR-V7NW).

A pair names an EP, its pack version, the OS and the GPU model. `quick-checks.json` holds the last result of a
pair, `passed` or `failed`, and `unclean-exits.json` holds the number of its unclean exits in a row.
A failed trial run of `verify()` is also a row `failed`, with its `cause` and `detail`. The pair holds no driver version,
so the failure stays after a driver update, until a trial run passes. `allowed` is true when the user allowed the EP
with no new trial run.
This module loads no library and uses no network.
"""

import time
from collections.abc import Collection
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
    """`(result, cause)`: `passed`, `failed` or None with no result. The cause of `failed` is `unclean-exits`, one of `TRIAL_CAUSES`, or None for a quick check."""
    row = (store.read_json(_checks_path()) or {}).get(pair)
    if not isinstance(row, dict) or row.get("result") not in ("passed", "failed") or row.get("allowed"):
        return None, None
    return row["result"], row.get("cause") if row["result"] == "failed" and row.get("cause") in (CAUSE, *TRIAL_CAUSES) else None


def read_trial(pair: str) -> dict | None:
    """The row of a failed trial run, with `cause`, `detail` and `allowed`; None when no trial run failed or a later one passed."""
    row = (store.read_json(_checks_path()) or {}).get(pair)
    return row if isinstance(row, dict) and row.get("cause") in TRIAL_CAUSES else None


def note_trial(pair: str, cause: str | None, detail: str | None = None) -> None:
    """Keep the failure of a trial run, or remove it when the trial run passed (`cause` None). An other failure of the pair stays."""
    with store.store_lock():
        checks = store.read_json(_checks_path()) or {}
        row = checks.get(pair) or {}
        if row.get("cause") not in TRIAL_CAUSES and (cause is None or row.get("result") == "failed"):
            return
        checks.pop(pair, None)
        if cause is not None:
            checks[pair] = {"result": "failed", "cause": cause, "detail": detail, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        store.write_json(_checks_path(), checks)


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
    """Let each pair run again, and give the pairs that were stopped. The row of a failed trial run stays, with `allowed`: a run then gives a warning."""
    with store.store_lock():
        checks = store.read_json(_checks_path()) or {}
        failed = {pair for pair in pairs if (checks.get(pair) or {}).get("result") == "failed" and not checks[pair].get("allowed")}
        for pair in failed:
            if checks[pair].get("cause") in TRIAL_CAUSES:
                checks[pair]["allowed"] = True
            else:
                del checks[pair]
        if failed:
            store.write_json(_checks_path(), checks)
        reset_counts(pairs)
    return failed
