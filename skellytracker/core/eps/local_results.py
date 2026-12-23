"""The results of the EPs on this PC: `quick-checks.json` and `unclean-exits.json` of the EP store (ADR-21BK, ADR-ER5X, ADR-8S4F).

A pair names an EP, its pack version, the OS and the GPU model. `quick-checks.json` holds the last result of a
pair, `passed` or `failed`, and `unclean-exits.json` holds the number of its unclean exits in a row.
This module loads no library and uses no network.
"""

import time
from collections.abc import Collection
from pathlib import Path

from skellytracker.core.eps import evidence, store
from skellytracker.core.eps.catalog import EpCatalog

UNCLEAN_LIMIT = 2  # this many unclean exits in a row mark the EP as failed on this PC
CAUSE = "unclean-exits"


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
