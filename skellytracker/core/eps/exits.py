"""Unclean exits of a process that held a session on a GPU EP (ADR-21BK item 3, ADR-ER5X item 5).

`build_session()` calls `note_session()` before it opens a session on a GPU EP. The first call of a process
writes a marker file in the folder `sessions` of the EP store, and holds a lock on it for the life of the
process. A clean exit of the interpreter, and `note_exit_requested()`, remove the marker. A marker with no lock
is the marker of a process that ended in an other way: a crash, a kill or a power cut.

`collect()` reads such markers. Each one counts as one unclean exit of each EP and GPU model of the marker.
One unclean exit is a record only. Two in a row mark the EP as failed on this PC (`local_results.py`).
A clean exit resets the count, and `clear_local_failure()` removes the mark and the count of an EP when the
user chooses the EP again after a warning (ADR-8S4F). Two more unclean exits mark it again.

The probe of `verify()` writes no marker: it runs each EP in a child process, and reports a crash of that child itself. This module loads no library and uses no network.
"""

import atexit
import os
import threading
import time
from pathlib import Path

from filelock import BaseFileLock, FileLock

from skellytracker.core.eps import gate, local_results, store
from skellytracker.core.eps.catalog import load_catalog
from skellytracker.core.eps.targets import EpTarget, targets
from skellytracker.core.errors import EpRequestError
from skellytracker.core.system.host import probe_host

_guard = threading.Lock()
_lock: BaseFileLock | None = None  # the lock on the marker of this process; it tells an other process that this process lives
_path: Path | None = None
_pairs: set[str] = set()
_exit_requested = False


def _sessions_dir() -> Path:
    return store.store_root() / "sessions"


def note_session(target: EpTarget) -> None:
    """Record that this process opens a session on the target. It never raises: a store that cannot be
    written gives no marker."""
    global _lock, _path  # one marker for the process
    if gate.probe_active() or _exit_requested or target.unit is None:
        return
    pair = target.pair
    with _guard:
        if pair in _pairs:
            return
        try:
            if _lock is None:
                collect()  # the markers of earlier processes, before this process adds its own
                folder = _sessions_dir()
                folder.mkdir(parents=True, exist_ok=True)
                _path = folder / f"{os.getpid()}-{time.time_ns()}.marker"
                lock = FileLock(_path, thread_local=False)  # an other thread can release it at the exit
                lock.acquire(blocking=False)
                _lock = lock
                atexit.register(_clean_exit)
            _pairs.add(pair)
            store.write_json(_path.with_suffix(".json"), {"pairs": sorted(_pairs)})
        except OSError:
            pass


def _clean_exit() -> None:
    """Remove the marker of this process, and reset the count of each of its pairs."""
    global _lock, _path
    with _guard:
        if _lock is None:
            return
        pairs, path = set(_pairs), _path
        try:
            _lock.release()
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
        except (OSError, RuntimeError):  # RuntimeError: a forked child, and the marker is of its parent
            pass
        _lock, _path = None, None
        _pairs.clear()
    try:
        with store.store_lock():
            local_results.reset_counts(pairs)
    except OSError:
        pass


def note_exit_requested() -> None:
    """The exit notice of an application: the user asked it to close, and it can now end this process in any way.

    After the call, an end of this process is not an unclean exit. The process writes no new marker.
    """
    global _exit_requested
    _exit_requested = True
    _clean_exit()


def collect() -> list[str]:
    """Count the markers of each process that is gone, and mark an EP as failed after `local_results.UNCLEAN_LIMIT` in a row.

    It returns the pairs that this call marked as failed. It never raises.
    """
    marked = []
    try:
        folder = _sessions_dir()
        if not folder.is_dir():
            return marked
        with store.store_lock():
            gone = []
            for marker in sorted(folder.glob("*.marker")):
                if marker == _path:
                    continue
                try:
                    with FileLock(marker, blocking=False):  # `Timeout` is an `OSError`: its process lives
                        pass
                    record = store.read_json(marker.with_suffix(".json")) or {}
                    marker.unlink(missing_ok=True)  # on Windows, the release of the lock deletes it
                    marker.with_suffix(".json").unlink(missing_ok=True)
                except OSError:
                    continue
                gone.extend(pair for pair in record.get("pairs", ()) if isinstance(pair, str))
            if gone:
                marked = local_results.count_unclean_exits(gone)
    except OSError:
        pass
    return marked


def _targets(execution_provider: str, device_key: str | None) -> list[EpTarget]:
    found = targets(load_catalog(), execution_provider, probe_host())  # an unknown or reserved key raises `EpRequestError`
    if device_key is not None:
        found = [target for target in found if target.check_key == device_key]
        if not found:
            raise EpRequestError(f"{device_key!r} is not a GPU of this host that {execution_provider!r} can use")
    return found


def clear_local_failure(execution_provider: str, device_key: str | None = None) -> tuple[str, ...]:
    """Let an EP run again after a failure on this PC, with no new check (ADR-8S4F, ADR-V7NW).

    It removes the row `failed` of `quick-checks.json` and the count of unclean exits. The row of a failed trial run
    stays as a warning: `PackStatus.failed_trial`. The permission after a failed trial run ends when a trial run
    passes, with `end_local_permission()`, and when the pack version, the driver or the GPU model changes. An application calls it when the user chooses the EP again after the warning of a failure. `device_key` names one
    GPU of `checks` of `status()`; None clears each GPU of the EP, or the chip of `coreml`. Two more unclean exits mark it as failed again. It returns the device key of each GPU whose
    failure it removed. An unknown or reserved EP key, and a device key that the EP cannot use on this host, raise
    `EpRequestError`.
    """
    found = _targets(execution_provider, device_key)
    failed = local_results.clear_failures([target.pair for target in found])
    failed |= local_results.allow_after_trial({target.pair: target.driver for target in found})
    return tuple(target.check_key for target in found if target.pair in failed)


def end_local_permission(execution_provider: str, device_key: str | None = None) -> tuple[str, ...]:
    """Stop an EP again that `clear_local_failure()` allowed after a failed trial run (ADR-V7NW).

    The arguments and the errors are those of `clear_local_failure()`. It returns the device key of each GPU on which
    the EP is stopped again. After an other failure there is no permission to end: `clear_local_failure()` removed that failure.
    """
    found = _targets(execution_provider, device_key)
    ended = local_results.end_permission([target.pair for target in found])
    return tuple(target.check_key for target in found if target.pair in ended)
