# 8YE2 — The last use of an EP pack is the modification time of its folder

**Status:** absorbed into [`core/eps/store.py`](../../skellytracker/core/eps/store.py), 2026-12-16 (user; PR: pending).

## Decision

1. The last use of a pack is the modification time of its folder `<pack_id>/<pack_ver>/` in the EP
   store. Each process that registers the pack sets this time one time. `gc()` reads it.
2. A registration does not write `verdicts.json`. Only `write_verdict()` writes this file, and it
   holds the store lock.
3. A registration writes nothing to the bundled folder.
4. The code does not read an old `last_used` value of `verdicts.json`, and it does not delete it.

## Reason

Before this entry, each registration read, changed and wrote `verdicts.json` with no lock. Two
processes could write at the same time. Then a registration could delete a verdict that a different
process wrote, and the verification of that EP had to run again.

## Consequences

- [ADR-YPH2](YPH2-verdict-key-of-the-own-catalog-entry.md) says in its Consequences that `last_used`
  in `verdicts.json` has the key `<pack_id>/<pack_version>`. That statement no longer holds. It is
  not a decision of that entry, so this entry does not supersede it.
- The first `gc()` after this change can delete a pack that no ref file names and that a process
  registered in the last 30 days. The user then installs the pack again.
- The measurement scripts of older entries drop the `last_used` write by the name `verdicts.json`.
  If such a script runs again, the registration sets the time of the pack folder.

## Evidence

Code facts: `register_pack()` in `core/eps/registration.py`, `gc()` in `core/eps/installer.py` and
`write_verdict()` in `core/eps/store.py`. The tests
`test_registration_is_done_one_time_by_the_library_path` and
`test_registration_of_a_bundled_pack_writes_nothing_to_its_folder` of
`skellytracker/tests/test_eps_session.py`, and `test_gc_and_remove` of
`skellytracker/tests/test_eps_store.py`.

## Alternatives rejected

- **The store lock around the old write.** `install()` holds the lock during a download, so the start
  of a session would wait for the download.
- **A separate file `last-used.json`.** Two processes could still lose the time of each other.
