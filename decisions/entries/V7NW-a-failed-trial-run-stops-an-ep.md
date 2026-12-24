# V7NW — An EP that fails its trial run on this system does not run

**Status:** absorbed into [`verification.py`](../../skellytracker/core/eps/verification.py), [`gate.py`](../../skellytracker/core/eps/gate.py), [`exits.py`](../../skellytracker/core/eps/exits.py), [`local_results.py`](../../skellytracker/core/eps/local_results.py), 2026-12-23 (user; PR: pending).

## Decision

1. **Stop.** `verify()` stops an EP on a GPU model when its trial run gives wrong results, crashes, does not end in
   the time limit, or gives an error. `recommend()` skips the EP. A run that names it is refused with the reason. This
   applies to each pipeline, and also to `directml` and `coreml`.
2. **No stop.** An EP with correct results stays usable with a warning when the CPU EP ran a part of the probe model.
   With no node on the EP, the trial run is an error.
3. **How long.** The stop stays after an update of the driver or of the OS. A trial run that passes at L3 ends it. A
   new version of the pack starts with no failure, because its install runs a check.
4. **The user allows it.** `clear_local_failure()` lets the EP run with no new check. After a failed trial run, the
   failure stays in `PackStatus.failed_trial` and each process that uses the EP logs a warning, until a trial run passes.
   The permission ends when a trial run passes, when the user ends it (`end_local_permission()`), or when
   the pack version, the driver or the GPU model changes. A restart does not end it.
5. **Not stored.** A check that a user cancels, or that a time limit shorter than the default stops, changes nothing.

6. **Old `Tracker`.** The old `Tracker` ignores a failed trial run, because it is a reference to upstream. Two unclean
   exits in a row still stop it.

The rules of [ADR-M6R2](M6R2-verify-never-reuses-a-failed-result.md) and
[ADR-8S4F](8S4F-an-application-can-switch-off-the-check-rule.md) stay. Item 4 adds the warning to item 3 of ADR-8S4F.

## Reason

- User ruling, 2026-12-23. Before, a pack with wrong results stayed usable, and `recommend()` could choose it. The
  tracking data was then wrong, with only a log line. The CPU is slower but accurate.
- The stored result of `verify()` has the driver version in its key, so a driver update removed the failure with no
  new check. The key of a local failure has no driver version.

## Consequences

- An error with a passing cause, for example a full GPU memory, also stops the EP. A new check ends that stop.
- The old `Tracker` can use a pack that gives wrong results. The only sign is a line in the log.
- No install checks `directml` and `coreml`, so only an explicit `verify()` can stop them.
- The trial session no longer sets `session.disable_cpu_ep_fallback`. With it, ONNX Runtime refused the session, and
  a part on the CPU was the same as an error.

## Evidence

Code facts: before this entry, `store._verdict_state()` gave `not_ready` only for a failed L2, and
`gate.check_reason()` read only quick checks and unclean exits. The limit of a correct result is `l3_atol` of the
EP catalog.

## Alternatives rejected

- **A warning only.** Wrong tracking data looks like correct data.
- **Stop until the driver changes.** A driver update is no proof that the results are correct.
