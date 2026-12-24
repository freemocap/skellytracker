# M6R2 — verify() never reuses a failed result

**Status:** accepted, 2026-12-16 (request of the freemocap session).

## Decision

`verify()` of `skellytracker/core/eps/verification.py` reuses a stored result only when it passed. A stored failed
result never ends a call: the check runs again, and its new result replaces the stored one. A pack whose state is
`not_ready` with the code `verify-failed` is verified again with no `force`. A `not_ready` pack with another code, for
example damaged files, still needs `force`.

## Reason

The key of a stored result holds the driver, the ONNX Runtime distribution, the pack, the device, the OS build and the
catalog entry. It holds no other fact of the host, for example the VC++ runtime. A failure of the registration or of a
library load can depend on such a fact. On a Windows system, the first check after a driver update failed with
`MSVCP140.dll` missing. The user then installed the runtime, and each new run of the install still gave the stored
failure, with the text "Run this command again to try again". That text was false.

## Consequences

A failed pack costs one new child process for each `verify()` call. A pack with a failed L2 result stays `not_ready`
in `status()` until a check passes. `skellytracker-eps verify KEY --force` stays for a pass that must be checked again.

## Evidence

Code: `verify()` of `skellytracker/core/eps/verification.py`, `verdict_key()` and `_verdict_state()` of
`skellytracker/core/eps/store.py`, `_verify()` of `skellytracker/core/eps/installer.py`. Test:
`test_verify_runs_again_after_a_stored_failure` of `skellytracker/tests/test_eps_session.py`.

## Alternatives rejected

- Store no failure that depends on the host. This needs a list of such failures, and each new error text would be a
  new case. It also removes the `not_ready` state that the gate and `status()` show.
- Add the VC++ runtime version to the key. The next missing host fact would give the same fault.

## Not repeated

The other reason codes: `timed-out` with a short limit and `cancelled` are already not stored. `crashed`, `no-result`
and `hung-at-exit` are stored, and this entry makes them retry too.
