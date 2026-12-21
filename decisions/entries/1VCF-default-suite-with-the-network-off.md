# 1VCF — The default suite passes with the network off

**Status:** evidence, 2026-12-09 (measurement of stage 1.3 of the implementation plan; PR: pending).

## Decision

The gate of stage 1.3 needs a run of the default suite with the network off. This run is that
gate part.

1. **What ran.** `uv run --no-sync pytest -m "not video"`, in an environment that `uv sync
   --all-extras --frozen` made on a copy of the CPython 3.13.18 folder of uv. A rule of Windows
   Firewall blocked each outbound connection of the `python.exe` of that copy
   (`New-NetFirewallRule -Direction Outbound -Action Block -Program <the copy>`). Each child
   process of the tests has the same `python.exe`, so the rule also applies to it.
2. **The block.** With the rule on, a request of the copy to an `https` address failed with
   `URLError` (WinError 10051). In the same minute, the same request of the shared interpreter
   connected. After the run, the rule was removed, and the request of the copy connected.
3. **Result.** 4499 passed, 4 skipped, 297 deselected, in 410 s. The same suite with the network on
   gave the same counts in 412 s on the same day. No test needs the network when the model files
   and the MediaPipe files are on the system.
4. **Why a copy.** The `python.exe` of a uv environment is a launcher. The process of the tests is
   the shared interpreter of uv. A rule on the shared interpreter blocks each other project on
   the system.

## Reason

- The gate of stage 1.3: "The default suite passes offline with no GPU". Until this run, the suite
  ran only with the network on.

## Evidence

- Host: Windows 11 build 26300, CPython 3.13.18, `onnxruntime` 1.30.0. 1 run with the network off
  and 1 run with the network on.
- The rule does not filter loopback connections. The tests that use a local `http.server` ran.
- The system has an NVIDIA GPU. The default suite deselects the tests with the marker `gpu`.
- Not measured: Linux and macOS; a system with no model file and no MediaPipe file in its caches.
- No script is tracked: the run is the two commands of item 1.

## Open work

See [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md).
