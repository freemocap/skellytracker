# 6TAA — The script of a measurement is tracked, its raw output is not

**Status:** absorbed into [`AGENTS.md#5-decision-log`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#5-decision-log), 2026-12-02 (user).

## Decision

These rules go into the kit block `sources` of `AGENTS.md`, so that each repository takes them.

1. **The script is tracked.** The script that made a measurement is in `scripts/` of the log of its
   entry, in the commit of the entry, with its private data removed. An entry is not decided on a
   script that git does not track.
2. **The raw output is not tracked.** Logs, arrays and dumps of a run stay outside git. Delete them
   when the entry is decided.
3. **The summary is the evidence.** The numbers that the entry uses are in the entry, or in a file
   in `evidence/` of its log, with the tool and its version, the command, the number of runs and the
   spread.
4. **A run that cannot be made again.** The entry says so. Then a small summary file in `evidence/`
   replaces a new run.
5. **Old entries stay.** A decided entry that says that its script was not kept does not change.
   Before a new decision uses its numbers, the run is made again with a tracked script, in a new
   entry.

## Reason

- The user asked for one general rule, not a ruling for each case.
- The scripts are small and the raw output is large. One local folder of the JPEG work holds
  0.8 MB of scripts and 172 MB of logs and arrays.
- Three decided entries say that their scripts were scratch scripts that git does not have. Their
  only copies were in a folder that git ignores.

## Consequences

- A measurement needs a clean script before its entry is decided.
- The raw output of an old run is gone after its folder is deleted. Only the summary of the entry
  stays.
