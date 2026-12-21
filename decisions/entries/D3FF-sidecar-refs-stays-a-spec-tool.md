# D3FF — `sidecar_refs.py` stays a spec tool of `skellyspecs`

**Status:** absorbed into [`AGENTS.md#1-purpose`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#1-purpose), 2026-12-09 (user: "Drop the planned move of sidecar_refs.py into the package, and delete that line from the plan"; PR: pending).

## Decision

1. `tools/sidecar_refs.py` stays a spec tool of `skellyspecs`. The package gets no command that
   replaces its `--write` and `--check`.
2. The item of stage 1.11 of `specs/sidecar-implementation-plan.md` that moved the two commands
   into the package, with a thin wrapper in `tools/`, goes.
3. The sentence "The implementation stage moves `--write` and `--check` into the package as a
   command, with a thin wrapper in `tools/`" of `model-sidecars/format/composition.md` of
   `skellyspecs` is no longer true. `skellyspecs` owns that text and removes it.

## Reason

- The tool moved to `skellyspecs` with the other spec tools, and a spec tool imports no
  `skellytracker` ([ADR-2DJ8](2DJ8-spec-tools-with-no-package-import.md)).
- A wrapper in `tools/` that starts package code breaks the rule of
  [ADR-W7DC](W7DC-no-file-in-tools-imports-the-package.md) item 4.
- An exporter needs the checkout of `skellyspecs` for the exporter guide and the bundle tool. A
  second copy of the hash commands in the package gives it nothing.

## Consequences

- The commands of the model addition workflow that write and check the hashes do not change.

## Alternatives rejected

- The move with no wrapper: a command of the package, and no tool in `skellyspecs`. It is work in
  two repositories for a command that an exporter can run today.

## Open work

None.
