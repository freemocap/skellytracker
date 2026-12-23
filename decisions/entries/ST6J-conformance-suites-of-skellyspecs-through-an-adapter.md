# ST6J — The conformance suites of skellyspecs run through an adapter

**Status:** proposed, 2026-12-23. It carries out skellyspecs ADR-GWF3, which is also proposed.

## Decision

1. **The suites.** `skellytracker/tests/test_skellyspecs.py` runs the suites `model-sidecars` and
   `tracker-pipelines` of `skellyspecs` on the package, at the commit that `[tool.skellyspecs]` of
   `pyproject.toml` pins. `implementer-guide.md` of `skellyspecs` gives the process.
2. **The versions.** `[[tool.skellyspecs.format]]` in `pyproject.toml` declares the format versions that
   the package reads and writes.
3. **The adapters.** `skellytracker/tests/spec/spec_adapter.py` holds one runner for each spec section.
   `spec_adapter_old_resize.py` runs the old resize functions, as the suite
   `model-sidecars-old-resize`. It goes with those functions.
4. **The expected results** are in `spec_expected.toml` and `spec_expected_old_resize.toml`. Each test
   that does not pass has a row there with its reason.
5. **No import.** No file imports Python code of `skellyspecs`. The suites run in a new process.
6. **The sidecar version.** The loader takes `2.0.0-alpha.1`, the version of `formats.toml`
   (skellyspecs ADR-YA05), and also `2.0.0`, which the package sidecars have. The pipelines pin the
   hashes of these sidecars, so their version changes only when the exporter writes them again.

## Reason

Each repository that implements a spec runs the same tests, so the spec and the code cannot differ
without a failure.

## Consequences

- A test run gives one result for each suite. The failure text names each case.
- A spec change needs a new pin before the suites see it.
- CI gets the pinned commit with `test_skellyspecs.py fetch`. On a developer system with no checkout of
  `skellyspecs`, the tests are skipped.
