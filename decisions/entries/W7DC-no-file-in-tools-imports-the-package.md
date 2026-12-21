# W7DC — No file in `tools/` imports the package

**Status:** absorbed into [`AGENTS.md#1-purpose`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#1-purpose), [`AGENTS.md#3-install-and-test`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#3-install-and-test), [`AGENTS.md#5-decision-log`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#5-decision-log), 2026-12-09 (user; skellycam ADR-JT9R items 4 and 5; PR: pending).

## Decision

1. **The rule.** No file in `tools/` or in `tools/tests/` imports `skellytracker`, also in a
   function body. A tool or a test that imports the package is in the package, under
   `skellytracker/tests/`. This is the kit rule "no file in `tools/` imports the product". The kit
   test `tools/tests/test_tools_import_no_product.py` checks it after the next `pull` of the kit.
2. **This changes [ADR-2DJ8](2DJ8-spec-tools-with-no-package-import.md).** Its rule "the parts
   that need the package stay here" stays. The place of those parts changes from `tools/` to the
   package. Its other rules stay as
   [`AGENTS.md`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#1-purpose) states them.
3. **The stages.** Each stage is one commit group:
   1. The 9 tests that check the package against the specs go to `skellytracker/tests/spec/`:
      `test_package_examples.py`, `test_package_sidecar_trace.py`, `test_package_traceability.py`,
      `test_package_vectors.py`, `test_package_verified_against.py`, `test_sidecar_normalize.py`,
      `test_landmark_schemas.py`, `test_pipeline_node_catalog.py` and
      `test_pipeline_package_schema.py`.
   2. `tools/onnx_stack.py` and its test go to `skellytracker/tests/repo_tools/`.
   3. `tools/certify_platform.py`, `tools/certify_eps.py`, `tools/certify_hardware.py` and their
      tests go to `skellytracker/tests/certify_suite/`.
   4. `tools/intake_gate.py`, `tools/sidecar_trace_package.py` and `tools/tests/test_intake_gate.py`
      go to `skellytracker/tests/repo_tools/`. This stage waits for `skellyspecs`: its exporter
      guide and its tools name the old paths, and the pin moves in the same commit group.
   5. The `pull` of the kit, after stage 4.
4. **No wrapper.** A moved tool leaves no file in `tools/`. A wrapper that starts the moved tool
   passes the kit test and breaks the rule.
5. **The commands.** `uv run pytest tools/tests` no longer runs the moved tests.
   `uv run pytest skellytracker/tests/spec` runs the tests of stage 1. `tools/run_checks.py` runs
   them in its step for the package tests.
6. **A moved file can import a module of `tools/`.** The root `conftest.py` puts `tools/` and the
   spec tools of `../skellyspecs` on the path, for example for `skellyspecs_pin` and
   `test_examples`. The rule has one direction only.

## Reason

- The user decided that the rule is a normal kit rule that each repository takes, and that the
  session of skellytracker makes the change (skellycam ADR-JT9R items 4 and 5).
- The kit test has no list of exempt files and no value in `kit.toml`. With a file in `tools/` that
  imports the package, each `pull` of the kit fails the doc tests.

## Consequences

- The moved files are in each wheel and each sdist, because flit packs each file of the package
  folder. `skellytracker/tests/` is in the wheel today.
- The tests of stage 1 need the sibling checkout `../skellyspecs`. They do not run from an installed
  wheel.
- Two scripts of decided entries import a certify tool by its name in `tools/`
  (`decisions/scripts/xse7_windows_ml_rehearsal.py` and
  `decisions/scripts/zgf5_session_measurements/dml_measure.py`). After stage 3 they do not run as
  they are. A script of a decided entry does not change.
- A plain-text old path in a decided entry stays, and means the same file at its new path.

## Alternatives rejected

- An exemption in the kit for skellytracker. The user refused it: the rule applies to each
  repository.
- The certify tools under `skellytracker/core/`. `tools/certify_platform.py` reads a package
  version by a computed name, and the freeze rule of the package forbids that in `core/`.

## Open work

See [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md).
