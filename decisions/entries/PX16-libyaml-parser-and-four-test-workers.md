# PX16 — The libyaml parser and four test workers

**Status:** absorbed into [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), [`skellytracker/AGENTS.md#tests`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#tests), [`tools/run_checks.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/tools/run_checks.py), 2026-12-14 (user; PR: pending).

## Decision

1. The spec loader and the scans of the two catalogs parse YAML with `SAFE_LOADER` of
   `core/model_spec/resolution.py`: `yaml.CSafeLoader`, the libyaml parser of the PyYAML wheel,
   else `yaml.SafeLoader`. The loader that refuses a duplicate key is a subclass of it. The other
   YAML loads of the package run one time for each process, and they do not change.
2. The fast tests run in four test workers of `pytest-xdist` (`-n 4`), in CI and in check 6 of
   `tools/run_checks.py`. The dev group pins `pytest-xdist`.
3. `test_mediapipe_detectors.py` runs in its own process, with no workers, in CI and in
   `tools/run_checks.py`. It is the canary of the MediaPipe hang
   ([ADR-R3F1](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/entries/R3F1-mediapipe-check-time-limit.md)).
4. A MediaPipe model download writes a temporary file with the process id in its name, so that two
   workers do not write one file.

## Reason

The fast tests took 5 to 9 minutes in CI. A profile of `tests/pipelines/test_executor.py` gave
about 80 % of its time in the Python YAML parser: each pipeline load scans and parses each sidecar
again. The CI runner has 4 cores, and pytest used one.

## Consequences

- A pipeline load and a detector load are faster in each application.
- A test must keep its folders and its variables in `tmp_path` and `monkeypatch`. The workers start
  after `pytest_sessionstart` of the main process (`trylast` in `xdist/dsession.py`), so the downloads
  of `tests/conftest.py` happen one time.
- The full tests (`tests-full.yml`) do not change.

## Evidence

One run of each, on the development system (Windows 11, 28 cores), Python 3.13.18, pytest 9.2.0,
pytest-xdist 3.9.0, PyYAML 6.0.3 with libyaml 0.2.5:

| Run | Time |
|---|---|
| `pytest -m "not video"`, one process | 424 s |
| The same, `-n 4` | 163 s |
| The same, `-n 4`, with the libyaml parser | 112 s |
| `tests/pipelines` and `test_generic_detectors.py`, Python parser | 185 s |
| The same, libyaml parser | 99 s |

The parser runs used [`cyaml_swap.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/px16_test_speed/cyaml_swap.py). The time in CI
is not measured: the runner has fewer and slower cores.
