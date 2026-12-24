---
name: change-ep-versions
description: Change a version of ONNX Runtime or of an EP wheel in skellytracker. Use before you edit an `ep-` dependency group, an index or `override-dependencies` in `pyproject.toml`, and when `tools/ep_catalog.py --check` fails.
---

# Change a version of ONNX Runtime or of an EP wheel

`pyproject.toml` is the one place for each version
([ADR-J6N5](../../../decisions/entries/J6N5-ep-wheel-versions-in-pyproject.md)). `uv.lock` and
`skellytracker/core/eps/ep_lock.yaml` are generated from it. `ep_catalog.yaml` is written by hand and holds no version.

All platforms move together, and `--check` fails when they do not:

- ONNX Runtime has the same `X.Y.Z` release on Windows, Linux and macOS. When one of them has no such release, do not move.
- An EP wheel has the same version on each OS that has it.
- The `ort` claim of a `ready` pack holds the ONNX Runtime version. A `field-test` pack can be behind.

1. Edit the pin in `pyproject.toml`.
   - EP wheel: its `name==version` entry in the `ep-` group. The first entry of a group is the plugin wheel, and the
     order of the group is the install order. A package in two groups has the same version in both.
   - ONNX Runtime: `onnxruntime`, `onnxruntime-windowsml` and `windowsml[with-ort]` in `dependencies`, and
     `onnxruntime` in `override-dependencies`. Each has the same ONNX Runtime release.
   - A wheel that is not on PyPI also needs a `[[tool.uv.index]]` with `explicit = true` and a row in `[tool.uv.sources]`.
2. A new group needs a pack row in `ep_catalog.yaml` with `group: <name>`. For a new version of a pack, set the `ort`
   claim of its row: the ONNX Runtime versions that the vendor tested, or `verified_by_us`.
3. Run `uv lock`, then `uv run python tools/ep_catalog.py --refresh`. The second command uses the network.
4. Run `uv run --locked python tools/ep_catalog.py --check` and `uv run --locked pytest tools/tests/test_ep_catalog.py`. Both pass.
5. Install the pack with `uv run skellytracker-eps install <key>`: the store shows a pack of an older version as not
   installed. Run a pipeline on it, for example
   `uv run skellytracker --pipeline yolox-rtmw-wholebody@skellytracker --ep <key>`.
6. Commit `pyproject.toml`, `uv.lock`, `ep_lock.yaml` and a changed `ep_catalog.yaml` together. In the PR, name each
   OS and GPU that did not run the pack.
7. FreeMoCap locks the same ONNX Runtime: run `uv lock` there after this change, and commit its `uv.lock`.
