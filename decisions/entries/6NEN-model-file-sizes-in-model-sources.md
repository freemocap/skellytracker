# 6NEN — The sizes of the package model files are in `model_sources.yaml`

**Status:** absorbed into [`core/detectors/sources.py`](../../skellytracker/core/detectors/sources.py), 2026-12-23 (user; PR: pending).

## Decision

1. `files` of the source `prod` in `core/model_zoo/model_sources.yaml` gives the size in bytes of each
   ONNX file of the package sidecars at the pinned commit. The download plan reads it. A path is
   relative to `core/model_zoo/`.
2. `files` holds no hash and no address. The sidecar holds the hash. The address comes from the
   repository, the commit `revision` and the path.
3. `ep_catalog.yaml` holds no model files. Its block `models` is removed.
4. A source of the user has no `files`. The refresh of a repository gives its sizes.

Item 9 of [ADR-T0C1](T0C1-model-sources-and-user-sources.md), the pinned commit of `prod`, stays.

## Reason

- The EP catalog is about execution providers. A change of a model file changed the revision of the EP
  catalog and made `ep_lock.yaml` out of date.
- The old rows repeated the hash of the sidecar and the commit of `model_sources.yaml`. A person had to
  change each of them together.

## Consequences

- `tools/ep_catalog.py --check` no longer checks model rows. A test compares the paths of `files` with
  the package sidecars and checks that each size is a positive whole number.

## Evidence

Code facts: `_place()` in `core/detectors/model_download.py` was the only reader of the block `models`.
The tests `test_the_pin_of_prod_names_the_onnx_files_of_the_package_sidecars` and
`test_the_plan_gives_no_address_for_a_folder_and_the_pinned_commit_of_prod_for_the_package` of
`skellytracker/tests/detectors/test_sources.py`.

## Alternatives rejected

- **The rows stay in `ep_catalog.yaml`.** The facts stay in two or three places.
- **No sizes.** The download prompt of an application could not show the size of a built-in pipeline.
