# S4T7 — A minimal installer that downloads at run time; offline installers with packs and model files

**Status:** absorbed into [`skellytracker/AGENTS.md#onnx-runtime`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#onnx-runtime), [`core/detectors/sources.py`](../../skellytracker/core/detectors/sources.py), 2026-12-08 (user; the absorb pass at 90% of the read path; PR: pending).

This entry replaces item 10 (the installer flows) of
[ADR-1N9Y](1N9Y-ep-store-install-and-certification-consolidation.md). Each other part of that
entry stays, also item 9: the user accepts each download.

## Decision

1. **Minimal installer.** It is the CPU build of the application. It holds ONNX Runtime and
   MediaPipe. It holds no EP pack and no model file. No installer has an EP page. The application
   downloads each EP pack and each model file at run time. This is the primary way for a user.
2. **MediaPipe.** MediaPipe is always in the frozen application. It is never a download.
3. **Offline installer.** It is the same frozen application with two read-only folders: `eps/`
   with unpacked packs, and `models/` with model files. It needs no network. The build freezes
   the application one time for each OS. For now, an offline installer has no automatic update. A
   change of installer kind is an uninstall and a new install.
4. **Kinds.** The file name of an offline installer ends in `-offline`. Each OS has the minimal
   installer and `-offline` (no pack). Windows and Linux have `-nvidia-offline`, with the packs
   `cuda` and `trt-rtx` and the component `gpu-jpeg-cu13`. Linux has `-amd-offline`
   ([ADR-X08T](X08T-amd-eps-rocm-wheels-and-field-test-offer.md)). No installer is split for its
   size. A file that is too large for a release asset goes to the other download host of the
   project.
5. **Model files of an offline installer.** `models/` holds the ONNX files that the built-in
   pipelines use with their default sizes, as fp16 and fp32, and the task files of MediaPipe that
   the built-in pipelines use.
6. **Second place.** An application gives the two folders to skellytracker with one call at its
   start. The EP registration and the pack state look in `eps/` first, then in the EP store.
   `remove` and `gc` never change `eps/`. `PackStatus` gives the place of a pack. The model
   manager of MediaPipe and the download folder of the generic detectors look in `models/` first.
   They download only a file that is in neither place.
7. **Model sources.** The package data file `core/model_zoo/model_sources.yaml` gives the Hugging
   Face repository, a revision and the path of each ONNX file, and the address and the sha256 of
   each task file of MediaPipe. The sidecar keeps the sha256 of each ONNX file. Each download
   checks the sha256 of its file.
8. **Prompt.** skellytracker never starts a download by itself. At its first start, the
   application shows one prompt. It lists the EP and the model files of the default setup: the
   name, the size, the source host and the licence of each item. The user can select each item.
   A declined prompt does not come back by itself. The application stores the decline. The prompt
   comes back when the GPU or the release changes. After an EP install, the quick check runs
   ([ADR-21BK](21BK-quick-check-local-pass-and-hand-in.md)).
9. **Build command.** skellytracker gives one command that fills a folder with the packs and the
   model files of one installer kind. The build of the application runs it.

## Reason

- The user wants one setup for a development system, an install with a network and an install
  from a USB key with no network, and a small first download for the common case.
- With one frozen application, each installer differs only in its two folders.
- A release asset on GitHub must be under 2 GiB [@githubReleaseAssetLimit]. The user has an other
  host for a larger file.

## Consequences

- The application of today can install only an EP of the Windows ML catalog. freemocap ADR-BMA1
  item 1 gives the wheel packs no install control. freemocap needs its own entries for the
  install route, the prompt and the installer kinds.
- The model manager of MediaPipe gets a hash check.

## Evidence

- `get_model_path()` of
  `skellytracker/core/detectors/keypoint_detectors/mediapipe/mediapipe_model_manager.py` downloads
  a task file at its first use and compares no hash.
- The package sidecars of `skellytracker/core/model_zoo/detectors/` give a `filename` and a
  `sha256` for each ONNX file, and no address.

## Alternatives rejected

- **Each EP in the frozen application, one build for each kind.** The download at run time then
  has no place, and each kind needs its own freeze.
- **Each ONNX file of each sidecar in an offline installer.** The Windows installer is then too
  large for its format.
- **An address in each package sidecar.** The package sidecars are byte copies of the reference
  examples of the spec, so a new place of the files would be a spec change.

## Open work

The stage [2.6](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/specs/sidecar-implementation-plan.md#26-ep-install-from-one-source-and-the-offline-installers)
of the implementation plan.
