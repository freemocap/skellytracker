# SkellyTracker — Agent Guidance

Follow the containing workspace's `AGENTS.md` for Git policy, code comments policy, and continuity/skills.

## Ownership

SkellyTracker owns standalone 2D detection, detector recipes, crop rules, keypoint schemas/connections, output assembly, preset-specific mapping selection, and mapping evaluation. It must remain independently usable and **never** import `freemocap`, `skellycam`, or `skellyforge` (including in tests). Cross-repository contract tests belong in Core.

- **Vocabulary:** Detector outputs are *keypoints*. *Mappings* relate keypoints to named anatomical landmarks; anatomical landmark definitions and 3D reconstruction belong to SkellyForge. Tracker's `Observation` container is distinct from mapped anatomical observations.
- **Hot-path performance & ownership:** Prepare numeric indices once and operate on dense arrays. Preserve observation ownership—reusing scratch memory must never mutate previously returned results.

## Architecture (`skellytracker/core/`)

`beartype` runtime type-checking is enabled package-wide via `beartype_this_package()`.

- **Pipeline:** `Tracker` (`core/tracker/tracker.py`, stateless between calls; `process_image` / `process_batch`) → `DetectionStage` (`core/tracker/detection_stage.py`, optional `ObjectDetector` crop + `KeypointDetector`s + child stages) → `ObjectDetector` / `KeypointDetector` (`core/detectors/`, registry-built from Pydantic configs) + shared backend `Session` (`core/sessions/`: `OnnxSession`, `MediaPipeSession`, `CpuSession`).
- **Data primitives (`core/data_primitives/`):** `Keypoints` (`.xyz (N, 3)`, `.names`, `.visibility`), `BoundingBox`, `Observation` (stable downstream contract via `observation.stages["name"].keypoints`), `TrackerState` (all cross-frame temporal state lives here, never on `Tracker`), `DataStore`.
- **Detectors:** MediaPipe (pose/hands/face), RTMPose (ONNX body/face/hand/wholebody), YOLOX (person bbox), Aruco, Charuco, Precomputed. Schemas/connections load via `core/detectors/keypoint_detectors/_schema_loader.py`.
- **Execution providers (`core/sessions/`):** the `Tracker` runs on `cuda`, `directml`, `coreml` or `cpu`. `cuda` uses the `cuda` EP pack (see below). Check a provider with `provider_loads()`: ONNX Runtime also lists providers that cannot load on this PC.
- **Composition:** Read [TRACKER_COMPOSITION.md](TRACKER_COMPOSITION.md) before changing combined RTMW/MediaPipe presets, crop rules, output schemas, or mapping selection.

## Pipelines and EP packs (`core/pipelines/`, `core/eps/`)

Pipelines are the second way to track, beside the `Tracker`. A pipeline YAML names its nodes and models; each model has a sidecar YAML (`core/model_zoo/`) that states its input, decoding and point names. The decision log ([decisions/README.md](decisions/README.md)) gives the reason for each `ADR-XXXX` in the code.

- **Both ways stay.** Keep the `Tracker` working when you change a pipeline. `core/io/pipeline_observations.py` gives a pipeline result in the point names of a `Tracker` preset, so mappings serve the two.
- **GPU support is a download, not a dependency.** `skellytracker-eps install` puts an EP pack in a store of the user. Keep GPU packages in the `ep-*` dependency groups of `pyproject.toml`, which a plain `uv sync` does not install.
- **EP versions:** load the skill [change-ep-versions](.agents/skills/change-ep-versions/SKILL.md) before you change ONNX Runtime, an EP wheel or `ep_lock.yaml`. All platforms move together: CI checks it, and `uvx pre-commit install` (once in each clone) adds the same check before a commit.
- **Import cost:** `import skellytracker.core.eps` loads no `onnxruntime`. Import it in the function that uses it (`tests/test_import_rules.py`).

## Key invariants

- **Mappings (`core/io/tracker_mapping.py`, `*_mapping.yaml`):** The one seam from keypoints to landmarks (passthrough string, mean list, weighted dict, `anatomical_offset`, or `passthrough_keypoints_as_landmarks: true`). Keep **measured vs. constructed** strictly separated via `directly_measured_landmark_names`—downstream scale fitting uses only directly measured landmarks, never `anatomical_offset`. Pass-through mappings require `known_tracker_keypoints` up front.
- **Board geometry:** `CharucoBoardDefinition` is the single source of truth for cv2 board, point names, normalized positions (`1.0` = one square), grid/marker connections, and `corner_positions_board_frame`. Never duplicate these.

## Commands & references

```bash
pytest skellytracker/tests                # full suite
pytest -m 'not video'                     # skip slow video tests
ruff check skellytracker/
python -m skellytracker --list            # webcam demos
```

See [README.md](README.md), [SIDECAR_CONTRACT.md](SIDECAR_CONTRACT.md), and [CITATIONS.md](CITATIONS.md).
