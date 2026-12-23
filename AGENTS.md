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
- **Execution providers (`core/sessions/`):** ONNX Runtime supports `cuda` (auto-preloads pip `nvidia-*` DLLs on Windows), `trt`, `directml`, and `cpu` (with CoreML EP on Apple Silicon). The `onnx-*` extras in `pyproject.toml` are mutually exclusive—install only one, and verify actual runtime provider loading rather than assuming GPU availability from installed extras.
- **Parametric fitting (`core/parametric/`):** `ParametricFitter`s (registry-built from `ParametricFitterConfig`; `GnmHeadFitter` behind the optional `gnm` extra) fit models such as GNM Head to keypoint sequences plus calibrated cameras and optional upstream-triangulated 3D points—never images, and separate from `Tracker`. *Model correspondences* (`ModelCorrespondence`, keypoint → 3-vertex surface weights for one model version) are distinct from anatomical mappings. Read [PARAMETRIC_FITTING.md](PARAMETRIC_FITTING.md) before changing fitting stages, losses, or correspondences; regenerate correspondences with `tools/gnm_correspondence/`.
- **Composition:** Read [TRACKER_COMPOSITION.md](TRACKER_COMPOSITION.md) before changing combined RTMW/MediaPipe presets, crop rules, output schemas, or mapping selection.

## Key invariants

- **Mappings (`core/io/tracker_mapping.py`, `*_mapping.yaml`):** The one seam from keypoints to landmarks (passthrough string, mean list, weighted dict, `anatomical_offset`, or `passthrough_keypoints_as_landmarks: true`). Keep **measured vs. constructed** strictly separated via `directly_measured_landmark_names`—downstream scale fitting uses only directly measured landmarks, never `anatomical_offset`. Pass-through mappings require `known_tracker_keypoints` up front.
- **Board geometry:** `CharucoBoardDefinition` is the single source of truth for cv2 board, point names, normalized positions (`1.0` = one square), grid/marker connections, and `corner_positions_board_frame`. Never duplicate these.

## Commands & references

```bash
pytest skellytracker/tests                # full suite
pytest -m 'not video'                     # skip slow video tests
pytest -m gnm                             # parametric GNM fitting (needs the gnm extra, Python 3.12)
ruff check skellytracker/
python -m skellytracker --list            # webcam demos
```

See [README.md](README.md), [SIDECAR_CONTRACT.md](SIDECAR_CONTRACT.md), and [CITATIONS.md](CITATIONS.md).
