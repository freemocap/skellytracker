# skellytracker

The tracking backend for freemocap. Collects different pose estimation tools behind a consistent API built around a **Tracker → Session → Detector** pipeline. Supports inference on images, webcams, and videos.

## Installation

The base package includes OpenCV-based trackers (Aruco, Charuco) with no extras needed:

```bash
pip install skellytracker

# Or with uv
uv add skellytracker
```

Add extras to enable additional tracker backends. Pick the bundle that matches your hardware:

| Extra | Hardware | What's included |
|---|---|---|
| `recommended-cpu` | Windows/Linux CPU or Apple Silicon | MediaPipe + RTMPose + YOLOX on CPU; enables CoreML EP on macOS |
| `recommended-cuda` | NVIDIA GPU (Linux / Windows) | MediaPipe + RTMPose + YOLOX with TensorRT (best performance) |
| `all-cpu` | Same as `recommended-cpu` | — |
| `all-cuda` | NVIDIA GPU, CUDA 12 only | MediaPipe + RTMPose + YOLOX via CUDA EP (no TensorRT) |
| `all-trt` | NVIDIA GPU, CUDA 12 + TensorRT | Same as `recommended-cuda` |
| `all-directml` | Any GPU on Windows | MediaPipe + RTMPose + YOLOX via DirectML |

The execution providers in this table apply to ONNX models such as RTMPose and
YOLOX. The current MediaPipe Tasks integration explicitly uses CPU, including
when installed with a GPU bundle. Its session reports CPU; requesting native
MediaPipe GPU execution with `disable_gpu=False` raises an unsupported-execution
error rather than silently using CPU.

TensorRT sessions prepare a batch profile from one image through the configured
`batch_size` during startup. When a person leaves some camera views, inference
can process the remaining crops without compiling another engine. Empty crops
are skipped. The initial engine build can take several minutes; subsequent
sessions reuse engines cached separately for each configured batch maximum.
Explicit profiles prevent the engine rebuilds that otherwise occur when inputs
leave the cached shape range. [@ortTensorRTProfiles]

```bash
# CPU / Mac
pip install "skellytracker[recommended-cpu]"
uv add "skellytracker[recommended-cpu]"

# NVIDIA GPU
pip install "skellytracker[recommended-cuda]"
uv add "skellytracker[recommended-cuda]"

# Windows with non-NVIDIA GPU
pip install "skellytracker[all-directml]"
uv add "skellytracker[all-directml]"
```

You can also mix extras for more granular control:

```bash
# RTMPose + YOLOX only (no MediaPipe), CUDA backend
pip install "skellytracker[onnx,onnx-cuda]"
uv add "skellytracker[onnx,onnx-cuda]"

# MediaPipe only
pip install "skellytracker[mediapipe]"
uv add "skellytracker[mediapipe]"
```

Available granular extras: `mediapipe`, `onnx`, `onnx-cpu`, `onnx-cuda`, `onnx-trt`, `onnx-directml`, `gnm`.

The `gnm` extra (Python 3.12+) enables fitting Google's GNM Head parametric model to
face keypoints; it installs `google-gnm` from GitHub and pulls in TensorFlow and JAX.
See [PARAMETRIC_FITTING.md](PARAMETRIC_FITTING.md).

> **Note:** `onnx-*` backend extras are mutually exclusive — install exactly one.

## Quick start

### RTMPose on Intel macOS

For YOLOX and RTMPose on an Intel Mac, install the ONNX-only extras with
`pip install ".[onnx,onnx-cpu]"` from the checkout. The Intel macOS CPU
extra selects ONNX Runtime 1.23.2. MediaPipe Tasks wheels are unavailable
on Intel macOS, so the MediaPipe extra supplies no backend there. Select the
CPU provider explicitly:

```bash
python -m skellytracker.core.detectors.keypoint_detectors.rtmpose.run_demo --provider cpu --camera 0
```

The demo checks for a person every 100 processed frames and once immediately
after losing a tracked pose. If the search finds an empty view, the periodic
checks continue. Set `--redetect-frames` to another positive interval or use
`--no-detector` for full-frame pose inference.

### MediaPipe (pose, hands, face)

```python
import cv2
from skellytracker.core import Tracker, TrackerConfig, DetectionStageConfig, TrackerState
from skellytracker.core.detectors.keypoint_detectors.mediapipe import (
    MediaPipeSession, MediaPipeSessionConfig,
    MediapipePoseDetectorConfig,
    MediapipeHandDetectorConfig,
    MediapipeFaceDetectorConfig,
)

session = MediaPipeSession.create(MediaPipeSessionConfig())
config = TrackerConfig(stages=[
    DetectionStageConfig(name="body",  keypoint_detectors=[MediapipePoseDetectorConfig()]),
    DetectionStageConfig(name="hands", keypoint_detectors=[MediapipeHandDetectorConfig()]),
    DetectionStageConfig(name="face",  keypoint_detectors=[MediapipeFaceDetectorConfig()]),
])
tracker = Tracker.create(config, sessions={"mediapipe": session})
state = TrackerState()

image = cv2.imread("image.jpg")
observation, state = tracker.process_image(image, frame_number=0, state=state)

body_keypoints = observation.stages["body"].keypoints   # Keypoints with .xyz (N,3), .names, .visibility
tracker.close()
```

### RTMPose + YOLOX (ONNX-based)

```python
import cv2
from skellytracker.core import Tracker, TrackerConfig, DetectionStageConfig, TrackerState
from skellytracker.core.detectors.object_detectors.yolox import YoloxPersonDetectorConfig
from skellytracker.core.detectors.keypoint_detectors.rtmpose import RTMPoseDetectorConfig
from skellytracker.core.sessions.onnx_session import OnnxSession, OnnxSessionConfig
from skellytracker.core.detectors.object_detectors.yolox import YoloxPersonDetector
from skellytracker.core.detectors.keypoint_detectors.rtmpose import RTMPoseKeypointDetector

session = OnnxSession.create(OnnxSessionConfig(
    batch_size=1,
    models=[
        YoloxPersonDetector.model_spec("yolox-m"),
        RTMPoseKeypointDetector.model_spec("rtmw-x-l_256x192"),
    ],
))
config = TrackerConfig(stages=[
    DetectionStageConfig(
        name="body",
        object_detector=YoloxPersonDetectorConfig(),
        keypoint_detectors=[RTMPoseDetectorConfig()],
    )
])
tracker = Tracker.create(config, sessions={"onnx": session})
state = TrackerState()

image = cv2.imread("image.jpg")
observation, state = tracker.process_image(image, frame_number=0, state=state)

keypoints = observation.stages["body"].keypoints  # 133 whole-body keypoints
tracker.close()
```

### Webcam demo

`skellytracker` installs a console script, so once it's on your environment you can run demos with `uv run skellytracker` (or plain `skellytracker` / `python -m skellytracker` if you've activated the venv yourself).

```bash
# Default demo (MediaPipe holistic: pose + hands + face)
uv run skellytracker

# Pick a different tracker
uv run skellytracker --tracker rtmpose
uv run skellytracker --tracker aruco
uv run skellytracker --tracker charuco

# Use a non-default camera
uv run skellytracker --tracker mediapipe --camera 1

# List available trackers
uv run skellytracker --list
```

`--tracker` chooses among `mediapipe`, `rtmpose`, `aruco`, and `charuco`. Each demo opens a live OpenCV window; press `q` (or close the window) to quit.

For tracker-specific options beyond `--camera` (model choice, execution provider, which body parts to detect, board geometry, etc.), run that tracker's `run_demo` module directly with `--help`:

```bash
# MediaPipe: toggle pose/hands/face
uv run python -m skellytracker.core.detectors.keypoint_detectors.mediapipe.run_demo --no-hands --no-face

# RTMPose: choose model/provider, or skip the YOLOX person detector
uv run python -m skellytracker.core.detectors.keypoint_detectors.rtmpose.run_demo --model rtmw-x-l_384x288 --provider cpu
uv run python -m skellytracker.core.detectors.keypoint_detectors.rtmpose.run_demo --no-detector

# Aruco: choose which marker IDs to look for
uv run python -m skellytracker.core.detectors.keypoint_detectors.aruco.run_demo --ids 0 1 2 3

# Charuco: set board geometry
uv run python -m skellytracker.core.detectors.keypoint_detectors.charuco.run_demo --squares-x 7 --squares-y 5 --square-mm 58
```

## API overview

- **`Tracker`** — top-level orchestrator. Built from a `TrackerConfig` and a `sessions` dict via `Tracker.create()`. Call `process_image(image, frame_number, state)` per frame; it returns `(Observation, TrackerState)`. Call `close()` when done.
- **`Session`** — manages computational resources (model weights, device context) shared across detectors. One session per backend (e.g. one `MediaPipeSession`, one `OnnxSession`).
- **`DetectionStage`** — one stage in the pipeline, configured via `DetectionStageConfig`. Each stage has an optional object detector (to crop person bounding boxes) and one or more keypoint detectors.
- **`Observation`** — per-frame result. `observation.stages["name"].keypoints` returns a `Keypoints` object with `.xyz` `(N, 3)`, `.names`, and `.visibility` arrays.
- **`TrackerState`** — temporal state (bounding box history, smoothing buffers) passed into and returned from each `process_image` call.
- **`ParametricFitter`** — fits a parametric model (e.g. GNM Head) to a sequence of keypoints from calibrated cameras, optionally seeded by triangulated 3D points. Built with `build_parametric_fitter(GnmHeadFitterConfig())`; `fit_shape` solves a person's shape once, `fit_sequence` fits every frame. See `skellytracker/examples/fit_gnm_head.py`.

## Extending the API

Implement a new keypoint detector by subclassing `KeypointDetector` and registering it:

```python
from skellytracker.core.detectors import KeypointDetector, KEYPOINT_DETECTOR_REGISTRY

class MyDetector(KeypointDetector):
    ...

KEYPOINT_DETECTOR_REGISTRY["my_detector"] = MyDetector
```

## Contributing

Pull requests are welcome! We use [Github Flow](https://docs.github.com/en/get-started/quickstart/github-flow).

1. Fork the repo and create your branch from `main`.
2. Install with dev dependencies: `uv sync --extra recommended-cpu`
3. If you've added a tracker, add tests under `skellytracker/tests/`.
4. Ensure the test suite passes: `pytest skellytracker/tests/` (or `pytest -m 'not video'` to skip slow video tests).
5. Lint: `ruff check skellytracker/`
6. Open a pull request.

---

# GPU setup

For help configuring your GPU for ONNX-based trackers (RTMPose, YOLOX), see the [GPU_SETUP_GUIDE](GPU_SETUP_GUIDE.md).
