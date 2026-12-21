# skellytracker

The tracking backend for freemocap. Collects different pose estimation tools behind a consistent API built around a **Tracker → Session → Detector** pipeline. Supports inference on images, webcams, and videos.

## Installation

skellytracker needs Python 3.13.18. It supports Windows on x86_64, Linux on x86_64 and macOS on
Apple Silicon (arm64). macOS on Intel (x86_64) is not supported.

The base package includes ONNX Runtime 1.30 for the CPU and the OpenCV trackers (ArUco, ChArUco):

```bash
pip install skellytracker

# Or with uv
uv add skellytracker
```

Add an extra to enable more trackers:

| Extra | What it adds |
|---|---|
| `mediapipe` | The MediaPipe trackers (pose, hands, face) |

```bash
pip install "skellytracker[mediapipe]"
uv add "skellytracker[mediapipe]"
```

The ONNX trackers run on the CPU. On macOS, they can also run on CoreML. A plain install gives the
CPU core of ONNX Runtime. A GPU EP for an NVIDIA GPU is a plugin EP pack:
`skellytracker-eps install` puts it in the EP store of the user. On Windows, the DirectML EP is a
part of ONNX Runtime. It is in a field test and needs an opt-in. The AMD GPU EPs (`migraphx` and
`amdgpu`) are in a field test too. The [GPU setup guide](GPU_SETUP_GUIDE.md) gives the procedure.

## Pipelines and the `Tracker`

There are two ways to track, and both stay available:

- **Pipelines** (`skellytracker.core.pipelines`) run on the CPU, on CoreML or on a GPU EP pack. A pipeline file
  names its models, and each model has a sidecar file that describes its input and output.
- **`Tracker`** (`skellytracker.core`) is the older API. Its `cuda` choice runs on the `cuda` pack.

```python
import cv2
from skellytracker.core.pipelines import Frame, load_pipeline, start_pipeline

config = load_pipeline("mediapipe-holistic-tasks@skellytracker")
with start_pipeline(config, camera_ids=["cam0"], running_mode="image") as run:
    result = run.process(Frame(cv2.imread("image.jpg"), frame_index=0))
print(result["holistic"].xy.shape)
```

`skellytracker --pipeline <key>` runs a pipeline on a webcam. The pipelines with ONNX models need a download first:
`plan_pipeline_download(key)` shows the files and their size, and `download_models(plan)` gets them.

## Quick start

### RTMPose redetection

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
2. Install with dev dependencies: `uv sync --all-extras`
3. If you've added a tracker, add tests under `skellytracker/tests/`.
4. Ensure the test suite passes: `pytest skellytracker/tests/` (or `pytest -m 'not video'` to skip slow video tests).
5. Lint: `ruff check skellytracker/`
6. Open a pull request.

---

# GPU setup

For help configuring your GPU for ONNX-based trackers (RTMPose, YOLOX), see the [GPU_SETUP_GUIDE](GPU_SETUP_GUIDE.md).
