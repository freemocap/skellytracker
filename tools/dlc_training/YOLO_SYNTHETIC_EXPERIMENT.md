# Benchy YOLO and synthetic-image experiment

The experiment compares YOLO26n Pose with the retained DLC ResNet50 checkpoint,
then tests synthetic augmentation with the same YOLO recipe. The official YOLO
trainer handles the custom 50-keypoint head [@ultralyticsPose2026]. No model has
been integrated into the application runtime by this experiment.

## Storage and ownership

All data and process logs live outside source worktrees:

`C:/Users/jonma/freemocap_data/training_projects/benchy/project-v1/working/yolo-synthetic-v001`

Tracker owns training, label-format conversion, model inference, and reporting.
Forge's `tools/stl_training` owns Blender geometry, calibrated projections,
visibility, distortion, and rigid fitting. Neither imports the other repository.
The existing experiment dashboard reads saved JSON and media; it does not use
browser storage. Product review/training UI work remains separate.

## Comparison contract

- Real dataset: 157 training images, 12 development images, 50 stable keypoint
  identities; the same prepared image bytes and coordinate labels used by DLC.
- Missing labels remain excluded from coordinate supervision. YOLO visibility
  targets are 2 for supported labels and 0 for unsupported labels. Its confidence
  semantics are not calibrated equivalently to DLC confidence.
- YOLO requires boxes: use all projected feature bounds plus 10%, clipped to the
  image. These are approximate object boxes, not independently measured masks.
- No mirrored augmentation: this object's keypoint schema has no mirror mapping.
- Fixed development metric: 227 supported native-image keypoints, with confidence
  filtering at 0.6 reported alongside retained counts. These are automatic
  geometry references, not independent empirical ground truth.
- Fixed challenge: the same 484 images (121 frames per camera), outside training.
- Timing: 36 warmed single-image API calls on the same predecoded 640×480 BGR
  images, GPU synchronized, preprocessing and postprocessing included, model
  loading, disk decoding, and drawing excluded. Run sequentially without training.
- DLC retains its cumulative bootstrap training. It is not a matched epoch-zero
  architecture trial. YOLO real-only versus mixed uses the same pretrained
  weights, seed, hyperparameters, validation set and wall-clock cap. The number
  of epochs, examples presented and optimizer updates can differ.
- YOLO policy: at most 600 epochs or 1,800 seconds, evaluation every 10 epochs,
  no plateau stop before epoch 200, then 100 epochs without 0.05-pixel improvement.
  A time cap takes precedence and does not establish convergence. Missing
  detections receive an image-diagonal penalty for checkpoint selection; raw
  error and missing counts remain separately reported.
- `best-pixel.pt` is selected by that policy. The official trainer's mAP-selected
  `best.pt` is a separate checkpoint and must not silently replace it.

## Synthetic dataset

Forge renders 48 frames from four calibrated cameras (192 images) using Blender
5.2.2 Cycles, CPU, four threads, 16 samples. The centered mesh dimensions and
camera transforms come from the registered assets; world metres in Blender are
converted explicitly to millimetres in camera-pose labels. Blender/OpenCV camera
projection agrees within 0.00025 native pixels in the scene test.

Trajectory anchors use training frames only. Rendered material roughness and
exposure vary. RGBA renders are distorted using the saved camera parameters and
composited onto recorded training backgrounds 180, 300 and 420. The original boat
envelope plus 12 pixels is inpainted in those backgrounds. Final images receive
the same 640×480 preparation geometry as the real dataset. Ray-tested surface
visibility determines supervised keypoints.

This is a rendered object on photographic backgrounds, not a fully reconstructed
room. Human occlusion, motion blur, and calibrated room illumination are not
modeled. Source camera calibration and automatic trajectory estimates determine
the simulation setup; exact synthetic labels do not prove accuracy on real data.

The first batch contains 3,277 visible labels. It covers 43 feature identities;
the real data covers 47. It adds no supervision for the three still-unseen
identities. Synthetic examples are training-only, and real validation bytes are
unchanged in the mixed dataset (349 training images total).

## Reproduction

Use the isolated environment; do not modify application or DLC environments.
The original commands refuse to overwrite run/dataset directories. Choose new
versioned output paths for reruns.

```powershell
$project = 'C:/Users/jonma/freemocap_data/training_projects/benchy/project-v1'
$experiment = "$project/working/yolo-synthetic-v001"
$python = 'C:/Users/jonma/freemocap_data/training_environments/benchy-yolo/Scripts/python.exe'
$tracker = 'C:/Users/jonma/code-stuff/github/freemocap/project/repos/skellytracker/tools/dlc_training'
$forge = 'C:/Users/jonma/code-stuff/github/freemocap/project/repos/skellyforge/tools/stl_training'

& $python -B "$tracker/prepare_yolo_dataset.py" --inputs "$project/working/bootstrap-v001/round-03/merged-inputs" --output "$experiment/real-dataset"
& $python -B "$tracker/train_yolo_experiment.py" --dataset "$experiment/real-dataset" --output "$experiment/real-run02" --weights "$experiment/yolo26n-pose.pt"

& 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe' --background --python "$forge/render_benchy_scene.py" -- --root $project --output "$experiment/blender-sequence" --frames 48 --render-count 48
& $python -B "$forge/validate_benchy_renders.py" --root $project --renders "$experiment/blender-sequence"
& $python -B "$forge/composite_benchy_renders.py" --root $project --renders "$experiment/blender-sequence" --output "$experiment/synthetic-dataset"

& $python -B "$tracker/evaluate_yolo_comparison.py" --root $project --checkpoint "$experiment/real-run02/best-pixel.pt" --output "$experiment/real-evaluation" --method yolo
& $python -B "$tracker/prepare_yolo_mixture.py" --real "$experiment/real-dataset" --synthetic "$experiment/synthetic-dataset" --output "$experiment/mixed-dataset"
& $python -B "$tracker/train_yolo_experiment.py" --dataset "$experiment/mixed-dataset" --output "$experiment/mixed-run01" --weights "$experiment/yolo26n-pose.pt"
& $python -B "$tracker/evaluate_yolo_comparison.py" --root $project --checkpoint "$experiment/mixed-run01/best-pixel.pt" --output "$experiment/mixed-evaluation" --method yolo
& $python -B "$tracker/report_yolo_comparison.py" --experiment $experiment
```

Run Forge's `compare_keypoint_geometry.py` in the existing geometry-capable
`benchy-dlc` environment, with `--root`, `--predictions` (the model's saved NPZ),
and `--output`. It reuses the existing PnP RANSAC/LM and silhouette scoring.
DLC timing uses `evaluate_yolo_comparison.py --method dlc --pose-config ...`
in that DLC environment, with the retained epoch-720 checkpoint.

The dashboard command is `bootstrap_dashboard.py --project $project
--experiment "$project/working/bootstrap-v001" --port 54517`. Its PID is saved
in `dashboard-server.json`; verify process identity before restarting it.

## Validation and limitations

YOLO provides a learned object box together with keypoints and an official export
workflow including ONNX and TensorRT [@ultralyticsExport2026]. These experiments
use PyTorch; no exported-runtime timing or application-sidecar integration is
claimed. DLC here uses its existing single-object image runner and has the
accumulated bootstrap history. Model size, training history and API overhead all
matter when interpreting the practical comparison.

The custom YOLO dataset currently leaves OKS sigmas at their official default:
uniform `1 / keypoint_count` for a non-COCO schema [@ultralyticsPoseDataset2026].
For a small object with 50 features, investigating that setting and object crops
is a possible follow-up, not an established explanation or a measured fix. The
checkpoint-selection metric remains native-pixel error, independent of OKS/mAP.

Conversion tests exercise missing points, non-square image round trips and the
current trainer's named-loss API. Every real image is hash-compared. Synthetic
camera poses are checked for rigidity and projected independently; prepared
distorted labels agreed within 0.00001 pixels. The geometry adapter reproduces
the saved DLC rigid-fit numbers exactly. Browser checks verify chart rendering
and actual video playback, not just HTTP availability.

`real-run01` is a preserved failed startup: the progress callback originally
expected tensor losses; Ultralytics 8.4.202 supplies a dictionary. The adapter
was corrected and tested before `real-run02`. Do not report that failed attempt
as a trained candidate. Read each run's `progress.json` for actual stopping
reason and `comparison.json` for measured results.
