# Per-image rigid pose experiment

Tracker owns `direct_pose_model.py`, `train_direct_pose.py`, and
`infer_direct_pose.py`. Geometry fitting and rendered silhouette evaluation live
in Forge; the tools exchange files, never import another subrepository.

The model uses Torchvision ResNet18 ImageNet initialization and documented RGB
normalization [@torchvisionResnet18]. Its two rotation columns are orthonormalized
into a matrix, following the continuous rotation representation [@zhou2019Rotation].
This is six numbers for rotation plus three translation parameters, not nine
physical degrees of freedom. Saved poses map centered STL millimetres into OpenCV
camera coordinates (+X right, +Y down, +Z forward).

Each 224-pixel undistorted image crop has exact crop intrinsics. A pose head predicts
rotation, image-center offsets and positive depth relative to crop focal length
and object extent. The loss combines normalized surface displacement and projected
feature displacement. Geometry-derived labels are estimates, not ground truth.
The initial labels originated in shared fitting; subsequent refinement and this
training objective use one image independently. Multi-view models remain future
experiments, not a prohibited direction.

Training uses dense preloaded GPU arrays, batch16, AdamW encoder2e-5/head2e-4,
fixed batch-normalization statistics and brightness-only augmentation. Seed20261104,
maximum300epochs, evaluation every10, patience60epochs with .05native-pixel meaningful
improvement. Retain the lowest-error checkpoint. Development errors project all50
fixed geometry features and are not interchangeable with DLC visible-keypoint errors.

## Reproduce with existing isolated environment

Set PowerShell variables to existing paths; use new output version names for a new run:

```powershell
$trainingPython = 'C:/Users/jonma/freemocap_data/training_environments/benchy-dlc/Scripts/python.exe'
$trainingProject = 'C:/Users/jonma/freemocap_data/training_projects/benchy/project-v1'
$trackerTools = 'C:/Users/jonma/code-stuff/github/freemocap/project/repos/skellytracker/tools/dlc_training'
$forgeTools = 'C:/Users/jonma/code-stuff/github/freemocap/project/repos/skellyforge/tools/stl_training'
$experimentDirectory = "$trainingProject/working/pose-experiment-v001"
& $trainingPython -B "$trackerTools/train_direct_pose.py" --project $trainingProject --output "$experimentDirectory/direct-pose-run01"
& $trainingPython -B "$forgeTools/prepare_pose_comparison.py" --project $trainingProject --output "$experimentDirectory/comparison-inputs" --dlc "$trainingProject/working/bootstrap-v001/round-03-continuation/evaluation/predictions.npz"
& $trainingPython -B "$trackerTools/infer_direct_pose.py" --inputs "$experimentDirectory/comparison-inputs" --checkpoint "$experimentDirectory/direct-pose-run01/best-model.pt" --output "$experimentDirectory/direct-pose-evaluation"
& $trainingPython -B "$forgeTools/evaluate_pose_comparison.py" --project $trainingProject --inputs "$experimentDirectory/comparison-inputs" --predictions "$experimentDirectory/direct-pose-evaluation/predictions.npz" --output "$experimentDirectory/comparison-report-v002" --ffmpeg C:/ProgramData/chocolatey/bin/ffmpeg.exe
& $trainingPython -B "$trackerTools/report_pose_experiment.py" --project $trainingProject
```

Existing output directories intentionally fail rather than overwrite prior results.
Dataset creation: Forge `per_image_pose_dataset.py`, followed by Tracker
`publish_pose_dataset.py`; see their explicit required CLI arguments.

## Interpretation and next experiments

Compare both methods on identical frames, include missing-pose counts, and report
silhouette IoU on their common successful frames as well as each method's coverage.
A network returning a matrix is not evidence that its pose is correct. Single-image
silhouettes can be ambiguous. The yellow localization may select distractors.
DLC remains a baseline; good direct poses may later initialize independent image
refinement and produce additional DLC labels, with rejection based on external image
evidence. No automatic promotion or new bootstrapping round follows this experiment.
MegaPose is deferred because public pretrained weights were unavailable; no results
were fabricated or substituted. All data and reports remain outside worktrees.
