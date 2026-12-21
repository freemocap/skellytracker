# 6Z51 — The working branch `dom/sidecars-pipelines-jpegs`, the merge of upstream `development`, and the old tracker stays

**Status:** accepted, 2026-12-02 (user).

## Decision

1. **Working branch.** The working branch is `dom/sidecars-pipelines-jpegs`. Its old name was
   `dom/sidecar-implementation`. The old name in a decided entry, a proposal record or a script of
   a decided entry stays, and means this branch. The fork has the branch under the old name until
   the first push of the new name. The CI read before that one push reads the runs of the old name.
2. **Upstream `development`.** The branch takes upstream `development` with one merge commit that
   keeps the files of this branch (the merge strategy `ours`). The branch is not rebased. The
   features of the upstream branch `sfn26` come into this branch as a port on the code of this
   branch, not as a merge. The files of upstream `development` that this branch does not have stay
   out. The Evidence section gives the groups.
3. **The old tracker stays.** The old `Tracker`, its detectors, its configs and its session code
   stay beside the pipeline API for A/B tests. The legacy tracker benchmark of freemocap runs them.
   Stages 2.1, 2.3 and 2.4 of the implementation plan (the deletion stages) are on hold. No stage
   deletes this code until the user says so. The user decides if the 2.0.0 release ships with the
   old code. This entry holds the deletion of item 7 of NHM3 and of AMJ8. It supersedes no entry.
4. **One checkout.** freemocap installs skellytracker from this checkout, as an editable install.
   No second clone holds a pinned commit. Use one worktree.
5. **DLC tools.** The folders `tools/dlc_training/` and `tools/dlc_inference/` of upstream
   `development` go to the repository `DLC-Exporter`. This repository gets no copy.

## Reason

- The user asked for one branch that freemocap imports, and for a name that says what the branch
  holds.
- A rebase replays 345 commits through the squash of `sfn26` and changes each commit SHA. Tracked
  files cite 15 of these SHAs. The merge gives the same files and changes no commit.
- An A/B test needs the old run code in the same install as the pipeline API.

## Consequences

- A PR from this branch to `development` deletes each upstream file that this branch does not
  have. The upstream maintainers must agree before that PR.
- The tests of freemocap see each edit of this checkout, also an edit that is not complete.
- The PR stack of `dom/52-process` to `dom/54-dependencies` is below a merge commit. The form of
  the PRs to `development` is open work.
- freemocap marks its code of the legacy tracker benchmark with "Deleted at skellytracker stage
  2.4". That stage is on hold.

## Evidence

- The merge commit has the parents `02c9c536` and upstream `d683dda4`. `git diff 02c9c536` of the
  merge commit shows no change. Upstream `efa9e7c6` is the squash of `sfn26`: 313 files.
- A trial merge with the default strategy (`git merge-tree`, git 2.x) gave 92 conflicts.
- The legacy tracker benchmark of freemocap (`freemocap/core/tracking/legacy_tracker_run.py` at
  freemocap `ac01906f`) imports these names of this package: `Tracker`, `TrackerConfig` and
  `DetectionStageConfig` of `skellytracker.core`; `RTMPoseKeypointDetector` and
  `RTMPoseDetectorConfig`; `YoloxPersonDetector` and `YoloxPersonDetectorConfig`;
  `core.sessions.model_registry`; `OnnxSession` and `OnnxSessionConfig`;
  `core.temporal_processing.temporal_processing_config`; `core.tracker.task_events`. Upstream
  `development` does not have `core/tracker/task_events.py`.
- The groups of files that upstream `development` has and this branch does not have (245 files):

  | Group | Files | Where the work is |
  |---|---|---|
  | `tools/dlc_training/`, `tools/dlc_inference/` | 81 | Item 5; "Later item C" of the implementation plan |
  | The tracker of `sfn26`: `tracker_factory.py`, `tracker_presets.py`, `hand_tracking_stage.py`, `keypoint_assembly.py`, `core/io/`, `core/sessions/shared_sessions.py`, `mediapipe_onnx/`, the `dlc` detector, and their tests | 88 | "Later item A" and "Later item B" of the implementation plan; the pipeline API replaces the run code |
  | `keypoint_detectors/charuco/` and `keypoint_detectors/aruco/` | 18 | Ported to `calibration_detectors/` |
  | `rearchitecture-docs/`, `TRACKER_COMPOSITION.md`, `SIDECAR_CONTRACT.md`, `SIDECAR_INTEGRATION.md`, `GPU_HANDS_FEASIBILITY.md`, `specs/sidecar-spec.md`, 8 pages of the docs site | 53 | They describe the code of `sfn26` |
  | `CITATIONS.md`, `references.bib`, `tools/check_references.py`, `tools/test_references.py` | 4 | A citation policy with its own tool. Not taken. The user decides |
  | `.github/workflows/deploy-docs.yml` | 1 | The user decides when it lands |

## Alternatives rejected

- **A rebase on `development`.** It changes each SHA, needs a force-push and changes the commits of
  PR #81.
- **The tracker of upstream `development` as the legacy pipeline.** The legacy toggle of freemocap
  runs the old code of this branch, so that code is the legacy pipeline.

## Open work

See [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md).
