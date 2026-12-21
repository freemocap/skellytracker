# 7Q3R — The board pose from the corner arrays

**Status:** absorbed into [`calibration.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/core/detectors/calibration.py), 2026-12-14 (user; PR: pending).

## Decision

1. `compute_board_pose_from_points(corner_ids, image_points, board_def, camera_matrix,
   distortion_coefficients)` of `skellytracker.core.detectors.calibration` gives the pose of a charuco
   board in one camera from the ids and the image points of the detected corners, as arrays.
   `image_points` is (N, 2) or (N, 1, 2).
2. It drops each point that is not finite and needs 6 points. A camera matrix or a distortion that
   is not finite gives None. A failed `solvePnP` and a result that is not finite give None. A
   different count of ids and points, and an id that is not a corner of the board, raise `ValueError`.
3. The math runs in float64, and the result is two (3,) float64 arrays.
4. `compute_board_pose(keypoints, ...)` calls it. It keeps its signature and gives float32 arrays,
   as before. A corner with visibility 0 is not detected.
5. `transform_to_camera_coordinates` takes a float32 or a float64 `rvec` and `tvec`.

## Reason

freemocap asked for it. Its `estimate_pose_points()` copied the logic of `compute_board_pose()` for
arrays, with its own tests, and the two copies had drifted: freemocap ran in float64 and refused a
result that is not finite, and skellytracker ran in float32 and did not. One function in
skellytracker replaces the copy. It takes the safer rules of each copy.

## Consequences

- The pose of `compute_board_pose()` can change in the last digits, because the math is now float64.
- freemocap can delete `estimate_pose_points()` and its tests. Its callers then get (3,) arrays, not
  the (3, 1) arrays of OpenCV.

## Evidence

The tests of `tests/test_charuco_detector.py` give the known pose of a projected board with
`compute_board_pose()` within 1e-4, and with `compute_board_pose_from_points()` within 1e-6.
