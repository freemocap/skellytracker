"""Fit the GNM Head to MediaPipe face keypoints from one or more synchronized videos.

Multi-view: pass a folder of synchronized videos and an anipose/FreeMoCap
calibration TOML. Each video is matched to the calibrated camera whose name
appears in its filename (e.g. SkellyCam's '<recording>.id-2725.idx-0.mp4' to
camera '2725'); otherwise cameras are taken in order against sorted video names.
Optionally pass triangulated, outlier-rejected face points as a
(frames, keypoints, 3) .npy in the calibration's units, in MediaPipe face schema
keypoint order.

Monocular: pass a single video and no calibration; an approximate pinhole camera
is assumed, so absolute depth is only as good as --fov-deg.

Requires the 'gnm' and 'mediapipe' extras:
    python -m skellytracker.examples.fit_gnm_head VIDEOS_OR_VIDEO OUTPUT_DIR [--calibration cal.toml]
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import cv2
import numpy as np

from skellytracker.core import (
    DetectionStageConfig,
    Tracker,
    TrackerConfig,
    process_video,
)
from skellytracker.core.annotation.keypoint_annotator import (
    KeypointAnnotator,
    KeypointAnnotatorConfig,
    StageAnnotationSchema,
)
from skellytracker.core.data_primitives import Keypoints, Observation, StageObservation
from skellytracker.core.detectors.keypoint_detectors.mediapipe import (
    MediapipeFaceDetectorConfig,
    MediaPipeSession,
    MediaPipeSessionConfig,
)
from skellytracker.core.parametric.camera_parameters import (
    CameraParameters,
    load_anipose_calibration_toml,
)
from skellytracker.core.parametric.fit_inputs import FitInputs
from skellytracker.core.parametric.fit_result import ParametricFitResult
from skellytracker.core.parametric.gnm.gnm_head_fitter_config import GnmHeadFitterConfig
from skellytracker.core.parametric.parametric_fitter import build_parametric_fitter

logger = logging.getLogger(__name__)

STAGE = "face"
_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def track_faces(videos: list[Path], output_dir: Path) -> tuple[list[list[Observation]], float]:
    session = MediaPipeSession.create(MediaPipeSessionConfig())
    tracker = Tracker.create(
        TrackerConfig(stages=[DetectionStageConfig(name=STAGE, keypoint_detectors=[MediapipeFaceDetectorConfig()])]),
        {"mediapipe": session},
    )
    try:
        stores = [process_video(tracker, None, video, output_dir / "keypoints_2d") for video in videos]
    finally:
        tracker.close()
    capture = cv2.VideoCapture(str(videos[0]))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    capture.release()
    n_frames = min(len(store.observations) for store in stores)
    return [store.observations[:n_frames] for store in stores], fps


def write_overlay(video: Path, camera: CameraParameters, result: ParametricFitResult,
                  observations: list[Observation], path: Path) -> None:
    """Detected keypoints (green) and fitted keypoints reprojected with full distortion (magenta)."""
    annotator = KeypointAnnotator(KeypointAnnotatorConfig(stage_schemas={
        STAGE: StageAnnotationSchema(keypoint_radius=2),
        "gnm_fit": StageAnnotationSchema(keypoint_color=(255, 0, 255), keypoint_radius=2),
    }))
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        for frame_index, observation in enumerate(observations):
            ok, frame = capture.read()
            if not ok:
                break
            projected = camera.project(result.fitted_keypoints_3d[frame_index])
            xyz = np.zeros((len(result.keypoint_names), 3))
            xyz[:, :2] = projected
            visibility = np.isfinite(projected).all(axis=1).astype(np.float64)
            fitted = Keypoints(names=result.keypoint_names, xyz=xyz, visibility=visibility)
            stages = dict(observation.stages)
            stages["gnm_fit"] = StageObservation(name="gnm_fit", keypoints=fitted)
            writer.write(annotator.annotate(frame, Observation(
                frame_number=frame_index, image_size=(height, width), stages=stages)))
    finally:
        capture.release()
        writer.release()


def match_cameras(videos: list[Path], cameras: tuple[CameraParameters, ...]) -> tuple[CameraParameters, ...]:
    by_name = {camera.name: camera for camera in cameras}
    matched = []
    for video in videos:
        tokens = set(re.split(r"[._\-\s]+", video.stem))
        hits = [name for name in by_name if name in tokens]
        if len(hits) != 1:
            break
        matched.append(by_name[hits[0]])
    else:
        if len({camera.name for camera in matched}) == len(matched):
            return tuple(matched)
    if len(cameras) != len(videos):
        raise SystemExit(
            f"{len(cameras)} calibrated cameras ({', '.join(by_name)}) for {len(videos)} videos, "
            "and camera names could not be matched to video filenames"
        )
    return cameras


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", type=Path, help="Folder of synchronized videos, or a single video")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--world-unit-m", type=float, default=None,
                        help="Meters per calibration unit (default 0.001 with a calibration, else 1.0)")
    parser.add_argument("--points-3d", type=Path, default=None)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.videos.is_dir():
        videos = sorted(p for p in args.videos.iterdir() if p.suffix.lower() in _VIDEO_SUFFIXES)
    else:
        videos = [args.videos]
    if args.calibration is not None:
        cameras = load_anipose_calibration_toml(args.calibration)
        world_unit_m = 0.001 if args.world_unit_m is None else args.world_unit_m
    else:
        if len(videos) != 1:
            raise SystemExit("Multiple videos need --calibration")
        capture = cv2.VideoCapture(str(videos[0]))
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        cameras = (CameraParameters.approximate_from_image_size(width, height, horizontal_fov_deg=args.fov_deg),)
        world_unit_m = 1.0 if args.world_unit_m is None else args.world_unit_m
    cameras = match_cameras(videos, cameras)
    for video, camera in zip(videos, cameras, strict=True):
        logger.info("Video %s -> camera %s", video.name, camera.name)

    per_camera, fps = track_faces(videos, args.output_dir)
    points_3d = None if args.points_3d is None else np.load(args.points_3d)[: len(per_camera[0])]
    inputs = FitInputs.from_observations(
        per_camera, STAGE, cameras, fps=fps, points_3d=points_3d, world_unit_m=world_unit_m,
    )

    fitter = build_parametric_fitter(GnmHeadFitterConfig(window_size=args.window_size))
    shape = fitter.fit_shape(inputs)
    shape.save(args.output_dir / "gnm_head_shape.npz")
    result = fitter.fit_sequence(inputs, shape)
    result.save(args.output_dir / "gnm_head_fit.npz")

    errors = result.reprojection_error_px
    for camera, camera_errors in zip(cameras, errors, strict=True):
        observed = np.isfinite(camera_errors)
        if observed.any():
            logger.info(
                f"{camera.name}: median reprojection {np.nanmedian(camera_errors):.2f} px, "
                f">10 px on {np.mean(camera_errors[observed] > 10.0):.1%} of observed points"
            )
    logger.info(f"Valid frames: {result.valid_frames.sum()}/{result.n_frames}")

    if not args.no_overlay:
        for video, camera, observations in zip(videos, cameras, per_camera, strict=True):
            write_overlay(video, camera, result, observations, args.output_dir / f"{video.stem}_gnm_overlay.mp4")


if __name__ == "__main__":
    main()
