"""Render the full fitted GNM Head mesh over each camera's video, and export OBJ meshes.

Reads the output of ``fit_gnm_head`` (``gnm_head_fit.npz``) and draws the
flat-shaded mesh, projected with full lens distortion, over the original videos.
Optionally writes Wavefront OBJ files (in calibration world units) for chosen
frames plus the solved shape at neutral expression and pose, for viewing in
Blender, MeshLab, etc.

Requires the 'gnm' extra:
    python -m skellytracker.examples.render_gnm_head_mesh FIT_DIR VIDEOS --calibration cal.toml \\
        [--obj-frames 0 90 200] [--alpha 0.6]
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from skellytracker.core.parametric.camera_parameters import (
    CameraParameters,
    load_anipose_calibration_toml,
)
from skellytracker.core.parametric.fit_result import ParametricFitResult
from skellytracker.core.parametric.gnm.gnm_head_fitter import GnmHeadFitter
from skellytracker.core.parametric.gnm.gnm_head_fitter_config import GnmHeadFitterConfig
from skellytracker.examples.fit_gnm_head import _VIDEO_SUFFIXES, match_cameras

logger = logging.getLogger(__name__)

_BATCH_FRAMES = 32
_SKIN_COLOR_BGR = np.array([150.0, 185.0, 230.0])


def outward_winding_sign(vertices: NDArray[np.float64], triangles: NDArray[np.int64]) -> float:
    """+1 if triangle normals (counter-clockwise cross product) point away from the mesh center."""
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outward = corners.mean(axis=1) - vertices.mean(axis=0)
    return 1.0 if np.sum(np.einsum("ij,ij->i", normals, outward) > 0) >= len(triangles) / 2 else -1.0


def draw_mesh(
    image: NDArray[np.uint8],
    vertices_world: NDArray[np.float64],
    triangles: NDArray[np.int64],
    camera: CameraParameters,
    winding_sign: float,
    alpha: float,
) -> NDArray[np.uint8]:
    """Painter's-algorithm flat-shaded mesh with back-face culling, blended over the image."""
    camera_points = vertices_world @ camera.rotation_matrix.T + camera.translation
    corners = camera_points[triangles]
    normals = winding_sign * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    centroids = corners.mean(axis=1)
    view = -centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    facing = np.einsum("ij,ij->i", normals, view)
    keep = (facing > 0) & (corners[:, :, 2] > 0).all(axis=1)
    if not keep.any():
        return image
    pixels = camera.project(vertices_world)
    order = np.flatnonzero(keep)[np.argsort(-centroids[keep, 2])]
    shades = (0.25 + 0.75 * facing[order])[:, None] * _SKIN_COLOR_BGR
    polygons = np.round(pixels[triangles[order]] * 16).astype(np.int32)
    layer = image.copy()
    mask = np.zeros(image.shape[:2], np.uint8)
    for polygon, shade in zip(polygons, shades, strict=True):
        cv2.fillConvexPoly(layer, polygon, shade.tolist(), lineType=cv2.LINE_AA, shift=4)
        cv2.fillConvexPoly(mask, polygon, 255, shift=4)
    blended = cv2.addWeighted(layer, alpha, image, 1.0 - alpha, 0.0)
    return np.where(mask[..., None] > 0, blended, image)


def write_obj(path: Path, vertices: NDArray[np.float64], triangles: NDArray[np.int64]) -> None:
    with open(path, "w") as f:
        f.write("# GNM Head mesh exported by skellytracker\n")
        np.savetxt(f, vertices, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, triangles + 1, fmt="f %d %d %d")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fit_dir", type=Path, help="fit_gnm_head output folder (contains gnm_head_fit.npz)")
    parser.add_argument("videos", type=Path, help="The same synchronized videos folder used for fitting")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--obj-frames", type=int, nargs="*", default=[], help="Frames to export as OBJ")
    parser.add_argument("--alpha", type=float, default=0.6, help="Mesh opacity over the video")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    result = ParametricFitResult.load(args.fit_dir / "gnm_head_fit.npz")
    fitter = GnmHeadFitter.create(GnmHeadFitterConfig())
    if result.model_name != fitter.model_name:
        raise SystemExit(f"Fit was made with {result.model_name}, but the loaded model is {fitter.model_name}")
    triangles = np.asarray(fitter.model.triangles, dtype=np.int64)

    mesh_dir = args.fit_dir / "meshes"
    if args.obj_frames:
        mesh_dir.mkdir(exist_ok=True)
        neutral_result = dataclasses.replace(
            result,
            expression=np.zeros_like(result.expression[:1]),
            rotations=np.zeros_like(result.rotations[:1]),
            translation=np.zeros_like(result.translation[:1]),
            fitted_keypoints_3d=result.fitted_keypoints_3d[:1],
            reprojection_error_px=result.reprojection_error_px[:, :1],
            valid_frames=result.valid_frames[:1],
            timestamps_s=result.timestamps_s[:1],
        )
        neutral = fitter.vertices(neutral_result)[0]
        write_obj(mesh_dir / "shape_neutral.obj", neutral, triangles)
        frames = np.array([f for f in args.obj_frames if 0 <= f < result.n_frames], dtype=np.intp)
        for frame, vertices in zip(frames, fitter.vertices(result, frames), strict=True):
            write_obj(mesh_dir / f"frame_{frame:05d}.obj", vertices, triangles)
        logger.info("Wrote %d OBJ meshes to %s", len(frames) + 1, mesh_dir)
    if args.no_video:
        return

    videos = sorted(p for p in args.videos.iterdir() if p.suffix.lower() in _VIDEO_SUFFIXES)
    cameras = match_cameras(videos, load_anipose_calibration_toml(args.calibration))
    winding_sign = outward_winding_sign(np.asarray(fitter.model.template_vertex_positions, np.float64), triangles)
    for video, camera in zip(videos, cameras, strict=True):
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        path = args.fit_dir / f"{video.stem}_gnm_mesh.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        try:
            for start in range(0, result.n_frames, _BATCH_FRAMES):
                frames = np.arange(start, min(start + _BATCH_FRAMES, result.n_frames))
                batch = fitter.vertices(result, frames)
                for frame, vertices in zip(frames, batch, strict=True):
                    ok, image = capture.read()
                    if not ok:
                        break
                    if result.valid_frames[frame]:
                        image = draw_mesh(image, vertices, triangles, camera, winding_sign, args.alpha)
                    writer.write(image)
        finally:
            capture.release()
            writer.release()
        logger.info("Wrote %s", path)
    fitter.close()


if __name__ == "__main__":
    main()
