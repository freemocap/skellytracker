"""Build the MediaPipe face mesh → GNM Head correspondence shipped with SkellyTracker.

GNM ships no MediaPipe correspondence, so this registers MediaPipe's canonical
face mesh (468 vertices, Apache-2.0) onto the GNM Head surface:

1. Similarity-align the canonical mesh to the GNM template using anchor pairs
   between MediaPipe indices and GNM's iBUG-ordered head_sparse_68 landmarks.
2. Non-rigid ICP in GNM's own shape space: alternately take each MediaPipe
   vertex's closest point on the GNM exterior skin, then refit GNM identity,
   expression and pose to the MediaPipe vertices with the SkellyTracker fitter.
3. Express each MediaPipe vertex as barycentric weights on its closest GNM skin
   triangle, in GNM's (vertex, weight) x3 format. Weights live on the topology,
   so they are valid for any GNM parameters.

Iris centers (468 right, 473 left; subject's side) map to the GNM pupil
centroids, so they follow the eye joints. Detector schemas that carry only the
iris ring points get the centers as derived keypoints (mean of the ring).

Run with the 'gnm' extra installed:
    python tools/gnm_correspondence/build_mediapipe_to_gnm.py \
        --output-dir skellytracker/core/parametric/gnm --qa-dir tools/gnm_correspondence/qa
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml
from gnm.shape import gnm_landmarks
from numpy.typing import NDArray

from skellytracker.core.parametric.camera_parameters import CameraParameters
from skellytracker.core.parametric.correspondence import ModelCorrespondence
from skellytracker.core.parametric.fit_inputs import FitInputs
from skellytracker.core.parametric.gnm.gnm_head_fitter import GnmHeadFitter
from skellytracker.core.parametric.gnm.gnm_head_fitter_config import (
    GnmHeadFitterConfig,
    GnmStageIterations,
)
from skellytracker.core.parametric.gnm.gnm_model import (
    GNM_HEAD_MODEL,
    load_gnm_head,
    model_version_string,
)
from skellytracker.core.parametric.rigid_alignment import weighted_rigid_transform

logger = logging.getLogger(__name__)

CANONICAL_MESH_PATH = Path(__file__).parent / "canonical_face_model.obj"
CANONICAL_UNIT_M = 0.01  # canonical_face_model.obj is in centimeters

# MediaPipe face mesh index → iBUG-68 index (GNM head_sparse_68 ordering).
ANCHORS: dict[int, int] = {
    33: 36,   # right eye outer corner
    133: 39,  # right eye inner corner
    362: 42,  # left eye inner corner
    263: 45,  # left eye outer corner
    61: 48,   # right mouth corner
    291: 54,  # left mouth corner
    4: 30,    # nose tip
    2: 33,    # subnasale
    152: 8,   # chin
    0: 51,    # upper lip top
    17: 57,   # lower lip bottom
    168: 27,  # nose bridge
}
IRIS_CENTERS: dict[int, str] = {468: "right_eye", 473: "left_eye"}
IRIS_RINGS: dict[int, tuple[int, ...]] = {468: (469, 470, 471, 472), 473: (474, 475, 476, 477)}
SKIN_GROUP = "skin_exterior"


def keypoint_name(index: int) -> str:
    return f"face_{index:04d}"


def load_obj_vertices(path: Path) -> NDArray[np.float64]:
    with open(path, encoding="utf-8") as f:
        rows = [line.split()[1:4] for line in f if line.startswith("v ")]
    return np.array(rows, dtype=np.float64)


def similarity_transform(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Return source mapped by the least-squares similarity onto target (Umeyama)."""
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_c, target_c = source - source_mean, target - target_mean
    scale = np.sqrt((target_c ** 2).sum() / (source_c ** 2).sum())
    rotation, _ = weighted_rigid_transform(source_c * scale, target_c)
    return lambda points: (points - source_mean) * scale @ rotation.T + target_mean


def closest_skin_barycentrics(
    vertices: NDArray[np.float64], skin_triangles: NDArray[np.int64], queries: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Closest point on the skin surface per query: (vertex ids (Q,3), weights (Q,3), distance (Q,))."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=skin_triangles, process=False)
    closest, distance, triangle_ids = trimesh.proximity.closest_point(mesh, queries)
    corners = skin_triangles[triangle_ids]
    weights = trimesh.triangles.points_to_barycentric(vertices[corners], closest)
    weights = np.clip(weights, 0.0, 1.0)
    weights /= weights.sum(axis=1, keepdims=True)
    return corners, weights, distance


def pupil_center_weights(model, group: str) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Three pupil vertices and convex weights best reproducing the pupil centroid."""
    mask = model.vertex_group_mask("pupils") & model.vertex_group_mask(group)
    indices = np.flatnonzero(mask)
    positions = model.template_vertex_positions[indices].astype(np.float64)
    centroid = positions.mean(axis=0)
    nearest = indices[np.argsort(np.linalg.norm(positions - centroid, axis=1))[:3]]
    corners = model.template_vertex_positions[nearest].astype(np.float64)
    system = np.vstack([corners.T, np.ones(3)])
    weights, *_ = np.linalg.lstsq(system, np.append(centroid, 1.0), rcond=None)
    weights = np.clip(weights, 0.0, None)
    return nearest, weights / weights.sum()


def fit_gnm_to_points(
    model, names: tuple[str, ...], vertex_ids: NDArray[np.int64], weights: NDArray[np.float64],
    targets: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fit GNM to static 3D targets with the production fitter; returns posed vertices."""
    correspondence = ModelCorrespondence(
        name="icp", model=GNM_HEAD_MODEL, model_version=model_version_string(model),
        keypoint_names=names, vertex_indices=vertex_ids.astype(np.int32), weights=weights,
    )
    config = GnmHeadFitterConfig(
        shape_keyframes=1,
        robust_kernel="huber",
        sigma_3d_m=0.002,
        min_points_per_frame=4,
        iterations=GnmStageIterations(shape=1500, fit_3d=300, refine_2d=1),
    )
    fitter = GnmHeadFitter(config, model, correspondence)
    camera = CameraParameters.approximate_from_image_size(640, 480)
    n = len(names)
    inputs = FitInputs(
        keypoint_names=names,
        points_2d=np.full((1, 1, n, 2), np.nan),
        confidence_2d=np.zeros((1, 1, n)),
        cameras=(camera,),
        timestamps_s=np.zeros(1),
        points_3d=targets[None],
        confidence_3d=np.ones((1, n)),
    )
    result = fitter.fit_sequence(inputs)
    return fitter.vertices(result, np.array([0]))[0]


def render_overlay(
    gnm_vertices: NDArray[np.float64], skin_mask: NDArray[np.bool_], mediapipe: NDArray[np.float64],
    mapped: NDArray[np.float64], path: Path, size: int = 1000,
) -> None:
    """Front orthographic view: GNM skin (grey), MediaPipe targets (red), mapped points (green)."""
    image = np.full((size, size, 3), 255, np.uint8)
    skin = gnm_vertices[skin_mask]
    center = skin[:, :2].mean(axis=0)
    scale = 0.45 * size / np.abs(skin[:, :2] - center).max()

    def to_px(points: NDArray[np.float64]) -> NDArray[np.int64]:
        xy = (points[:, :2] - center) * scale
        return np.stack([size / 2 + xy[:, 0], size / 2 - xy[:, 1]], axis=1).astype(np.int64)

    for x, y in to_px(skin[skin[:, 2] > np.percentile(skin[:, 2], 40)]):
        image[np.clip(y, 0, size - 1), np.clip(x, 0, size - 1)] = (190, 190, 190)
    for (x0, y0), (x1, y1) in zip(to_px(mediapipe), to_px(mapped), strict=True):
        cv2.line(image, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 0), 1)
    for x, y in to_px(mediapipe):
        cv2.circle(image, (int(x), int(y)), 3, (0, 0, 255), -1)
    for x, y in to_px(mapped):
        cv2.circle(image, (int(x), int(y)), 2, (0, 160, 0), -1)
    cv2.imwrite(str(path), image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="Where to write the YAML")
    parser.add_argument("--qa-dir", type=Path, default=None, help="Where to write report/overlay (default: output dir)")
    parser.add_argument("--icp-iterations", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = args.qa_dir or args.output_dir
    qa_dir.mkdir(parents=True, exist_ok=True)

    model = load_gnm_head()
    template = model.template_vertex_positions.astype(np.float64)
    skin_mask = model.vertex_group_mask(SKIN_GROUP)
    triangles = np.asarray(model.triangles, dtype=np.int64)
    skin_triangles = triangles[skin_mask[triangles].all(axis=1)]

    sparse = gnm_landmarks.load_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
    template_landmarks = (template[sparse.indices] * sparse.weights[..., None]).sum(axis=1)

    canonical = load_obj_vertices(CANONICAL_MESH_PATH) * CANONICAL_UNIT_M
    mp_ids = np.array(list(ANCHORS))
    ibug_ids = np.array(list(ANCHORS.values()))
    transform = similarity_transform(canonical[mp_ids], template_landmarks[ibug_ids])
    targets = transform(canonical)
    anchor_error = np.linalg.norm(targets[mp_ids] - template_landmarks[ibug_ids], axis=1)
    logger.info(f"Anchor similarity residual: median {np.median(anchor_error) * 1000:.1f} mm")

    names = tuple(keypoint_name(i) for i in range(len(canonical)))
    posed = template
    for iteration in range(args.icp_iterations):
        vertex_ids, weights, distance = closest_skin_barycentrics(posed, skin_triangles, targets)
        logger.info(
            f"ICP {iteration}: closest-point distance median {np.median(distance) * 1000:.2f} mm, "
            f"p95 {np.percentile(distance, 95) * 1000:.2f} mm"
        )
        posed = fit_gnm_to_points(model, names, vertex_ids, weights, targets)

    vertex_ids, weights, distance = closest_skin_barycentrics(posed, skin_triangles, targets)
    mapped = (posed[vertex_ids] * weights[..., None]).sum(axis=1)
    logger.info(f"Final: median {np.median(distance) * 1000:.2f} mm, max {distance.max() * 1000:.2f} mm")

    correspondences: dict[str, list[int | float]] = {}
    for i, name in enumerate(names):
        correspondences[name] = [
            value for v, w in zip(vertex_ids[i], weights[i], strict=True) for value in (int(v), round(float(w), 6))
        ]
    for mp_index, group in IRIS_CENTERS.items():
        ids, iris_weights = pupil_center_weights(model, group)
        correspondences[keypoint_name(mp_index)] = [
            value for v, w in zip(ids, iris_weights, strict=True) for value in (int(v), round(float(w), 6))
        ]

    document = {
        "name": "mediapipe_face_to_gnm_head",
        "model": GNM_HEAD_MODEL,
        "model_version": model_version_string(model),
        "source_schema": "MediaPipe_FaceMesh",
        "generated_by": "tools/gnm_correspondence/build_mediapipe_to_gnm.py",
        "format": "keypoint: [vertex_0, weight_0, vertex_1, weight_1, vertex_2, weight_2]",
        "correspondences": correspondences,
        "derived_keypoints": {
            keypoint_name(center): [keypoint_name(i) for i in ring] for center, ring in IRIS_RINGS.items()
        },
    }
    yaml_path = args.output_dir / "mediapipe_face_to_gnm_head.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(document, f, sort_keys=False, default_flow_style=None, width=200)

    # Sliding check: on the neutral template, anchors should land near GNM's own iBUG landmarks.
    neutral_anchor_points = np.array([
        (template[vertex_ids[i]] * weights[i][:, None]).sum(axis=0) for i in mp_ids
    ])
    neutral_anchor_error = np.linalg.norm(neutral_anchor_points - template_landmarks[ibug_ids], axis=1)

    report = {
        "gnm_model_version": model_version_string(model),
        "anchor_vs_head_sparse_68_on_neutral_template_mm": {
            f"mp_{k}_vs_ibug_{v}": round(float(e) * 1000, 3)
            for (k, v), e in zip(ANCHORS.items(), neutral_anchor_error, strict=True)
        },
        "anchor_similarity_residual_mm": {str(k): round(float(e) * 1000, 3) for k, e in zip(ANCHORS, anchor_error, strict=True)},
        "surface_distance_mm": {
            "median": round(float(np.median(distance)) * 1000, 3),
            "p95": round(float(np.percentile(distance, 95)) * 1000, 3),
            "max": round(float(distance.max()) * 1000, 3),
        },
        "worst_points_mm": {
            names[i]: round(float(distance[i]) * 1000, 3) for i in np.argsort(-distance)[:15]
        },
    }
    (qa_dir / "mediapipe_face_to_gnm_head_report.json").write_text(json.dumps(report, indent=2))
    render_overlay(posed, skin_mask, targets, mapped, qa_dir / "mediapipe_face_to_gnm_head_overlay.png")
    logger.info(f"Wrote {yaml_path}")


if __name__ == "__main__":
    main()
