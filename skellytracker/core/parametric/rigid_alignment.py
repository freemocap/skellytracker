from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation, Slerp

from skellytracker.core.parametric.camera_parameters import CameraParameters

MIN_POINTS_RIGID_3D = 4
MIN_POINTS_PNP = 6


def weighted_rigid_transform(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Kabsch/Umeyama without scale: R, t minimizing sum w ||R s + t - d||²."""
    w = np.ones(len(source)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    source_mean = w @ source
    target_mean = w @ target
    covariance = ((target - target_mean) * w[:, None]).T @ (source - source_mean)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    return rotation, target_mean - rotation @ source_mean


def similarity_scale(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
) -> float:
    """Umeyama scale s of the best similarity transform target ~ s R source + t."""
    w = np.ones(len(source)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    source_centered = source - w @ source
    target_centered = target - w @ target
    covariance = (target_centered * w[:, None]).T @ source_centered
    u, singular_values, vt = np.linalg.svd(covariance)
    signs = np.ones(3)
    signs[2] = np.sign(np.linalg.det(u @ vt))
    variance = float(w @ np.sum(source_centered**2, axis=1))
    return float(singular_values @ signs) / variance


def ransac_rigid_transform(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    inlier_threshold: float,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]] | None:
    """Robust rigid alignment; refits on the largest weighted inlier set."""
    n = len(source)
    if n < MIN_POINTS_RIGID_3D:
        return None
    best_inliers: NDArray[np.bool_] | None = None
    best_score = -1.0
    probabilities = weights / weights.sum()
    for _ in range(iterations):
        sample = rng.choice(n, size=3, replace=False, p=probabilities)
        if np.linalg.matrix_rank(source[sample] - source[sample].mean(axis=0), tol=1e-6) < 2:
            continue
        rotation, translation = weighted_rigid_transform(source[sample], target[sample])
        residual = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
        inliers = residual < inlier_threshold
        score = float(weights[inliers].sum())
        if score > best_score:
            best_score, best_inliers = score, inliers
    if best_inliers is None or best_inliers.sum() < MIN_POINTS_RIGID_3D:
        return None
    rotation, translation = weighted_rigid_transform(
        source[best_inliers], target[best_inliers], weights[best_inliers]
    )
    return rotation, translation, best_inliers


def pnp_world_pose(
    model_points: NDArray[np.float64],
    undistorted_pixels: NDArray[np.float64],
    camera: CameraParameters,
    *,
    reprojection_threshold_px: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """World-frame pose of model points from one view (pixels already undistorted).

    Returns (R, t) with x_world = R @ x_model + t, or None if PnP fails.
    """
    if len(model_points) < MIN_POINTS_PNP:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        model_points.astype(np.float64).reshape(-1, 1, 3),
        undistorted_pixels.astype(np.float64).reshape(-1, 1, 2),
        camera.intrinsic_matrix,
        None,
        reprojectionError=reprojection_threshold_px,
        iterationsCount=200,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < MIN_POINTS_PNP:
        return None
    inlier_idx = inliers.ravel()
    ok, rvec, tvec = cv2.solvePnP(
        model_points[inlier_idx].reshape(-1, 1, 3),
        undistorted_pixels[inlier_idx].reshape(-1, 1, 2),
        camera.intrinsic_matrix,
        None,
        rvec=rvec,
        tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or tvec[2, 0] <= 0:
        return None
    rotation_cam, _ = cv2.Rodrigues(rvec)
    camera_rotation_t = camera.rotation_matrix.T
    rotation_world = camera_rotation_t @ rotation_cam
    translation_world = camera_rotation_t @ (tvec.ravel() - camera.translation)
    return rotation_world, translation_world


def triangulate_views(
    undistorted_pixels: NDArray[np.float64],
    confidence: NDArray[np.float64],
    cameras: tuple[CameraParameters, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Confidence-weighted DLT of (C, K, 2) undistorted pixels into (K, 3) world points.

    Returns (points, confidence): keypoints observed (finite, confidence > 0)
    in fewer than two views are NaN with confidence 0; otherwise confidence is the
    mean over contributing views. No outlier rejection: callers should use a
    robust consumer such as ransac_rigid_transform.
    """
    # Precondition: normalized image coordinates, and a world frame centered on the
    # cameras and scaled by their spread, so units (mm vs m) and a camera at the
    # origin don't make the DLT ill-conditioned.
    centers = np.stack([camera.position_world for camera in cameras])
    origin = centers.mean(axis=0)
    scale = float(np.mean(np.linalg.norm(centers - origin, axis=1))) or 1.0
    projections = np.stack([
        np.hstack([camera.rotation_matrix, ((camera.rotation_matrix @ origin + camera.translation) / scale)[:, None]])
        for camera in cameras
    ])
    homogeneous_pixels = np.concatenate(
        [undistorted_pixels, np.ones((*undistorted_pixels.shape[:-1], 1))], axis=-1
    )
    normalized = np.einsum("cij,ckj->cki", np.linalg.inv(np.stack([c.intrinsic_matrix for c in cameras])),
                           homogeneous_pixels)
    undistorted_pixels = normalized[..., :2] / normalized[..., 2:]
    observed = np.isfinite(undistorted_pixels).all(axis=-1) & (confidence > 0)
    weights = np.where(observed, confidence, 0.0)
    pixels = np.where(observed[..., None], undistorted_pixels, 0.0)
    rows_x = pixels[..., 0, None] * projections[:, None, 2] - projections[:, None, 0]
    rows_y = pixels[..., 1, None] * projections[:, None, 2] - projections[:, None, 1]
    rows = np.concatenate([rows_x, rows_y], axis=0)
    rows = rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-12)
    rows = rows * np.concatenate([weights, weights])[..., None]
    _, _, vt = np.linalg.svd(np.moveaxis(rows, 0, 1))
    homogeneous = vt[:, -1]
    views = (weights > 0).sum(axis=0)
    usable = (views >= 2) & (np.abs(homogeneous[:, 3]) > 1e-12)
    points = np.full((confidence.shape[1], 3), np.nan)
    points[usable] = origin + scale * homogeneous[usable, :3] / homogeneous[usable, 3:]
    out_confidence = np.where(usable, weights.sum(axis=0) / np.maximum(views, 1), 0.0)
    return points, out_confidence


def fill_missing_poses(
    rotations: NDArray[np.float64],
    translations: NDArray[np.float64],
    solved: NDArray[np.bool_],
    timestamps_s: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Interpolate unsolved frames (rotation matrices via slerp, translations linearly).

    Frames outside the solved range take the nearest solved pose.
    """
    solved_idx = np.flatnonzero(solved)
    if solved_idx.size == 0:
        raise ValueError("Rigid initialization failed on every frame; not enough keypoints")
    out_rotations = rotations.copy()
    out_translations = translations.copy()
    if solved_idx.size == 1:
        out_rotations[:] = rotations[solved_idx[0]]
        out_translations[:] = translations[solved_idx[0]]
        return out_rotations, out_translations
    query = np.clip(timestamps_s, timestamps_s[solved_idx[0]], timestamps_s[solved_idx[-1]])
    slerp = Slerp(timestamps_s[solved_idx], Rotation.from_matrix(rotations[solved_idx]))
    missing = ~solved
    out_rotations[missing] = slerp(query[missing]).as_matrix()
    for axis in range(3):
        out_translations[missing, axis] = np.interp(
            query[missing], timestamps_s[solved_idx], translations[solved_idx, axis]
        )
    return out_rotations, out_translations
