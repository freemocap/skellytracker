"""Differentiable loss terms for parametric fitting (JAX).

All inputs must be NaN-free: callers replace missing observations with zeros
and zero confidence before tracing, because NaN * 0 is still NaN in gradients.
Data terms are confidence-weighted means of a robust kernel applied to squared
residuals normalized by a scale sigma, so a residual of one sigma costs ~1.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

RobustKernel = Literal["l2", "huber", "cauchy", "geman_mcclure"]

_EPS = 1e-9


def robust_kernel(squared_normalized: jax.Array, kernel: RobustKernel) -> jax.Array:
    """rho(s) for s = ||r||² / sigma²; every kernel matches s near zero."""
    s = squared_normalized
    if kernel == "l2":
        return s
    if kernel == "huber":
        root = jnp.sqrt(s + _EPS)
        return jnp.where(s <= 1.0, s, 2.0 * root - 1.0)
    if kernel == "cauchy":
        return jnp.log1p(s)
    if kernel == "geman_mcclure":
        return s / (1.0 + s)
    raise ValueError(f"Unknown robust kernel {kernel!r}")


def weighted_mean(values: jax.Array, weights: jax.Array) -> jax.Array:
    return jnp.sum(values * weights) / jnp.maximum(jnp.sum(weights), _EPS)


def point_loss_3d(
    predicted: jax.Array,    # (F, K, 3)
    observed: jax.Array,     # (F, K, 3)
    confidence: jax.Array,   # (F, K)
    sigma: float,
    kernel: RobustKernel,
) -> jax.Array:
    squared = jnp.sum(jnp.square(predicted - observed), axis=-1) / (sigma * sigma)
    return weighted_mean(robust_kernel(squared, kernel), confidence)


def project_pinhole(
    points_world: jax.Array,  # (F, K, 3)
    rotations: jax.Array,     # (C, 3, 3) world → camera
    translations: jax.Array,  # (C, 3)
    intrinsics: jax.Array,    # (C, 3, 3)
    min_depth: float = 1e-3,
) -> jax.Array:
    """Undistorted pinhole projection to pixels, (C, F, K, 2)."""
    camera_points = jnp.einsum("cij,fkj->cfki", rotations, points_world) + translations[:, None, None, :]
    depth = jnp.maximum(camera_points[..., 2], min_depth)
    normalized = camera_points[..., :2] / depth[..., None]
    fx = intrinsics[:, 0, 0][:, None, None]
    fy = intrinsics[:, 1, 1][:, None, None]
    skew = intrinsics[:, 0, 1][:, None, None]
    cx = intrinsics[:, 0, 2][:, None, None]
    cy = intrinsics[:, 1, 2][:, None, None]
    u = fx * normalized[..., 0] + skew * normalized[..., 1] + cx
    v = fy * normalized[..., 1] + cy
    return jnp.stack([u, v], axis=-1)


def reprojection_loss(
    projected: jax.Array,    # (C, F, K, 2)
    observed: jax.Array,     # (C, F, K, 2) undistorted pixels
    confidence: jax.Array,   # (C, F, K)
    sigma_px: float,
    kernel: RobustKernel,
) -> jax.Array:
    squared = jnp.sum(jnp.square(projected - observed), axis=-1) / (sigma_px * sigma_px)
    return weighted_mean(robust_kernel(squared, kernel), confidence)


def quadratic_prior(coefficients: jax.Array, per_component_weight: jax.Array | None = None) -> jax.Array:
    """Mean squared coefficient (standard-normal latent prior), optionally weighted."""
    squared = jnp.square(coefficients)
    if per_component_weight is not None:
        squared = squared * per_component_weight
    return jnp.mean(squared)


def joint_limit_loss(
    rotations: jax.Array,  # (F, J, 3) axis-angle
    lower: jax.Array,      # (J, 3)
    upper: jax.Array,      # (J, 3)
) -> jax.Array:
    """Soft hinge on per-component axis-angle limits; zero inside the box."""
    below = jax.nn.relu(lower - rotations)
    above = jax.nn.relu(rotations - upper)
    return jnp.mean(jnp.sum(jnp.square(below) + jnp.square(above), axis=(-1, -2)))


class TemporalSpacing(NamedTuple):
    """Precomputed inverse frame intervals for finite differences in physical units.

    Velocities are per second and accelerations per second squared, so temporal
    sigmas mean the same thing at any frame rate and across dropped frames.
    Pairs separated by more than the maximum gap are not coupled.
    """

    inverse_dt: jax.Array           # (F-1,) 1 / (t[i+1] - t[i])
    velocity_mask: jax.Array        # (F-1,)
    inverse_dt_mid: jax.Array       # (F-2,) 1 / mean of adjacent intervals
    acceleration_mask: jax.Array    # (F-2,)


def temporal_spacing(timestamps_s: NDArray[np.float64], max_gap_s: float) -> TemporalSpacing:
    timestamps = np.asarray(timestamps_s, dtype=np.float64)
    if timestamps.size < 3:
        n = max(timestamps.size - 1, 0)
        return TemporalSpacing(
            jnp.zeros(n, jnp.float32), jnp.zeros(n, jnp.float32), jnp.zeros(0, jnp.float32), jnp.zeros(0, jnp.float32)
        )
    dt = np.diff(timestamps)
    velocity_mask = (dt <= max_gap_s).astype(np.float64)
    return TemporalSpacing(
        inverse_dt=jnp.asarray(1.0 / dt, dtype=jnp.float32),
        velocity_mask=jnp.asarray(velocity_mask, dtype=jnp.float32),
        inverse_dt_mid=jnp.asarray(2.0 / (dt[1:] + dt[:-1]), dtype=jnp.float32),
        acceleration_mask=jnp.asarray(velocity_mask[1:] * velocity_mask[:-1], dtype=jnp.float32),
    )


def temporal_loss(
    values: jax.Array,  # (F, ...)
    spacing: TemporalSpacing,
    sigma: float,
    order: Literal[1, 2],
) -> jax.Array:
    """Mean squared velocity (order 1, sigma per s) or acceleration (order 2, sigma per s²).

    sigma is per component; the result is a mean over components and coupled frames.
    """
    if values.shape[0] < 3:
        return jnp.zeros((), dtype=values.dtype)
    flat = values.reshape(values.shape[0], -1)
    velocity = (flat[1:] - flat[:-1]) * spacing.inverse_dt[:, None]
    if order == 1:
        per_frame = jnp.mean(jnp.square(velocity), axis=-1) / (sigma * sigma)
        return weighted_mean(per_frame, spacing.velocity_mask)
    acceleration = (velocity[1:] - velocity[:-1]) * spacing.inverse_dt_mid[:, None]
    per_frame = jnp.mean(jnp.square(acceleration), axis=-1) / (sigma * sigma)
    return weighted_mean(per_frame, spacing.acceleration_mask)
