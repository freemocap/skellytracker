"""JAX loss terms for parametric fitting (requires the 'gnm' extra's JAX)."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from skellytracker.core.parametric import losses
from skellytracker.core.parametric.camera_parameters import (
    CameraParameters,
)


@pytest.mark.parametrize("kernel", ["l2", "huber", "cauchy", "geman_mcclure"])
def test_kernels_match_l2_near_zero_and_bound_outliers(kernel: str) -> None:
    small = jnp.asarray([1e-4])
    np.testing.assert_allclose(losses.robust_kernel(small, kernel), small, rtol=1e-3)
    huge = float(losses.robust_kernel(jnp.asarray([1e6]), kernel)[0])
    if kernel == "l2":
        assert huge == pytest.approx(1e6)
    else:
        assert huge < 2.1e3


def test_geman_mcclure_gradient_vanishes_for_gross_outliers() -> None:
    def loss(x):
        return losses.point_loss_3d(x, jnp.zeros((1, 2, 3)), jnp.ones((1, 2)), 0.01, "geman_mcclure")

    x = jnp.asarray([[[0.005, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    grad = np.asarray(jax.grad(loss)(x))
    assert abs(grad[0, 1, 0]) < 1e-3 * abs(grad[0, 0, 0])


def test_confidence_zero_points_do_not_contribute() -> None:
    predicted = jnp.zeros((1, 2, 3))
    observed = jnp.asarray([[[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]])
    value = losses.point_loss_3d(predicted, observed, jnp.asarray([[1.0, 0.0]]), 0.01, "l2")
    assert float(value) == 0.0


def test_pinhole_projection_matches_camera_project() -> None:
    camera = CameraParameters(
        name="c", intrinsic_matrix=np.array([[800.0, 0.0, 320.0], [0.0, 820.0, 240.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(5), rotation_vector=np.array([0.05, 0.3, -0.02]),
        translation=np.array([0.01, 0.02, 1.0]), image_size=(640, 480),
    )
    points = np.random.default_rng(0).normal(size=(4, 6, 3)) * 0.05
    projected = losses.project_pinhole(
        jnp.asarray(points, jnp.float32),
        jnp.asarray(camera.rotation_matrix[None], jnp.float32),
        jnp.asarray(camera.translation[None], jnp.float32),
        jnp.asarray(camera.intrinsic_matrix[None], jnp.float32),
    )
    np.testing.assert_allclose(np.asarray(projected[0]), camera.project(points), atol=1e-2)


def test_joint_limits_zero_inside_and_quadratic_outside() -> None:
    lower = jnp.asarray([[-0.5, -0.5, -0.5]])
    upper = jnp.asarray([[0.5, 0.5, 0.5]])
    inside = jnp.asarray([[[0.4, -0.4, 0.0]]])
    outside = jnp.asarray([[[0.7, 0.0, -0.6]]])
    assert float(losses.joint_limit_loss(inside, lower, upper)) == 0.0
    assert float(losses.joint_limit_loss(outside, lower, upper)) == pytest.approx(0.2**2 + 0.1**2, rel=1e-5)


def test_temporal_loss_ignores_constant_velocity_and_gaps() -> None:
    timestamps = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    spacing = losses.temporal_spacing(timestamps, max_gap_s=1.0)
    linear = jnp.asarray(timestamps[:, None] * 3.0, jnp.float32)
    assert float(losses.temporal_loss(linear, spacing, 1.0, order=2)) == pytest.approx(0.0, abs=1e-6)
    assert float(losses.temporal_loss(linear, spacing, 1.0, order=1)) > 0

    jump = jnp.asarray([0.0, 0.0, 0.0, 1.0, 1.0])[:, None]
    gapped = losses.temporal_spacing(np.array([0.0, 0.1, 0.2, 5.0, 5.1]), max_gap_s=1.0)
    assert float(losses.temporal_loss(jump, gapped, 1.0, order=2)) == 0.0
    assert float(losses.temporal_loss(jump, spacing, 1.0, order=2)) > 0


def test_temporal_loss_rescales_uneven_spacing() -> None:
    timestamps = np.array([0.0, 0.1, 0.3, 0.4])  # one dropped frame
    spacing = losses.temporal_spacing(timestamps, max_gap_s=1.0)
    linear = jnp.asarray(timestamps[:, None] * 2.0, jnp.float32)
    assert float(losses.temporal_loss(linear, spacing, 1.0, order=2)) == pytest.approx(0.0, abs=1e-6)
