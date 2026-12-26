"""GNM model loading and a sparse, correspondence-only forward pass.

The full GNM Head evaluates ~17.8k vertices against 253 identity and 383
expression basis vectors. Fitting only needs the handful of vertices the
keypoint correspondence touches, so the bases, skinning weights and pose
correctives are sliced to those vertices once, and the per-iteration forward
pass runs on the slice. Skinning itself is delegated to GNM's own gnm_common
so the posing math stays identical to upstream.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

try:
    from gnm.shape import gnm_common, gnm_numpy
    from gnm.shape.data.versions import gnm_specs
except ImportError as error:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "GNM fitting requires the optional 'gnm' extra (Python >= 3.12): "
        "pip install 'skellytracker[gnm]'"
    ) from error

logger = logging.getLogger(__name__)

GNM_HEAD_MODEL = "gnm_head"


@functools.cache
def load_gnm_head(major_version: str = "4") -> Any:
    """Load the GNM Head (NumPy backend) once per process; weights cache in ~/.cache/gnm."""
    version = gnm_specs.GNMMajorVersion(major_version)
    logger.info(f"Loading GNM Head v{major_version}")
    return gnm_numpy.GNM.from_remote(version=version, variant=gnm_specs.GNMVariant.HEAD)


def model_version_string(model: Any) -> str:
    return str(model.version)


class SparseModelArrays(NamedTuple):
    """Model data restricted to the M vertices a correspondence uses (a JAX pytree)."""

    template_vertices: jax.Array    # (M, 3)
    identity_basis: jax.Array       # (I_active, M, 3)
    expression_basis: jax.Array     # (E_active, M, 3)
    template_joints: jax.Array      # (J, 3)
    joint_identity_basis: jax.Array  # (I_active, J, 3)
    skinning_weights: jax.Array     # (J, M)
    pose_correctives: jax.Array     # (9J, M, 3); zeros if the model has none
    point_vertices: jax.Array       # (K, 3) indices into M
    point_weights: jax.Array        # (K, 3)


@dataclass(frozen=True)
class SparseGnm:
    """Prepared sparse GNM: static topology plus the sliced arrays."""

    arrays: SparseModelArrays
    joint_parent_indices: tuple[int, ...]
    joint_names: tuple[str, ...]
    active_identity: NDArray[np.intp]
    active_expression: NDArray[np.intp]
    identity_dim: int
    expression_dim: int

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)


def prepare_sparse_gnm(
    model: Any,
    vertex_indices: NDArray[np.int32],
    weights: NDArray[np.float64],
    active_identity: NDArray[np.intp],
    active_expression: NDArray[np.intp],
) -> SparseGnm:
    if getattr(model, "deformation_rig", None) is not None:
        raise NotImplementedError("Sparse GNM forward pass does not support helper-joint deformation rigs yet")
    if str(model.rotation_frame).lower().endswith("bone_aligned"):
        raise NotImplementedError("Sparse GNM forward pass expects world-aligned joint rotations")

    unique_vertices, inverse = np.unique(vertex_indices.ravel(), return_inverse=True)
    point_vertices = inverse.reshape(vertex_indices.shape)
    num_joints = int(model.num_joints)

    regressor = model.pose_correctives_regressor
    if regressor is None:
        correctives = np.zeros((9 * num_joints, unique_vertices.size, 3), dtype=np.float32)
    else:
        correctives = np.asarray(regressor).reshape(9 * num_joints, model.num_vertices, 3)[:, unique_vertices]

    f32 = jnp.float32
    arrays = SparseModelArrays(
        template_vertices=jnp.asarray(model.template_vertex_positions[unique_vertices], f32),
        identity_basis=jnp.asarray(model.vertex_identity_basis[active_identity][:, unique_vertices], f32),
        expression_basis=jnp.asarray(model.expression_basis[active_expression][:, unique_vertices], f32),
        template_joints=jnp.asarray(model.template_joint_positions, f32),
        joint_identity_basis=jnp.asarray(model.joint_identity_basis[active_identity], f32),
        skinning_weights=jnp.asarray(model.skinning_weights[:, unique_vertices], f32),
        pose_correctives=jnp.asarray(correctives, f32),
        point_vertices=jnp.asarray(point_vertices, jnp.int32),
        point_weights=jnp.asarray(weights, f32),
    )
    parents = tuple(int(p) for p in model.joint_parent_indices)
    return SparseGnm(
        arrays=arrays,
        joint_parent_indices=parents,
        joint_names=tuple(str(n) for n in model.joint_names),
        active_identity=np.asarray(active_identity, dtype=np.intp),
        active_expression=np.asarray(active_expression, dtype=np.intp),
        identity_dim=int(model.identity_dim),
        expression_dim=int(model.expression_dim),
    )


def sparse_points(
    arrays: SparseModelArrays,
    joint_parent_indices: tuple[int, ...],
    identity: jax.Array,     # (I_active,) shared across frames
    expression: jax.Array,   # (F, E_active)
    rotations: jax.Array,    # (F, J, 3) axis-angle, world-aligned
    translation: jax.Array,  # (F, 3) meters
) -> jax.Array:
    """Corresponded model points (F, K, 3), matching GNM's full forward pass."""
    identity_vertices = arrays.template_vertices + jnp.einsum("i,imk->mk", identity, arrays.identity_basis)
    vertices = identity_vertices[None] + jnp.einsum("fe,emk->fmk", expression, arrays.expression_basis)
    joints = arrays.template_joints + jnp.einsum("i,ijk->jk", identity, arrays.joint_identity_basis)
    joints = jnp.broadcast_to(joints, (rotations.shape[0], *joints.shape))

    rotation_matrices = gnm_common.axis_angle_to_rotation_matrix(rotations)
    pose_features = (rotation_matrices - jnp.eye(3, dtype=rotations.dtype)).reshape(rotations.shape[0], -1)
    vertices = vertices + jnp.einsum("fp,pmk->fmk", pose_features, arrays.pose_correctives)

    posed = gnm_common.linear_blend_skinning_from_rotation_matrices(
        local_vertices=vertices,
        joint_positions=joints,
        rotation_matrices=rotation_matrices,
        translation=translation,
        skinning_weights=arrays.skinning_weights,
        joint_parent_indices=joint_parent_indices,
    )
    gathered = posed[:, arrays.point_vertices]  # (F, K, 3, 3)
    return jnp.sum(gathered * arrays.point_weights[None, :, :, None], axis=-2)


def indices_with_prefixes(names: Sequence[str], prefixes: Sequence[str]) -> NDArray[np.intp]:
    return np.array([i for i, name in enumerate(names) if name.startswith(tuple(prefixes))], dtype=np.intp)
