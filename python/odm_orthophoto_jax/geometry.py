"""Geometric helpers: bounds, ROI transform, sliver test, mesh split.

Mirrors C++ functions:
- ``computeBoundsForModel`` (OdmOrthoPhoto.cpp:625-657)
- ``getROITransform`` (OdmOrthoPhoto.cpp:659-685)
- ``isSliverPolygon`` (OdmOrthoPhoto.cpp:1020-1030)
- mesh splitting loop (OdmOrthoPhoto.cpp:419-470)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from .obj_loader import Mesh


@dataclass(frozen=True)
class Bounds:
    xmin: float
    xmax: float
    ymin: float
    ymax: float


def compute_bounds(vertices: np.ndarray) -> Bounds:
    """Min/max XY of a point cloud (Z is ignored, as in the C++ tool)."""
    if vertices.size == 0:
        return Bounds(0.0, 0.0, 0.0, 0.0)
    xmin, ymin = float(vertices[:, 0].min()), float(vertices[:, 1].min())
    xmax, ymax = float(vertices[:, 0].max()), float(vertices[:, 1].max())
    return Bounds(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)


def roi_transform(xmin: float, ymax: float, resolution: float) -> np.ndarray:
    """Build a 4×4 affine that maps world XY → pixel XY.

    Matches ``getROITransform`` (the C++ caller passes ``-bounds.yMax`` as
    ``yMin``, so the effective Y translation is ``ymax * resolution``).
    """
    M = np.eye(4, dtype=np.float32)
    M[0, 0] = resolution        # X scale
    M[1, 1] = -resolution       # Y mirrored — image rows grow downward
    M[0, 3] = -xmin * resolution
    M[1, 3] = ymax * resolution
    return M


def apply_transform(vertices: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply a 4×4 affine to an ``(N, 3)`` point set, return ``(N, 3)``."""
    n = vertices.shape[0]
    homog = np.concatenate([vertices, np.ones((n, 1), dtype=vertices.dtype)], axis=1)
    transformed = homog @ M.T
    return transformed[:, :3].astype(np.float32, copy=False)


def is_sliver(v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> bool:
    """Return True if the triangle has near-zero area (FLT_EPSILON threshold)."""
    a = np.asarray(v1, dtype=np.float64)
    b = np.asarray(v2, dtype=np.float64)
    c = np.asarray(v3, dtype=np.float64)
    cross = np.cross(a - b, c - b)
    area = 0.5 * float(np.linalg.norm(cross))
    return area <= sys.float_info.epsilon


# ---------------------------------------------------------------------------
# Mesh expansion
# ---------------------------------------------------------------------------


def expand_per_face(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Expand a mesh so each face owns its own 3 vertices and 3 UVs.

    Returns ``(verts_expanded, uvs_expanded, faces_per_material)`` where
    ``verts_expanded`` is ``(3*F, 3)``, ``uvs_expanded`` is ``(3*F, 2)`` and the
    ``faces_per_material`` arrays index into the new face id range. This is the
    Python equivalent of the mesh-split loop in C++ (which only triggers when
    UV count ≠ 3 * face count, but we always expand for simplicity — the
    rasterizer assumes 3 UVs per face).
    """

    F = mesh.n_faces
    if F == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            [np.zeros((0,), dtype=np.int32) for _ in mesh.materials],
        )

    verts_expanded = np.empty((3 * F, 3), dtype=np.float32)
    uvs_expanded = np.zeros((3 * F, 2), dtype=np.float32)

    for f in range(F):
        for k in range(3):
            v_idx = int(mesh.f2v[f, k])
            if 0 <= v_idx < mesh.n_vertices:
                verts_expanded[3 * f + k] = mesh.vertices[v_idx]
            else:
                verts_expanded[3 * f + k] = 0.0
            vt_idx = int(mesh.f2vt[f, k])
            if 0 <= vt_idx < mesh.n_uvs:
                uvs_expanded[3 * f + k] = mesh.uvs[vt_idx]

    return verts_expanded, uvs_expanded, mesh.faces_per_material
