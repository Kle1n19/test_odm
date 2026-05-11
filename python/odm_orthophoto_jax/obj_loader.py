"""OBJ + MTL parsing.

Mirrors the custom parser in ``OdmOrthoPhoto::loadObjFile`` (lines 1054-1260)
faithfully, including the ``f2vt`` remapping behaviour when a face references
texture coordinates whose count does not match the vertex count.

The output is plain numpy arrays — no JAX dependency here. The pipeline
converts them to JAX once, just before the rasterizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Material:
    """One MTL material, optionally with a texture image path."""

    name: str
    tex_file: str = ""


@dataclass
class Mesh:
    """Parsed OBJ mesh.

    Attributes:
        vertices: ``(V, 3)`` float32 — all ``v`` rows.
        uvs: ``(T, 2)`` float32 — all ``vt`` rows; perspective-divided by w.
        f2v: ``(F, 3)`` int32 — vertex indices per face.
        f2vt: ``(F, 3)`` int32 — texture-coord indices per face (-1 if missing).
        materials: list of :class:`Material` in the order they were declared.
        faces_per_material: list of int32 arrays — face indices for each
            material in :attr:`materials`. Faces with no active material end up
            in the last group, matching the C++ implementation.
    """

    vertices: np.ndarray
    uvs: np.ndarray
    f2v: np.ndarray
    f2vt: np.ndarray
    materials: list[Material]
    faces_per_material: list[np.ndarray]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.f2v.shape[0])

    @property
    def n_uvs(self) -> int:
        return int(self.uvs.shape[0])

    def is_model_ok(self) -> bool:
        """Match ``OdmOrthoPhoto::isModelOk``: 3 UVs per face."""
        return self.n_uvs == 3 * self.n_faces


# ---------------------------------------------------------------------------
# MTL parser
# ---------------------------------------------------------------------------


def parse_mtl(path: Path) -> list[Material]:
    """Parse a wavefront .mtl file into a list of Material objects."""

    materials: list[Material] = []
    name: str | None = None
    tex_file = ""
    base = path.parent

    def flush() -> None:
        nonlocal name, tex_file
        if name is not None:
            resolved = ""
            if tex_file:
                cand = base / tex_file
                resolved = str(cand) if cand.exists() else tex_file
            materials.append(Material(name=name, tex_file=resolved))
        name = None
        tex_file = ""

    if not path.exists():
        return materials

    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = re.split(r"\s+", line)
        head = tokens[0].lower()
        if head == "newmtl":
            flush()
            name = tokens[1] if len(tokens) > 1 else ""
        elif head == "map_kd":
            tex_file = " ".join(tokens[1:]).strip()
    flush()

    return materials


# ---------------------------------------------------------------------------
# OBJ parser
# ---------------------------------------------------------------------------


_FACE_TOKEN = re.compile(r"^(-?\d+)(?:/(-?\d*)?(?:/(-?\d*)?)?)?$")


def _parse_face_index(token: str, count: int) -> int:
    """Parse ``v``, ``v/vt``, ``v//vn``, ``v/vt/vn``, return 0-based or -1."""
    if not token:
        return -1
    try:
        idx = int(token)
    except ValueError:
        return -1
    if idx == 0:
        return -1
    return count + idx if idx < 0 else idx - 1


def load_obj(path: str | Path) -> Mesh:
    """Load an OBJ file plus referenced MTL libraries."""

    path = Path(path)
    base = path.parent

    vertices: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    f2v: list[tuple[int, int, int]] = []
    f2vt: list[tuple[int, int, int]] = []

    materials: list[Material] = []
    materials_by_name: dict[str, Material] = {}
    # face index → material index. -1 = no material yet.
    face_material: list[int] = []
    current_material_idx: int = -1

    def ensure_material(name: str) -> int:
        nonlocal current_material_idx
        if name in materials_by_name:
            mat = materials_by_name[name]
        else:
            mat = Material(name=name, tex_file="")
            materials.append(mat)
            materials_by_name[name] = mat
        return materials.index(mat)

    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = re.split(r"[\s\t]+", line)
        head = tokens[0]
        if head == "v":
            x, y, z = (float(tokens[i]) for i in (1, 2, 3))
            vertices.append((x, y, z))
        elif head == "vt":
            # 2 or 3 components; if 3, perspective-divide by the third.
            if len(tokens) >= 4 and float(tokens[3]) != 0.0:
                w = float(tokens[3])
                u = float(tokens[1]) / w
                v = float(tokens[2]) / w
            else:
                u = float(tokens[1])
                v = float(tokens[2])
            uvs.append((u, v))
        elif head == "mtllib":
            mtl_path = base / " ".join(tokens[1:]).strip()
            for mat in parse_mtl(mtl_path):
                if mat.name in materials_by_name:
                    # Update existing material with parsed texture path.
                    idx = materials.index(materials_by_name[mat.name])
                    materials[idx] = mat
                    materials_by_name[mat.name] = mat
                else:
                    materials.append(mat)
                    materials_by_name[mat.name] = mat
        elif head == "usemtl":
            current_material_idx = ensure_material(tokens[1] if len(tokens) > 1 else "")
        elif head == "f":
            # Triangulate fan-style if more than 3 verts.
            verts: list[tuple[int, int]] = []
            for tok in tokens[1:]:
                m = _FACE_TOKEN.match(tok)
                if m is None:
                    continue
                v_str, vt_str, _vn_str = m.groups()
                v_idx = _parse_face_index(v_str or "", len(vertices))
                vt_idx = _parse_face_index(vt_str or "", len(uvs))
                verts.append((v_idx, vt_idx))
            for k in range(1, len(verts) - 1):
                v_a, v_b, v_c = verts[0], verts[k], verts[k + 1]
                f2v.append((v_a[0], v_b[0], v_c[0]))
                f2vt.append((v_a[1], v_b[1], v_c[1]))
                face_material.append(current_material_idx)

    # Ensure there is always at least one material — match C++ which expects
    # the texture loop to run even when the OBJ omits ``usemtl``.
    if not materials:
        materials.append(Material(name="default", tex_file=""))
        face_material = [0] * len(f2v)
    else:
        # Faces emitted before any usemtl get bucketed into material 0.
        face_material = [0 if idx < 0 else idx for idx in face_material]

    fm_arr = np.asarray(face_material, dtype=np.int32) if face_material else np.zeros((0,), np.int32)
    faces_per_material = [
        np.flatnonzero(fm_arr == m).astype(np.int32) for m in range(len(materials))
    ]

    return Mesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        uvs=np.asarray(uvs, dtype=np.float32) if uvs else np.zeros((0, 2), dtype=np.float32),
        f2v=np.asarray(f2v, dtype=np.int32) if f2v else np.zeros((0, 3), dtype=np.int32),
        f2vt=np.asarray(f2vt, dtype=np.int32) if f2vt else np.zeros((0, 3), dtype=np.int32),
        materials=materials,
        faces_per_material=faces_per_material,
    )
