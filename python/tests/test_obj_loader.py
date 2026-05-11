"""Tests for the OBJ + MTL loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from odm_orthophoto_jax.obj_loader import load_obj


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_capsule_obj():
    mesh = load_obj(REPO_ROOT / "capsule.obj")

    assert mesh.n_faces == 10200
    # capsule has v == vt counts (vt block matches vertex layout exactly).
    assert mesh.n_vertices > 0
    assert mesh.n_uvs > 0
    assert mesh.f2v.shape == (10200, 3)
    assert mesh.f2vt.shape == (10200, 3)

    assert len(mesh.materials) == 1
    mat = mesh.materials[0]
    assert mat.name == "material0"
    assert mat.tex_file.endswith("capsule0.jpg")


def test_load_cottage_obj_multimaterial():
    cottage = REPO_ROOT / "cottage_obj.obj"
    if not cottage.exists():
        pytest.skip("cottage_obj.obj not present in repo root")
    mesh = load_obj(cottage)

    # cottage_obj.mtl declares 3 materials; the OBJ uses 3 (light_1 referenced
    # multiple times). The loader keeps unique names.
    names = {m.name for m in mesh.materials}
    assert names.issuperset({"ground", "light_1"})
    # tex_file is empty since the MTL has no map_Kd entries.
    for mat in mesh.materials:
        if mat.name in {"ground", "light_1", "cottage_texture"}:
            assert mat.tex_file == ""


def test_face_indices_are_zero_based():
    mesh = load_obj(REPO_ROOT / "capsule.obj")
    assert (mesh.f2v >= 0).all()
    assert (mesh.f2v < mesh.n_vertices).all()
