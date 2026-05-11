"""Tests for bounds, ROI transform, and sliver detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from odm_orthophoto_jax.geometry import (
    apply_transform,
    compute_bounds,
    is_sliver,
    roi_transform,
)
from odm_orthophoto_jax.obj_loader import load_obj


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_capsule_bounds():
    mesh = load_obj(REPO_ROOT / "capsule.obj")
    bounds = compute_bounds(mesh.vertices)
    assert bounds.xmin == pytest.approx(-1.0, abs=0.01)
    assert bounds.xmax == pytest.approx(1.0, abs=0.01)
    assert bounds.ymin == pytest.approx(-1.0, abs=0.01)
    assert bounds.ymax == pytest.approx(1.0, abs=0.01)


def test_roi_transform_maps_corners_to_image_corners():
    bounds_xmin, bounds_ymax = -1.0, 1.0
    res = 5.0
    M = roi_transform(bounds_xmin, bounds_ymax, res)

    # World corner (xmin, ymax) → image (0, 0).
    pts = np.array(
        [
            [bounds_xmin, bounds_ymax, 0.0],
            [1.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    out = apply_transform(pts, M)
    assert np.allclose(out[0, :2], [0.0, 0.0])
    assert np.allclose(out[1, :2], [10.0, 10.0])


def test_sliver_detection():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([2.0, 0.0, 0.0])
    assert is_sliver(a, b, c) is True

    triangle = np.array([0.0, 1.0, 0.0])
    assert is_sliver(a, b, triangle) is False
