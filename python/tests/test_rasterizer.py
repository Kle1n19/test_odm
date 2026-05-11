"""Tests for the JAX rasterizer."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from odm_orthophoto_jax.rasterizer import make_initial_buffers, render_material


def _checker_texture(size: int = 8) -> jnp.ndarray:
    """A 2-colour checker so we can detect mis-sampling."""
    a = np.indices((size, size)).sum(0) % 2
    img = np.stack([a * 255, (1 - a) * 255, np.zeros_like(a)], axis=-1)
    return jnp.asarray(img.astype(np.float32))


def test_single_triangle_fills_image():
    H, W = 16, 16
    color, alpha, depth = make_initial_buffers(H, W, 3, 255.0)
    tex = _checker_texture()
    # Two triangles forming a quad over the whole image.
    tri_xyz = jnp.asarray(
        [
            [[-1.0, -1.0, 0.0], [W + 1.0, -1.0, 0.0], [W + 1.0, H + 1.0, 0.0]],
            [[-1.0, -1.0, 0.0], [W + 1.0, H + 1.0, 0.0], [-1.0, H + 1.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    tri_uv = jnp.asarray(
        [
            [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        ],
        dtype=jnp.float32,
    )

    color, alpha, depth = render_material(
        color, alpha, depth, tri_xyz, tri_uv, tex, height=H, width=W
    )
    color_np = np.asarray(color)
    alpha_np = np.asarray(alpha)
    # Alpha should be > 0 across all pixels (quad covers the screen).
    assert (alpha_np > 0).all()
    # All rendered pixels share the same colour (uniform UV).
    inside = color_np.reshape(-1, 3)
    assert np.std(inside, axis=0).max() < 1e-3


def test_depth_test_picks_closer_z():
    H, W = 8, 8
    color, alpha, depth = make_initial_buffers(H, W, 3, 255.0)

    # Solid red and solid green textures.
    red = jnp.asarray(np.tile(np.array([255, 0, 0], np.float32), (4, 4, 1)))
    green = jnp.asarray(np.tile(np.array([0, 255, 0], np.float32), (4, 4, 1)))

    full_tri = jnp.asarray(
        [[[-1.0, -1.0, 0.0], [W + 1.0, -1.0, 0.0], [W * 0.5, H + 1.0, 0.0]]],
        dtype=jnp.float32,
    )
    uv = jnp.asarray([[[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]], dtype=jnp.float32)

    # First draw red at z=0, then green at z=10 (further along +Z) — green wins
    # because depth test is ``z >= depth`` (greater-is-closer in this code).
    far_z = full_tri.at[0, :, 2].set(0.0)
    color, alpha, depth = render_material(color, alpha, depth, far_z, uv, red,
                                          height=H, width=W)
    near_z = full_tri.at[0, :, 2].set(10.0)
    color, alpha, depth = render_material(color, alpha, depth, near_z, uv, green,
                                          height=H, width=W)

    color_np = np.asarray(color)
    # Closer triangle (green, z=10) should win.
    assert color_np[H // 2, W // 2, 1] > color_np[H // 2, W // 2, 0]


def test_offscreen_triangle_no_op():
    H, W = 8, 8
    color, alpha, depth = make_initial_buffers(H, W, 3, 255.0)
    color_before = np.asarray(color).copy()
    alpha_before = np.asarray(alpha).copy()

    tri_xyz = jnp.asarray(
        [[[-100.0, -100.0, 0.0], [-50.0, -100.0, 0.0], [-100.0, -50.0, 0.0]]],
        dtype=jnp.float32,
    )
    tri_uv = jnp.asarray([[[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]], dtype=jnp.float32)
    red = jnp.asarray(np.tile(np.array([255, 0, 0], np.float32), (4, 4, 1)))

    color, alpha, depth = render_material(color, alpha, depth, tri_xyz, tri_uv, red,
                                          height=H, width=W)
    assert np.array_equal(np.asarray(color), color_before)
    assert np.array_equal(np.asarray(alpha), alpha_before)


def test_sliver_triangle_no_op():
    H, W = 8, 8
    color, alpha, depth = make_initial_buffers(H, W, 3, 255.0)
    color_before = np.asarray(color).copy()
    alpha_before = np.asarray(alpha).copy()

    # Three collinear vertices — zero area.
    tri_xyz = jnp.asarray(
        [[[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]]],
        dtype=jnp.float32,
    )
    tri_uv = jnp.asarray([[[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]], dtype=jnp.float32)
    red = jnp.asarray(np.tile(np.array([255, 0, 0], np.float32), (4, 4, 1)))

    color, alpha, depth = render_material(color, alpha, depth, tri_xyz, tri_uv, red,
                                          height=H, width=W)
    assert np.array_equal(np.asarray(color), color_before)
    assert np.array_equal(np.asarray(alpha), alpha_before)
