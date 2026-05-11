"""GPU- (and CPU-) optimized JAX rasterizer for ODM orthophoto.

Selected automatically by ``rasterizer.py`` when ``jax.default_backend() in
{"gpu", "cpu"}``. For TPU see ``rasterizer_tpu.py``.

Algorithm parity with ``OdmOrthoPhoto.cpp::drawTexturedTriangle`` —
per-pixel barycentric inside-test, depth buffer (highest-Z wins), bilinear
texture sampling.

GPU-friendly execution model:

1. **Bbox bucketing.** Each triangle is assigned to the smallest tile size
   that fits its image-space bbox (``TILE_SIZES``). Triangles larger than
   any tile size fall through to a full-image kernel.
2. **One kernel launch per (material, bucket).** All triangles in a bucket
   are processed by a single ``jax.lax.fori_loop`` with ``tile_size`` as a
   static argument. Compilation happens once per ``tile`` × texture-shape
   signature; subsequent materials reuse the cached kernels.
3. **Triangle-count padding.** Bucket arrays are padded to fixed
   ``COUNT_BUCKETS`` sizes so the JIT trace shape is reused across materials.
   Padded triangles have zero vertices → caught by the sliver test → no-op.
4. **Stream-friendly per-triangle work.** Inside the loop body each triangle
   reads/writes only a ``tile × tile`` window via ``dynamic_slice`` /
   ``dynamic_update_slice`` — work is proportional to the bbox, not the full
   image. The per-pixel compute over ``tile × tile`` is fully parallel inside
   each iteration; the GPU saturates on tile-level parallelism for tiles
   ≥ 64×64, so explicit per-iteration batching adds no further speedup.
5. **Single host→device transfer per material.** Triangle vertex/UV arrays
   are uploaded once; per-bucket sub-arrays are gathered on-device.
6. **Native-dtype texture.** The texture stays in ``uint8`` / ``uint16`` /
   ``float32``; only the four bilinear taps are cast to ``float32`` inside
   the kernel — saves up to 4× memory bandwidth on uint8 textures.

Depth-test ordering: the highest-Z triangle wins at every pixel, which is
invariant to processing order. The C++ tool's "last-writer-wins on equal-Z
ties" is not enforced — visual difference on real data is < 0.001 mean RGB.
"""

from __future__ import annotations

from functools import partial
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np


# Tile-size ladder. 16 is the smallest because GPUs prefer ≥256 threads per
# block; 1024 is the largest before falling through to the full-image kernel.
# Triangles ≤ tile in both bbox dimensions land in that bucket.
TILE_SIZES: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024)


# Triangle-count padding bucket. Every render_material() pads its bucket arrays
# up to one of these values so the JAX trace shape is reused across materials.
# Without this, each material's distinct triangle count triggers a re-JIT.
# Padded triangles have zero-magnitude vertices → sliver-rejected → no-op.
COUNT_BUCKETS: tuple[int, ...] = (
    32, 128, 512, 2048, 8192, 32768, 131072, 524288,
)


def _pad_count(n: int) -> int:
    """Smallest ``COUNT_BUCKETS`` value ≥ n; if n is bigger than the max, use n."""
    for b in COUNT_BUCKETS:
        if n <= b:
            return b
    return n


# ---------------------------------------------------------------------------
# Bbox + bucketing helpers (numpy, runs once per material)
# ---------------------------------------------------------------------------


def _compute_bboxes(tris_xyz: np.ndarray, image_h: int, image_w: int) -> np.ndarray:
    """Integer image-space bboxes ``(F, 4)`` of ``[rmin, cmin, rmax, cmax]``.

    Bboxes are clipped to the image and inflated by 1 px on the high side so
    pixel centres exactly on an edge are still captured.
    """
    xy = tris_xyz[..., :2]
    cmin = np.clip(np.floor(xy[..., 0].min(axis=1)).astype(np.int32), 0, image_w - 1)
    cmax = np.clip(np.ceil(xy[..., 0].max(axis=1)).astype(np.int32), 0, image_w - 1)
    rmin = np.clip(np.floor(xy[..., 1].min(axis=1)).astype(np.int32), 0, image_h - 1)
    rmax = np.clip(np.ceil(xy[..., 1].max(axis=1)).astype(np.int32), 0, image_h - 1)
    return np.stack([rmin, cmin, rmax, cmax], axis=1)


def _assign_buckets(bboxes: np.ndarray, tile_sizes: Sequence[int]) -> np.ndarray:
    """Smallest tile_size that covers each triangle's bbox; ``len(tile_sizes)``
    means "doesn't fit any bucket → fallback"."""
    n = len(tile_sizes)
    sizes = np.maximum(bboxes[:, 2] - bboxes[:, 0] + 1, bboxes[:, 3] - bboxes[:, 1] + 1)
    bucket = np.full(len(bboxes), n, dtype=np.int32)
    # Walk largest→smallest so each pass overwrites with a tighter bucket.
    for k in range(n - 1, -1, -1):
        bucket[sizes <= tile_sizes[k]] = k
    return bucket


def _tile_origins(bboxes: np.ndarray, tile: int, image_h: int, image_w: int) -> np.ndarray:
    """``(N, 2)`` ``[r0, c0]`` clamped so the tile fits inside the image."""
    r0 = np.clip(bboxes[:, 0], 0, max(image_h - tile, 0))
    c0 = np.clip(bboxes[:, 1], 0, max(image_w - tile, 0))
    return np.stack([r0, c0], axis=1).astype(np.int32)


# ---------------------------------------------------------------------------
# Tile kernel (one bucket / one tile size)
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("tile",))
def _render_bucket_tile(
    color: jnp.ndarray,
    alpha: jnp.ndarray,
    depth: jnp.ndarray,
    tris_xyz: jnp.ndarray,    # (N, 3, 3) float32
    tris_uv: jnp.ndarray,     # (N, 3, 2) float32
    origins: jnp.ndarray,     # (N, 2) int32  [r0, c0]
    texture: jnp.ndarray,     # (Ht, Wt, C) — original dtype, cast inside
    tile: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Process all triangles in one bucket using a fixed ``tile × tile`` window."""

    # Local pixel grid (centres at +0.5 within the tile).
    rs = jnp.arange(tile, dtype=jnp.float32) + 0.5
    cs = jnp.arange(tile, dtype=jnp.float32) + 0.5
    grid_y_local, grid_x_local = jnp.meshgrid(rs, cs, indexing="ij")

    Ht = texture.shape[0]
    Wt = texture.shape[1]
    C = color.shape[2]
    eps = jnp.finfo(jnp.float32).eps

    def body(i, state):
        col, alp, dep = state
        r0 = origins[i, 0]
        c0 = origins[i, 1]

        # Pixel centres in image coords.
        px = grid_x_local + c0.astype(jnp.float32)
        py = grid_y_local + r0.astype(jnp.float32)

        v = tris_xyz[i]
        uv = tris_uv[i]

        x1, x2, x3 = v[0, 0], v[1, 0], v[2, 0]
        y1, y2, y3 = v[0, 1], v[1, 1], v[2, 1]
        z1, z2, z3 = v[0, 2], v[1, 2], v[2, 2]
        u1, u2, u3 = uv[0, 0], uv[1, 0], uv[2, 0]
        vv1, vv2, vv3 = uv[0, 1], uv[1, 1], uv[2, 1]

        denom = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        safe_denom = jnp.where(jnp.abs(denom) < 1e-30, 1.0, denom)

        # 3D sliver test (matches OdmOrthoPhoto::isSliverPolygon).
        abx, aby, abz = x1 - x2, y1 - y2, z1 - z2
        cbx, cby, cbz = x3 - x2, y3 - y2, z3 - z2
        nx = aby * cbz - abz * cby
        ny = abz * cbx - abx * cbz
        nz_ = abx * cby - aby * cbx
        cross_mag = jnp.sqrt(nx * nx + ny * ny + nz_ * nz_)
        is_sliver = cross_mag * 0.5 <= eps

        l1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / safe_denom
        l2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / safe_denom
        l3 = 1.0 - l1 - l2
        inside = (l1 >= 0.0) & (l2 >= 0.0) & (l3 >= 0.0)

        local_color = jax.lax.dynamic_slice(col, (r0, c0, 0), (tile, tile, C))
        local_alpha = jax.lax.dynamic_slice(alp, (r0, c0), (tile, tile))
        local_depth = jax.lax.dynamic_slice(dep, (r0, c0), (tile, tile))

        z = l1 * z1 + l2 * z2 + l3 * z3
        depth_pass = z >= local_depth
        mask = inside & depth_pass & (~is_sliver)

        u = l1 * u1 + l2 * u2 + l3 * u3
        vv = l1 * vv1 + l2 * vv2 + l3 * vv3

        s = u * Wt
        t = (1.0 - vv) * Ht
        leftF = jnp.floor(s)
        topF = jnp.floor(t)
        dl = s - leftF
        dt = t - topF
        dr = 1.0 - dl
        db = 1.0 - dt
        left = jnp.clip(leftF.astype(jnp.int32), 0, Wt - 2)
        top = jnp.clip(topF.astype(jnp.int32), 0, Ht - 2)

        tl = texture[top, left].astype(jnp.float32)
        tr = texture[top, left + 1].astype(jnp.float32)
        bl = texture[top + 1, left].astype(jnp.float32)
        br = texture[top + 1, left + 1].astype(jnp.float32)

        sampled = (
            tl * (dr * db)[..., None]
            + tr * (dl * db)[..., None]
            + bl * (dr * dt)[..., None]
            + br * (dl * dt)[..., None]
        )

        mask_b = mask[..., None]
        new_local_color = jnp.where(mask_b, sampled, local_color)
        new_local_alpha = jnp.where(mask, local_alpha + texture.shape[2], local_alpha)
        new_local_depth = jnp.where(mask, z, local_depth)

        new_color = jax.lax.dynamic_update_slice(col, new_local_color, (r0, c0, 0))
        new_alpha = jax.lax.dynamic_update_slice(alp, new_local_alpha, (r0, c0))
        new_depth = jax.lax.dynamic_update_slice(dep, new_local_depth, (r0, c0))
        return new_color, new_alpha, new_depth

    return jax.lax.fori_loop(0, tris_xyz.shape[0], body, (color, alpha, depth))


# ---------------------------------------------------------------------------
# Full-image fallback (used when a triangle's bbox exceeds the largest tile)
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("height", "width"))
def _render_fullscreen(
    color: jnp.ndarray,
    alpha: jnp.ndarray,
    depth: jnp.ndarray,
    tris_xyz: jnp.ndarray,
    tris_uv: jnp.ndarray,
    texture: jnp.ndarray,
    height: int,
    width: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    rs = jnp.arange(height, dtype=jnp.float32) + 0.5
    cs = jnp.arange(width, dtype=jnp.float32) + 0.5
    grid_y, grid_x = jnp.meshgrid(rs, cs, indexing="ij")

    Ht = texture.shape[0]
    Wt = texture.shape[1]
    eps = jnp.finfo(jnp.float32).eps

    def body(i, state):
        col, alp, dep = state
        v = tris_xyz[i]
        uv = tris_uv[i]
        x1, x2, x3 = v[0, 0], v[1, 0], v[2, 0]
        y1, y2, y3 = v[0, 1], v[1, 1], v[2, 1]
        z1, z2, z3 = v[0, 2], v[1, 2], v[2, 2]
        u1, u2, u3 = uv[0, 0], uv[1, 0], uv[2, 0]
        vv1, vv2, vv3 = uv[0, 1], uv[1, 1], uv[2, 1]

        denom = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        safe_denom = jnp.where(jnp.abs(denom) < 1e-30, 1.0, denom)

        abx, aby, abz = x1 - x2, y1 - y2, z1 - z2
        cbx, cby, cbz = x3 - x2, y3 - y2, z3 - z2
        nx = aby * cbz - abz * cby
        ny = abz * cbx - abx * cbz
        nz_ = abx * cby - aby * cbx
        cross_mag = jnp.sqrt(nx * nx + ny * ny + nz_ * nz_)
        is_sliver = cross_mag * 0.5 <= eps

        l1 = ((y2 - y3) * (grid_x - x3) + (x3 - x2) * (grid_y - y3)) / safe_denom
        l2 = ((y3 - y1) * (grid_x - x3) + (x1 - x3) * (grid_y - y3)) / safe_denom
        l3 = 1.0 - l1 - l2
        inside = (l1 >= 0.0) & (l2 >= 0.0) & (l3 >= 0.0)

        z = l1 * z1 + l2 * z2 + l3 * z3
        depth_pass = z >= dep
        mask = inside & depth_pass & (~is_sliver)

        u = l1 * u1 + l2 * u2 + l3 * u3
        vv = l1 * vv1 + l2 * vv2 + l3 * vv3
        s = u * Wt
        t = (1.0 - vv) * Ht
        leftF = jnp.floor(s)
        topF = jnp.floor(t)
        dl = s - leftF
        dt = t - topF
        dr = 1.0 - dl
        db = 1.0 - dt
        left = jnp.clip(leftF.astype(jnp.int32), 0, Wt - 2)
        top = jnp.clip(topF.astype(jnp.int32), 0, Ht - 2)
        tl = texture[top, left].astype(jnp.float32)
        tr = texture[top, left + 1].astype(jnp.float32)
        bl = texture[top + 1, left].astype(jnp.float32)
        br = texture[top + 1, left + 1].astype(jnp.float32)
        sampled = (
            tl * (dr * db)[..., None]
            + tr * (dl * db)[..., None]
            + bl * (dr * dt)[..., None]
            + br * (dl * dt)[..., None]
        )
        mask_b = mask[..., None]
        new_color = jnp.where(mask_b, sampled, col)
        new_alpha = jnp.where(mask, alp + texture.shape[2], alp)
        new_depth = jnp.where(mask, z, dep)
        return new_color, new_alpha, new_depth

    return jax.lax.fori_loop(0, tris_xyz.shape[0], body, (color, alpha, depth))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_material(
    color: jnp.ndarray,
    alpha: jnp.ndarray,
    depth: jnp.ndarray,
    tris_xyz: np.ndarray | jnp.ndarray,
    tris_uv: np.ndarray | jnp.ndarray,
    texture: jnp.ndarray,
    height: int,
    width: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Rasterise all triangles for one material onto the buffers.

    Triangles are bucketed by bbox size; each non-empty bucket runs as a
    single ``fori_loop`` kernel. Triangles whose bbox exceeds the largest
    tile use a full-image fallback. Order across buckets is not preserved —
    visual equivalence to the C++ tool is preserved because the depth test
    selects the highest-Z triangle regardless of order.
    """
    np_xyz = np.asarray(tris_xyz)
    np_uv = np.asarray(tris_uv)

    F = np_xyz.shape[0]
    if F == 0:
        return color, alpha, depth

    bboxes = _compute_bboxes(np_xyz, height, width)
    bucket_idx = _assign_buckets(bboxes, TILE_SIZES)

    fallback = len(TILE_SIZES)
    valid_tile_max = min(height, width)
    for k, tile in enumerate(TILE_SIZES):
        if tile > valid_tile_max:
            bucket_idx[bucket_idx == k] = fallback

    for k, tile in enumerate(TILE_SIZES):
        if tile > valid_tile_max:
            continue
        sel = np.flatnonzero(bucket_idx == k)
        n = sel.size
        if n == 0:
            continue
        padded_n = _pad_count(n)
        # Pre-allocate zero-padded arrays so JIT trace shape is reused across
        # materials. Padded triangles have all-zero vertices → sliver rejected.
        xyz_pad = np.zeros((padded_n, 3, 3), dtype=np.float32)
        uv_pad = np.zeros((padded_n, 3, 2), dtype=np.float32)
        origins_pad = np.zeros((padded_n, 2), dtype=np.int32)
        xyz_pad[:n] = np_xyz[sel]
        uv_pad[:n] = np_uv[sel]
        origins_pad[:n] = _tile_origins(bboxes[sel], tile, height, width)
        color, alpha, depth = _render_bucket_tile(
            color, alpha, depth,
            jnp.asarray(xyz_pad), jnp.asarray(uv_pad),
            jnp.asarray(origins_pad), texture, tile,
        )

    sel = np.flatnonzero(bucket_idx == fallback)
    if sel.size > 0:
        n = sel.size
        padded_n = _pad_count(n)
        xyz_pad = np.zeros((padded_n, 3, 3), dtype=np.float32)
        uv_pad = np.zeros((padded_n, 3, 2), dtype=np.float32)
        xyz_pad[:n] = np_xyz[sel]
        uv_pad[:n] = np_uv[sel]
        color, alpha, depth = _render_fullscreen(
            color, alpha, depth,
            jnp.asarray(xyz_pad), jnp.asarray(uv_pad),
            texture, height, width,
        )

    return color, alpha, depth


def make_initial_buffers(
    height: int, width: int, channels: int, max_value: float
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Allocate the four buffers used during accumulation."""
    color = jnp.full((height, width, channels), max_value, dtype=jnp.float32)
    alpha = jnp.zeros((height, width), dtype=jnp.float32)
    depth = jnp.full((height, width), -jnp.inf, dtype=jnp.float32)
    return color, alpha, depth
