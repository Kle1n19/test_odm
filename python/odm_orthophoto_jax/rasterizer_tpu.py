"""TPU-optimized JAX rasterizer for ODM orthophoto.

Selected automatically by ``rasterizer.py`` when ``jax.default_backend() ==
"tpu"``. For GPU/CPU see ``rasterizer_gpu.py``.

Why a separate TPU path:

- ``dynamic_slice`` / ``dynamic_update_slice`` compile to **full-buffer**
  pad-and-shift operations on TPU. The bbox-tile optimisation that makes the
  GPU kernel fast is therefore wasted on TPU — every tile update touches the
  whole image anyway.
- TPU's MXU/VPU pipeline excels at dense, static-shape operations over the
  full image.
- Sequential ``fori_loop`` underuses TPU's 128-wide VPU; batching triangles
  with ``vmap`` keeps lanes full.

Strategy:

1. **Full-image kernel.** No ``dynamic_slice`` — everything is a static
   ``(H, W)`` operation.
2. **vmap-batched compute.** Each ``fori_loop`` iteration processes
   ``BATCH_SIZE`` triangles in parallel via ``vmap``: each computes a
   ``(H, W)`` mask, ``(H, W)`` Z, and ``(H, W, C)`` sampled colour.
3. **argmax-z reduction.** The batch is stacked with the current depth as
   candidate 0; per-pixel ``argmax(z)`` selects the winner (no scatter, no
   sequential merge). ``take_along_axis`` gathers the winner's depth and
   colour.
4. **Alpha approximation.** Increments by ``tex_C`` whenever a new
   triangle wins (``winner > 0``). On equal-Z ties this can undercount vs
   the C++ tool, but the threshold in ``output.finalize_alpha`` is
   ``alpha >= n_color`` — a single hit per material per pixel is already
   sufficient, so the visual mask is unchanged.

Algorithm parity (barycentric inside test, 3D sliver test, bilinear
sampling, V-flip) is identical to the GPU path.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


# Triangles processed in parallel per fori_loop iteration. Memory cost per
# batch is roughly ``BATCH_SIZE * H * W * (C + 2) * 4`` bytes — for B=8,
# H=W=4000, C=3 that's ≈ 640 MB. Reduce to 4 if you see OOM on huge orthos.
BATCH_SIZE: int = 8


# Triangle-count padding bucket. Same role as in ``rasterizer_gpu.py``:
# matching shapes across materials → JIT cache hits. All values are
# multiples of ``BATCH_SIZE`` so the reshape into (num_batches, BATCH_SIZE)
# is exact.
COUNT_BUCKETS: tuple[int, ...] = (
    32, 128, 512, 2048, 8192, 32768, 131072, 524288,
)


def _pad_count(n: int) -> int:
    """Smallest ``COUNT_BUCKETS`` value ≥ n; otherwise round up to a
    multiple of ``BATCH_SIZE``."""
    for b in COUNT_BUCKETS:
        if n <= b:
            return b
    return ((n + BATCH_SIZE - 1) // BATCH_SIZE) * BATCH_SIZE


# ---------------------------------------------------------------------------
# Per-triangle full-image compute (pure function — no buffer access).
#
# Returns ``(mask, z, sampled_color)`` at every pixel of the full image.
# Designed to be vmap'd over a batch of triangles.
# ---------------------------------------------------------------------------


def _per_triangle_full_image(
    v: jnp.ndarray,           # (3, 3) float32
    uv: jnp.ndarray,          # (3, 2) float32
    grid_x: jnp.ndarray,      # (H, W) float32 — pixel-centre X
    grid_y: jnp.ndarray,      # (H, W) float32 — pixel-centre Y
    texture: jnp.ndarray,     # (Ht, Wt, C) — original dtype
    Ht: int,
    Wt: int,
    eps: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """``(mask, z, sampled)`` at every pixel for one triangle."""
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

    l1 = ((y2 - y3) * (grid_x - x3) + (x3 - x2) * (grid_y - y3)) / safe_denom
    l2 = ((y3 - y1) * (grid_x - x3) + (x1 - x3) * (grid_y - y3)) / safe_denom
    l3 = 1.0 - l1 - l2
    inside = (l1 >= 0.0) & (l2 >= 0.0) & (l3 >= 0.0)

    z = l1 * z1 + l2 * z2 + l3 * z3
    mask = inside & (~is_sliver)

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
    return mask, z, sampled


# ---------------------------------------------------------------------------
# Material kernel
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("height", "width"))
def _render_material_tpu(
    color: jnp.ndarray,       # (H, W, C) float32
    alpha: jnp.ndarray,       # (H, W)   float32
    depth: jnp.ndarray,       # (H, W)   float32
    tris_xyz: jnp.ndarray,    # (N, 3, 3) float32, N % BATCH_SIZE == 0
    tris_uv: jnp.ndarray,     # (N, 3, 2) float32
    texture: jnp.ndarray,     # (Ht, Wt, C) — original dtype
    height: int,
    width: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Render every triangle for one material into the buffers."""
    rs = jnp.arange(height, dtype=jnp.float32) + 0.5
    cs = jnp.arange(width, dtype=jnp.float32) + 0.5
    grid_y, grid_x = jnp.meshgrid(rs, cs, indexing="ij")

    Ht = texture.shape[0]
    Wt = texture.shape[1]
    tex_C = texture.shape[2]
    eps = jnp.finfo(jnp.float32).eps

    N = tris_xyz.shape[0]
    num_batches = N // BATCH_SIZE
    bxyz = tris_xyz.reshape(num_batches, BATCH_SIZE, 3, 3)
    buv = tris_uv.reshape(num_batches, BATCH_SIZE, 3, 2)

    def compute_one(v, uv):
        return _per_triangle_full_image(v, uv, grid_x, grid_y, texture, Ht, Wt, eps)

    # vmap over the batch axis → (B, H, W), (B, H, W), (B, H, W, C)
    vmapped = jax.vmap(compute_one, in_axes=(0, 0))

    def batch_body(i, state):
        col, alp, dep = state
        b_xyz = bxyz[i]
        b_uv = buv[i]

        masks, zs, samples = vmapped(b_xyz, b_uv)

        # Replace masked-out z with -inf so argmax never picks an invalid
        # candidate. Padded triangles (zero vertices) are sliver-rejected.
        zs_eff = jnp.where(masks, zs, -jnp.inf)

        # Candidate 0 = current state; candidates 1..B = batch triangles.
        all_z = jnp.concatenate([dep[None], zs_eff], axis=0)       # (B+1, H, W)
        all_col = jnp.concatenate([col[None], samples], axis=0)    # (B+1, H, W, C)

        # Per-pixel argmax over the (B+1) candidates.
        winner = jnp.argmax(all_z, axis=0)                         # (H, W) int

        new_dep = jnp.take_along_axis(all_z, winner[None], axis=0)[0]
        new_col = jnp.take_along_axis(all_col, winner[None, ..., None], axis=0)[0]

        # Alpha: bump by tex_C wherever a batch triangle won. See module
        # docstring for the rationale of this approximation.
        won_new = winner > 0
        new_alp = jnp.where(won_new, alp + tex_C, alp)

        return new_col, new_alp, new_dep

    return jax.lax.fori_loop(0, num_batches, batch_body, (color, alpha, depth))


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
    """Rasterise all triangles for one material onto the buffers (TPU path)."""
    np_xyz = np.asarray(tris_xyz)
    np_uv = np.asarray(tris_uv)

    F = np_xyz.shape[0]
    if F == 0:
        return color, alpha, depth

    padded_n = _pad_count(F)
    xyz_pad = np.zeros((padded_n, 3, 3), dtype=np.float32)
    uv_pad = np.zeros((padded_n, 3, 2), dtype=np.float32)
    xyz_pad[:F] = np_xyz
    uv_pad[:F] = np_uv

    return _render_material_tpu(
        color, alpha, depth,
        jnp.asarray(xyz_pad), jnp.asarray(uv_pad),
        texture, height, width,
    )


def make_initial_buffers(
    height: int, width: int, channels: int, max_value: float
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Allocate the buffers used during accumulation."""
    color = jnp.full((height, width, channels), max_value, dtype=jnp.float32)
    alpha = jnp.zeros((height, width), dtype=jnp.float32)
    depth = jnp.full((height, width), -jnp.inf, dtype=jnp.float32)
    return color, alpha, depth
