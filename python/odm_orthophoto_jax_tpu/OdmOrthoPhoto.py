"""TPU-optimized JAX rasterizer.

Inherits the OBJ/MTL loading, ROI transform, bounds, buffer init, and
TIFF writer from :mod:`odm_orthophoto_jax.OdmOrthoPhoto` — only the
per-material rasterization is reimplemented for TPU.

Algorithmic differences vs. the GPU port
----------------------------------------
The GPU port runs a ``lax.fori_loop`` of 2048 triangles, anchoring a
64x64 tile via ``dynamic_slice`` per iteration. That's exactly the wrong
pattern for TPU: dynamic slicing forces the MXU/VPU off the matmul path
and the long thin loop pays high HBM-roundtrip cost per iteration.

This TPU port flips the loop nesting:

1. The image is padded to a multiple of TILE_H x TILE_W and reshaped to
   ``(n_tiles, tile_h, tile_w, C)`` — fixed shapes, no dynamic indexing.
2. The host bins each triangle into the tiles its 2D bbox overlaps and
   emits a ``(n_tiles, M)`` array of triangle indices per tile. Indices
   are filled in OBJ order so the C++ "later-overwrites-earlier on z=="
   semantics survive across spill passes.
3. The TPU kernel ``vmap``s across all tiles. Inside each tile it
   ``vmap``s across the M triangles to produce per-triangle
   ``(z, color, mask)`` for the tile's pixels, then reduces by
   ``argmax(z)`` over the M-axis. This replaces the sequential
   z-buffer scan with a single parallel reduction — the dataflow shape
   TPU's compiler turns into MXU-resident kernels.
4. When a tile has more than M triangles the host emits multiple passes;
   the running depth buffer carries state across passes so ties between
   passes still resolve in OBJ order.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from ..odm_orthophoto_jax.OdmOrthoPhoto import (
    OdmOrthoPhoto,
    OdmOrthoPhotoException,
)

__all__ = ["OdmOrthoPhotoTPU", "OdmOrthoPhotoException"]


# Tile size for TPU. 128x128 lines up with TPU's preferred MXU tiling
# (128-lane VPU, 128x128 MXU contraction shape). Larger than the GPU
# port's 64x64 because TPU prefers fewer, fatter tensors.
TILE_H: int = 128
TILE_W: int = 128

# Max triangles processed in a single pass per tile. Tiles with more
# triangles spill into additional passes (rare for typical meshes).
MAX_TRIS_PER_TILE: int = 64


@partial(
    jax.jit,
    static_argnames=("n_channels", "total_channels", "tile_h", "tile_w",
                     "max_per_tile"),
    donate_argnums=(0, 1, 2),
)
def _render_tpu_pass(
    color_tiles: jnp.ndarray,    # (n_tiles, tile_h, tile_w, total_channels)
    alpha_tiles: jnp.ndarray,    # (n_tiles, tile_h, tile_w)
    depth_tiles: jnp.ndarray,    # (n_tiles, tile_h, tile_w)
    tile_origin_r: jnp.ndarray,  # (n_tiles,) int32 — top-left pixel row
    tile_origin_c: jnp.ndarray,  # (n_tiles,) int32 — top-left pixel col
    tri_idx: jnp.ndarray,        # (n_tiles, max_per_tile) int32
    tri_active: jnp.ndarray,     # (n_tiles, max_per_tile) bool
    all_tris_xyz: jnp.ndarray,   # (F, 3, 3) float32 — full triangle table
    all_tris_uv: jnp.ndarray,    # (F, 3, 2) float32
    texture: jnp.ndarray,        # (Ht, Wt, C)
    band_offset: jnp.ndarray,    # scalar int32
    n_channels: int,
    total_channels: int,
    tile_h: int,
    tile_w: int,
    max_per_tile: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One TPU rasterization pass.

    For every tile in parallel:
      - gather its (up to ``max_per_tile``) triangles,
      - compute per-triangle (z, color, mask) over the tile in parallel,
      - reduce by argmax z to a single winning color per pixel,
      - merge with the running color/alpha/depth tile buffers under the
        standard ``z >= depth`` test.
    """
    Ht = texture.shape[0]
    Wt = texture.shape[1]
    eps = jnp.finfo(jnp.float32).eps

    # Constant tile-local pixel offsets.
    rr = jnp.arange(tile_h, dtype=jnp.float32) + 0.5
    cc = jnp.arange(tile_w, dtype=jnp.float32) + 0.5

    def per_tile(color_t, alpha_t, depth_t, r0, c0, idx, active):
        # Pixel coordinates of this tile.
        r0f = r0.astype(jnp.float32)
        c0f = c0.astype(jnp.float32)
        gy = rr[:, None] + r0f                   # (tile_h, 1)
        gx = cc[None, :] + c0f                   # (1, tile_w)

        # Gather the M triangles assigned to this tile.
        tris_xyz = jnp.take(all_tris_xyz, idx, axis=0)  # (M, 3, 3)
        tris_uv = jnp.take(all_tris_uv, idx, axis=0)    # (M, 3, 2)

        def per_tri(v, uv, act):
            x1, x2, x3 = v[0, 0], v[1, 0], v[2, 0]
            y1, y2, y3 = v[0, 1], v[1, 1], v[2, 1]
            z1, z2, z3 = v[0, 2], v[1, 2], v[2, 2]
            u1, u2, u3 = uv[0, 0], uv[1, 0], uv[2, 0]
            vt1, vt2, vt3 = uv[0, 1], uv[1, 1], uv[2, 1]

            denom = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
            safe_denom = jnp.where(jnp.abs(denom) < 1e-30, 1.0, denom)
            l1 = ((y2 - y3) * (gx - x3) + (x3 - x2) * (gy - y3)) / safe_denom
            l2 = ((y3 - y1) * (gx - x3) + (x1 - x3) * (gy - y3)) / safe_denom
            l3 = 1.0 - l1 - l2
            inside = (l1 >= 0.0) & (l2 >= 0.0) & (l3 >= 0.0)

            abx, aby, abz = x1 - x2, y1 - y2, z1 - z2
            cbx, cby, cbz = x3 - x2, y3 - y2, z3 - z2
            nx = aby * cbz - abz * cby
            ny = abz * cbx - abx * cbz
            nz_ = abx * cby - aby * cbx
            cross_mag = jnp.sqrt(nx * nx + ny * ny + nz_ * nz_)
            is_sliver = cross_mag * 0.5 <= eps

            z = l1 * z1 + l2 * z2 + l3 * z3
            mask = inside & act & (~is_sliver)

            u_pix = l1 * u1 + l2 * u2 + l3 * u3
            v_pix = l1 * vt1 + l2 * vt2 + l3 * vt3
            s = u_pix * jnp.float32(Wt)
            t = (1.0 - v_pix) * jnp.float32(Ht)
            leftF = jnp.floor(s)
            topF = jnp.floor(t)
            dl = s - leftF
            dt_ = t - topF
            dr = 1.0 - dl
            db = 1.0 - dt_
            left = jnp.clip(leftF.astype(jnp.int32), 0, Wt - 2)
            top = jnp.clip(topF.astype(jnp.int32), 0, Ht - 2)

            tl = texture[top, left].astype(jnp.float32)
            trv = texture[top, left + 1].astype(jnp.float32)
            blv = texture[top + 1, left].astype(jnp.float32)
            brv = texture[top + 1, left + 1].astype(jnp.float32)
            color = (
                tl * (dr * db)[..., None]
                + trv * (dl * db)[..., None]
                + blv * (dr * dt_)[..., None]
                + brv * (dl * dt_)[..., None]
            )
            return z, color, mask

        # vmap over the M triangles → (M, th, tw), (M, th, tw, C), (M, th, tw)
        zs, colors, masks = jax.vmap(per_tri)(tris_xyz, tris_uv, active)

        # Argmax-z reduction across the triangle dimension. Pixels with no
        # covering triangle keep z = -inf and are filtered out by any_hit.
        z_safe = jnp.where(masks, zs, jnp.float32(-jnp.inf))
        best_idx = jnp.argmax(z_safe, axis=0)             # (th, tw)
        best_z = jnp.take_along_axis(
            z_safe, best_idx[None], axis=0
        )[0]                                              # (th, tw)
        any_hit = best_z > jnp.float32(-jnp.inf)

        # Gather the winning color per pixel.
        best_color = jnp.take_along_axis(
            colors, best_idx[None, ..., None], axis=0
        )[0]                                              # (th, tw, C)

        # Standard z-buffer merge with the running tile buffers.
        depth_pass = any_hit & (best_z >= depth_t)
        color_band = jax.lax.dynamic_slice_in_dim(
            color_t, band_offset, n_channels, axis=-1
        )
        color_band = jnp.where(depth_pass[..., None], best_color, color_band)
        color_t = jax.lax.dynamic_update_slice_in_dim(
            color_t, color_band, band_offset, axis=-1
        )
        alpha_t = jnp.where(
            depth_pass, alpha_t + jnp.float32(n_channels), alpha_t
        )
        depth_t = jnp.where(depth_pass, best_z, depth_t)
        return color_t, alpha_t, depth_t

    # vmap across all tiles in parallel — the central TPU win.
    return jax.vmap(per_tile)(
        color_tiles, alpha_tiles, depth_tiles,
        tile_origin_r, tile_origin_c,
        tri_idx, tri_active,
    )


def _bin_triangles_to_tiles(
    tris_xyz: np.ndarray,    # (F, 3, 3)
    image_height: int,
    image_width: int,
    tile_h: int,
    tile_w: int,
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """Bin triangles into image-grid tiles by their 2D bbox.

    Returns
    -------
    bins : (n_tiles, max_per_tile_total) int32
        Triangle indices per tile, packed in OBJ order; unused slots = 0.
    active : (n_tiles, max_per_tile_total) bool
        ``True`` only where bins[t, k] is a real triangle.
    n_tiles_y, n_tiles_x : int
        Tile grid dimensions (image is padded up to a multiple of
        TILE_H x TILE_W).
    max_per_tile_total : int
        The peak number of triangles assigned to any single tile.
    """
    F = tris_xyz.shape[0]
    xs = tris_xyz[..., 0]
    ys = tris_xyz[..., 1]
    x_min = np.floor(xs.min(axis=1)).astype(np.int64)
    x_max = np.ceil(xs.max(axis=1)).astype(np.int64)
    y_min = np.floor(ys.min(axis=1)).astype(np.int64)
    y_max = np.ceil(ys.max(axis=1)).astype(np.int64)

    # Cull triangles entirely outside the image.
    inside = (
        (x_min < image_width) & (x_max >= 0)
        & (y_min < image_height) & (y_max >= 0)
    )

    # Clip bbox to image bounds.
    x_min_c = np.clip(x_min, 0, image_width - 1)
    x_max_c = np.clip(x_max - 1, 0, image_width - 1)
    y_min_c = np.clip(y_min, 0, image_height - 1)
    y_max_c = np.clip(y_max - 1, 0, image_height - 1)

    ty_start = (y_min_c // tile_h).astype(np.int64)
    ty_end = (y_max_c // tile_h + 1).astype(np.int64)
    tx_start = (x_min_c // tile_w).astype(np.int64)
    tx_end = (x_max_c // tile_w + 1).astype(np.int64)

    ty_counts = np.where(inside, ty_end - ty_start, 0)
    tx_counts = np.where(inside, tx_end - tx_start, 0)
    overlaps = (ty_counts * tx_counts).astype(np.int64)
    total = int(overlaps.sum())

    n_tiles_y = (image_height + tile_h - 1) // tile_h
    n_tiles_x = (image_width + tile_w - 1) // tile_w
    n_tiles = n_tiles_y * n_tiles_x

    if total == 0:
        return (
            np.zeros((n_tiles, 1), dtype=np.int32),
            np.zeros((n_tiles, 1), dtype=bool),
            n_tiles_y, n_tiles_x, 0,
        )

    tri_idx_per_entry = np.repeat(np.arange(F, dtype=np.int64), overlaps)
    cum_start = np.cumsum(overlaps) - overlaps
    local_idx = np.arange(total, dtype=np.int64) - cum_start[tri_idx_per_entry]
    tx_per_tri = np.maximum(tx_counts[tri_idx_per_entry], 1)
    ty_local = local_idx // tx_per_tri
    tx_local = local_idx % tx_per_tri
    ty_per_entry = ty_start[tri_idx_per_entry] + ty_local
    tx_per_entry = tx_start[tri_idx_per_entry] + tx_local
    tile_idx_per_entry = (
        ty_per_entry * n_tiles_x + tx_per_entry
    ).astype(np.int64)

    # Stable lexsort keeps OBJ order within each tile. lexsort sorts by
    # the LAST key first, so tile_idx is primary, tri_idx is secondary.
    order = np.lexsort((tri_idx_per_entry, tile_idx_per_entry))
    tile_idx_sorted = tile_idx_per_entry[order]
    tri_idx_sorted = tri_idx_per_entry[order].astype(np.int32)

    counts = np.bincount(tile_idx_sorted, minlength=n_tiles)
    max_per_tile_total = int(counts.max())

    bins = np.zeros((n_tiles, max_per_tile_total), dtype=np.int32)
    active = np.zeros((n_tiles, max_per_tile_total), dtype=bool)
    prefix = np.cumsum(counts) - counts
    pos_in_tile = (
        np.arange(len(tile_idx_sorted), dtype=np.int64)
        - prefix[tile_idx_sorted]
    )
    bins[tile_idx_sorted, pos_in_tile] = tri_idx_sorted
    active[tile_idx_sorted, pos_in_tile] = True
    return bins, active, n_tiles_y, n_tiles_x, max_per_tile_total


class OdmOrthoPhotoTPU(OdmOrthoPhoto):
    """TPU-optimized variant of OdmOrthoPhoto.

    Reuses everything (arg parsing, OBJ loading, bounds, buffer init,
    TIFF writer) from the parent and only swaps the rasterization
    kernel. CLI surface and output format are identical, so this can be
    used as a drop-in replacement when running on TPU.
    """

    def _render_material(
        self,
        tris_xyz_np: np.ndarray,
        tris_uv_np: np.ndarray,
        tex_jax: jnp.ndarray,
        band_offset: jnp.ndarray,
        n_channels: int,
        total_channels: int,
        mat_label: str,
    ) -> None:
        F = tris_xyz_np.shape[0]
        if F == 0:
            return

        # --- 1. Pad image to a multiple of tile size, reshape buffers ---
        pad_h = (-self.height) % TILE_H
        pad_w = (-self.width) % TILE_W
        H_pad = self.height + pad_h
        W_pad = self.width + pad_w

        bands_dev = self.bands
        alpha_dev = self.alphaBand
        depth_dev = self.depth_
        assert bands_dev is not None and alpha_dev is not None and depth_dev is not None

        if pad_h or pad_w:
            bands_pad = jnp.pad(
                bands_dev,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode="constant",
                constant_values=0.0,
            )
            alpha_pad = jnp.pad(
                alpha_dev,
                ((0, pad_h), (0, pad_w)),
                mode="constant",
                constant_values=0.0,
            )
            depth_pad = jnp.pad(
                depth_dev,
                ((0, pad_h), (0, pad_w)),
                mode="constant",
                constant_values=-jnp.inf,
            )
        else:
            bands_pad = bands_dev
            alpha_pad = alpha_dev
            depth_pad = depth_dev

        # --- 2. Host-side tile binning ---
        bins, active, n_tiles_y, n_tiles_x, raw_max_per_tile = (
            _bin_triangles_to_tiles(
                tris_xyz_np, H_pad, W_pad, TILE_H, TILE_W,
            )
        )
        n_tiles = n_tiles_y * n_tiles_x
        if raw_max_per_tile == 0:
            return

        # Tile origin coordinates (top-left pixel of each tile).
        ty = np.arange(n_tiles_y, dtype=np.int32)
        tx = np.arange(n_tiles_x, dtype=np.int32)
        origin_r = np.repeat(ty * TILE_H, n_tiles_x).astype(np.int32)
        origin_c = np.tile(tx * TILE_W, n_tiles_y).astype(np.int32)

        # Reshape buffers from (H_pad, W_pad, …) to (n_tiles, TILE_H, TILE_W, …).
        bands_tiled = (
            bands_pad
            .reshape(n_tiles_y, TILE_H, n_tiles_x, TILE_W, total_channels)
            .transpose(0, 2, 1, 3, 4)
            .reshape(n_tiles, TILE_H, TILE_W, total_channels)
        )
        alpha_tiled = (
            alpha_pad
            .reshape(n_tiles_y, TILE_H, n_tiles_x, TILE_W)
            .transpose(0, 2, 1, 3)
            .reshape(n_tiles, TILE_H, TILE_W)
        )
        depth_tiled = (
            depth_pad
            .reshape(n_tiles_y, TILE_H, n_tiles_x, TILE_W)
            .transpose(0, 2, 1, 3)
            .reshape(n_tiles, TILE_H, TILE_W)
        )

        # --- 3. Upload triangle table and run one pass per spill chunk ---
        tris_xyz_dev = jnp.asarray(tris_xyz_np.astype(np.float32, copy=False))
        tris_uv_dev = jnp.asarray(tris_uv_np.astype(np.float32, copy=False))
        origin_r_dev = jnp.asarray(origin_r)
        origin_c_dev = jnp.asarray(origin_c)

        # Number of passes is determined by the most-crowded tile.
        n_passes = (raw_max_per_tile + MAX_TRIS_PER_TILE - 1) // MAX_TRIS_PER_TILE
        padded_width = n_passes * MAX_TRIS_PER_TILE
        if padded_width != raw_max_per_tile:
            pad_extra = padded_width - raw_max_per_tile
            bins = np.concatenate(
                [bins, np.zeros((n_tiles, pad_extra), dtype=np.int32)],
                axis=1,
            )
            active = np.concatenate(
                [active, np.zeros((n_tiles, pad_extra), dtype=bool)],
                axis=1,
            )

        pbar = tqdm(
            range(n_passes),
            desc=(
                f"{mat_label} ({F} faces, {n_tiles} tiles, "
                f"peak {raw_max_per_tile}/tile → {n_passes} pass"
                f"{'es' if n_passes != 1 else ''})"
            ),
            unit="pass",
            leave=False,
            disable=n_passes <= 1,
        )
        for p in pbar:
            lo = p * MAX_TRIS_PER_TILE
            hi = lo + MAX_TRIS_PER_TILE
            tri_idx_pass = jnp.asarray(bins[:, lo:hi])
            active_pass = jnp.asarray(active[:, lo:hi])

            bands_tiled, alpha_tiled, depth_tiled = _render_tpu_pass(
                bands_tiled,
                alpha_tiled,
                depth_tiled,
                origin_r_dev,
                origin_c_dev,
                tri_idx_pass,
                active_pass,
                tris_xyz_dev,
                tris_uv_dev,
                tex_jax,
                band_offset,
                n_channels,
                total_channels,
                TILE_H,
                TILE_W,
                MAX_TRIS_PER_TILE,
            )

        bands_tiled.block_until_ready()

        # --- 4. Un-tile, crop padding, and write back to self.* ---
        bands_pad = (
            bands_tiled
            .reshape(n_tiles_y, n_tiles_x, TILE_H, TILE_W, total_channels)
            .transpose(0, 2, 1, 3, 4)
            .reshape(H_pad, W_pad, total_channels)
        )
        alpha_pad = (
            alpha_tiled
            .reshape(n_tiles_y, n_tiles_x, TILE_H, TILE_W)
            .transpose(0, 2, 1, 3)
            .reshape(H_pad, W_pad)
        )
        depth_pad = (
            depth_tiled
            .reshape(n_tiles_y, n_tiles_x, TILE_H, TILE_W)
            .transpose(0, 2, 1, 3)
            .reshape(H_pad, W_pad)
        )

        if pad_h or pad_w:
            self.bands = bands_pad[: self.height, : self.width, :]
            self.alphaBand = alpha_pad[: self.height, : self.width]
            self.depth_ = depth_pad[: self.height, : self.width]
        else:
            self.bands = bands_pad
            self.alphaBand = alpha_pad
            self.depth_ = depth_pad
