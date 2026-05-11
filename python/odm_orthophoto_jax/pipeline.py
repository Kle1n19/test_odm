"""End-to-end orchestration — Python equivalent of ``createOrthoPhoto``.

Mirrors the C++ flow at OdmOrthoPhoto.cpp:30-65 (``run``) and
OdmOrthoPhoto.cpp:337-623 (``createOrthoPhoto``).
"""

from __future__ import annotations

import math
import sys
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from .cli import Args, CliError, HELP_TEXT, parse_args
from .geometry import (
    Bounds,
    apply_transform,
    compute_bounds,
    expand_per_face,
    roi_transform,
)
from .logger import Logger
from .obj_loader import Mesh, load_obj
from .output import write_corner_file, write_tiff
from .rasterizer import active_backend, make_initial_buffers, render_material
from .texture import MAX_VALUE, Texture, load_texture


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _band_descriptions(bands_order: str) -> list[str]:
    return [item.strip() for item in bands_order.split(",") if item.strip()]


def _gather_triangles(
    f_idx: np.ndarray,
    verts_expanded: np.ndarray,
    uvs_expanded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(triangles_xyz, triangles_uv)`` for the faces in ``f_idx``."""
    if f_idx.size == 0:
        return (
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3, 2), dtype=np.float32),
        )
    base = f_idx[:, None] * 3 + np.arange(3, dtype=np.int32)[None, :]
    flat = base.reshape(-1)
    tris_xyz = verts_expanded[flat].reshape(-1, 3, 3)
    tris_uv = uvs_expanded[flat].reshape(-1, 3, 2)
    return tris_xyz.astype(np.float32, copy=False), tris_uv.astype(np.float32, copy=False)


def _world_to_pixel(vertices: np.ndarray, bounds: Bounds, resolution: float) -> np.ndarray:
    """Apply ROI transform, returning vertices in pixel space."""
    M = roi_transform(bounds.xmin, bounds.ymax, resolution)
    return apply_transform(vertices, M)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def create_orthophoto(args: Args, log: Logger | None = None) -> int:
    log = log or Logger(print_to_cout=args.verbose)

    if not args.input_files:
        raise ValueError("Failed to create ortho photo, no texture meshes given.")

    log(f"Rasterizer backend: {active_backend()} (JAX default: {jax.default_backend()})\n")

    band_descriptions = _band_descriptions(args.bands_order)

    color = alpha = depth = None
    bounds: Bounds | None = None
    width = height = 0
    texture_depth: str | None = None
    current_band_index = 0

    for file_index, input_file in enumerate(args.input_files):
        log(f"Reading mesh file... {input_file}\n")
        mesh = load_obj(input_file)
        log("Mesh file read.\n\n")

        b = compute_bounds(mesh.vertices)
        log(f"Model bounds x : {b.xmin} -> {b.xmax}\n")
        log(f"Model bounds y : {b.ymin} -> {b.ymax}\n")

        if bounds is None:
            bounds = b
        elif (b.xmin, b.xmax, b.ymin, b.ymax) != (
            bounds.xmin,
            bounds.xmax,
            bounds.ymin,
            bounds.ymax,
        ):
            raise ValueError("Bounds between models must all match, but they don't.")

        x_diff = bounds.xmax - bounds.xmin
        y_diff = bounds.ymax - bounds.ymin
        log(f"Model area : {x_diff * y_diff}m2\n")

        height = max(int(math.ceil(args.resolution * y_diff)), 1)
        width = max(int(math.ceil(args.resolution * x_diff)), 1)
        log(f"Model resolution, width x height : {width}x{height}\n")

        # Pre-compute per-vertex/uv arrays in pixel space (one expansion per file).
        verts_pix = _world_to_pixel(mesh.vertices, bounds, args.resolution)
        # Build f-major arrays where each face owns 3 verts + 3 uvs (no shared
        # indexing in the JAX kernel).
        verts_expanded = np.zeros((3 * mesh.n_faces, 3), dtype=np.float32)
        uvs_expanded = np.zeros((3 * mesh.n_faces, 2), dtype=np.float32)
        if mesh.n_faces:
            v_idx = mesh.f2v.reshape(-1)
            v_idx_clamped = np.clip(v_idx, 0, max(mesh.n_vertices - 1, 0))
            verts_expanded[:] = verts_pix[v_idx_clamped]

            vt_idx = mesh.f2vt.reshape(-1)
            valid = (vt_idx >= 0) & (vt_idx < mesh.n_uvs)
            vt_idx_clamped = np.where(valid, vt_idx, 0)
            uvs_expanded[:] = (
                mesh.uvs[vt_idx_clamped] if mesh.n_uvs else np.zeros((vt_idx.size, 2), dtype=np.float32)
            )
            uvs_expanded[~valid] = 0.0

        log("Translating and scaling mesh...\n")
        log(".. mesh translated and scaled.\n\n")
        log("Rendering the ortho photo...\n")

        # First file initialises the full set of buffers based on the texture
        # bit-depth seen for material 0.
        for material_index, material in enumerate(tqdm(mesh.materials, desc=f"File {file_index+1}/{len(args.input_files)} materials", unit="mat", leave=True)):
            texture = load_texture(material.tex_file)
            if texture is None:
                log(
                    "Material texture could not be read:\n"
                    f"{material.tex_file}\n"
                    "Could not be read as image, does the file exist?\n"
                )
                continue

            if texture_depth is None:
                texture_depth = texture.depth

            # We require all input files to share a bit depth; convert outliers.
            tex_image = _convert_texture_dtype(texture, texture_depth)
            channels = tex_image.shape[2]

            if color is None:
                # Allocate buffers sized to the first material we successfully load.
                # The total number of color channels equals the band order length
                # (matches C++: bands map to a global allocation, alpha tracks hits).
                total_channels = max(len(band_descriptions), channels)
                color, alpha, depth = make_initial_buffers(
                    height, width, total_channels, MAX_VALUE[texture_depth]
                )

            f_idx = mesh.faces_per_material[material_index]
            tris_xyz, tris_uv = _gather_triangles(f_idx, verts_expanded, uvs_expanded)
            if tris_xyz.shape[0] == 0:
                continue

            # Keep texture in native dtype — the kernel casts to fp32 only for
            # the four bilinear taps. Saves 4x memory bandwidth for uint8.
            tex_jax = jnp.asarray(tex_image)

            # Slice the active range of channels so each material writes into
            # its own band slot.
            channel_slice = slice(current_band_index, current_band_index + channels)
            sub_color = color[:, :, channel_slice]
            sub_color, alpha, depth = render_material(
                sub_color,
                alpha,
                depth,
                tris_xyz,
                tris_uv,
                tex_jax,
                height=height,
                width=width,
            )
            color = color.at[:, :, channel_slice].set(sub_color)
            log(f"Material {material_index} rendered.\n")

        log("... model rendered\n\n")

        if texture is not None:
            current_band_index += channels  # type: ignore[possibly-undefined]

    if color is None or texture_depth is None:
        raise ValueError("Unsupported bit depth value: -1")

    log(f"Writing ortho photo to {args.output_file}\n")
    write_tiff(
        args.output_file,
        np.asarray(color),
        np.asarray(alpha),
        texture_depth,
        band_descriptions,
    )

    if args.output_corner_file and bounds is not None:
        log(f"Writing corner coordinates to {args.output_corner_file}\n")
        write_corner_file(
            args.output_corner_file,
            bounds.xmin,
            bounds.ymin,
            bounds.xmax,
            bounds.ymax,
        )

    log("Orthophoto generation done.\n")
    return 0


def _convert_texture_dtype(texture: Texture, target_depth: str) -> np.ndarray:
    """Best-effort dtype conversion (parity with OdmOrthoPhoto.cpp:512-528)."""
    src = texture.image
    if texture.depth == target_depth:
        return src
    if texture.depth == "u8" and target_depth == "u16":
        return (src.astype(np.uint16) * 257)  # 65535/255 ≈ 257
    if texture.depth == "u16" and target_depth == "u8":
        return (src.astype(np.float32) * (255.0 / 65535.0)).astype(np.uint8)
    raise ValueError(
        f"Unknown conversion from {texture.depth} to {target_depth}"
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def run(argv: Sequence[str]) -> int:
    try:
        args = parse_args(argv)
    except CliError as exc:
        sys.stderr.write(f"Error: {exc}\n{HELP_TEXT}")
        return 2

    if args.help_requested:
        sys.stdout.write(HELP_TEXT)
        if not args.input_files or args.resolution <= 0:
            return 0

    log = Logger(print_to_cout=args.verbose)
    try:
        rc = create_orthophoto(args, log)
    except Exception as exc:  # noqa: BLE001 - mirror C++ catch-all
        log.set_is_printing_in_cout(True)
        log(f"Error in OdmOrthoPhoto:\n{exc}\n")
        if args.log_file:
            log.dump_to_file(args.log_file)
        return 1

    if args.log_file:
        log.dump_to_file(args.log_file)
    return rc
