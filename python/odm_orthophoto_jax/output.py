"""TIFF output + corner-file writing.

The C++ tool uses GDAL with explicit per-band colour interpretations and
descriptions. We use ``tifffile`` (a pure-Python TIFF writer) which can attach
descriptive band names via ``ExtraSamples`` and ``Software`` tags — sufficient
for visual equivalence even though GDAL-specific metadata is omitted.

Mirrors:
- ``OdmOrthoPhoto::saveTIFF`` (lines 230-288)
- ``OdmOrthoPhoto::finalizeAlphaBand`` (lines 323-334)
- corner-file write block (lines 608-622)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from .texture import MAX_VALUE, NUMPY_DTYPE


PHOTOMETRIC_RGB = 2  # tifffile photometric tag for RGB


def finalize_alpha(alpha: np.ndarray, n_color_channels: int, depth: str) -> np.ndarray:
    """Threshold accumulator alpha into a binary mask (255 / 0 — or dtype max)."""
    max_val = MAX_VALUE[depth]
    out = np.where(alpha >= n_color_channels, max_val, 0.0)
    return out.astype(NUMPY_DTYPE[depth])


def write_tiff(
    path: str | Path,
    color: np.ndarray,        # (H, W, C) float32 accumulator
    alpha: np.ndarray,        # (H, W) float32 accumulator
    depth: str,               # "u8" | "u16" | "f32"
    band_descriptions: list[str],
) -> None:
    """Write the accumulated buffers as a multi-band TIFF.

    The last band is always the finalised alpha mask.
    """
    n_color = color.shape[2]
    finalized_alpha = finalize_alpha(alpha, n_color, depth)
    target_dtype = NUMPY_DTYPE[depth]

    color_u = np.clip(color, 0.0, MAX_VALUE[depth]).astype(target_dtype, copy=False)
    out = np.concatenate([color_u, finalized_alpha[..., None]], axis=2)

    extratags = []
    if band_descriptions:
        # GDAL recognises the "TIFFTAG_GDAL_METADATA" tag (id 42112) for per-band
        # descriptions. Other readers (PIL, tifffile) ignore it gracefully.
        items = []
        for i, name in enumerate(band_descriptions[:n_color]):
            items.append(
                f'<Item name="DESCRIPTION" sample="{i}" role="description">{name}</Item>'
            )
        items.append(
            f'<Item name="DESCRIPTION" sample="{n_color}" role="description">alpha</Item>'
        )
        meta = "<GDALMetadata>" + "".join(items) + "</GDALMetadata>\x00"
        extratags.append((42112, "s", 0, meta, True))

    tifffile.imwrite(
        str(path),
        out,
        photometric="rgb" if n_color in (3, 4) else "minisblack",
        extrasamples=("UNASSALPHA",),
        extratags=extratags,
        compression=None,
    )


def write_corner_file(path: str | Path, xmin: float, ymin: float, xmax: float, ymax: float) -> None:
    """Write the bounding rectangle in scientific notation, 17-digit precision.

    Format: ``"xmin ymin xmax ymax"`` (matches OdmOrthoPhoto.cpp:617-619).
    """
    fmt = "{:.17e}"
    line = " ".join(fmt.format(v) for v in (xmin, ymin, xmax, ymax))
    Path(path).write_text(line)
