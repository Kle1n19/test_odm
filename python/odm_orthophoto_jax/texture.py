"""Texture image loading.

Uses OpenCV with ``IMREAD_ANYDEPTH | IMREAD_UNCHANGED`` to match the C++
loader (``OdmOrthoPhoto.cpp:501``). 3-channel textures are converted from
BGR to RGB.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# Map numpy dtype to a short identifier used throughout the pipeline.
DTYPE_TO_DEPTH: dict[np.dtype, str] = {
    np.dtype(np.uint8): "u8",
    np.dtype(np.uint16): "u16",
    np.dtype(np.float32): "f32",
}


@dataclass(frozen=True)
class Texture:
    """Decoded texture image."""

    image: np.ndarray  # (H, W, C) — channels-last
    depth: str         # "u8" | "u16" | "f32"

    @property
    def channels(self) -> int:
        if self.image.ndim == 2:
            return 1
        return int(self.image.shape[2])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


def load_texture(path: str | Path) -> Texture | None:
    """Load a texture image, returning ``None`` if the path is empty or invalid."""

    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None

    img = cv2.imread(str(p), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_UNCHANGED)
    if img is None:
        return None

    # Ensure HWC layout. Grayscale is loaded as 2D; promote to 3D for uniformity.
    if img.ndim == 2:
        img = img[:, :, None]

    # OpenCV loads BGR → switch to RGB for 3-channel.
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)

    dtype = img.dtype
    depth = DTYPE_TO_DEPTH.get(np.dtype(dtype))
    if depth is None:
        raise ValueError(f"Unsupported texture dtype: {dtype}")

    return Texture(image=np.ascontiguousarray(img), depth=depth)


# Maximum value per supported depth (used to fill colour bands and the alpha
# threshold value, mirroring ``maxRange<T>`` in the C++ tool).
MAX_VALUE: dict[str, float] = {
    "u8": float(np.iinfo(np.uint8).max),
    "u16": float(np.iinfo(np.uint16).max),
    "f32": 1.0,
}

NUMPY_DTYPE: dict[str, np.dtype] = {
    "u8": np.dtype(np.uint8),
    "u16": np.dtype(np.uint16),
    "f32": np.dtype(np.float32),
}
