"""TPU-optimized JAX port of ODM orthophoto rasterizer.

This package mirrors the public surface of :mod:`odm_orthophoto_jax` but
uses a different rasterization strategy tuned for TPU MXU/VPU traits:

- fixed image-grid tiles (no ``dynamic_slice`` per triangle),
- ``vmap`` across all tiles instead of a Python or fori_loop sweep,
- ``vmap`` across each tile's triangles + argmax-z reduction instead of a
  sequential z-buffer overwrite scan,
- multi-pass spilling when a tile has more triangles than the static cap,
  with the running depth buffer carrying state across passes.

For the original GPU-optimized version see :mod:`odm_orthophoto_jax`.
"""

from .OdmOrthoPhoto import OdmOrthoPhotoTPU, OdmOrthoPhotoException

__all__ = ["OdmOrthoPhotoTPU", "OdmOrthoPhotoException"]
__version__ = "0.1.0"
