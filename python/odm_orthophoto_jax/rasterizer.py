"""Backend-aware rasterizer dispatch.

At import time we inspect ``jax.default_backend()`` and route ``render_material``
/ ``make_initial_buffers`` to the appropriate implementation:

- ``"gpu"`` / ``"cpu"`` → :mod:`rasterizer_gpu` — bbox-tile kernels with
  ``dynamic_slice`` / ``dynamic_update_slice`` (works well on real partial-
  buffer hardware).
- ``"tpu"`` → :mod:`rasterizer_tpu` — full-image vmap-batched kernel with
  argmax-z reduction (TPU's MXU/VPU pipeline prefers dense static-shape ops).

The two backends share an algorithmic core (barycentric inside test, 3D
sliver test, bilinear sampling, V-flip) and produce visually-equivalent
output. Override via the ``ODM_RASTERIZER_BACKEND`` env var (e.g.
``ODM_RASTERIZER_BACKEND=gpu`` to force the GPU kernel even when JAX
reports a different default).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import jax

from . import rasterizer_gpu, rasterizer_tpu

if TYPE_CHECKING:
    import jax.numpy as jnp
    import numpy as np


def _select_backend_module():
    """Return the module providing ``render_material`` for the current device."""
    override = os.environ.get("ODM_RASTERIZER_BACKEND", "").lower()
    if override in ("tpu",):
        return rasterizer_tpu
    if override in ("gpu", "cuda", "cpu"):
        return rasterizer_gpu

    backend = jax.default_backend().lower()
    if backend == "tpu":
        return rasterizer_tpu
    return rasterizer_gpu


_BACKEND = _select_backend_module()


def render_material(*args, **kwargs):
    return _BACKEND.render_material(*args, **kwargs)


def make_initial_buffers(*args, **kwargs):
    return _BACKEND.make_initial_buffers(*args, **kwargs)


def active_backend() -> str:
    """Name of the rasterizer module currently in use (for logging/debug)."""
    return _BACKEND.__name__
