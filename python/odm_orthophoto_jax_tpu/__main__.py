"""Entry point: ``python -m odm_orthophoto_jax_tpu``."""

from __future__ import annotations

import sys

from .main import main


if __name__ == "__main__":
    sys.exit(main())
