"""CLI entry — mirrors src/main.cpp and odm_orthophoto_jax.main."""

from __future__ import annotations

import sys

from .OdmOrthoPhoto import OdmOrthoPhotoTPU


def main() -> int:
    return OdmOrthoPhotoTPU().run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
