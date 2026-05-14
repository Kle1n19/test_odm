"""Mirrors src/main.cpp."""

from __future__ import annotations

import sys

from .OdmOrthoPhoto import OdmOrthoPhoto


def main() -> int:
    orthoPhotoGenerator = OdmOrthoPhoto()
    return orthoPhotoGenerator.run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
