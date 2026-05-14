"""JAX port of src/odm_orthophoto.

The package mirrors the three C++ source files at src/:

- :mod:`OdmOrthoPhoto` — the main class (was OdmOrthoPhoto.{hpp,cpp})
- :mod:`Logger` — logging utility (was Logger.{hpp,cpp})
- :mod:`main` — entry point (was main.cpp)
"""

from .OdmOrthoPhoto import OdmOrthoPhoto, OdmOrthoPhotoException
from .Logger import Logger

__all__ = ["OdmOrthoPhoto", "OdmOrthoPhotoException", "Logger"]
__version__ = "0.1.0"
