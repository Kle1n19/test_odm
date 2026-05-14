"""Mirrors src/Logger.{hpp,cpp}.

Buffered stream that optionally echoes to stdout. ``operator<<`` is rendered
as Python's ``__lshift__`` so the C++-style chained syntax ``log << "a" << b``
keeps working.
"""

from __future__ import annotations

import io
import sys


class Logger:
    def __init__(self, is_printing_in_cout: bool = True):
        self._is_printing_in_cout = is_printing_in_cout
        self._stream = io.StringIO()

    def __lshift__(self, msg) -> "Logger":
        text = str(msg)
        if self._is_printing_in_cout:
            sys.stdout.write(text)
            sys.stdout.flush()
        self._stream.write(text)
        return self

    def is_printing_in_cout(self) -> bool:
        return self._is_printing_in_cout

    def set_is_printing_in_cout(self, flag: bool) -> None:
        self._is_printing_in_cout = flag

    def print(self, file_path: str) -> None:
        with open(file_path, "w") as f:
            f.write(self._stream.getvalue())
