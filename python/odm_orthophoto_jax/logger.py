"""Mirrors ``Logger.{hpp,cpp}``: buffered messages with optional cout mirroring."""

from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path


class Logger:
    """In-memory log buffer that can also stream to stdout."""

    def __init__(self, print_to_cout: bool = False) -> None:
        self._buffer = StringIO()
        self._print_to_cout = print_to_cout

    def set_is_printing_in_cout(self, value: bool) -> None:
        self._print_to_cout = value

    def write(self, message: str) -> None:
        self._buffer.write(message)
        if self._print_to_cout:
            sys.stdout.write(message)
            sys.stdout.flush()

    def __call__(self, message: object) -> "Logger":
        self.write(str(message))
        return self

    def newline(self) -> None:
        self.write("\n")

    def dump_to_file(self, path: str | Path) -> None:
        Path(path).write_text(self._buffer.getvalue())
