"""CLI parsing — mirrors ``OdmOrthoPhoto::parseArguments``.

The C++ tool uses single-dash flags (`-inputFiles`, `-resolution`, ...). We hand-
parse to keep that surface identical instead of using ``argparse`` (which would
force `--double-dash`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


HELP_TEXT = """\
odm_orthophoto

Purpose
Create an orthograpical photo from an oriented textured mesh.

Usage:
The program requires a path to an input OBJ mesh file and a resolution, as pixels/m. All other input parameters are optional.

The following flags are available
Call the program with flag "-help", or without parameters to print this message, or check any generated log file.
Call the program with flag "-verbose", to print log messages in the standard output stream as well as in the log file.

Parameters are specified as: "-<argument name> <argument>", (without <>), and the following parameters are configureable:
"-inputFiles <path>[,<path2>,<path3>,...]" (mandatory)
"Input obj files that must contain a textured mesh.

"-outputFile <path>" (optional, default: ortho.tif)
"Target file in which the orthophoto is saved.

"-outputCornerFile <path>" (optional)
"Target text file for boundary corner points, written as "xmin ymin xmax ymax".

"-resolution <pixels/m>" (mandatory)
"The number of pixels used per meter.

"-bands red,green,blue,[...]" (optional)
"Naming of bands to assign color interpolation values when creating output TIFF.
"""


@dataclass
class Args:
    input_files: list[str] = field(default_factory=list)
    output_file: str = "ortho.tif"
    output_corner_file: str = ""
    resolution: float = 0.0
    bands_order: str = "red,green,blue"
    verbose: bool = False
    log_file: str = ""
    help_requested: bool = False


class CliError(ValueError):
    """Argument parsing errors."""


def parse_args(argv: Sequence[str]) -> Args:
    """Parse a C++-style argument vector (``argv[0]`` is the program name)."""

    args = Args()
    args.log_file = f"{argv[0]}_log.txt" if argv else "odm_orthophoto_jax_log.txt"

    if len(argv) <= 1:
        args.help_requested = True
        return args

    i = 1
    n = len(argv)
    while i < n:
        flag = argv[i]
        if flag == "-help":
            args.help_requested = True
            i += 1
            continue
        if flag == "-verbose":
            args.verbose = True
            i += 1
            continue

        # All remaining flags take exactly one value.
        if i + 1 >= n:
            raise CliError(
                f"Argument '{flag}' expects 1 more input following it, but no more inputs were provided."
            )
        value = argv[i + 1]
        if flag == "-resolution":
            try:
                args.resolution = float(value)
            except ValueError as exc:
                raise CliError(f"Argument '{flag}' has a bad value '{value}'.") from exc
        elif flag == "-inputFiles":
            args.input_files = [item for item in value.split(",") if item]
        elif flag == "-outputFile":
            args.output_file = value
        elif flag == "-outputCornerFile":
            args.output_corner_file = value
        elif flag == "-bands":
            args.bands_order = value
        elif flag == "-logFile":
            args.log_file = value
        else:
            raise CliError(f"Unrecognised argument '{flag}'")
        i += 2

    return args
