"""Benchmark harness for the JAX port vs the C++ binary.

Runs each input OBJ once with the C++ baseline and twice with the JAX port
(cold + warm, to separate the JIT compilation cost from steady-state work).
Reports wall-time, alpha-mask IoU, and mean RGB delta on covered pixels.

Usage
-----
::

    python -m odm_orthophoto_jax.benchmark \
        --resolution 200 \
        --cpp ./build/odm_orthophoto \
        capsule.obj files/odm_textured_model_geo.obj
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import tifffile
from tqdm import tqdm

from .OdmOrthoPhoto import OdmOrthoPhoto


def _run_cpp(cpp_bin: Path, obj: Path, resolution: float, out_tif: Path) -> float:
    t0 = time.perf_counter()
    subprocess.run(
        [
            str(cpp_bin),
            "-inputFiles", str(obj),
            "-resolution", str(resolution),
            "-outputFile", str(out_tif),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return time.perf_counter() - t0


def _run_jax(obj: Path, resolution: float, out_tif: Path) -> float:
    t0 = time.perf_counter()
    rc = OdmOrthoPhoto().run([
        "odm_orthophoto_jax",
        "-inputFiles", str(obj),
        "-resolution", str(resolution),
        "-outputFile", str(out_tif),
    ])
    if rc != 0:
        raise RuntimeError(f"JAX run failed with rc={rc}")
    return time.perf_counter() - t0


def _compare(cpp_tif: Path, jax_tif: Path) -> Tuple[Tuple[int, ...], float, float]:
    a = tifffile.imread(str(cpp_tif))
    b = tifffile.imread(str(jax_tif))
    if a.shape != b.shape:
        raise RuntimeError(f"shape mismatch: cpp={a.shape} jax={b.shape}")
    alpha_a = a[..., -1] > 0
    alpha_b = b[..., -1] > 0
    union = (alpha_a | alpha_b).sum()
    iou = 1.0 if union == 0 else float((alpha_a & alpha_b).sum() / union)
    covered = alpha_a & alpha_b
    if covered.any():
        delta = float(
            np.abs(
                a[..., :-1].astype(np.int32) - b[..., :-1].astype(np.int32)
            )[covered].mean()
        )
    else:
        delta = 0.0
    return tuple(a.shape), iou, delta


def _human(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.3f} s"


def benchmark(
    objs: Iterable[Path],
    resolution: float,
    cpp_bin: Optional[Path],
    warmup: bool,
) -> int:
    fmt = "{:<40s}  {:>10s}  {:>10s}  {:>10s}  {:>10s}  {:>7s}  {:>9s}"
    print(
        fmt.format(
            "input",
            "C++",
            "JAX cold",
            "JAX warm",
            "speedup*",
            "α IoU",
            "ΔRGB",
        )
    )
    print("-" * 110)

    # Warm the JAX import + kernel cache once so the first per-file measurement
    # isn't polluted by import-time work (it stays in JIT-cache-miss territory
    # only for the first triangle-count signature anyway).
    if warmup and objs:
        first = next(iter(objs))
        with tempfile.TemporaryDirectory() as tmp:
            try:
                _run_jax(first, resolution, Path(tmp) / "warmup.tif")
            except Exception:
                pass

    rc_summary = 0
    objs = list(objs)
    outer = tqdm(objs, desc="Benchmarking", unit="obj", disable=len(objs) <= 1)
    for obj in outer:
        outer.set_postfix_str(str(obj))
        if not obj.exists():
            print(f"{obj}: missing — skipped")
            rc_summary = 1
            continue
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cpp_tif = tmp / "cpp.tif"
            jax_cold = tmp / "jax_cold.tif"
            jax_warm = tmp / "jax_warm.tif"

            t_cpp = (
                _run_cpp(cpp_bin, obj, resolution, cpp_tif) if cpp_bin else float("nan")
            )
            t_cold = _run_jax(obj, resolution, jax_cold)
            t_warm = _run_jax(obj, resolution, jax_warm)

            if cpp_bin and cpp_tif.exists():
                shape, iou, delta = _compare(cpp_tif, jax_warm)
                speedup = (
                    f"{t_cpp / t_warm:.2f}x" if t_warm > 0 else "—"
                )
                iou_s = f"{iou:.4f}"
                delta_s = f"{delta:.3f}"
            else:
                speedup = "—"
                iou_s = "—"
                delta_s = "—"

            print(
                fmt.format(
                    str(obj),
                    _human(t_cpp) if cpp_bin else "—",
                    _human(t_cold),
                    _human(t_warm),
                    speedup,
                    iou_s,
                    delta_s,
                )
            )

    print()
    print("* speedup = C++ wall time / JAX warm wall time (>1 means JAX is faster)")
    return rc_summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="odm_orthophoto_jax.benchmark",
        description="Benchmark the JAX port against the C++ binary on one or more OBJ files.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="OBJ files to benchmark (one row per file).",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=200.0,
        help="Pixels per meter (passed through to both binaries).",
    )
    parser.add_argument(
        "--cpp",
        type=Path,
        default=Path("build/odm_orthophoto"),
        help=(
            "Path to the C++ odm_orthophoto binary. Pass '' to skip the C++ "
            "baseline and only time the JAX port."
        ),
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the dedicated warmup pass before the measured runs.",
    )
    args = parser.parse_args(argv)

    # Treat the C++ baseline as enabled only if --cpp points at a real,
    # executable file. Empty strings, missing paths, and directories (e.g.
    # Path("") → ".") all degrade gracefully to "JAX-only" mode rather than
    # blowing up with a confusing PermissionError mid-run.
    raw = str(args.cpp).strip() if args.cpp is not None else ""
    cpp_bin: Optional[Path] = None
    if raw and raw != ".":
        p = Path(raw)
        if p.is_file() and os.access(p, os.X_OK):
            cpp_bin = p
        else:
            print(
                f"warning: C++ binary not usable at {p} "
                f"(exists={p.exists()}, is_file={p.is_file()}, "
                f"executable={p.exists() and os.access(p, os.X_OK)}); "
                "skipping baseline",
                file=sys.stderr,
            )

    return benchmark(args.inputs, args.resolution, cpp_bin, warmup=not args.no_warmup)


if __name__ == "__main__":
    sys.exit(main())
