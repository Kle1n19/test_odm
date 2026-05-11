"""Side-by-side timing harness for the C++ binary and the JAX pipeline.

Usage::

    python -m odm_orthophoto_jax.benchmark --obj ../capsule.obj --resolution 100 \
        --cpp ../build/odm_orthophoto

Run with ``--warmup`` to discount the first JAX JIT compile from the timed run.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import jax
import numpy as np
import tifffile

from .cli import Args
from .pipeline import create_orthophoto


def _time_cpp(binary: Path, obj: Path, resolution: float, output: Path) -> float:
    cmd = [
        str(binary),
        "-inputFiles",
        str(obj),
        "-resolution",
        str(resolution),
        "-outputFile",
        str(output),
    ]
    start = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True)
    return time.perf_counter() - start


def _time_python(obj: Path, resolution: float, output: Path, warmup: bool) -> float:
    args = Args(
        input_files=[str(obj)],
        output_file=str(output),
        resolution=resolution,
    )
    if warmup:
        # JIT compiles per tile-size bucket, and bucket distribution depends on
        # resolution — so we warm at the same resolution to ensure all kernels
        # the timed run will hit are already compiled.
        warm = Args(
            input_files=[str(obj)],
            output_file=str(output.with_suffix(".warm.tif")),
            resolution=resolution,
        )
        create_orthophoto(warm)
        jax.block_until_ready(np.asarray(0.0))

    start = time.perf_counter()
    create_orthophoto(args)
    jax.block_until_ready(np.asarray(0.0))
    return time.perf_counter() - start


def _diff_summary(cpp_path: Path, py_path: Path) -> dict[str, float]:
    cp = tifffile.imread(cpp_path)
    py = tifffile.imread(py_path)
    if cp.shape != py.shape:
        return {"shape_mismatch": 1.0}
    cp_alpha = cp[..., -1]
    py_alpha = py[..., -1]
    mask = (cp_alpha > 0) & (py_alpha > 0)
    rgb_diff = np.abs(cp[..., :3].astype(int) - py[..., :3].astype(int))
    return {
        "alpha_match_pct": float(np.mean(cp_alpha == py_alpha) * 100),
        "mean_rgb_abs_diff": float(rgb_diff[mask].mean()) if mask.any() else 0.0,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--obj", required=True, type=Path)
    p.add_argument("--resolution", required=True, type=float)
    p.add_argument("--cpp", type=Path, default=None,
                   help="Path to C++ binary; if omitted, only the JAX run is timed.")
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp"))
    args = p.parse_args()

    py_out = args.out_dir / "bench_python.tif"
    if args.warmup:
        print("Warming up JAX JIT (first run compiles kernels, not counted)...")
    print("Running Python+JAX pipeline...")
    py_t = _time_python(args.obj, args.resolution, py_out, warmup=args.warmup)
    print(f"Python+JAX: {py_t:.3f}s  → {py_out}")

    if args.cpp is not None:
        cpp_out = args.out_dir / "bench_cpp.tif"
        print("Running C++ pipeline...")
        cpp_t = _time_cpp(args.cpp, args.obj, args.resolution, cpp_out)
        print(f"C++       : {cpp_t:.3f}s  → {cpp_out}")
        print("Comparing outputs...")
        for k, v in _diff_summary(cpp_out, py_out).items():
            print(f"  {k}: {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
