"""Side-by-side parity test against the C++ ``odm_orthophoto`` binary.

Skipped automatically when the C++ binary is not present at
``<repo>/build/odm_orthophoto``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile


REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = Path(__file__).resolve().parents[1]
CPP_BIN = REPO_ROOT / "build" / "odm_orthophoto"
CAPSULE_OBJ = REPO_ROOT / "capsule.obj"
ODM_OBJ = REPO_ROOT / "files" / "odm_textured_model_geo.obj"


def _have_cpp() -> bool:
    return CPP_BIN.exists() and CPP_BIN.is_file()


def _have_capsule() -> bool:
    return CAPSULE_OBJ.exists()


def _have_odm() -> bool:
    return ODM_OBJ.exists()


def _run_cpp(obj: Path, resolution: float, out_tif: Path, out_corners: Path) -> None:
    subprocess.run(
        [
            str(CPP_BIN),
            "-inputFiles", str(obj),
            "-resolution", str(resolution),
            "-outputFile", str(out_tif),
            "-outputCornerFile", str(out_corners),
        ],
        check=True,
        cwd=str(REPO_ROOT),
    )


def _run_jax(obj: Path, resolution: float, out_tif: Path, out_corners: Path) -> None:
    env = os.environ.copy()
    extra = str(PYTHON_ROOT)
    env["PYTHONPATH"] = f"{extra}:{env.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run(
        [
            sys.executable, "-m", "odm_orthophoto_jax",
            "-inputFiles", str(obj),
            "-resolution", str(resolution),
            "-outputFile", str(out_tif),
            "-outputCornerFile", str(out_corners),
        ],
        check=True,
        cwd=str(REPO_ROOT),
        env=env,
    )


def _compare(cpp_tif: Path, jax_tif: Path) -> tuple[float, float]:
    a = tifffile.imread(str(cpp_tif))
    b = tifffile.imread(str(jax_tif))
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    alpha_a = a[..., -1] > 0
    alpha_b = b[..., -1] > 0
    union = (alpha_a | alpha_b).sum()
    if union == 0:
        iou = 1.0
    else:
        iou = float((alpha_a & alpha_b).sum() / union)
    covered = alpha_a & alpha_b
    if covered.any():
        delta = float(
            np.abs(a[..., :-1].astype(np.int32) - b[..., :-1].astype(np.int32))[covered].mean()
        )
    else:
        delta = 0.0
    return iou, delta


@pytest.mark.skipif(not _have_cpp(), reason="C++ binary not built at build/odm_orthophoto")
@pytest.mark.skipif(not _have_capsule(), reason="capsule.obj missing from repo")
def test_capsule_parity(tmp_path: Path) -> None:
    cpp_tif = tmp_path / "capsule_cpp.tif"
    jax_tif = tmp_path / "capsule_jax.tif"
    cpp_cnr = tmp_path / "capsule_cpp.corners"
    jax_cnr = tmp_path / "capsule_jax.corners"

    _run_cpp(CAPSULE_OBJ, 200.0, cpp_tif, cpp_cnr)
    _run_jax(CAPSULE_OBJ, 200.0, jax_tif, jax_cnr)

    iou, delta = _compare(cpp_tif, jax_tif)
    assert iou >= 0.99, f"alpha IoU too low: {iou}"
    assert delta <= 2.0, f"mean RGB delta on covered pixels too high: {delta}"

    # Corner files should match exactly (same float formatting).
    assert cpp_cnr.read_text().strip() == jax_cnr.read_text().strip()


@pytest.mark.slow
@pytest.mark.skipif(not _have_cpp(), reason="C++ binary not built")
@pytest.mark.skipif(not _have_odm(), reason="files/odm_textured_model_geo.obj missing")
def test_odm_textured_model_parity(tmp_path: Path) -> None:
    cpp_tif = tmp_path / "odm_cpp.tif"
    jax_tif = tmp_path / "odm_jax.tif"
    cpp_cnr = tmp_path / "odm_cpp.corners"
    jax_cnr = tmp_path / "odm_jax.corners"

    _run_cpp(ODM_OBJ, 50.0, cpp_tif, cpp_cnr)
    _run_jax(ODM_OBJ, 50.0, jax_tif, jax_cnr)

    iou, delta = _compare(cpp_tif, jax_tif)
    assert iou >= 0.95, f"alpha IoU too low: {iou}"
    assert delta <= 4.0, f"mean RGB delta on covered pixels too high: {delta}"
