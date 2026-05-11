"""End-to-end smoke test on the bundled capsule mesh."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from odm_orthophoto_jax.cli import Args
from odm_orthophoto_jax.pipeline import create_orthophoto


REPO_ROOT = Path(__file__).resolve().parents[2]
CAPSULE = REPO_ROOT / "capsule.obj"


@pytest.mark.slow
def test_capsule_pipeline_renders_to_tif(tmp_path):
    if not CAPSULE.exists():
        pytest.skip("capsule.obj not present in repo root")

    out_tif = tmp_path / "ortho.tif"
    corner = tmp_path / "corners.txt"
    args = Args(
        input_files=[str(CAPSULE)],
        output_file=str(out_tif),
        output_corner_file=str(corner),
        resolution=20.0,
    )
    rc = create_orthophoto(args)
    assert rc == 0
    assert out_tif.exists()
    assert corner.exists()

    img = tifffile.imread(out_tif)
    assert img.dtype == np.uint8
    assert img.shape[0] == 40 and img.shape[1] == 40
    assert img.shape[2] == 4  # RGB + alpha

    alpha = img[..., 3]
    assert (alpha > 0).any(), "expected at least some pixels covered"

    # Corner file format: "xmin ymin xmax ymax" in scientific notation.
    parts = corner.read_text().split()
    assert len(parts) == 4
    xmin, ymin, xmax, ymax = (float(p) for p in parts)
    assert xmin == pytest.approx(-1.0, abs=0.01)
    assert xmax == pytest.approx(1.0, abs=0.01)
    assert ymin == pytest.approx(-1.0, abs=0.01)
    assert ymax == pytest.approx(1.0, abs=0.01)
