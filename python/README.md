# odm_orthophoto_jax

Python+JAX port of the C++ `odm_orthophoto` rasterizer in [`../src/`](../src/).

The package mirrors `src/` 1:1:

| Python file | C++ counterpart |
| --- | --- |
| `odm_orthophoto_jax/main.py` | `src/main.cpp` |
| `odm_orthophoto_jax/OdmOrthoPhoto.py` | `src/OdmOrthoPhoto.{hpp,cpp}` |
| `odm_orthophoto_jax/Logger.py` | `src/Logger.{hpp,cpp}` |

`OdmOrthoPhoto.py` implements the full pipeline — argument parsing, OBJ/MTL
loading, bounds, ROI transform, sliver test, JAX rasterizer, alpha
finalization, TIFF write, corner-file write — as one class, member-for-member
with the C++ original.

## Install

```bash
pip install -e .
```

## CLI

```bash
python -m odm_orthophoto_jax \
    -inputFiles /path/to/model.obj \
    -resolution 5.0 \
    -outputFile out.tif \
    -bands red,green,blue
```

Supported flags match the C++ tool exactly: `-inputFiles`, `-resolution`,
`-outputFile`, `-outputCornerFile`, `-bands`, `-verbose`, `-logFile`, `-help`.

## JAX rasterizer

The kernel mirrors `OdmOrthoPhoto::drawTexturedTriangle`:

- triangles processed in C++ order via `jax.lax.fori_loop`
- depth test `z >= depth` (so equal-Z later triangles overwrite — matches C++
  last-writer-wins on ties)
- 3D sliver test (cross-product magnitude / 2 against `FLT_EPSILON`)
- C++ barycentric formula
- V-flipped bilinear texture sampling

Triangle counts are padded to a fixed ladder (32/128/512/…) so the JIT cache
is reused across materials. The same kernel runs on whatever device JAX
picks — no GPU/TPU fork.

## Testing parity with the C++ binary

Build the C++ binary at `build/odm_orthophoto` first (CMake), then run any of:

### 1. Side-by-side on the capsule fixture

```bash
./build/odm_orthophoto \
    -inputFiles capsule.obj -resolution 200 \
    -outputFile /tmp/capsule_cpp.tif \
    -outputCornerFile /tmp/capsule_cpp.corners

python -m odm_orthophoto_jax \
    -inputFiles capsule.obj -resolution 200 \
    -outputFile /tmp/capsule_jax.tif \
    -outputCornerFile /tmp/capsule_jax.corners
```

Compare:

```bash
python - <<'PY'
import tifffile, numpy as np
a = tifffile.imread('/tmp/capsule_cpp.tif')
b = tifffile.imread('/tmp/capsule_jax.tif')
print("shapes:", a.shape, b.shape)
alpha_a, alpha_b = a[..., -1] > 0, b[..., -1] > 0
iou = (alpha_a & alpha_b).sum() / max((alpha_a | alpha_b).sum(), 1)
covered = alpha_a & alpha_b
delta = np.abs(a[..., :-1].astype(int) - b[..., :-1].astype(int))[covered].mean()
print(f"alpha IoU: {iou:.4f}  |  mean RGB delta on covered: {delta:.3f}")
PY
diff /tmp/capsule_cpp.corners /tmp/capsule_jax.corners
```

### 2. Multi-material fixture (4 materials)

```bash
./build/odm_orthophoto -inputFiles files/odm_textured_model_geo.obj \
    -resolution 50 -outputFile /tmp/odm_cpp.tif
python -m odm_orthophoto_jax -inputFiles files/odm_textured_model_geo.obj \
    -resolution 50 -outputFile /tmp/odm_jax.tif
```

### 3. Stress fixture (~90 materials)

```bash
./build/odm_orthophoto -inputFiles odm_texturing/odm_textured_model_geo.obj \
    -resolution 25 -outputFile /tmp/big_cpp.tif
python -m odm_orthophoto_jax -inputFiles odm_texturing/odm_textured_model_geo.obj \
    -resolution 25 -outputFile /tmp/big_jax.tif
```

### 4. Automated pytest

```bash
cd python && pytest tests/test_parity.py -v          # capsule
cd python && pytest tests/test_parity.py -v -m slow  # also the 4-material fixture
```

The parity test asserts:

- shape match
- alpha-mask IoU ≥ 0.99 (≥ 0.95 on the multi-material fixture)
- mean RGB delta ≤ 2 on covered pixels (≤ 4 on the multi-material fixture)
- corner files are byte-identical
