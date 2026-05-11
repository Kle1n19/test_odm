# odm_orthophoto_jax

Python + JAX port of the C++ `odm_orthophoto` rasterizer in [`../src/`](../src/).

The two implementations target *visual equivalence* (matching alpha mask and
small RGB delta), not bit-exact parity.

## Install

```bash
pip install -e .
```

Dependencies: `jax`, `jaxlib`, `numpy`, `opencv-python`, `tifffile`. Pytest is
optional for the test suite.

## CLI

```bash
python -m odm_orthophoto_jax \
    -inputFiles /path/to/model.obj \
    -resolution 5.0 \
    -outputFile out.tif \
    -bands red,green,blue
```

Supported flags mirror the C++ tool: `-inputFiles`, `-resolution`,
`-outputFile`, `-outputCornerFile`, `-bands`, `-verbose`, `-logFile`, `-help`.

## Layout

| File | Mirrors |
| --- | --- |
| `cli.py` | `OdmOrthoPhoto::parseArguments` |
| `obj_loader.py` | `OdmOrthoPhoto::loadObjFile` (incl. MTL) |
| `texture.py` | `cv::imread + BGR→RGB` block |
| `geometry.py` | `computeBoundsForModel`, `getROITransform`, `isSliverPolygon`, mesh split |
| `rasterizer.py` | `drawTexturedTriangle` + `renderPixel` (JAX `fori_loop`) |
| `output.py` | `saveTIFF`, `finalizeAlphaBand`, corner-file write |
| `pipeline.py` | `createOrthoPhoto`, `run` |
| `logger.py` | `Logger.{hpp,cpp}` |

## JAX strategy

The rasterizer keeps the C++ semantics intact (per-triangle atomic depth
updates) but vectorises everything inside one triangle. Each `fori_loop`
iteration computes barycentrics for **every pixel of the image at once** and
uses `jnp.where` to combine the masked update into the colour, alpha, and
depth buffers. The kernel is JIT-compiled once per `(H, W)` signature.

For dense ortho images this is asymptotically `O(F · H · W)` work but the
inner loop is fully SIMD-friendly. If a future workload is dominated by tiny
triangles, swap the inner image grid for a `dynamic_slice` tile keyed on the
triangle bbox (see notes in the original plan).

## Tests

```bash
python -m pytest
```

Covers OBJ parsing, geometry helpers, the JAX kernel (single triangle, depth
ordering, off-screen, sliver), and the full pipeline on `capsule.obj`.

## Benchmarking

```bash
python -m odm_orthophoto_jax.benchmark \
    --obj ../capsule.obj \
    --resolution 200 \
    --cpp ../build/odm_orthophoto \
    --warmup
```

Prints wall-time for both implementations plus an alpha-mask agreement and
mean RGB delta on the rendered region.
