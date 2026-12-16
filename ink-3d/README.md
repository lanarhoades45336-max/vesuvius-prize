# ink-3d

CPU inference for **`stos`**, the 25.57M-parameter 3D U-Net that predicts ink
directly in Vesuvius CT volumes. No GPU. No `vc_reader`. No framework beyond
PyTorch and NumPy.

## Why this exists

On a 2000×2000 region of **PHerc1667** with ground-truth labels, the published
2D prediction reaches **pixel AUC 0.939 / tile AUC 0.919** (it is trained on
this scroll, so the number is in-sample). The CPU 3D model reaches **0.629 /
0.728**, and the two predictions correlate only **0.20**: the 3D model carries
independent evidence that a 2D-only pipeline does not see.

![stos vs 2D](docs/stos_vs_2d.png)

Left: `stos` probability at the surface slice. Middle: ground-truth ink
("Ν Τ Ο Α Ι Κ"). Right: published 2D prediction on the same region.

## Results (PHerc1667, 2000×2000 at 2.399 µm, 7.79% ink)

| model | pixel AUC | 1 cm tile AUC |
|---|---|---|
| `stos` 3D (CPU), 2000×2000 | 0.629 | **0.728** |
| `stos` 3D (CPU), 500×500 subregion | **0.708** | — |
| published 2D prediction (in-sample) | **0.939** | **0.919** |

Spatially held-out z-slice ensemble (fit on the left half, scored on the right
half): single slice 0.714 → **0.739**
([`results/ph1667_stos_ensemble.json`](results/ph1667_stos_ensemble.json)).

Full per-slice numbers: [`results/ph1667_stos_cpu.json`](results/ph1667_stos_cpu.json).

## How it works

`ink3d/infer.py` reimplements the windowing and Gaussian stitching of
`vesuvius.ink_detection.stos.infer` for a local NumPy volume, so the model runs
without the `vc_reader` C++ extension:

- 128³ windows, stride 4 output grid, Gaussian-weighted overlap blending.
- uint8 CT normalized to [0, 1]; all-zero 8×8 tiles marked invalid.
- The model's `spacing` conditioning is set to the volume's voxel size.
- 0.78 s per window on two CPU threads; 961 windows (2000×2000) in ~12.5 min.

`ink3d/evaluate.py` compares the probability volume against native `inklabels`
and reports pixel and 1 cm tile AUC, plus an optional 2D-prediction baseline.

## Run

```bash
# 1. checkpoint
curl -L -o /tmp/stos.pt https://huggingface.co/scrollprize/stos/resolve/main/stos-25.57m-linear-fs4.pt

# 2. a CT region as a .npy volume (Z, Y, X), e.g. from the PHerc1667 surface volume
python - <<'PY'
import s3fs, zarr, numpy as np
root = ("vesuvius-challenge-open-data/PHerc1667/segments/"
        "20240304141531-w013_20240304141531_flatboi/surface-volumes/"
        "2.399um-0.22m-78keV-volume-20251217075048.zarr/2")
z = zarr.open(s3fs.S3Map(root=root, s3=s3fs.S3FileSystem(anon=True)), mode="r")
np.save("/tmp/vol.npy", z[:, 4000:6000, 2500:4500])
PY

# 3. inference (bbox is z0 y0 x0 z1 y1 x1 in the volume's grid)
python -m ink3d.infer --checkpoint /tmp/stos.pt --volume /tmp/vol.npy \
  --bbox 0 0 0 109 2000 2000 --step 64 --out /tmp/prob.npy

# 4. evaluation against native labels
python -m ink3d.evaluate --prob /tmp/prob.npy --labels /tmp/l2.npy \
  --label-bbox 4000 6000 2500 4500 --pred-2d /tmp/ph1667_pred.tif \
  --out results/ph1667_stos_cpu.json
```

## Notes

- The model is trained on 9.6 µm cubes; the `spacing` conditioning lets it run on
  2.399 µm volumes. The output grid is stride 4 (9.596 µm).
- 8× flip TTA **hurts** this model (AUC 0.62 vs 0.73): the CT is directionally
  oriented (surface normal), so flipping z is out of distribution. Plain
  inference is the right default.
- The published prediction tif is at native resolution (4x the label grid).
  Crop with `bbox * 4` and stride by `stride * 4`, or the comparison silently
  scores a different region.

## License

MIT.
