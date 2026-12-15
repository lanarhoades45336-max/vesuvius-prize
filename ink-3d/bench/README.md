# Orientation benchmark

Reproduce the rotation-sensitivity result and the 2D-guided selector on any
tifxyz-style volume with labels.

```bash
# 1) per-region rotations + ensemble
PYTHONPATH=. python3 experiments/orientation_ensemble.py \
  --volume /tmp/vol_4000_2500.npy --labels /tmp/labels/l2.npy \
  --bbox 900 900 1400 109 1412 1412 --label-bbox 4000 4512 3400 3912 \
  --step 128 --spacing-um 2.399 --out results/bench_r900.json

# 2) 2D-guided selection over all regions
PYTHONPATH=. python3 experiments/orientation_select.py \
  --probs results/*_probs.npy --pred-2d /tmp/ph1667_pred.tif \
  --labels /tmp/labels/l2.npy --out results/bench_select.json
```

`orientation_ensemble.py` writes `*_probs.npy` next to its JSON. The selector
prints `picked_mean`, `best_mean`, `fixed0_mean`, `worst_mean` and
`gap_to_oracle`. A method is useful when `picked_mean` is close to `best_mean`
and above `fixed0_mean`.
