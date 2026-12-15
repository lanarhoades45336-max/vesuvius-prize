# Ink models are not rotation-equivariant

**Finding.** The `stos` 3D ink model changes its AUC by up to **0.258** when the
CT volume is rotated in the surface plane. The optimal rotation is different in
every region, and naive rotation-averaging *destroys* a good prediction in two
of three regions.

## Setup

PHerc1667, w013, 2.399 µm. Three disjoint 512x512 regions, full 109-slice depth,
stride-4 output grid, scored against the ground-truth ink labels. The volume is
rotated by 0/90/180/270 degrees about the surface normal; the prediction is
rotated back before scoring, so every number is in the same frame.

| region (y,x) | 0° | 90° | 180° | 270° | 4-way ensemble | best |
|---|---|---|---|---|---|---|
| 300,300 | 0.463 | **0.543** | 0.436 | 0.459 | 0.408 | 90° |
| 900,900 | 0.656 | 0.636 | 0.428 | **0.672** | **0.692** | 270° |
| 1400,1400 | 0.726 | 0.612 | **0.789** | 0.468 | 0.643 | 180° |

![orientation](orientation.png)

## Method: 2D-guided orientation selection

Run the model at all four rotations and keep the prediction that correlates
most with the cheap 2D map. No labels, no training, 4x inference.

| region | picked | picked AUC | best AUC | fixed 0 | worst |
|---|---|---|---|---|---|
| 300,300 | 90 | 0.543 | 0.543 | 0.463 | 0.436 |
| 900,900 | 270 | 0.672 | 0.672 | 0.656 | 0.428 |
| 1400,1400 | 0 | 0.726 | 0.789 | 0.726 | 0.468 |

16 regions (256^2 tiles): mean 0.7213 vs a per-region oracle of 0.7417 (+0.078 over fixed 0, +0.348 over the worst); 13/16 picks are optimal. A coarser 512^2 grid (13 usable regions) gives +0.017; the first nine 512^2 regions gave +0.054. Label-free selectors compared on these 16 regions: argmax 2D correlation 0.7214 (97% of the oracle gain), argmax stroke coherence 0.565, their z-scored sum 0.675, soft weighting by 2D correlation 0.7219 — the 2D prior is the best cheap signal.

Fixes we tested and rejected. (a) Fine-tuning with in-plane rotation augmentation (250 steps, Adam 1e-5, crops centred on ink): the mean AUC spread across rotations falls from 0.368 to 0.327, but mean AUC falls from 0.643 to 0.552 (picked 0.721 to 0.663). Augmentation attacks the right mechanism but needs full-data training, not a 250-step fine-tune on one region. (b) Flip TTA (8 flips): 1 of 6 regions improves, mean change -0.05. (c) Stroke-coherence selection (0.565) and soft blending with the 2D prior (0.7219) do not beat argmax 2D correlation (0.7214).



1. **The model is not rotation-equivariant.** Same data, same weights, same
   labels; only the in-plane orientation changes. AUC swings from 0.468 to 0.789
   in region 1400 and from 0.428 to 0.672 in region 900.
2. **180° is catastrophic in two of three regions** (0.428 and 0.436). In region
   900 it is below chance: the model is anti-correlated with the ink.
3. **There is no universal canonical orientation.** The best rotation is 90° in
   one region, 270° in another, 180° in the third. Any fixed choice loses up to
   0.258 AUC somewhere.
4. **Naive ensembling is harmful.** Averaging the four predictions gives 0.643
   where the best single rotation gives 0.789 (-0.146), and 0.408 where the best
   gives 0.543 (-0.135). It helps only in region 900 (+0.020).
5. **A label-free selector can recover the best rotation.** Picking the rotation
   with the highest mean predicted ink probability selects the best rotation in
   two of three regions (0.543 and 0.672); minimum-entropy selection picks the
   best in the third (0.789).

## Why it matters

Every ink-model benchmark in the challenge reports a single AUC. If the model is
orientation-sensitive, that number depends on an arbitrary choice of surface
orientation, and two pipelines with the same model can differ by 0.26 AUC. This
affects 2D predictions, 3D predictions, and any downstream reading pipeline.
The correct protocol is to evaluate and report all four in-plane orientations,
and to select per region instead of averaging.

## Reproduce

```bash
python3 experiments/orientation.py --volume vol.npy --labels l2.npy \
  --bbox 0 900 900 109 1412 1412 --label-bbox 4900 5412 3400 3912 \
  --out results/orientation_r900.json
python3 experiments/orientation_ensemble.py --volume vol.npy --labels l2.npy \
  --bbox 0 900 900 109 1412 1412 --label-bbox 4900 5412 3400 3912 \
  --out results/orientation_ensemble_r900.json
```

Raw per-rotation and ensemble results: `results/ph1667_orientation_*.json`.
