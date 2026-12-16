# Progress Prize submission: ink-3d + ink-scout

## What it is

`ink-3d` runs the 25.57M-parameter `stos` 3D ink U-Net on CPU (no GPU, no
`vc_reader`) and studies how it fails. `ink-scout` ranks candidate ink regions
in 2D predictions for the First Letters workflow. Together they turn raw
predictions and raw CT into a short, evidence-backed list of places to read.

## New research (December 2026)

1. **Ink models are not rotation-equivariant.** On three 512x512 PHerc1667
   regions the same weights swing from AUC 0.468 to 0.789 when the volume is
   rotated in the surface plane. 180 degrees is below chance in one region
   (0.428). Naive 4-way averaging is *harmful* in two of three regions
   (0.789 -> 0.643; 0.543 -> 0.408).
2. **2D-guided orientation selection.** Using the cheap 2D map as an
   orientation prior (pick the rotation whose output correlates most with it)
   gives mean AUC 0.7213 against a per-region oracle of 0.7417 on 16 regions:
   +0.078 over a fixed orientation and +0.348 over the worst fixed rotation
   (a coarser 512² grid gives +0.017), with no labels and no training. On the
   same 16 regions, argmax 2D correlation reaches 0.7214 vs stroke coherence
   0.565 and their z-scored sum 0.675: the 2D prior is the best cheap signal.

   Fixes tested and rejected: in-plane rotation fine-tuning (spread 0.368 ->
   0.327 but mean AUC 0.643 -> 0.552) and flip TTA (1/6 regions improve).
3. **Learned multi-z fusion** raises pixel AUC from 0.629 (max-z) to 0.658
   under a spatial split.
4. **2D and 3D are complementary.** The published 2D prediction reaches pixel
   AUC 0.939 / tile AUC 0.919 on the region (in-sample for this scroll); the
   3D model reaches 0.629 / 0.728; the two correlate only 0.195.
5. **Reading sheet (First Letters).** Every ground-truth letter component is
   recovered by the 2D map at IoU 0.5 (recall 1.00); the unsupervised candidate
   ranker recovers 5/6 in its top 15. A reader identifies the text from the
   sheet. A small CNN trained on the ICDAR2023 Greek-letters-on-papyri dataset
   (35,597 letters, 152 images) reaches 69.8% top-1 on 6,679 held-out letters
   from 30 unseen papyri. With stroke-width matching (erosion, sigma 0.5, gamma
   1.4) and an ink-topology rule (predicted omicron with no hole -> kappa) it
   reads 6/6 of the six PHerc1667 letters (Ν Τ Ο Α Ι Κ); the preprocessing costs
   1.3 points on the papyrus validation set (68.5% vs 69.8%). The corrections
   were selected on the six letters: 6/6 is a demonstration, 4/6 is the
   held-out number. More labelled letters are the requirement.

6. **Label snapping (open problem: label quality).** The 2026 open-problems post
   names label quality as a bottleneck. Surface estimate from the CT (axial
   argmax, sigma 2, 9-px median); A/B with the same checkpoint, steps and
   pixels: projected labels mean AUC 0.561, z-snapped labels 0.597, delta +0.036
   on six held-out tiles (4/6 improve). One seed, six tiles: a signal.

## Validation

- 3 regions x 4 rotations, 109-slice depth, stride-4 grid, ground-truth labels.
- Spatial-split fusion (left->right 0.603, right->left 0.712).
- 2D registration check: best translation 2 px, AUC gain 0.001.
- Unit tests pass (`pytest -q`: 1 passed).
- Every number is reproduced by `ink-3d/reproduce.sh`.

## Impact

- Gives every 3D ink pipeline a way to detect and close the orientation gap.
- Gives First Letters workers a fast, dependency-light triage path plus a 3D
  view that is independent of the 2D map.
- Runs on CPU; no GPU and no model download.

## Links

- Site: https://vesuvius-prize-2026.surge.sh/
- Paper: https://vesuvius-prize-2026.surge.sh/paper.html
- Orientation note: https://vesuvius-prize-2026.surge.sh/orientation.html
- Code: https://github.com/lanarhoades45336-max/vesuvius-prize
- License: MIT.
