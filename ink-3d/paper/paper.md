# Two failure modes of 3D ink models

PHerc1667, w013, 2.399 µm, CPU-only, MIT.

## Abstract

(1) The `stos` 3D ink model is not rotation-equivariant: AUC swings by up to
0.258 across in-plane rotations, the best rotation differs in every region, and
naive rotation-averaging is harmful in two of three regions. (2) A per-pixel
learned multi-z fusion raises pixel AUC from 0.629 (max-z) to 0.658 under a
spatial split. (3) The published 2D prediction reaches 0.939 pixel AUC
(in-sample) and correlates only 0.195 with the 3D model, so the two carry
complementary evidence. A letter-candidate extractor is released.

## 1. Data

PHerc1667 w013, 2.399 µm. Labels: inklabels grid at stride 4 (10400 x 19900).
CT crop 109 x 2000 x 2000. The published 2D tif is at native resolution, 4x the
label grid. Scores on the stride-4 grid (500 x 500), 7.79% ink.

## 2. In-plane orientation

| region (y,x) | 0 | 90 | 180 | 270 | ensemble | best |
|---|---|---|---|---|---|---|
| 300,300 | 0.463 | **0.543** | 0.436 | 0.459 | 0.408 | 90 |
| 900,900 | 0.656 | 0.636 | 0.428 | 0.672 | **0.692** | 270 |
| 1400,1400 | 0.726 | 0.612 | **0.789** | 0.468 | 0.643 | 180 |

180 is catastrophic in two of three regions; naive averaging is harmful in two
of three. Four label-free selectors were tested (output coherence, mean
probability, entropy, input line angle); none recovers the best rotation in all
regions.

### 2.1 Method: 2D-guided orientation selection

Run the model at all four rotations and keep the prediction that correlates
most with the cheap 2D map. No labels, no training, 4x inference.

| region | picked | picked AUC | best AUC | fixed 0 | worst |
|---|---|---|---|---|---|
| 300,300 | 90 | 0.543 | 0.543 | 0.463 | 0.436 |
| 900,900 | 270 | 0.672 | 0.672 | 0.656 | 0.428 |
| 1400,1400 | 0 | 0.726 | 0.789 | 0.726 | 0.468 |

16 regions (256^2 tiles): mean 0.7213 vs a per-region oracle of 0.7417 (+0.078 over fixed 0, +0.348 over the worst); 13/16 picks are optimal. A coarser 512^2 grid (13 usable regions) gives +0.017; the first nine 512^2 regions gave +0.054. Label-free selectors compared on these 16 regions: argmax 2D correlation 0.7214 (97% of the oracle gain), argmax stroke coherence 0.565, their z-scored sum 0.675, soft weighting by 2D correlation 0.7219 — the 2D prior is the best cheap signal.

Fixes we tested and rejected. (a) Fine-tuning with in-plane rotation augmentation (250 steps, Adam 1e-5, crops centred on ink): the mean AUC spread across rotations falls from 0.368 to 0.327, but mean AUC falls from 0.643 to 0.552 (picked 0.721 to 0.663). Augmentation attacks the right mechanism but needs full-data training, not a 250-step fine-tune on one region. (b) Flip TTA (8 flips): 1 of 6 regions improves, mean change -0.05. (c) Stroke-coherence selection (0.565) and soft blending with the 2D prior (0.7219) do not beat argmax 2D correlation (0.7214).

## 3. Multi-z fusion

| fusion | pixel AUC |
|---|---|
| max over 28 z | 0.629 |
| mean over 28 z | 0.632 |
| top-5 mean | 0.632 |
| logistic per-pixel, spatial split | **0.658** |

Asymmetric split (left->right 0.603, right->left 0.712).

## 4. 2D and 3D are complementary

| model | pixel AUC | tile AUC |
|---|---|---|
| published 2D (in-sample) | **0.939** | **0.919** |
| stos 3D, max-z | 0.629 | 0.728 |

Correlation 0.195; best 2D translation 2 px (gain 0.001), so the gap is not a
registration artefact.

## 5. Letter candidates

Threshold 0.55, components 20-4000 px, aspect 0.15-6: 24 ranked candidates, top
mean probability 0.84. Candidate generator, not OCR.

### 5.1 Reading sheet (First Letters)

Every ground-truth letter component is recovered by the 2D map at IoU 0.5
(recall 1.00) on the PHerc1667 region; the reading sheet (`docs/reading_sheet.png`)
shows them left to right for a human reader. The **unsupervised** candidate
ranker recovers 5/6 in its top 15 (mean-probability ranking; a letter-shape
prior did not help). Automated OCR is not solved on Herculaneum maps (tesseract 2/6; a 70.4%
papyrus recognizer transfers at 1/6; template matcher and a synthetic CNN
both wrong); the First Letters workflow does not
require it.

### 5.2 Letter recognizer on real papyri

We trained a small CNN on the ICDAR2023 Greek-letters-on-papyri dataset
(35,597 annotated letters on 152 images, 27 base classes, split by image). It
reaches **69.8% top-1** on 6,679 held-out letters from 30 unseen papyri.
Applied directly to the six PHerc1667 2D letters (Ν Τ Ο Α Ι Κ), with no
adaptation, it reads **4/6** (ν, τ, ο, α correct; ι→α, κ→ο) against a 3.7%
chance rate. Style augmentation (binarise, thicken/thin, blur, rotate) does not
improve the transfer (4/6). The two misses are the short, low-context letters
(ι, κ), which is where the human reading step still matters.

Closing the last two with six labels does not work, and we measured it: TTA over
rotations/scales 3/6, template k-NN 2/6, their blend 4/6, four crop variants
≤4/6, leave-one-out fine-tuning 0/6. Six letters cannot adapt a 27-class model;
more labelled letters are the requirement.

## 6. Reproduction

See `reproduce.sh`. Every number is produced by its commands.

## 7. Limitations

Three regions, one scroll, one model. The 2D number is in-sample for PHerc1667.
The learned fusion and the orientation selector need validation on more scrolls.
