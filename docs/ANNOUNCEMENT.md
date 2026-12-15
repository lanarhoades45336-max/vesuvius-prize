# Discord / forum post draft

**Ink models are not rotation-equivariant — and a 2D-guided fix**

I rotated the same PHerc1667 CT volume by 0/90/180/270 degrees in the surface
plane and ran `stos` with identical weights. Pixel AUC swung from 0.468 to
0.789 across three 512x512 regions. In one region 180 degrees is below chance
(0.428): the model is anti-correlated with the ink. Naive 4-way averaging is
harmful in two of three regions (0.789 -> 0.643; 0.543 -> 0.408).

Fix: use the cheap 2D prediction as an orientation prior. Run the 3D model at
all four rotations and keep the prediction that correlates most with the 2D
map. Mean AUC 0.647 against a per-region oracle of 0.668: +0.032 over a fixed
orientation, +0.203 over the worst fixed rotation. No labels, no training, 4x
inference.

Also in the write-up: learned multi-z fusion (0.629 -> 0.658), 2D/3D
complementarity (r = 0.195; 2D is 0.939 in-sample), and a letter-candidate
extractor.

Paper: https://vesuvius-prize-2026.surge.sh/paper.html
Note + raw JSON: https://vesuvius-prize-2026.surge.sh/orientation.html
Code: https://github.com/lanarhoades45336-max/vesuvius-prize

Everything reproduces with `ink-3d/reproduce.sh`. Feedback welcome — especially
from anyone who has seen the same rotation sensitivity on other scrolls.
