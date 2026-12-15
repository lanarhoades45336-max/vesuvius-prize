# Submissão pronta — 1 clique

## 1. Formulário (Google login)

URL pré-preenchida e corrigida:

https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform

Abra, confira os 3 links, e clique em **Submit**. O texto já está corrigido
(2D 0.939 in-sample; orientação; método 2D-guiado).

## 2. Texto para colar (se o formulário pedir de novo)

ink-3d + ink-scout: CPU-only 3D ink detection and a study of how the model fails.

(1) Data: PHerc1667 w013 (2.399 um, ground-truth labels); PHerc0800 published
predictions; PHerc0139 title segment.

(2) Discovery: the stos 3D ink model is not rotation-equivariant. On three
512x512 regions the same weights swing from AUC 0.468 to 0.789 across in-plane
rotations; 180 degrees is below chance in one region (0.428); naive 4-way
averaging is harmful in two of three regions (0.789 -> 0.643; 0.543 -> 0.408).

(3) Method: 2D-guided orientation selection. Run the 3D model at four
rotations and keep the prediction that correlates most with the cheap 2D map.
Mean AUC 0.647 vs a per-region oracle of 0.668 (+0.032 over a fixed
orientation, +0.203 over the worst). No labels, no training.

(4) Also: learned multi-z fusion (0.629 -> 0.658); 2D and 3D are complementary
(r = 0.195; 2D is 0.939 in-sample, 3D is 0.629/0.728); 24 ranked letter
candidates.

Links: https://vesuvius-prize-2026.surge.sh/paper.html and
https://vesuvius-prize-2026.surge.sh/orientation.html

Code: https://github.com/lanarhoades45336-max/vesuvius-prize

## 3. Discord

Postar o texto de ANNOUNCEMENT.md em https://discord.gg/V4fJhvtaQn
