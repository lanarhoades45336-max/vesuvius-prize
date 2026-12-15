# Submissão pronta — 1 clique

## 1. Formulário (Google login)

URL pré-preenchida e corrigida:

https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform?entry.1993829763=UPDATED%20submission%20%28supersedes%20my%20earlier%20one%29.%0A%0Aink-3d%20%2B%20ink-scout%3A%20CPU-only%203D%20ink%20detection%20and%20a%20study%20of%20how%20the%20model%20fails.%0A%0A%281%29%20Data%3A%20PHerc1667%20w013%20%282.399%20um%2C%20ground-truth%20labels%29%3B%20PHerc0800%20published%20predictions%3B%20PHerc0139%20title%20segment.%0A%0A%282%29%20Discovery%3A%20the%20stos%203D%20ink%20model%20is%20not%20rotation-equivariant.%20On%2016%20PHerc1667%20regions%20the%20same%20weights%20swing%20from%20AUC%200.37%20to%200.79%20across%20in-plane%20rotations%3B%20180%20degrees%20is%20below%20chance%20in%20some%20regions%3B%20naive%204-way%20averaging%20is%20harmful.%0A%0A%283%29%20Method%3A%202D-guided%20orientation%20selection.%20Run%20the%203D%20model%20at%20four%20rotations%20and%20keep%20the%20prediction%20that%20correlates%20most%20with%20the%20cheap%202D%20map.%2016%20regions%3A%20mean%20AUC%200.7214%20vs%20a%20per-region%20oracle%20of%200.7417%20%28%2B0.078%20over%20a%20fixed%20orientation%2C%20%2B0.348%20over%20the%20worst%29%3B%2013%2F16%20picks%20are%20optimal.%20No%20labels%2C%20no%20training.%0A%0A%284%29%20Also%3A%20learned%20multi-z%20fusion%20%280.629%20-%3E%200.658%29%3B%202D%20and%203D%20are%20complementary%20%28r%20%3D%200.195%3B%202D%20is%200.939%20in-sample%2C%203D%200.629%2F0.728%29%3B%20a%20reading%20sheet%20surfaces%20letter%20candidates%20for%20a%20human%20reader%20%28GT%20recall%201.00%20at%20IoU%200.5%3B%20unsupervised%20ranker%205%2F6%20in%20top%2015%29.%0A%0A%285%29%20Tested%20and%20rejected%3A%20rotation%20fine-tuning%20%28spread%200.368%20-%3E%200.327%20but%20mean%20AUC%200.643%20-%3E%200.552%29%20and%20flip%20TTA%20%281%2F6%20regions%20improve%29.%0A%0ACode%20and%20artifacts%3A%20https%3A%2F%2Fvesuvius-prize-2026.surge.sh%2F&entry.1208722520=lanarhoades45336-max&entry.1602765710=Individual%20submission%20%28GitHub%3A%20lanarhoades45336-max%29.&entry.1701067692=https%3A%2F%2Fvesuvius-prize-2026.surge.sh%2F&entry.564712824=Yes%2C%20I%20agree&usp=pp_url&usp=pp_url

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
