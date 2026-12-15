#!/usr/bin/env bash
# Reproduce every number in paper/paper.md.
# Required env: VOL (CT .npy), LAB (inklabels .npy), PROB (stos prob .npy), PRED2D (tif)
set -euo pipefail
cd "$(dirname "$0")"
: "${VOL:?set VOL to the CT volume .npy}"
: "${LAB:?set LAB to the inklabels .npy}"
: "${PROB:?set PROB to the stos probability .npy}"
: "${PRED2D:?set PRED2D to the published 2D tif}"

for spec in "300 300 4300 2800" "900 900 4900 3400" "1400 1400 5400 3900"; do
  set -- $spec
  python3 experiments/orientation.py --volume "$VOL" --labels "$LAB" \
    --bbox 0 "$1" "$2" 109 $(( $1 + 512 )) $(( $2 + 512 )) \
    --label-bbox "$3" $(( $3 + 512 )) "$4" $(( $4 + 512 )) \
    --out "results/ph1667_orientation_r$1_$2.json"
  python3 experiments/orientation_ensemble.py --volume "$VOL" --labels "$LAB" \
    --bbox 0 "$1" "$2" 109 $(( $1 + 512 )) $(( $2 + 512 )) \
    --label-bbox "$3" $(( $3 + 512 )) "$4" $(( $4 + 512 )) \
    --out "results/ph1667_orientation_ensemble_r$1.json"
done

python3 experiments/multiz_fusion.py --prob "$PROB" --labels "$LAB" \
  --bbox 4000 6000 2500 4500 --out results/ph1667_multiz_fusion.json
python3 experiments/two_d_vs_three_d.py --pred-2d "$PRED2D" --prob-3d "$PROB" \
  --labels "$LAB" --bbox 4000 6000 2500 4500 --out results/ph1667_2d_vs_3d.json
python3 experiments/letter_candidates.py --prob "$PROB" \
  --out-json results/ph1667_letter_candidates.json --out-png docs/letter_candidates.png
python3 experiments/make_orientation_figure.py
echo "done"
