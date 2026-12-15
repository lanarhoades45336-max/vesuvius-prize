#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for spec in "900 900 1400" "1400 1400 1400" "300 300 1400"; do
  set -- $spec
  PYTHONPATH=. python3 experiments/orientation_ensemble.py \
    --volume /tmp/vol_4000_2500.npy --labels /tmp/labels/l2.npy \
    --bbox "$1" "$2" "$3" 109 "$(( $2 + 512 ))" "$(( $3 + 512 ))" \
    --label-bbox 4000 4512 "$(( 2500 + $3 ))" "$(( 3000 + $3 ))" \
    --step 128 --spacing-um 2.399 --out "results/bench_r$1_$2.json"
done
PYTHONPATH=. python3 experiments/orientation_select.py \
  --probs results/bench_r*_probs.npy --pred-2d /tmp/ph1667_pred.tif \
  --labels /tmp/labels/l2.npy --out results/bench_select.json
