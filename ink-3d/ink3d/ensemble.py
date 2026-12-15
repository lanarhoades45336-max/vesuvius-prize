"""Spatially held-out z-slice ensemble for a stos probability volume.

Fits a logistic combination of z-slices on the left half of the region and
reports AUC on the untouched right half, alongside the best single slice.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--label-bbox", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--z", type=int, nargs="+", default=list(range(10, 17)))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prob = np.load(args.prob)
    y0, y1, x0, x1 = args.label_bbox
    lab = np.load(args.labels)[y0:y1, x0:x1][:: args.stride, :: args.stride] > 0
    X = np.stack([prob[z].ravel() for z in args.z], 1)
    y = lab.ravel()

    W = lab.shape[1]
    tr = np.zeros_like(lab, dtype=bool)
    tr[:, : W // 2] = True
    te = ~tr

    clf = LogisticRegression(max_iter=2000).fit(X[tr.ravel()], y[tr.ravel()])
    single = args.z.index(13) if 13 in args.z else 0
    out = {
        "z_slices": args.z,
        "held_out": "right half (left half used for fit)",
        "single_slice_auc": float(roc_auc_score(y[te.ravel()], X[te.ravel(), single])),
        "ensemble_auc": float(roc_auc_score(y[te.ravel()], clf.predict_proba(X[te.ravel()])[:, 1])),
        "coef": clf.coef_[0].tolist(),
    }
    out["gain"] = out["ensemble_auc"] - out["single_slice_auc"]
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
