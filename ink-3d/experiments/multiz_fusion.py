"""Learned multi-z fusion for a 3D ink probability volume.

Compares max-over-z, mean-over-z and top-5-mean against a per-pixel logistic
regression on the 28 z-slices, scored with a spatial split (left half -> right
half and the reverse).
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
    ap.add_argument("--bbox", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    y0, y1, x0, x1 = args.bbox
    lab = np.load(args.labels)[y0:y1, x0:x1][:: args.stride, :: args.stride] > 0
    prob = np.load(args.prob)
    Z, H, W = prob.shape
    if (H, W) != lab.shape:
        raise ValueError(f"prob {prob.shape} vs labels {lab.shape}")

    flat = prob.reshape(Z, -1).T.astype(np.float32)
    y = lab.ravel().astype(np.int8)
    xs = np.tile(np.arange(W), H)

    out = {
        "prob_shape": list(prob.shape),
        "ink_fraction": float(lab.mean()),
        "max_z": float(roc_auc_score(y, prob.max(0).ravel())),
        "mean_z": float(roc_auc_score(y, prob.mean(0).ravel())),
        "top5_mean_z": float(roc_auc_score(y, np.sort(prob, axis=0)[-5:].mean(0).ravel())),
    }

    aucs = []
    for name, train_mask, test_mask in [
        ("left_to_right", xs < W // 2, xs >= W // 2),
        ("right_to_left", xs >= W // 2, xs < W // 2),
    ]:
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(flat[train_mask], y[train_mask])
        p = clf.predict_proba(flat[test_mask])[:, 1]
        aucs.append(float(roc_auc_score(y[test_mask], p)))
        out[name] = aucs[-1]
    out["learned_mean"] = float(np.mean(aucs))
    out["gain_vs_max_z"] = round(out["learned_mean"] - out["max_z"], 4)

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
