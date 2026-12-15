"""Where and why the published 2D ink prediction disagrees with 3D and labels.

Computes the AUC of the published 2D prediction and of the stos 3D prediction
on the same PHerc1667 region, then sweeps 2D translations to test whether the
2D failure is a registration (offset) problem rather than a signal problem.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

Image.MAX_IMAGE_PIXELS = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-2d", required=True)
    ap.add_argument("--prob-3d", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--bbox", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--shift-max", type=int, default=24)
    ap.add_argument("--shift-step", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    y0, y1, x0, x1 = args.bbox
    lab_full = np.load(args.labels)
    lab = lab_full[y0:y1, x0:x1][:: args.stride, :: args.stride] > 0
    pub_full = np.asarray(Image.open(args.pred_2d))
    scale = pub_full.shape[0] // lab_full.shape[0]
    two = pub_full[y0 * scale:y1 * scale, x0 * scale:x1 * scale][:: args.stride * scale, :: args.stride * scale].astype(np.float32) / 255.0
    three = np.load(args.prob_3d).max(0)
    if three.shape != lab.shape:
        raise ValueError(f"3D {three.shape} vs labels {lab.shape}")

    out = {
        "auc_2d": float(roc_auc_score(lab.ravel(), two.ravel())),
        "auc_3d": float(roc_auc_score(lab.ravel(), three.ravel())),
        "corr_2d_3d": float(np.corrcoef(two.ravel(), three.ravel())[0, 1]),
        "ink_fraction": float(lab.mean()),
    }

    def shifted(img, dy, dx):
        H, W = img.shape
        out = np.zeros_like(img)
        ys0, ys1 = max(0, dy), min(H, H + dy)
        xs0, xs1 = max(0, dx), min(W, W + dx)
        yd0, yd1 = max(0, -dy), min(H, H - dy)
        xd0, xd1 = max(0, -dx), min(W, W - dx)
        out[yd0:yd1, xd0:xd1] = img[ys0:ys1, xs0:xs1]
        return out, (yd0, yd1, xd0, xd1)

    shifts = []
    m = args.shift_max
    for dy in range(-m, m + 1, args.shift_step):
        for dx in range(-m, m + 1, args.shift_step):
            s, (a0, a1, b0, b1) = shifted(two, dy, dx)
            l = lab[a0:a1, b0:b1]
            shifts.append({"dy": dy, "dx": dx, "auc": float(roc_auc_score(l.ravel(), s[a0:a1, b0:b1].ravel()))})
    best = max(shifts, key=lambda r: r["auc"])
    out["shift_sweep"] = shifts
    out["best_shift"] = best
    out["shift_gain"] = round(best["auc"] - out["auc_2d"], 4)

    t = 100
    H, W = lab.shape
    n = (H // t) * (W // t)
    lab_t = lab[: H // t * t, : W // t * t].reshape(H // t, t, W // t, t).mean((1, 3))
    two_t = two[: H // t * t, : W // t * t].reshape(H // t, t, W // t, t).mean((1, 3))
    three_t = three[: H // t * t, : W // t * t].reshape(H // t, t, W // t, t).mean((1, 3))
    hi2, hi3, hi_lab = two_t > np.median(two_t), three_t > np.median(three_t), lab_t > 0.1
    out["tiles"] = {
        "n": int(n),
        "both_high_ink": int(((hi2 & hi3) & hi_lab).sum()),
        "3d_only_ink": int(((~hi2 & hi3) & hi_lab).sum()),
        "2d_only_ink": int(((hi2 & ~hi3) & hi_lab).sum()),
        "neither_ink": int(((~hi2 & ~hi3) & hi_lab).sum()),
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: out[k] for k in ("auc_2d", "auc_3d", "corr_2d_3d", "best_shift", "shift_gain", "tiles")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
