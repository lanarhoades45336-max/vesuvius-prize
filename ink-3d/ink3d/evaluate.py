"""Evaluate a 3D ink-probability volume against PHerc1667 ground-truth labels.

The probability volume is on the model's stride-4 grid; labels are the native
2.399 um inklabels grid. Both are compared after the same stride reduction.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score


def tile_means(a: np.ndarray, t: int = 10) -> np.ndarray:
    H, W = a.shape
    return a[: H // t * t, : W // t * t].reshape(H // t, t, W // t, t).mean(axis=(1, 3))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True, help="stos probability .npy, shape (Z, H, W)")
    ap.add_argument("--labels", required=True, help="native inklabels .npy, shape (H, W)")
    ap.add_argument("--label-bbox", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--pred-2d", default=None, help="optional 2D prediction TIF for comparison")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prob = np.load(args.prob)
    y0, y1, x0, x1 = args.label_bbox
    lab_full = np.load(args.labels)
    lab = lab_full[y0:y1, x0:x1][:: args.stride, :: args.stride] > 0
    if lab.shape != prob.shape[1:]:
        raise ValueError(f"label {lab.shape} does not match prob {prob.shape[1:]}")

    out = {
        "prob_shape": list(prob.shape),
        "label_shape": list(lab.shape),
        "ink_fraction": float(lab.mean()),
        "pixel_auc": {},
    }
    for z in range(prob.shape[0]):
        out["pixel_auc"][str(z)] = float(roc_auc_score(lab.ravel(), prob[z].ravel()))
    out["pixel_auc_maxz"] = float(roc_auc_score(lab.ravel(), prob.max(0).ravel()))
    best_z = max(out["pixel_auc"], key=out["pixel_auc"].get)
    out["best_z"] = int(best_z)

    tm = tile_means(prob[int(best_z)])
    lm = tile_means(lab.astype(np.float32))
    yt = (lm > 0.1).ravel()
    if yt.sum() and (~yt).sum():
        out["tile_auc"] = float(roc_auc_score(yt, tm.ravel()))
        out["tile_positives"] = int(yt.sum())

    if args.pred_2d:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        pub_full = np.asarray(Image.open(args.pred_2d))
        scale = pub_full.shape[0] // lab_full.shape[0]
        pub = pub_full[y0 * scale:y1 * scale, x0 * scale:x1 * scale][:: args.stride * scale, :: args.stride * scale].astype(np.float32) / 255.0
        out["published2d_pixel_auc"] = float(roc_auc_score(lab.ravel(), pub.ravel()))
        if yt.sum() and (~yt).sum():
            out["published2d_tile_auc"] = float(roc_auc_score(yt, tile_means(pub).ravel()))

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
