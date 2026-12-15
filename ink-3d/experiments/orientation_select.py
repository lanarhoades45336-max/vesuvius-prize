"""2D-guided orientation selection for the 3D ink model.

The cheap 2D prediction is used as an orientation prior: run the 3D model at
0/90/180/270 degrees, rotate each prediction back, and keep the one that
correlates most with the 2D map. No labels, no training, 4x inference.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

Image.MAX_IMAGE_PIXELS = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="gate_r{y}_{x}_probs.npy files")
    ap.add_argument("--pred-2d", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lab_full = np.load(args.labels, mmap_mode="r")
    pub = np.asarray(Image.open(args.pred_2d))
    scale = pub.shape[0] // lab_full.shape[0]

    regions = []
    for f in sorted(args.probs):
        import re as _re
        _m = _re.search(r"r(\d+)_(\d+)_probs", f)
        y, x = int(_m.group(1)), int(_m.group(2))
        y0, x0 = 4000 + y, 2500 + x
        y1, x1 = y0 + args.size, x0 + args.size
        lab = (np.asarray(lab_full[y0:y1, x0:x1])[:: args.stride, :: args.stride] > 0)
        two = pub[y0 * scale:y1 * scale, x0 * scale:x1 * scale][:: args.stride * scale, :: args.stride * scale].astype(np.float32) / 255.0
        probs = np.load(f)
        pm = probs.max(1)
        if pm.shape[1:] != lab.shape or lab.min() == lab.max():
            continue
        aucs = [float(roc_auc_score(lab.ravel(), pm[k].ravel())) for k in range(4)]
        if not all(np.isfinite(aucs)):
            continue
        cors = [float(np.corrcoef(pm[k].ravel(), two.ravel())[0, 1]) for k in range(4)]
        pick = int(np.argmax(cors))
        regions.append(
            {
                "region": f"{y}_{x}",
                "aucs": [round(a, 3) for a in aucs],
                "corr_with_2d": [round(c, 3) for c in cors],
                "picked_rot": pick * 90,
                "picked_auc": round(aucs[pick], 3),
                "best_auc": round(max(aucs), 3),
                "fixed0_auc": round(aucs[0], 3),
                "worst_auc": round(min(aucs), 3),
            }
        )

    out = {
        "regions": regions,
        "picked_mean": round(float(np.mean([r["picked_auc"] for r in regions])), 4),
        "best_mean": round(float(np.mean([r["best_auc"] for r in regions])), 4),
        "fixed0_mean": round(float(np.mean([r["fixed0_auc"] for r in regions])), 4),
        "worst_mean": round(float(np.mean([r["worst_auc"] for r in regions])), 4),
    }
    out["gap_to_oracle"] = round(out["picked_mean"] - out["best_mean"], 4)
    out["gain_vs_fixed0"] = round(out["picked_mean"] - out["fixed0_mean"], 4)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
