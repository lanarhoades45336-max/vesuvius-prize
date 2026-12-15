"""In-plane orientation sensitivity of the stos ink model.

Rotates the CT volume by 0/90/180/270 degrees in the surface plane, re-runs
inference on each rotation, rotates the prediction back, and scores every
rotation against the same ground-truth labels.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ink3d.infer import infer_bbox, load_checkpoint


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--bbox", type=int, nargs=6, required=True, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    ap.add_argument("--label-bbox", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--step", type=int, default=64)
    ap.add_argument("--spacing-um", type=float, default=2.399)
    ap.add_argument("--checkpoint", default="/tmp/stos.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    vol = np.load(args.volume)
    lab_full = np.load(args.labels)
    y0, y1, x0, x1 = args.label_bbox
    lab = lab_full[y0:y1, x0:x1][:: args.stride, :: args.stride] > 0

    model, _ = load_checkpoint(args.checkpoint, device="cpu")
    model.eval()

    rows = []
    for k in range(4):
        v = np.rot90(vol, k, axes=(1, 2)) if k else vol
        t0 = time.time()
        prob = infer_bbox(model, v, tuple(args.bbox), args.step, torch.device("cpu"), args.spacing_um)
        if k:
            prob = np.rot90(prob, -k, axes=(1, 2))
        auc = float(roc_auc_score(lab.ravel(), prob.max(0).ravel()))
        rows.append({"rot90": k * 90, "pixel_auc": auc, "seconds": round(time.time() - t0, 1)})
        print(rows[-1], flush=True)

    base = rows[0]["pixel_auc"]
    for r in rows:
        r["delta_vs_0"] = round(r["pixel_auc"] - base, 4)
    out = {
        "bbox": args.bbox,
        "label_bbox": args.label_bbox,
        "rotations": rows,
        "max_abs_delta": round(max(abs(r["delta_vs_0"]) for r in rows), 4),
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
