"""Orientation-ensembled inference and label-free canonical-orientation selection.

Runs the model at 0/90/180/270 degrees in the surface plane, rotates each
prediction back to the canonical frame, and reports:
  * AUC of every single rotation,
  * AUC of the mean prediction (orientation ensemble),
  * AUC of the rotation chosen by a label-free stroke-coherence score.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ink3d.infer import infer_bbox, load_checkpoint


def stroke_coherence(img: np.ndarray) -> float:
    gy, gx = np.gradient(img.astype(np.float32))
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    return float(np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-12))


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

    probs, rows = [], []
    for k in range(4):
        v = np.rot90(vol, k, axes=(1, 2)) if k else vol
        t0 = time.time()
        p = infer_bbox(model, v, tuple(args.bbox), args.step, torch.device("cpu"), args.spacing_um)
        if k:
            p = np.rot90(p, -k, axes=(1, 2))
        probs.append(p)
        pmax = p.max(0)
        rows.append(
            {
                "rot90": k * 90,
                "pixel_auc": float(roc_auc_score(lab.ravel(), pmax.ravel())),
                "stroke_coherence": stroke_coherence(pmax),
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(rows[-1], flush=True)

    ens = np.mean(probs, axis=0)
    ens_auc = float(roc_auc_score(lab.ravel(), ens.max(0).ravel()))
    best_rot = max(rows, key=lambda r: r["stroke_coherence"])
    out = {
        "bbox": args.bbox,
        "label_bbox": args.label_bbox,
        "rotations": rows,
        "ensemble_pixel_auc": ens_auc,
        "ensemble_gain_vs_worst": round(ens_auc - min(r["pixel_auc"] for r in rows), 4),
        "ensemble_gain_vs_mean": round(ens_auc - float(np.mean([r["pixel_auc"] for r in rows])), 4),
        "canonical_choice_rot90": best_rot["rot90"],
        "canonical_choice_auc": best_rot["pixel_auc"],
        "canonical_choice_is_best": best_rot["pixel_auc"] == max(r["pixel_auc"] for r in rows),
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    np.save(args.out.replace(".json", "_probs.npy"), np.stack(probs))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
