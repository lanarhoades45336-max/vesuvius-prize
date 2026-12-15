"""Evaluate a checkpoint at 4 rotations on the 16 tiles (optional TTA)."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from ink3d.infer import infer_bbox, load_checkpoint

Image.MAX_IMAGE_PIXELS = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/tmp/stos_rot.pt")
    ap.add_argument("--tiles", default="/tmp/tiles16.txt")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--out", default="results/ph1667_rot_finetune_eval.json")
    args = ap.parse_args()

    model, _ = load_checkpoint("/tmp/stos.pt", device="cpu")
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()
    vol = np.load("/tmp/vol_4000_2500.npy")
    lab_full = np.load("/tmp/labels/l2.npy", mmap_mode="r")
    pub = np.asarray(Image.open("/tmp/ph1667_pred.tif"))
    scale = pub.shape[0] // lab_full.shape[0]
    rows = []
    for line in open(args.tiles):
        Y, X = (int(v) for v in line.split())
        y0, x0 = Y - 4000, X - 2500
        bbox = (0, y0, x0, 109, y0 + 256, x0 + 256)
        lab = (np.asarray(lab_full[Y:Y + 256, X:X + 256])[::4, ::4] > 0)
        two = pub[Y * scale:(Y + 256) * scale, X * scale:(X + 256) * scale][::4 * scale, ::4 * scale].astype(np.float32) / 255.0
        probs = []
        for k in range(4):
            v = np.rot90(vol, k, axes=(1, 2)) if k else vol
            p = infer_bbox(model, v, bbox, 96, torch.device("cpu"), 2.399, tta=args.tta)
            if k:
                p = np.rot90(p, -k, axes=(1, 2))
            probs.append(p)
        aucs = [float(roc_auc_score(lab.ravel(), p.max(0).ravel())) for p in probs]
        corr = [float(np.corrcoef(p.max(0).ravel(), two.ravel())[0, 1]) for p in probs]
        pick = int(np.argmax(corr))
        rows.append({"region": f"{Y}_{X}", "aucs": [round(a, 3) for a in aucs], "pick": pick, "picked_auc": round(aucs[pick], 3)})
        print(rows[-1], flush=True)
    agg = {
        "n": len(rows),
        "mean_fixed0": float(np.mean([r["aucs"][0] for r in rows])),
        "mean_picked": float(np.mean([r["picked_auc"] for r in rows])),
        "mean_oracle": float(np.mean([max(r["aucs"]) for r in rows])),
        "mean_worst": float(np.mean([min(r["aucs"]) for r in rows])),
        "mean_spread": float(np.mean([max(r["aucs"]) - min(r["aucs"]) for r in rows])),
        "optimal_picks": int(sum(1 for r in rows if r["picked_auc"] == max(r["aucs"]))),
        "tta": args.tta,
    }
    print(json.dumps(agg, indent=2))
    json.dump({"aggregate": agg, "regions": rows}, open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
