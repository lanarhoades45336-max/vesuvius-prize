"""Learned gate that picks the in-plane rotation per region.

For every region we have four predictions (0/90/180/270) and their AUC. The
gate is trained on cheap features of each prediction (and of the input) to
predict the AUC of that rotation; at test time it picks the argmax. Scored
leave-one-region-out against the best, mean and worst single rotation.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

LABELS = {
    "300": (4300, 4812, 2800, 3312),
    "900": (4900, 5412, 3400, 3912),
    "1400": (5400, 5912, 3900, 4412),
}


def label_bbox(region: str) -> tuple[int, int, int, int]:
    if region in LABELS:
        return LABELS[region]
    y, x = (int(v) for v in region.split("_"))
    return 4000 + y, 4000 + y + 512, 2500 + x, 2500 + x + 512


def entropy(p: np.ndarray) -> float:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(q * np.log(q) + (1 - q) * np.log(1 - q)).mean())


def coherence(img: np.ndarray) -> float:
    gy, gx = np.gradient(img.astype(np.float32))
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    return float(np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy) / (jxx + jyy + 1e-12))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()

    lab_full = np.load(args.labels)
    rows = []
    for f in sorted(glob.glob("results/gate_r*_probs.npy")):
        region = f.split("gate_r")[-1].replace("_probs.npy", "")
        y0, y1, x0, x1 = label_bbox(region)
        lab = (lab_full[y0:y1, x0:x1][:: args.stride, :: args.stride] > 0).ravel()
        probs = np.load(f)
        pm = probs.max(1)
        if lab.min() == lab.max():
            continue
        aucs = [roc_auc_score(lab, pm[k].ravel()) for k in range(4)]
        if not all(np.isfinite(aucs)):
            continue
        for k in range(4):
            others = np.mean([pm[j] for j in range(4) if j != k], axis=0)
            feat = [
                float(pm[k].mean()),
                float(pm[k].std()),
                entropy(pm[k]),
                coherence(pm[k]),
                float(np.percentile(pm[k], 95)),
                float((pm[k] > 0.5).mean()),
                float(np.corrcoef(pm[k].ravel(), others.ravel())[0, 1]),
            ]
            rows.append({"region": region, "rot": k * 90, "auc": aucs[k], "features": feat})

    regions = sorted({r["region"] for r in rows})
    X = np.array([r["features"] for r in rows], dtype=np.float64)
    y = np.array([r["auc"] for r in rows], dtype=np.float64)

    preds = np.zeros(len(rows))
    for held in regions:
        tr = np.array([r["region"] != held for r in rows])
        sc = StandardScaler().fit(X[tr])
        m = Ridge(alpha=1.0).fit(sc.transform(X[tr]), y[tr])
        preds[~tr] = m.predict(sc.transform(X[~tr]))

    out = {"n_regions": len(regions), "regions": regions, "folds": []}
    for held in regions:
        idx = [i for i, r in enumerate(rows) if r["region"] == held]
        true = y[idx]
        pick = int(np.argmax(preds[idx]))
        out["folds"].append(
            {
                "region": held,
                "aucs": [round(float(a), 3) for a in true],
                "picked_rot": int(rows[idx[pick]]["rot"]),
                "picked_auc": round(float(true[pick]), 3),
                "best_auc": round(float(true.max()), 3),
                "mean_auc": round(float(true.mean()), 3),
                "worst_auc": round(float(true.min()), 3),
            }
        )
    out["picked_mean"] = round(float(np.mean([f["picked_auc"] for f in out["folds"]])), 4)
    out["best_mean"] = round(float(np.mean([f["best_auc"] for f in out["folds"]])), 4)
    out["mean_mean"] = round(float(np.mean([f["mean_auc"] for f in out["folds"]])), 4)
    out["worst_mean"] = round(float(np.mean([f["worst_auc"] for f in out["folds"]])), 4)

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
