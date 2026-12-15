"""Compare label-free orientation selectors on the 16 stored regions."""
from __future__ import annotations

import glob
import json
import re

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

Image.MAX_IMAGE_PIXELS = None
ROTS = [0, 90, 180, 270]


def main() -> int:
    lab_full = np.load("/tmp/labels/l2.npy", mmap_mode="r")
    pub = np.asarray(Image.open("/tmp/ph1667_pred.tif"))
    scale = pub.shape[0] // lab_full.shape[0]
    rows = []
    for pf in sorted(glob.glob("results/t256_r*_probs.npy")):
        m = re.search(r"t256_r(\d+)_(\d+)_probs", pf)
        y, x = int(m.group(1)), int(m.group(2))
        y0, x0 = 4000 + y, 2500 + x
        lab = (np.asarray(lab_full[y0:y0 + 256, x0:x0 + 256])[::4, ::4] > 0)
        two = pub[y0 * scale:(y0 + 256) * scale, x0 * scale:(x0 + 256) * scale][::4 * scale, ::4 * scale].astype(np.float32) / 255.0
        probs = np.load(pf)
        pm = probs.max(1)
        if pm.shape[1:] != lab.shape or lab.min() == lab.max():
            continue
        jf = pf.replace("_probs.npy", ".json")
        j = json.load(open(jf))
        coh = {r["rot90"]: r["stroke_coherence"] for r in j["rotations"]}
        corr = np.array([np.corrcoef(pm[k].ravel(), two.ravel())[0, 1] for k in range(4)])
        cohv = np.array([coh[r] for r in ROTS])
        aucs = np.array([roc_auc_score(lab.ravel(), pm[k].ravel()) for k in range(4)])
        rows.append({"region": f"{y}_{x}", "corr": corr, "coh": cohv, "aucs": aucs, "pm": pm, "lab": lab})

    def z(a):
        return (a - a.mean()) / (a.std() + 1e-9)

    out = {}
    out["argmax_corr"] = float(np.mean([r["aucs"][int(np.argmax(r["corr"]))] for r in rows]))
    out["argmax_coh"] = float(np.mean([r["aucs"][int(np.argmax(r["coh"]))] for r in rows]))
    out["argmax_corr+coh"] = float(np.mean([r["aucs"][int(np.argmax(z(r["corr"]) + z(r["coh"])))] for r in rows]))
    out["fixed0"] = float(np.mean([r["aucs"][0] for r in rows]))
    out["oracle"] = float(np.mean([r["aucs"].max() for r in rows]))
    out["worst"] = float(np.mean([r["aucs"].min() for r in rows]))
    for T in (0.05, 0.1, 0.2):
        vals = []
        for r in rows:
            w = np.exp(z(r["corr"]) / T); w /= w.sum()
            blend = (w[:, None, None] * r["pm"]).sum(0)
            vals.append(roc_auc_score(r["lab"].ravel(), blend.ravel()))
        out[f"soft_corr_T{T}"] = float(np.mean(vals))
    for T in (0.1, 0.2):
        vals = []
        for r in rows:
            w = np.exp((z(r["corr"]) + z(r["coh"])) / T); w /= w.sum()
            blend = (w[:, None, None] * r["pm"]).sum(0)
            vals.append(roc_auc_score(r["lab"].ravel(), blend.ravel()))
        out[f"soft_corr+coh_T{T}"] = float(np.mean(vals))

    print(json.dumps(out, indent=2))
    json.dump({"n_regions": len(rows), "selectors": out}, open("results/ph1667_orientation_fusion.json", "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
