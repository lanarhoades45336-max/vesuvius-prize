"""Letter-candidate contact sheet for any 2D ink prediction (no labels needed)."""
from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    pub = np.asarray(Image.open(args.pred)).astype(np.float32) / 255.0
    H, W = pub.shape
    rows = []
    for t in (0.45, 0.5, 0.55, 0.6):
        C, k = ndi.label(pub > t)
        for i in range(1, k + 1):
            ys, xs = np.where(C == i)
            if not 20 <= len(ys) <= 4000:
                continue
            h = int(ys.max() - ys.min() + 1)
            w = int(xs.max() - xs.min() + 1)
            aspect = w / h
            fill = len(ys) / (h * w)
            if not (0.2 <= aspect <= 5 and 0.2 <= fill <= 0.9 and 20 <= h <= 160):
                continue
            rows.append({"y": int(ys.min()), "x": int(xs.min()), "h": h, "w": w, "conf": float(pub[ys, xs].mean())})
    rows.sort(key=lambda r: -r["conf"])
    keep = []
    for r in rows:
        cy, cx = r["y"] + r["h"] / 2, r["x"] + r["w"] / 2
        if all(abs(cy - (q["y"] + q["h"] / 2)) > 8 or abs(cx - (q["x"] + q["w"] / 2)) > 8 for q in keep):
            keep.append(r)
    top = keep[: args.top]
    for i, r in enumerate(top):
        r["rank"] = i + 1

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols = 6
        rows_n = (len(top) + cols - 1) // cols
        fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.2, rows_n * 2.4))
        axes = np.atleast_1d(axes).ravel()
        for ax, r in zip(axes, top):
            pad = 3
            patch = pub[max(0, r["y"] - pad):r["y"] + r["h"] + pad, max(0, r["x"] - pad):r["x"] + r["w"] + pad]
            ax.imshow(patch, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"#{r['rank']} {r['conf']:.2f}", fontsize=7)
            ax.axis("off")
        for ax in axes[len(top):]:
            ax.axis("off")
        fig.suptitle(f"letter candidates — {args.pred.split('/')[-1][:60]}", fontsize=9)
        fig.tight_layout()
        fig.savefig(args.out_png, dpi=160)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)

    with open(args.out_json, "w") as fh:
        json.dump({"pred": args.pred, "n_candidates": len(keep), "top": top}, fh, indent=2)
    print(json.dumps({"n_candidates": len(keep), "top3": top[:3]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
