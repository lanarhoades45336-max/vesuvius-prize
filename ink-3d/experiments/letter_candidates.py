"""Letter-candidate extraction from a 3D ink probability map.

Thresholds the max-z probability, labels connected components, filters them by
size/aspect, and writes a ranked gallery plus a JSON of boxes and scores.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import ndimage as ndi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--min-area", type=int, default=20)
    ap.add_argument("--max-area", type=int, default=4000)
    ap.add_argument("--top", type=int, default=24)
    args = ap.parse_args()

    pmax = np.load(args.prob).max(0)
    mask = pmax > args.threshold
    lab, n = ndi.label(mask)
    rows = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        area = len(ys)
        if not (args.min_area <= area <= args.max_area):
            continue
        h = ys.max() - ys.min() + 1
        w = xs.max() - xs.min() + 1
        aspect = w / h
        if not (0.15 <= aspect <= 6.0):
            continue
        fill = area / float(h * w)
        conf = float(pmax[ys, xs].mean())
        rows.append(
            {
                "y": int(ys.min()),
                "x": int(xs.min()),
                "h": int(h),
                "w": int(w),
                "area": int(area),
                "aspect": round(float(aspect), 2),
                "fill": round(float(fill), 2),
                "confidence": round(conf, 3),
            }
        )
    rows.sort(key=lambda r: -r["confidence"])
    rows = rows[: args.top]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols = 8
        nrows = max(1, (len(rows) + cols - 1) // cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(cols * 1.5, nrows * 1.6))
        axes = np.atleast_2d(axes)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, r in zip(axes.ravel(), rows):
            pad = 3
            y0, y1 = max(0, r["y"] - pad), min(pmax.shape[0], r["y"] + r["h"] + pad)
            x0, x1 = max(0, r["x"] - pad), min(pmax.shape[1], r["x"] + r["w"] + pad)
            ax.imshow(pmax[y0:y1, x0:x1], cmap="inferno", vmin=0, vmax=1)
            ax.set_title(f"{r['confidence']:.2f}", fontsize=7)
        fig.tight_layout()
        fig.savefig(args.out_png, dpi=150)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)

    with open(args.out_json, "w") as fh:
        json.dump({"threshold": args.threshold, "n_candidates": len(rows), "candidates": rows}, fh, indent=2)
    print(json.dumps({"n_candidates": len(rows), "top": rows[:5]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
