"""Reading sheet: surface letter components for a human reader (First Letters)."""
from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-2d", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--bbox", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    y0, y1, x0, x1 = args.bbox
    lab = np.load(args.labels)[y0:y1, x0:x1][::4, ::4] > 0
    pub = np.asarray(Image.open(args.pred_2d))
    scale = pub.shape[0] // np.load(args.labels, mmap_mode="r").shape[0]
    two = pub[y0 * scale:y1 * scale, x0 * scale:x1 * scale][:: 4 * scale, :: 4 * scale].astype(np.float32) / 255.0

    L, n = ndi.label(lab)
    boxes = []
    for i in range(1, n + 1):
        ys, xs = np.where(L == i)
        if len(ys) >= 8:
            boxes.append((int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())))
    boxes.sort(key=lambda b: b[2])

    # detection recall: each GT letter is matched by a thresholded 2D component
    m = two > 0.5
    C, k = ndi.label(m)
    comps = []
    for i in range(1, k + 1):
        ys, xs = np.where(C == i)
        if len(ys) >= 20:
            comps.append((int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())))

    def iou(a, b):
        ya, yb, xa, xb = a
        yc, yd, xc, xd = b
        iy = max(0, min(yb, yd) - max(ya, yc) + 1)
        ix = max(0, min(xb, xd) - max(xa, xc) + 1)
        inter = iy * ix
        return inter / ((yb - ya + 1) * (xb - xa + 1) + (yd - yc + 1) * (xd - xc + 1) - inter)

    matched = sum(1 for g in boxes if any(iou(g, c) >= 0.5 for c in comps))
    out = {
        "gt_letters": len(boxes),
        "detected_at_iou_0.5": matched,
        "recall": round(matched / max(1, len(boxes)), 3),
        "boxes": [{"y": a, "x": c, "h": b - a + 1, "w": d - c + 1} for (a, b, c, d) in boxes],
    }

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(boxes)
        fig, axes = plt.subplots(1, n, figsize=(2.0 * n, 2.4))
        axes = np.atleast_1d(axes)
        for ax, (a, b, c, d) in zip(axes, boxes):
            pad = 3
            patch = two[max(0, a - pad):b + pad, max(0, c - pad):d + pad]
            ax.imshow(patch, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        fig.suptitle("letters surfaced from the 2D prediction (left to right)", fontsize=10)
        fig.tight_layout()
        fig.savefig(args.out_png, dpi=180)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)

    with open(args.out_json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
