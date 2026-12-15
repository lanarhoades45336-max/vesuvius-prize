"""Rank tiles of a whole scroll (or any volume) with the 3D ink model."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from ink3d.infer import infer_bbox, load_checkpoint


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", required=True)
    ap.add_argument("--bbox", type=int, nargs=6, required=True, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--stride", type=int, default=0, help="tile step, 0 = tile size")
    ap.add_argument("--step", type=int, default=64)
    ap.add_argument("--spacing-um", type=float, default=2.399)
    ap.add_argument("--checkpoint", default="/tmp/stos.pt")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    vol = np.load(args.volume, mmap_mode="r")
    z0, y0, x0, z1, y1, x1 = args.bbox
    model, _ = load_checkpoint(args.checkpoint, device="cpu")
    model.eval()
    stride = args.stride or args.tile

    rows = []
    for y in range(y0, y1 - args.tile + 1, stride):
        for x in range(x0, x1 - args.tile + 1, stride):
            sub = np.asarray(vol[z0:z1, y:y + args.tile, x:x + args.tile])
            p = infer_bbox(model, sub, (0, 0, 0, sub.shape[0], sub.shape[1], sub.shape[2]), args.step, torch.device("cpu"), args.spacing_um)
            rows.append({"y": y, "x": x, "mean": float(p.max(0).mean()), "p95": float(np.percentile(p.max(0), 95))})
            print(f"tile {y},{x} mean={rows[-1]['mean']:.3f}", flush=True)

    rows.sort(key=lambda r: -r["mean"])
    top = rows[: args.top]
    for i, r in enumerate(top):
        r["rank"] = i + 1

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(np.asarray(vol[z0:z1, y0:y1, x0:x1]).max(0), cmap="gray")
        for r in top:
            ax.add_patch(Rectangle((r["x"] - x0, r["y"] - y0), args.tile, args.tile, fill=False, ec="#39d353", lw=1.2))
            ax.text(r["x"] - x0 + 3, r["y"] - y0 + 14, str(r["rank"]), color="#39d353", fontsize=8)
        ax.set_title(f"top {args.top} tiles ({args.tile}px) by mean ink probability")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(args.out_png, dpi=150)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)

    with open(args.out_json, "w") as fh:
        json.dump({"bbox": args.bbox, "tile": args.tile, "n_tiles": len(rows), "top": top}, fh, indent=2)
    print(json.dumps({"n_tiles": len(rows), "top3": top[:3]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
