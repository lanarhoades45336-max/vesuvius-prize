"""Rank tiles of an ink probability map: where to read first."""
from __future__ import annotations

import argparse
import json

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True)
    ap.add_argument("--tile", type=int, default=50)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    pm = np.load(args.prob).max(0)
    H, W = pm.shape
    t = args.tile
    rows = []
    for y in range(0, H - t + 1, t):
        for x in range(0, W - t + 1, t):
            patch = pm[y:y + t, x:x + t]
            rows.append({"y": y, "x": x, "mean": float(patch.mean()), "p95": float(np.percentile(patch, 95))})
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
        ax.imshow(pm, cmap="inferno", vmin=0, vmax=1)
        for r in top:
            ax.add_patch(Rectangle((r["x"], r["y"]), t, t, fill=False, ec="#39d353", lw=1.2))
            ax.text(r["x"] + 2, r["y"] + 10, str(r["rank"]), color="#39d353", fontsize=7)
        ax.set_title(f"top {args.top} tiles by mean ink probability ({t}x{t})")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(args.out_png, dpi=160)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)

    with open(args.out_json, "w") as fh:
        json.dump({"tile": t, "n_tiles": len(rows), "top": top}, fh, indent=2)
    print(json.dumps({"n_tiles": len(rows), "top3": top[:3]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
