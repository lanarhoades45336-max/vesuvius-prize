"""Figure for the orientation-sensitivity study."""
from __future__ import annotations

import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def key(f: str) -> str:
    base = f.split("/")[-1]
    return base.split("_r")[-1].split("_")[0].split(".")[0]


def load() -> tuple[list[str], dict[str, dict[int, float]], dict[str, float]]:
    rot, ens = {}, {}
    for f in sorted(glob.glob("results/ph1667_orientation_r*.json")):
        d = json.load(open(f))
        rot[key(f)] = {r["rot90"]: r["pixel_auc"] for r in d["rotations"]}
    for f in sorted(glob.glob("results/ph1667_orientation_ensemble_r*.json")):
        d = json.load(open(f))
        ens[key(f)] = d["ensemble_pixel_auc"]
    return sorted(rot), rot, ens


def main() -> int:
    regions, rot, ens = load()
    angles = [0, 90, 180, 270]
    x = np.arange(len(regions))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.6))
    colors = ["#2b6cb0", "#4299e1", "#e53e3e", "#38a169"]
    for i, a in enumerate(angles):
        ax.bar(x + (i - 1.5) * width, [rot[r][a] for r in regions], width, label=f"{a} deg", color=colors[i])
    ax.scatter(x, [ens[r] for r in regions], marker="D", s=70, color="black", zorder=5, label="4-way ensemble")
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"region {r}" for r in regions])
    ax.set_ylabel("pixel AUC vs ground truth")
    ax.set_ylim(0.35, 0.85)
    ax.set_title("stos ink model is not rotation-equivariant (PHerc1667, 512x512 regions)")
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig("docs/orientation.png", dpi=160)
    print("saved docs/orientation.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
