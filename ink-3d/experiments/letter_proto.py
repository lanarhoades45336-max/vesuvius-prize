"""Prototypical readout on pretrained features for the six PHerc1667 letters."""
from __future__ import annotations

import json

import numpy as np
import torch

from experiments.letter_icdar import Net
from experiments.letter_tta import CLASSES, GT, crops

ROOT = "/workspace/project/work/icdar/ICDAR2023_Competition_on_Detection_and_Recognition_of_Greek_Letters_on_Papyri_Dataset"


def feats(net, xs: np.ndarray) -> np.ndarray:
    out = []
    h = net.head[2].register_forward_hook(lambda m, i, o: out.append(o.detach()))
    with torch.no_grad():
        net(torch.from_numpy(xs)[:, None])
    h.remove()
    return out[0].numpy()


def main() -> int:
    ck = torch.load("results/letter_icdar.pt", map_location="cpu")
    net = Net(len(CLASSES))
    net.load_state_dict(ck["state"])
    net.eval()
    cs = [((c - c.mean()) / (c.std() + 1e-6)).astype(np.float32) for c in crops()]
    F = feats(net, np.stack(cs))
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)

    rows = []
    for h in range(6):
        sims = F @ F[h]
        others = [j for j in range(6) if j != h]
        best = max(others, key=lambda j: sims[j])
        pred = GT[best]
        rows.append({"held_out": GT[h], "pred": pred, "sim": round(float(sims[best]), 3),
                     "top1": GT[int(np.argmax(sims))], "is_self": int(np.argmax(sims)) == h})
        print(rows[-1], flush=True)
    loo = sum(r["held_out"] == r["pred"] for r in rows) / 6
    selfhit = sum(r["is_self"] for r in rows)
    print("LOO proto", loo, "| self-nearest", selfhit, "/6")
    json.dump({"rows": rows, "loo_accuracy": loo, "self_nearest": selfhit}, open("results/ph1667_letter_proto.json", "w"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
