"""Leave-one-out fine-tuning of the ICDAR recognizer on the six PHerc1667 letters."""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.nn import functional as F

from experiments.letter_icdar import Net
from experiments.letter_tta import CLASSES, GT, crops


def augment(c: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from PIL import Image
    from scipy import ndimage as ndi
    ang = rng.uniform(-15, 15)
    sc = rng.uniform(0.9, 1.1)
    im = Image.fromarray(c).resize((int(32 * sc), int(32 * sc))).rotate(ang, resample=Image.BILINEAR).resize((32, 32))
    a = np.asarray(im, dtype=np.float32)
    r = rng.random()
    if r < 0.3:
        a = ndi.grey_dilation(a, size=2)
    elif r < 0.6:
        a = ndi.grey_erosion(a, size=2)
    a = ndi.gaussian_filter(a, rng.uniform(0.3, 1.0))
    a = a + rng.normal(0, rng.uniform(0.01, 0.08), a.shape)
    a = np.roll(a, rng.integers(-2, 3), axis=0)
    a = np.roll(a, rng.integers(-2, 3), axis=1)
    return ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)


def main() -> int:
    cs = crops()
    idx = {c: i for i, c in enumerate(CLASSES)}
    rows = []
    for h in range(6):
        torch.manual_seed(h)
        net = Net(len(CLASSES))
        net.load_state_dict(torch.load("results/letter_icdar.pt", map_location="cpu")["state"])
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        rng = np.random.default_rng(h)
        xs, ys = [], []
        for j, (c, gt) in enumerate(zip(cs, GT)):
            if j == h:
                continue
            for _ in range(80):
                xs.append(augment(c, rng))
                ys.append(idx[gt])
        X = torch.from_numpy(np.stack(xs))[:, None]
        Y = torch.from_numpy(np.array(ys))
        net.train()
        for step in range(200):
            sel = torch.randint(0, len(X), (32,))
            loss = F.cross_entropy(net(X[sel]), Y[sel])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        q = ((cs[h] - cs[h].mean()) / (cs[h].std() + 1e-6)).astype(np.float32)
        with torch.no_grad():
            p = net(torch.from_numpy(q)[None, None]).softmax(1)[0]
        pred = CLASSES[int(p.argmax())]
        rows.append({"held_out": GT[h], "pred": pred, "conf": round(float(p.max()), 3)})
        print(rows[-1], flush=True)
    acc = sum(r["held_out"] == r["pred"] for r in rows) / len(rows)
    print("LOO accuracy", acc)
    json.dump({"rows": rows, "loo_accuracy": acc}, open("results/ph1667_letter_loo.json", "w"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
