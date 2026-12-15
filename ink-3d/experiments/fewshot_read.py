"""Leave-one-out few-shot reading with the 6 known letters of the region."""
from __future__ import annotations

import json
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter

from experiments.letter_recognizer import CHARS, Net, to_tensor

TEXT = "NOTAIK"


def augment(a: np.ndarray, rng: random.Random) -> np.ndarray:
    img = Image.fromarray((a * 255).astype(np.uint8))
    img = img.rotate(rng.uniform(-15, 15), resample=Image.BILINEAR)
    s = rng.uniform(0.8, 1.2)
    img = img.resize((max(8, int(32 * s)), max(8, int(32 * s))), Image.LANCZOS).resize((32, 32), Image.LANCZOS)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.2)))
    b = np.asarray(img).astype(np.float32) / 255.0
    b += np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(0.0, 0.15), b.shape).astype(np.float32)
    return np.clip(b, 0, 1)


def main() -> int:
    crops = np.load("/tmp/letters6.npy")  # (6,32,32) float 0..1
    labels = [CHARS.index(c) for c in TEXT]
    rng = random.Random(0)
    results = []
    for hold in range(6):
        net = Net(len(CHARS))
        net.load_state_dict(torch.load("/tmp/letter_cnn.pt", map_location="cpu"))
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        lossf = nn.CrossEntropyLoss()
        train_idx = [i for i in range(6) if i != hold]
        for step in range(300):
            xs = torch.stack([to_tensor(augment(crops[i], rng)) for i in train_idx])
            ys = torch.tensor([labels[i] for i in train_idx])
            opt.zero_grad()
            loss = lossf(net(xs), ys)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.softmax(net(to_tensor(crops[hold]).unsqueeze(0)), 1)[0]
        pred = CHARS[int(p.argmax())]
        results.append({"held_out": TEXT[hold], "pred": pred, "conf": round(float(p.max()), 3)})
        print(hold, TEXT[hold], "->", pred, round(float(p.max()), 3), flush=True)
    acc = sum(r["pred"] == r["held_out"] for r in results) / 6
    out = {"loo_accuracy": acc, "results": results}
    json.dump(out, open("results/ph1667_fewshot_read.json", "w"), indent=2)
    print("LOO accuracy", acc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
