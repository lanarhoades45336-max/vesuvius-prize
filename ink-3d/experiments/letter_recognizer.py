"""Synthetic-to-real capital-letter recognizer.

Trains a small CNN on rendered capitals (DejaVu families, random size,
rotation, blur, noise) and applies it to letter components cropped from the
published 2D ink map.
"""
from __future__ import annotations

import argparse
import glob
import json
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = glob.glob("/usr/share/fonts/truetype/dejavu/*.ttf")
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Net(nn.Module):
    def __init__(self, n: int = 26):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def render(ch: str, rng: random.Random) -> np.ndarray:
    size = rng.randint(18, 30)
    font = ImageFont.truetype(rng.choice(FONTS), size)
    img = Image.new("L", (56, 56), 0)
    d = ImageDraw.Draw(img)
    bbox = d.textbbox((0, 0), ch, font=font)
    d.text(((56 - (bbox[2] - bbox[0])) / 2 - bbox[0], (56 - (bbox[3] - bbox[1])) / 2 - bbox[1]), ch, fill=255, font=font)
    img = img.rotate(rng.uniform(-10, 10), resample=Image.BILINEAR)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.4)))
    img = img.resize((32, 32), Image.LANCZOS)
    a = np.asarray(img).astype(np.float32) / 255.0
    a += np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(0.0, 0.12), a.shape).astype(np.float32)
    return np.clip(a, 0, 1)


def to_tensor(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((a - 0.3) / 0.25).unsqueeze(0).float()


def train(epochs: int, per_class: int, seed: int) -> Net:
    rng = random.Random(seed)
    xs, ys = [], []
    for ci, ch in enumerate(CHARS):
        for _ in range(per_class):
            xs.append(render(ch, rng))
            ys.append(ci)
    X = torch.stack([to_tensor(a) for a in xs])
    Y = torch.tensor(ys)
    net = Net(len(CHARS))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            out = net(X[idx])
            loss = lossf(out, Y[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        print(f"epoch {ep + 1}/{epochs} loss {tot / n:.3f}", flush=True)
    return net


def predict(net: Net, patch: np.ndarray) -> tuple[str, float]:
    with torch.no_grad():
        p = torch.softmax(net(to_tensor(patch).unsqueeze(0)), 1)[0]
    k = int(p.argmax())
    return CHARS[k], float(p[k])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "predict"], required=True)
    ap.add_argument("--model", default="/tmp/letter_cnn.pt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pred-2d")
    ap.add_argument("--labels")
    ap.add_argument("--bbox", type=int, nargs=4)
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.mode == "train":
        net = train(args.epochs, args.per_class, args.seed)
        torch.save(net.state_dict(), args.model)
        print("saved", args.model)
        return 0

    from scipy import ndimage as ndi

    Image.MAX_IMAGE_PIXELS = None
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

    net = Net(len(CHARS))
    net.load_state_dict(torch.load(args.model, map_location="cpu"))
    net.eval()

    rows = []
    for (a, b, c, d) in boxes:
        pad = 3
        patch = two[max(0, a - pad):b + pad, max(0, c - pad):d + pad]
        pi = Image.fromarray((patch * 255).astype(np.uint8)).resize((32, 32), Image.LANCZOS)
        arr = np.asarray(pi).astype(np.float32) / 255.0
        ch, conf = predict(net, arr)
        rows.append({"box": [a, b, c, d], "char": ch, "confidence": round(conf, 3)})

    text = "".join(r["char"] for r in rows)
    out = {"text": text, "letters": rows}
    if args.out:
        json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
