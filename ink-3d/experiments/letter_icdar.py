"""Train and test a Greek-letter recognizer on the ICDAR2023 papyri dataset."""
from __future__ import annotations

import argparse
import json
import os
import unicodedata

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
from torch import nn
from torch.nn import functional as F

Image.MAX_IMAGE_PIXELS = None
ROOT = "/workspace/project/work/icdar/ICDAR2023_Competition_on_Detection_and_Recognition_of_Greek_Letters_on_Papyri_Dataset"
GREEK = set("αβγδεζηθικλμνξοπρστυφχψω")


def base(ch: str) -> str:
    for c in unicodedata.normalize("NFD", ch):
        low = c.lower()
        if low in GREEK:
            return low
    return ch


def otsu(a: np.ndarray) -> float:
    hist, edges = np.histogram(a, bins=64)
    hist = hist.astype(np.float64)
    total = hist.sum()
    w0 = np.cumsum(hist)
    w1 = total - w0
    centres = (edges[:-1] + edges[1:]) / 2
    m0 = np.cumsum(hist * centres)
    m1 = m0[-1] - m0
    var = (m0[:-1] / np.maximum(w0[:-1], 1) - m1[:-1] / np.maximum(w1[:-1], 1)) ** 2 * w0[:-1] * w1[:-1]
    return float(centres[int(np.argmax(var))])


def binarize(a: np.ndarray) -> np.ndarray:
    b = a > otsu(a)
    if b.mean() > 0.5:
        b = ~b
    return b.astype(np.float32)


def stylise(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from scipy import ndimage as ndi
    b = binarize(arr)
    r = rng.random()
    if r < 0.35:
        b = ndi.binary_dilation(b, iterations=1).astype(np.float32)
    elif r < 0.7:
        b = ndi.binary_erosion(b, iterations=1).astype(np.float32)
    b = ndi.gaussian_filter(b, rng.uniform(0.3, 1.2))
    b = b + rng.normal(0, rng.uniform(0.02, 0.12), b.shape)
    b = ndi.rotate(b, rng.uniform(-12, 12), reshape=False, order=1)
    return b.astype(np.float32)


def load_split(json_path: str, image_root: str, classes: list[str], keep=None, binarise: bool = False, style: bool = False, raw: bool = False, size: int = 32):
    d = json.load(open(json_path))
    name = {c["id"]: c["name"] for c in d["categories"]}
    idx = {c: i for i, c in enumerate(classes)}
    index = {}
    for dirpath, _, files in os.walk(image_root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                index.setdefault(f, os.path.join(dirpath, f))
    by_img: dict[int, list] = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    X, y = [], []
    rng = np.random.default_rng(1234)
    for img in d["images"]:
        if keep is not None and img["id"] not in keep:
            continue
        path = index.get(os.path.basename(img["file_name"]))
        if not path:
            continue
        try:
            im = Image.open(path).convert("L")
        except Exception:
            continue
        W, H = im.size
        for a in by_img.get(img["id"], []):
            lab = base(name[a["category_id"]])
            if lab not in idx:
                continue
            x, y0, w, h = a["bbox"]
            x0, y1 = max(0, int(x)), min(H, int(y0 + h))
            x1, y2 = min(W, int(x + w)), min(H, int(y0 + h))
            if x1 <= x0 or y2 <= y0:
                continue
            crop = im.crop((x0, max(0, int(y0)), x1, y1)).resize((size, size))
            arr = np.asarray(crop, dtype=np.float32)
            if binarise:
                arr = binarize(arr)
            if style:
                arr = stylise(arr, rng)
            if not raw:
                arr = (arr - arr.mean()) / (arr.std() + 1e-6)
            X.append(arr)
            y.append(idx[lab])
    return np.stack(X)[:, None], np.array(y)


class Net(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 16, 128), nn.ReLU(), nn.Linear(128, n))

    def forward(self, x):
        return self.head(self.body(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--out", default="results/letter_icdar.pt")
    ap.add_argument("--binarise", action="store_true")
    ap.add_argument("--style", action="store_true")
    args = ap.parse_args()
    classes = [".", "?", "α", "β", "γ", "δ", "ε", "ζ", "η", "θ", "ι", "κ", "λ", "μ", "ν", "ξ", "ο", "π", "ρ", "σ", "τ", "υ", "φ", "χ", "ψ", "ω", "ϲ"]
    meta = json.load(open(f"{ROOT}/2a.Training/HomerCompTraining.json"))
    ids = [i["id"] for i in meta["images"]]
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    val_ids = set(ids[:30])
    train_ids = set(ids[30:])
    Xtr, ytr = load_split(f"{ROOT}/2a.Training/HomerCompTraining.json", f"{ROOT}/2a.Training/images", classes, keep=train_ids, binarise=args.binarise, style=args.style)
    Xte, yte = load_split(f"{ROOT}/2a.Training/HomerCompTraining.json", f"{ROOT}/2a.Training/images", classes, keep=val_ids, binarise=args.binarise, style=args.style)
    print("train", Xtr.shape, "val", Xte.shape, flush=True)
    Xtr = torch.from_numpy(Xtr)
    ytr = torch.from_numpy(ytr)
    Xte = torch.from_numpy(Xte)
    yte = torch.from_numpy(yte)
    net = Net(len(classes))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(net(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        print(f"epoch {ep} loss {tot / len(Xtr):.4f}", flush=True)
        if ep % 2 == 1:
            net.eval()
            with torch.no_grad():
                va = float((net(Xte).argmax(1) == yte).float().mean())
            print(f"  val top1 {va:.4f}", flush=True)
            net.train()
    net.eval()
    with torch.no_grad():
        pred = net(Xte).argmax(1)
    acc = float((pred == yte).float().mean())
    print("TEST top1", round(acc, 4), "n", len(yte))
    per = {}
    for c in classes:
        i = classes.index(c)
        m = yte == i
        if int(m.sum()) > 20:
            per[c] = round(float((pred[m] == yte[m]).float().mean()), 3)
    print("per-class", json.dumps(per, ensure_ascii=False))
    torch.save({"state": net.state_dict(), "classes": classes}, args.out)
    json.dump({"test_top1": acc, "n_test": len(yte), "n_train": len(ytr), "per_class": per}, open(args.out.replace(".pt", "_eval.json"), "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
