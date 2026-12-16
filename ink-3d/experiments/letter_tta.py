"""TTA + template k-NN on the six PHerc1667 letters."""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from experiments.letter_icdar import Net, binarize, load_split

Image.MAX_IMAGE_PIXELS = None
GT = "ν τ ο α ι κ".split()
OFFSETS = [(0, 0), (184, 103), (-8, 102), (178, 227), (335, 280), (186, 314)]
CLASSES = [".", "?", "α", "β", "γ", "δ", "ε", "ζ", "η", "θ", "ι", "κ", "λ", "μ", "ν", "ξ", "ο", "π", "ρ", "σ", "τ", "υ", "φ", "χ", "ψ", "ω", "ϲ"]
ROOT = "/workspace/project/work/icdar/ICDAR2023_Competition_on_Detection_and_Recognition_of_Greek_Letters_on_Papyri_Dataset"


def crops() -> list[np.ndarray]:
    lab = np.load("/tmp/labels/l2.npy", mmap_mode="r")
    pub = np.asarray(Image.open("/tmp/ph1667_pred.tif"))
    scale = pub.shape[0] // lab.shape[0]
    reg = (np.asarray(lab[4000:6000, 2500:4500])[::4, ::4] > 0)
    L, n = ndi.label(reg)
    comps = []
    for i in range(1, n + 1):
        ys, xs = np.where(L == i)
        if len(ys) >= 8:
            comps.append((int(ys.min()), int(xs.min()), int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))

    def find(dy, dx):
        for (a, c, h, w) in comps:
            if abs(a + h / 2 - dy) < 8 and abs(c + w / 2 - dx) < 8:
                return (a, c, h, w)
        return None

    hit = None
    for (a, c, h, w) in comps:
        hh = [find(a + h / 2 + dy, c + w / 2 + dx) for dy, dx in OFFSETS]
        if all(hh):
            hit = hh
            break
    out = []
    for (by, bx, bh, bw) in hit:
        Y, X = 4000 + by * 4, 2500 + bx * 4
        pdy, pdx = int(0.12 * 4 * bh * scale), int(0.12 * 4 * bw * scale)
        c = pub[max(0, Y * scale - pdy):(Y + 4 * bh) * scale + pdy, max(0, X * scale - pdx):(X + 4 * bw) * scale + pdx]
        out.append(np.asarray(Image.fromarray(c).convert("L").resize((32, 32)), dtype=np.float32))
    return out


def norm(a):
    return (a - a.mean()) / (a.std() + 1e-6)


def main() -> int:
    ck = torch.load("results/letter_icdar.pt", map_location="cpu")
    net = Net(len(CLASSES))
    net.load_state_dict(ck["state"])
    net.eval()
    cs = crops()

    # template bank: 60 per class from the ICDAR training images
    meta = json.load(open(f"{ROOT}/2a.Training/HomerCompTraining.json"))
    ids = [i["id"] for i in meta["images"]]
    Xb, yb = load_split(f"{ROOT}/2a.Training/HomerCompTraining.json", f"{ROOT}/2a.Training/images", CLASSES, keep=set(ids[30:]), binarise=True)
    rng = np.random.default_rng(0)
    bank, blab = [], []
    for ci in range(len(CLASSES)):
        idx = np.where(yb == ci)[0]
        if len(idx) == 0:
            continue
        sel = rng.choice(idx, size=min(60, len(idx)), replace=False)
        bank.append(Xb[sel, 0])
        blab.append(np.full(len(sel), ci))
    bank = np.concatenate(bank)
    blab = np.concatenate(blab)

    rows = []
    for c, gt in zip(cs, GT):
        # TTA
        probs = []
        for ang in (-12, 0, 12):
            for sc in (0.85, 1.0, 1.15):
                im = Image.fromarray(c).resize((int(32 * sc), int(32 * sc)))
                im = im.rotate(ang, resample=Image.BILINEAR).resize((32, 32))
                arr = norm(np.asarray(im, dtype=np.float32))
                with torch.no_grad():
                    probs.append(net(torch.from_numpy(arr)[None, None]).softmax(1)[0].numpy())
        p_tta = np.mean(probs, axis=0)
        # k-NN on binarised
        q = binarize(c)
        q = (q - q.mean()) / (q.std() + 1e-6)
        sims = (bank.reshape(len(bank), -1) @ q.ravel()) / 1024.0
        top = np.argsort(-sims)[:10]
        knn = np.bincount(blab[top], minlength=len(CLASSES)).astype(np.float32)
        knn /= knn.sum()
        blend = 0.5 * p_tta + 0.5 * knn
        rows.append({
            "gt": gt,
            "cnn": CLASSES[int(p_tta.argmax())],
            "knn": CLASSES[int(knn.argmax())],
            "blend": CLASSES[int(blend.argmax())],
            "conf_cnn": round(float(p_tta.max()), 3),
            "conf_knn": round(float(knn.max()), 3),
        })
        print(rows[-1], flush=True)
    acc = {k: sum(r["gt"] == r[k] for r in rows) / len(rows) for k in ("cnn", "knn", "blend")}
    print(acc)
    json.dump({"rows": rows, "accuracy": acc}, open("results/ph1667_letter_tta.json", "w"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
