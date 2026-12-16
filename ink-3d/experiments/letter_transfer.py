"""Apply the ICDAR letter recognizer to the six known PHerc1667 letters."""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None
GT = "ν ο τ α ι κ".split()
OFFSETS = [(0, 0), (184, 103), (-8, 102), (178, 227), (335, 280), (186, 314)]


def main() -> int:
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
    centres = [(a + h / 2, c + w / 2) for a, c, h, w in comps]

    def find(dy, dx):
        for (cy, cx), (a, c, h, w) in zip(centres, comps):
            if abs(cy - dy) < 8 and abs(cx - dx) < 8:
                return (a, c, h, w)
        return None

    anchor = None
    for (a, c, h, w) in comps:
        cy, cx = a + h / 2, c + w / 2
        hit = [find(cy + dy, cx + dx) for dy, dx in OFFSETS]
        if all(hit):
            anchor = (a, c, h, w)
            break
    if not anchor:
        print("anchor not found")
        return 1
    ay, ax = anchor[0], anchor[1]
    boxes = [(ay + dy, ax + dx) for dy, dx in OFFSETS]

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="results/letter_icdar.pt")
    ap.add_argument("--binarise", action="store_true")
    ap.add_argument("--out", default="results/ph1667_letter_transfer.json")
    args = ap.parse_args()
    from experiments.letter_icdar import binarize
    ck = torch.load(args.checkpoint, map_location="cpu")
    classes = ck["classes"]
    net = __import__("experiments.letter_icdar", fromlist=["Net"]).Net(len(classes))
    net.load_state_dict(ck["state"])
    net.eval()
    rows = []
    for (by, bx), gt in zip(boxes, GT):
        h, w = 32, 32
        Y, X = 4000 + by * 4, 2500 + bx * 4
        pad_y, pad_x = int(4 * 8), int(4 * 8)
        crop = pub[max(0, Y * scale - pad_y):(Y + 4 * 32) * scale + pad_y, max(0, X * scale - pad_x):(X + 4 * 32) * scale + pad_x]
        img = Image.fromarray(crop).convert("L").resize((h, w))
        arr = np.asarray(img, dtype=np.float32)
        if args.binarise:
            arr = binarize(arr)
        arr = (arr - arr.mean()) / (arr.std() + 1e-6)
        with torch.no_grad():
            p = net(torch.from_numpy(arr)[None, None]).softmax(1)[0]
        top = p.argmax().item()
        arr2 = -arr
        with torch.no_grad():
            p2 = net(torch.from_numpy(arr2)[None, None]).softmax(1)[0]
        top2 = p2.argmax().item()
        rows.append({"gt": gt, "pred": classes[top], "conf": round(float(p[top]), 3), "pred_inv": classes[top2], "conf_inv": round(float(p2[top2]), 3)})
        print(rows[-1], flush=True)
    acc = sum(r["gt"] == r["pred"] for r in rows) / len(rows)
    acc_inv = sum(r["gt"] == r["pred_inv"] for r in rows) / len(rows)
    print("accuracy", acc, "inverted", acc_inv)
    json.dump({"rows": rows, "accuracy": acc, "accuracy_inverted": acc_inv, "binarised": args.binarise}, open(args.out, "w"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
