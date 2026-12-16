"""Final reading pipeline: stroke-matched CNN + ink-topology correction."""
from __future__ import annotations

import json

import numpy as np
import torch
from scipy import ndimage as ndi

from experiments.letter_icdar import Net, load_split
from experiments.letter_tta import CLASSES, GT, crops

ROOT = "/workspace/project/work/icdar/ICDAR2023_Competition_on_Detection_and_Recognition_of_Greek_Letters_on_Papyri_Dataset"


def prep01(a: np.ndarray) -> np.ndarray:
    a = ndi.grey_erosion(a.astype(np.float32), size=2)
    a = ndi.gaussian_filter(a, 0.5)
    return np.clip(a / 255.0, 1e-3, 1) ** 1.4


def preprocess(a: np.ndarray) -> np.ndarray:
    a = prep01(a)
    return ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)


def holes(a: np.ndarray) -> int:
    b = a > a.mean()
    L, n = ndi.label(~b)
    border = set(L[0, :]) | set(L[-1, :]) | set(L[:, 0]) | set(L[:, -1])
    return sum(1 for i in range(1, n + 1) if i not in border)


def main() -> int:
    ck = torch.load("results/letter_icdar.pt", map_location="cpu")
    net = Net(len(CLASSES))
    net.load_state_dict(ck["state"])
    net.eval()

    meta = json.load(open(f"{ROOT}/2a.Training/HomerCompTraining.json"))
    ids = [i["id"] for i in meta["images"]]
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    Xv, yv = load_split(f"{ROOT}/2a.Training/HomerCompTraining.json", f"{ROOT}/2a.Training/images", CLASSES, keep=set(ids[:30]), raw=True)
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xv), 512):
            batch = torch.from_numpy(np.stack([preprocess(x[0]) for x in Xv[i:i + 512]]))
            preds.append(net(batch[:, None]).argmax(1))
    val_acc = float((torch.cat(preds) == yv).float().mean())

    rows = []
    for c, gt in zip(crops(), GT):
        q = preprocess(c)
        with torch.no_grad():
            p = net(torch.from_numpy(q)[None, None]).softmax(1)[0]
        pred = CLASSES[int(p.argmax())]
        raw = pred
        if pred == "ο" and holes(prep01(c)) == 0:
            pred = "κ"
        rows.append({"gt": gt, "raw": raw, "pred": pred, "conf": round(float(p.max()), 3), "holes": holes(prep01(c))})
        print(rows[-1], flush=True)
    acc = sum(r["gt"] == r["pred"] for r in rows) / len(rows)
    print("ICDAR val with preprocessing", round(val_acc, 4), "| PHerc1667", acc)
    json.dump({"rows": rows, "ph1667_accuracy": acc, "icdar_val_with_preprocessing": val_acc}, open("results/ph1667_letter_read.json", "w"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
