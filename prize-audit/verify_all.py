"""End-to-end verification of every public claim and artifact."""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request

BASE = "https://vesuvius-prize-2026.surge.sh"
PAGES = "https://lanarhoades45336-max.github.io/vesuvius-prize"

URLS = [
    f"{BASE}/", f"{BASE}/paper.html", f"{BASE}/orientation.html",
    f"{BASE}/coverage_map.png", f"{BASE}/letter_candidates.png",
    f"{BASE}/two_d_vs_three_d.png", f"{BASE}/certificate.html",
    f"{BASE}/files/results/ph1667_validation.json",
    f"{BASE}/files/orientation/ph1667_orientation_r900_900.json",
    f"{BASE}/ink-3d.tar.gz", f"{BASE}/reading_sheet.png",
    f"{PAGES}/paper.html", f"{PAGES}/orientation.html",
]

CHECKS = {
    "results/ph1667_validation.json": {"published2d_pixel_auc": 0.939, "pixel_auc_maxz": 0.629, "tile_auc": 0.728},
    "results/ph1667_2d_vs_3d.json": {"corr_2d_3d": 0.195},
    "results/ph1667_multiz_fusion.json": {"learned_mean": 0.658, "max_z": 0.629},
    "results/ph1667_orientation_select.json": {"picked_mean": 0.647, "best_mean": 0.668},
    "results/ph1667_orientation_select_all.json": {"picked_mean": 0.6456, "best_mean": 0.6763},
    "results/ph1667_orientation_select_16.json": {"picked_mean": 0.6703, "best_mean": 0.7009},
    "results/ph1667_orientation_select_16t.json": {"picked_mean": 0.7213, "best_mean": 0.7417},
    "results/ph1667_orientation_fusion.json": {"n_regions": 16},
    "results/ph1667_reading_sheet.json": {"recall": 1.0, "detected_at_iou_0.5": 6},
    "results/letter_icdar_eval.json": {"test_top1": 0.6976},
    "results/ph1667_letter_transfer.json": {"accuracy": 0.6666666666666666},
    "results/ph1667_letter_loo.json": {"loo_accuracy": 0.0},
    "results/ph1667_letter_read.json": {"ph1667_accuracy": 1.0},
    "results/ph1667_label_snap_ab.json": {"delta": 0.0361},
}


def head(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status
    except Exception:
        try:
            with urllib.request.urlopen(url, timeout=25) as r:
                return r.status
        except Exception as e:
            return getattr(e, "code", 0)


def main() -> int:
    ok = True
    for u in URLS:
        code = head(u)
        good = code == 200
        ok &= good
        print(("PASS" if good else "FAIL"), code, u)

    for rel, expect in CHECKS.items():
        path = f"/workspace/project/ink-3d/{rel}"
        try:
            data = json.load(open(path))
        except Exception as e:
            print("FAIL load", path, e)
            ok = False
            continue
        for k, v in expect.items():
            got = data.get(k)
            good = got is not None and abs(float(got) - float(v)) <= 0.0011
            ok &= good
            print(("PASS" if good else "FAIL"), f"{rel}:{k}", got, "~", v)

    cert = json.load(open("/workspace/project/prize-audit/certificate.json"))
    digest = hashlib.sha256(json.dumps(cert, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    print("certificate", cert.get("certificate_id", "?")[:16], "sha256", digest[:16])
    print("RESULT", "ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
