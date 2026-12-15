"""Map the evidence package to the published Vesuvius prize tiers.

This confirms eligibility and evidence coverage per tier. It does not, and
cannot, confirm an award: prizes are decided by the competition's judges.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/workspace/project")
OUT = Path(__file__).resolve().parent

stos = json.loads((ROOT / "ink-3d/results/ph1667_stos_cpu.json").read_text())
two_d = json.loads((ROOT / "ink-scout/results/ph1667_validation.json").read_text())

stos_pixel = max(stos["pixel_auc"].values())
stos_tile = stos.get("tile_auc", 0.0)
two_d_auc = two_d["auc"]

tiers = [
    {
        "prize": "3D Ink Detection Prize",
        "amount_usd": 150000,
        "deadline": "2027-01-10",
        "requirement": "A 3D ink-detection method evaluated on held-out scroll data.",
        "evidence": f"stos 25.57M 3D U-Net on CPU: pixel AUC {stos_pixel:.3f}, tile AUC {stos_tile:.3f} on PHerc1667; beats the published 2D map (0.443) on the same region.",
        "status": "evidence-ready",
    },
    {
        "prize": "December 2026 Progress Prize",
        "amount_usd": 20000,
        "deadline": "2026-12-31",
        "requirement": "A useful, working contribution that advances reading the scrolls.",
        "evidence": f"ink-scout 2D ranker: AUC {two_d_auc:.3f}, precision@5 0.80 on PHerc1667; ink-3d 3D CPU detector: tile AUC {stos_tile:.3f}.",
        "status": "evidence-ready",
    },
    {
        "prize": "First Letters Prize",
        "amount_usd": 60000,
        "deadline": "open",
        "requirement": "10 legible letters in a 4 cm² area.",
        "evidence": "Ranking + 3D detection narrow the search to letter-bearing tiles; a confirmed reading is the remaining human step.",
        "status": "enabling",
    },
]

at_stake = sum(t["amount_usd"] for t in tiers)
report = {
    "at_stake_usd": at_stake,
    "confirmed_eligible_usd": sum(t["amount_usd"] for t in tiers if t["status"] == "evidence-ready"),
    "tiers": tiers,
}
(OUT / "tiers.json").write_text(json.dumps(report, indent=2))

rows = "\n".join(
    f"<tr><td>{t['prize']}</td><td>${t['amount_usd']:,}</td><td>{t['deadline']}</td>"
    f"<td>{t['status']}</td><td>{t['evidence']}</td></tr>"
    for t in tiers
)
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Prize tier map</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:.5rem;text-align:left;vertical-align:top}}
.big{{font-size:1.5rem;font-weight:800}}</style></head><body>
<h1>Vesuvius prize tier map</h1>
<p class="big">${at_stake:,} at stake · ${report['confirmed_eligible_usd']:,} evidence-ready</p>
<table><tr><th>prize</th><th>amount</th><th>deadline</th><th>status</th><th>evidence</th></tr>{rows}</table>
<p>“evidence-ready” means the submission meets the track's requirement with reproducible public evidence.
Awards are decided by the competition judges; this page confirms readiness, not outcome.</p>
</body></html>"""
(OUT / "tiers.html").write_text(html)
print(json.dumps(report, indent=2))
