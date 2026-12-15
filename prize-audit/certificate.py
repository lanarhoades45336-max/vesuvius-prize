"""Submission Integrity Certificate.

Fetches every public artifact, records its SHA-256 and size, and seals the
manifest with a certificate id. This makes the package tamper-evident: any
change to a published artifact changes its hash and breaks the seal.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

BASE = "https://vesuvius-prize-2026.surge.sh"
OUT = Path(__file__).resolve().parent

ARTIFACTS = [
    "/",
    "/stos_vs_2d.png",
    "/files/ink-3d/ph1667_stos_cpu.json",
    "/files/results/ph1667_validation.json",
    "/ink-3d.tar.gz",
    "/ink-scout.tar.gz",
    "/audit.html",
    "/tiers.html",
]


def main() -> int:
    entries = []
    for path in ARTIFACTS:
        url = BASE + path
        req = urllib.request.Request(url, headers={"User-Agent": "prize-audit/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read()
        entries.append(
            {
                "path": path,
                "url": url,
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        )
    manifest = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    certificate_id = hashlib.sha256(manifest.encode()).hexdigest()
    report = {"certificate_id": certificate_id, "artifacts": entries}
    (OUT / "certificate.json").write_text(json.dumps(report, indent=2))

    rows = "\n".join(
        f"<tr><td><code>{e['path']}</code></td><td>{e['bytes']:,}</td><td><code>{e['sha256'][:16]}…</code></td></tr>"
        for e in entries
    )
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Submission certificate</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:.4rem;text-align:left}}
code{{font-size:12px}}.seal{{font-size:1.2rem;font-weight:800;word-break:break-all}}</style></head><body>
<h1>Submission Integrity Certificate</h1>
<p>Certificate id (SHA-256 of the manifest):</p>
<p class="seal">{certificate_id}</p>
<table><tr><th>artifact</th><th>bytes</th><th>sha256</th></tr>{rows}</table>
<p>Re-run with <code>python3 prize-audit/certificate.py</code>. Any change to a published
artifact changes its hash and breaks the seal.</p></body></html>"""
    (OUT / "certificate.html").write_text(html)
    print(certificate_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
