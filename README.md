# Vesuvius prize site — permanent URL in 3 steps

The site is already live at the sandbox URL, but that URL dies with the
sandbox. This repo makes it permanent on GitHub Pages.

## 1. Create the repo

Open https://github.com/new, name it **`vesuvius-prize`**, make it **Public**,
do not add a README.

## 2. Push (one command)

```bash
cd /workspace/project/prize-site
git remote add origin https://github.com/lanarhoades45336-max/vesuvius-prize.git
git push -u origin main
```

## 3. Turn on Pages

Repo **Settings → Pages → Source: `Deploy from a branch` → Branch `main`, folder `/docs` → Save.**

Permanent URL: **https://lanarhoades45336-max.github.io/vesuvius-prize/**

## What is in `docs/`

`index.html`, `README.md`, `SUBMISSION.md`, `audit.html`, `tiers.html`,
`certificate.html`, `stos_vs_2d.png`, the contact sheets, and both source
tarballs. Everything is static; no build step.
