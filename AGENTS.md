# Kernel-Engg — Agent Instructions

This repository holds coursework, GPU visualizations, the published `pages.swesty.net/kernels/` static site source (`web/kernels/`), and the **Sparkforge Capstone Report** (`capstone/`).

## Repository Layout

- `lecture1/` … `lecture20/`, `assignment1/`, `assignment2/`: Vizuara Kernel Engineering Workshop code and experiments.
- `capstone/`: Modular LaTeX capstone report (`main.tex`, `sections/*.tex`), reproducible matplotlib figure generator (`scripts/generate_figures.py`), verified kernel metrics (`data/roofline_data.json`), vector figures (`figures/*.{pdf,svg}`), and the canonical Qwen3.8-Flash-Next visualizer (`web/qwen3.8-flash-next.html`). See [`capstone/AGENTS.md`](capstone/AGENTS.md).
- `web/kernels/` & `scripts/build-kernels-site.py`: Source and build pipeline for `https://pages.swesty.net/kernels/`.

## Publishing to `pages.swesty.net`

- Caddy on `macstudio` serves `/Users/swesty/Sites/pages`.
- Publish only individual updated tool subdirectories under `/Users/swesty/Sites/pages/kernels/` (or `web/kernels/`). **Never overwrite `/Users/swesty/Sites/pages/brief/`** (managed separately).
- Always run `uv run scripts/build-kernels-site.py` (or verify SHA-256 parity) before syncing so `web/kernels/` in git stays identical to the deployed site.
- Never load external CDN scripts or fonts in published tools; keep every page self-contained (inline CSS/JS/SVG or local vendored assets).

## Keeping Capstone & Local Docs Synchronized

Whenever `sparkforge` lands a new kernel, performance milestone, or GB10 hardware measurement, follow [`capstone/AGENTS.md`](capstone/AGENTS.md) so the LaTeX report, vector figures, empirical tracker, and live `pages.swesty.net/kernels/qwen3.8-flash-next/` visualizer stay current.
