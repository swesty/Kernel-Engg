# Capstone Report (`capstone/`) — Agent Maintenance Rules

This directory is the canonical source for the **Qwen3.8-Flash-Next + Sparkforge on GB10 (`sm_121a`)** LaTeX capstone report and its interactive companion visualizer.

## Evidence & Provenance Rules

1. **Primary sources only:** Every architectural dimension comes from `sparkforge/configs/qwen3.8-flash-next-nvfp4.json` and `sparkforge/src/`. Every GB10 latency, bandwidth, or TFLOPS number comes from `sparkforge/docs/kernels.md`, `sparkforge/docs/performance.md`, `sparkforge/knowledge/gb10.md`, `sparkforge/knowledge/bench-timing.md`, or a saved run in `~/Developer/experiments/sparkforge-probes/`.
2. **Respect `gpu_shared: no`:** Never cite a timing from a `spark-5` run whose `env.txt` reports `gpu_shared: yes` or `unknown`.
3. **Label provenance explicitly:** Keep measured numbers, published specs, code constants, and arithmetic derivations clearly distinguished (matching `sparkforge/knowledge/README.md`).

## Mandatory Sync Checklist (When `sparkforge` Numbers Change)

Whenever a `sparkforge` PR merges a kernel improvement, closes an open item in `sections/06_open_items_and_tracker.tex` (`SHA-757`, `SHA-778`, `SHA-1361`, `SHA-775`, BF12 `hc_up`, 32K/128K sweeps), or records a new GB10 hardware measurement:

1. **Update data & regenerate figures:**
   - Edit `scripts/generate_figures.py` with the new verified measurements.
   - Run `make figures` (uses `../.venv/bin/python` + matplotlib) to regenerate `data/roofline_data.json` and all PDF/SVG figures in `figures/`.
   - Visually inspect regenerated PDFs before committing to ensure zero overlapping labels or clipped bars.
2. **Update LaTeX sections:**
   - Update `main.tex` (`\date{...}` and `sparkforge` HEAD commit).
   - Update affected tables and text in `sections/03_hardware_gb10.tex`, `sections/04_kernels_and_roofline.tex`, `sections/05_evaluation_and_roadmap.tex`, and mark completed items in `sections/06_open_items_and_tracker.tex`.
   - Run `make pdf` if `tectonic` / `latexmk` / `pdflatex` is installed.
3. **Sync the interactive visual model (`pages.swesty.net`):**
   - Update `web/qwen3.8-flash-next.html` to match `data/roofline_data.json` and the latest benchmark progression.
   - Copy to `../web/kernels/qwen3.8-flash-next/index.html` (or run `make sync-web`) and deploy to `macstudio:~/Sites/pages/kernels/qwen3.8-flash-next/index.html`.
   - Verify HTTP 200 and matching SHA-256 on `https://pages.swesty.net/kernels/qwen3.8-flash-next/`.
4. **Update `sparkforge` local docs in tandem:**
   - Ensure `sparkforge/README.md`, `sparkforge/docs/performance.md`, `sparkforge/docs/kernels.md`, and `sparkforge/knowledge/gb10.md` reflect the same numbers and commit SHA.
