# Sparkforge Capstone Report (LaTeX + Figures)

This directory holds the modular LaTeX draft capstone report for **Optimizing Qwen3.8-Flash-Next on NVIDIA DGX Spark (GB10 / `sm_121a`)** using **Sparkforge**, together with reproducible figure generation scripts and verified GB10 roofline data.

- **Live interactive companion:** https://pages.swesty.net/kernels/qwen3.8-flash-next/
- **Canonical web visualizer source:** [`web/qwen3.8-flash-next.html`](web/qwen3.8-flash-next.html) (published into `../web/kernels/qwen3.8-flash-next/` by `../scripts/build-kernels-site.py`)
- **Agent maintenance rules:** [`AGENTS.md`](AGENTS.md)

## Structure

```text
capstone/
├── main.tex                              # Top-level LaTeX document (Overleaf / TeXLive / Tectonic)
├── main.pdf                              # Compiled PDF report
├── capstone_draft.md                     # Up-to-date Markdown mirror of the report
├── references.bib                        # BibTeX references
├── Makefile                              # make figures | make pdf | make sync-web | make clean
├── AGENTS.md                             # Rules for keeping report, figures & site synced with sparkforge
├── sections/
│   ├── 01_introduction.tex               # Capstone framing & contributions
│   ├── 02_architecture.tex               # Qwen3.8-Flash-Next explained from GPT-2 + TikZ diagram
│   ├── 03_hardware_gb10.tex              # GB10 (sm_121a) vs B200 + measured compute peaks & ridges
│   ├── 04_kernels_and_roofline.tex       # Multi-precision roofline + 32-kernel catalog & optimizations
│   ├── 05_evaluation_and_roadmap.tex     # Decode progression, byte budget, prefill status
│   └── 06_open_items_and_tracker.tex     # Open empirical items & hardware anomalies
├── scripts/
│   └── generate_figures.py               # Recomputes roofline_data.json + PDF/SVG figures
├── data/
│   └── roofline_data.json                # Verified metrics for all 32 Sparkforge kernels
├── figures/
│   ├── gb10_roofline.{pdf,svg}
│   ├── decode_progression.{pdf,svg}
│   └── decode_byte_budget.{pdf,svg}
└── web/
    └── qwen3.8-flash-next.html           # Interactive visualizer source for pages.swesty.net
```

## Building

Regenerate all vector PDF/SVG figures and `data/roofline_data.json`:

```bash
cd capstone
make figures
```

Compile `main.pdf` (supports `tectonic`, `latexmk`, or `pdflatex`; on macOS, `brew install tectonic` installs a single self-contained binary):

```bash
cd capstone
make pdf
```

Refresh the `web/kernels/` site bundle in this repo:

```bash
cd capstone
make sync-web
```
