# IEEE IGARSS Paper Workspace: Prototype-KL SS for RGB-T Tracking

## Directory Structure
- `main.tex` — IEEEtran conference paper source (4-page double-column budget; Overleaf-ready)
- `references.bib` — IEEE BibTeX bibliography
- `scripts/plot_fig1_diagnosis.py` — Generates `figures/fig1_diagnosis.{pdf,png}` directly from `汇报/结果/SS_cls_热图诊断_20261220/summary.json`
- `scripts/plot_fig2_method.py` — Generates `figures/fig2_method.{pdf,png}` (Prototype-KL SS architecture diagram)
- `figures/` — Publication-ready vector PDF & 300 DPI PNG figures (IEEE double-column width `7.16 in`, single-column `3.5 in`)

## Regenerate Figures
```bash
MPLCONFIGDIR=/tmp/matplotlib python3 论文/IGARSS_2027_PrototypeKL/scripts/plot_fig1_diagnosis.py
MPLCONFIGDIR=/tmp/matplotlib python3 论文/IGARSS_2027_PrototypeKL/scripts/plot_fig2_method.py
```

## Compile PDF (Overleaf or Local TeX Live)
Upload `main.tex`, `references.bib`, and `figures/` to Overleaf and compile with `pdfLaTeX`.
