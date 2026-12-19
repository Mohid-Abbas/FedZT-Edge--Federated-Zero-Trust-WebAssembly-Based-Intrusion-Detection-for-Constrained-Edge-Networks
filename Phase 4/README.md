# Phase 4 — Research Paper Writing & Final Submission
## FedZT-Edge: Federated, Zero-Trust, WebAssembly-Based IDS for Edge Networks

**Authors:** Mohid Abbas (24i-0074) · Ali Khan (24i-0069)  
**Course:** Computer Networks (BS DS/AI) — FAST-NUCES, Fall 2026  
## Build the manuscript

Use [main.tex](main.tex) with the included class, bibliography styles and figures. Compile with pdfLaTeX in Overleaf or run `latexmk -pdf main.tex` in this folder. For Overleaf, upload the folder contents together and select `main.tex` as the main document.

[Download the existing paper](24i-0069_24i-0074_Cnet_Phase_4.pdf) or inspect [the plotting script](generate_figures.py). Regenerating the figures reads saved logs from the sibling Phase 3 folder and replaces the PNG outputs.

## Source files

* `main.tex` / `sn-article.tex` — Official Springer Nature manuscript (`\documentclass[sn-mathphys,Numbered]{sn-jnl}`)
* `sn-jnl.cls` — The core official Springer Nature document class
* `sn-mathphys.bst`, `sn-basic.bst`, `sn-nature.bst`, `sn-vancouver.bst`, `sn-aps.bst`, `sn-chicago.bst`, `sn-apacite.bst` — Official reference styles
* `empty.eps` — Official fallback vector image
* `fig1_adversarial.png` — Adversarial robustness plot (0% to 30% label-flipping)
* `fig2_heterogeneity.png` — Dirichlet $\alpha$ non-IID sweep plot
* `fig3_convergence.png` — Empirical multi-round convergence trajectories
* `fig4_baseline_bar.png` — Grouped bar chart comparing all 7 baselines across UNSW-NB15 & CICIDS-2017
* `fig5_energy.png` — Multi-tier resource and latency model plot
