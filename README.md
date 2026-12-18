# Eliminate, Don't Skip: Decision-Aligned Adaptive Compute and Batch-Invariant Ragged Pruning for Generative Recommendation

ICML 2027 submission manuscript and figure generation scripts.

## Repository Structure

- `main.tex`: Main ICML 2027 LaTeX manuscript (8 pages main body + Impact Statement + References + Appendices).
- `main.pdf`: Compiled camera-ready-formatted anonymous submission PDF.
- `references.bib`: Verified BibTeX references.
- `figures/`: Vector PDF figures (`fig1_mechanism.pdf` -- `fig4_mini5.pdf`).
- `scripts/make_figures.py`: Deterministic script regenerating all vector figures directly from audited experimental CSVs.
- `icml2027.sty`, `icml2027.bst`, `fancyhdr.sty`, `algorithm.sty`, `algorithmic.sty`: Official ICML 2027 LaTeX style files.

## Building the PDF

With `pdflatex` + `bibtex`:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Or with `tectonic`:

```bash
tectonic main.tex
```
