# Model architecture presentation

`models_explained.pdf` is a widescreen Beamer presentation with 12 main slides and one source appendix. All graphics are editable LaTeX/TikZ; no external images or network access are needed. Presenter notes are embedded in the `.tex` source with `\note{...}`.

The narrative follows the shared estimator, the visual distance problem and learned correction, the peak compute problem and ultra schedule, then a comparison of tradeoffs.

Build from this directory:

```bash
pdflatex -interaction=nonstopmode -halt-on-error models_explained.tex
pdflatex -interaction=nonstopmode -halt-on-error models_explained.tex
```

Optional presenter copy with slide and notes side by side:

```bash
pdflatex -interaction=nonstopmode -halt-on-error -jobname=models_explained_notes '\def\withnotes{1}\input{models_explained.tex}'
pdflatex -interaction=nonstopmode -halt-on-error -jobname=models_explained_notes '\def\withnotes{1}\input{models_explained.tex}'
```

Settings describe the related local source implementations. The exact artifact compile flags are not recorded; the appendix makes this attribution limit explicit. The illustrative distance example and workload chart are not benchmark measurements.
