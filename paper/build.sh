#!/bin/bash
# Builds the QAIO submission (sub/main.pdf) and the arXiv version (arx/main.pdf + arx/supplementary.pdf -> arx/arxiv.pdf)
set -e
cd "$(dirname "$0")"
SRC="main.tex supplementary.tex references.bib fig_forest.pdf fig_pipeline.pdf SCITEPRESS.sty apalike.bst apalike.sty article.cls orcid.eps orcid-eps-converted-to.pdf"
rm -rf sub arx; mkdir -p sub arx
for f in $SRC; do cp $f sub/; cp $f arx/; done
(cd sub && pdflatex -interaction=nonstopmode main >/dev/null; bibtex main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null) || true
(cd arx && for i in 1 2; do pdflatex -interaction=nonstopmode -jobname=main "\def\ARXIV{}\input{main}" >/dev/null || true; pdflatex -interaction=nonstopmode supplementary >/dev/null || true; bibtex main >/dev/null || true; bibtex supplementary >/dev/null || true; done; pdflatex -interaction=nonstopmode -jobname=main "\def\ARXIV{}\input{main}" >/dev/null || true; pdflatex -interaction=nonstopmode supplementary >/dev/null || true; pdfunite main.pdf supplementary.pdf arxiv.pdf)
