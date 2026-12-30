PYTHON ?= ../.venv/bin/python
# "=" not "?=": make predefines TEX as "tex", so "?=" would never take effect.
TEX     = main.tex
PDF    ?= main.pdf

.PHONY: all figures pdf clean sync-web check

all: figures pdf

figures:
	$(PYTHON) scripts/generate_figures.py

pdf: figures
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile $(TEX); \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode $(TEX); \
	elif command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode $(TEX) && pdflatex -interaction=nonstopmode $(TEX); \
	else \
		echo "No LaTeX compiler found (install tectonic or MacTeX/BasicTeX: 'brew install tectonic')."; \
		exit 1; \
	fi

sync-web:
	cd .. && uv run scripts/build-kernels-site.py

clean:
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.fdb_latexmk *.fls *.synctex.gz
