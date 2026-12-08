PYTHON ?= python3
.PHONY: test paper clean
test:
	$(PYTHON) -m unittest discover -s tests -v

paper:
	cd paper && pdflatex -interaction=nonstopmode -halt-on-error paper_v4ns.tex
	cd paper && pdflatex -interaction=nonstopmode -halt-on-error paper_v4ns.tex

clean:
	rm -rf __pycache__ ns/__pycache__ tests/__pycache__
	rm -f paper/*.aux paper/*.log paper/*.out
