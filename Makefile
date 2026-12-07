PYTHON ?= python3

.PHONY: test tables figures probe all clean

all: test tables figures probe

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q

tables:
	PYTHONPATH=src $(PYTHON) scripts/reproduce_tables.py

figures:
	PYTHONPATH=src $(PYTHON) scripts/reproduce_figures.py

probe:
	PYTHONPATH=src $(PYTHON) scripts/run_dynamic_probe.py

clean:
	rm -rf out/figures/*.pdf out/tables/*.tex
