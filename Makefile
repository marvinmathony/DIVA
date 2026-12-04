# Regenerate every paper figure and table from the shipped results (CPU, a few minutes).
PY   ?= python
FIGS := fig2 fig3 fig4 figS1 figS2 figS3 figS4 figS6 figS7 figS8 figS9 figS10

.PHONY: all figures tables $(FIGS)

all: figures tables

figures: $(FIGS)

$(FIGS):
	$(PY) figures/$@.py

tables:
	$(PY) tables/make_tables.py
