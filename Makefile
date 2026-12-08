# Reproduce everything, in dependency order. Each target writes into results/ and depends
# only on the ones before it, so `make experiments` (say) re-runs just that phase onward.
#
#   make           # == make all
#   make all       # every phase, then every figure           (~20 min)
#   make quick     # the same shape at coarse resolution      (~3 min, NOT the results)
#   make test      # the test suite
#   make data      # fetch Scout into data/ (needs network; see README.md)
#   make clean     # remove generated results/, keep data/
#
# The data fetch is deliberately not a dependency of `all`: it needs the network, it is the
# one step that can fail for reasons outside this repo, and it only has to happen once.

PY := ./.venv/bin/python
SCOUT := data/scout
SCOUT_URL := https://github.com/oxhead/scout.git

.PHONY: all quick test data clean phase1 phase2 phase3 phase4 verify experiments \
        headroom analysis figures venv

all: figures

venv:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

data: $(SCOUT)/.git

# Blobless sparse checkout: 15 MB of report.json instead of the 589 MB repository.
$(SCOUT)/.git:
	git clone --filter=blob:none --no-checkout --depth 1 $(SCOUT_URL) $(SCOUT)
	cd $(SCOUT) && git sparse-checkout init --no-cone && \
	  git sparse-checkout set '/README.md' '/LICENSE' '/dataset/*.md' \
	    '/dataset/osr_multiple_nodes/*/report.json' && \
	  git checkout master

phase1:
	$(PY) -m src.inventory

phase2: phase1
	$(PY) -m src.scout_data

phase3: phase2
	$(PY) -m src.central

phase4: phase3
	$(PY) -m src.nash

verify: phase4
	$(PY) -m src.verify --selftest

experiments: verify
	$(PY) -m src.experiments --all

headroom: experiments
	$(PY) -m src.headroom --all

analysis: headroom
	$(PY) -m src.analysis --all

figures: analysis
	$(PY) -m src.figures

# Coarse grids everywhere they exist: exercises every code path in a few minutes. The CSVs
# it writes are explicitly not the reported results.
quick:
	$(PY) -m src.inventory
	$(PY) -m src.scout_data
	$(PY) -m src.verify --selftest
	$(PY) -m src.experiments --all --quick
	$(PY) -m src.headroom --all --quick
	$(PY) -m src.analysis --all --quick
	$(PY) -m src.figures

test:
	$(PY) -m pytest tests

clean:
	rm -f results/exp_*.csv results/exp_*.csv.gz results/fig_*.png \
	      results/table_*.md results/*_log.txt results/*_check.txt \
	      results/fit_*.csv results/fit_*.txt results/scout_*.csv \
	      results/scout_*.txt results/verify_selftest.txt
