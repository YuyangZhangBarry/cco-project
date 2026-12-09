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
# Phase 7 -- the two further datasets -- is separate, because each needs its own fetch:
#
#   make data-c3o  # fetch C3O into data/c3o/            (seconds, 270 KB)
#   make data-spec # fetch SPEC MPI2007 result CSVs      (~35 min: honours a 5 s crawl delay)
#   make phase7    # fit both and write results/c3o_*, results/spec_*
#
# No data fetch is a dependency of `all`: each needs the network, each is the kind of step
# that can fail for reasons outside this repo, and each only has to happen once.

PY := ./.venv/bin/python
SCOUT := data/scout
SCOUT_URL := https://github.com/oxhead/scout.git
C3O := data/c3o
SPEC := data/spec_mpi2007

.PHONY: all quick test data data-c3o data-spec clean phase1 phase2 phase3 phase4 verify \
        experiments headroom analysis figures phase7 c3o spec venv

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

# C3O: five TSVs at a pinned commit. pagerank.tsv stands for all five -- src.c3o_data
# fetches whichever are missing and leaves the rest alone.
data-c3o: $(C3O)/pagerank.tsv

$(C3O)/pagerank.tsv:
	$(PY) -m src.c3o_data --fetch

# SPEC MPI2007: one CSV per published result, cached under data/spec_mpi2007/results/ with
# a manifest pinning the set. Resumable -- re-running costs no request for what is cached.
data-spec: $(SPEC)/manifest.csv

$(SPEC)/manifest.csv:
	$(PY) -m src.spec_data --fetch --suite medium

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

# Phase 7: the same fitting layer on two further measured datasets. Independent of
# Phases 1-6 -- it shares only src/scout_data.fit_observations -- so it is not part of
# `all`, and each half needs its dataset fetched first.
phase7: c3o spec

c3o: data-c3o
	$(PY) -m src.c3o_data

spec: data-spec
	$(PY) -m src.spec_data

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
	      results/scout_*.txt results/verify_selftest.txt \
	      results/c3o_*.csv results/c3o_*.csv.gz \
	      results/spec_*.csv results/spec_*.csv.gz
