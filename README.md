# Efficiency Loss under Proportional Bidding with Scout Workload Data

Convex Optimization project — Yuyang Zhang & Shao Lin Tan.

**Research question.** How much social welfare does proportional bidding lose relative to
centralized allocation, when each user's valuation is fitted from *measured* cloud workload
performance instead of assumed? The largest loss found in our experiments is compared against
the 25% worst-case benchmark of Johari & Tsitsiklis (2004).

> Status: complete. All six phases of `plan.md` are done — data inventory, valuation
> fitting, the centralized optimum, the proportional-bidding equilibrium, the experiments,
> and the headroom check, the analysis and the write-up — with 697 tests.
> **Start with [`docs/explanation.md`](docs/explanation.md)**, which is the written
> explanation the project set out to produce.
>
> A seventh phase, outside the proposal's scope, re-runs the whole pipeline on two further
> measured datasets to separate what is a property of proportional bidding from what is a
> property of Scout — [`docs/phase7_other_datasets.md`](docs/phase7_other_datasets.md) and
> [`results/table_datasets.md`](results/table_datasets.md). It does not change any number
> below.

## Headline result

Over **63 849 verified instances** — every weight vector, workload subset, capacity and
EC2 instance type the sweeps tested — plus a further 304 synthetic ceilings, the largest
efficiency loss found was **17.85 %**, about 71 % of the 25 % worst-case bound. Three
numbers, because the answer depends on how much licence the fitted model is given:

| | `L` | % of the 25% bound |
|---|---|---|
| equal weights, 11 `r4.large` workloads, `C = 44` | **0.37 %** | 1.5 % |
| largest found, any weights / subset / capacity / instance type | **17.85 %** | 71.4 % |
| largest found with **every share inside the measured node counts** | **6.88 %** | 27.5 % |

No instance violated the bound and no instance failed verification. The gap between the
second and third rows is extrapolation: the loss-maximizing allocations put users far
outside the 4–48 node range Scout measured.

**The remaining 7.2 points to the bound are the data's, not the search's.** With `β` free,
the valuation family's own supremum *is* the full 25 %, but only as `β → 1` **and**
`n → ∞`; Scout's steepest fit is `0.972` and no instance type offers more than 12
workloads. Decomposed, the gap is 1.08 points of `n`, 2.79 of `β`, 3.29 because a real
workload set is not twelve copies of its steepest member — and 0.07 that the search
missed. Details, caveats and figures in
[`docs/explanation.md`](docs/explanation.md),
[`docs/phase5_experiments.md`](docs/phase5_experiments.md) and
[`docs/phase6_headroom_analysis.md`](docs/phase6_headroom_analysis.md).

![Largest loss per sweep](results/fig_summary.png)
![Ceiling against beta and n](results/fig_loss_vs_beta.png)

## Setup

```sh
make venv        # python3 -m venv .venv && pip install -r requirements.txt
```

## Data

Three measured datasets. **Scout** is the one the proposal commits to and the one every
number in the headline comes from; the other two are Phase 7, an exploration of whether the
result travels (see `plan.md` Phase 7 and the module docstrings of `src/c3o_data.py` and
`src/spec_data.py` for what each one is for).

### Scout — the primary dataset

Large-scale performance data of Hadoop and Spark on AWS EC2.

| | |
|---|---|
| Paper | C.-J. Hsu, V. Nair, T. Menzies, V. W. Freeh, *Scout: An Experienced Guide to Find the Best Cloud Configuration*, arXiv:1803.01296 (2018) |
| Repository | <https://github.com/oxhead/scout> |
| Commit | `e0dfc3a7d08ec4d441578565c0b7d4b24e56d5cb` (branch `master`) |
| Subset used | `dataset/osr_multiple_nodes` — the multi-node setting |
| License | see `data/scout/LICENSE` |

The full repository is ~589 MB, almost all of it `sar_node*.csv` low-level metric traces we do
not need. Every quantity the project uses (`completed`, `elapsed_time`, `input_size`,
`framework`, `workload`, `datasize`) lives in each run's 320-byte `report.json`, so we fetch
only those via a blobless sparse checkout — 15 MB instead of 589 MB:

```sh
git clone --filter=blob:none --no-checkout --depth 1 \
    https://github.com/oxhead/scout.git data/scout
cd data/scout
git sparse-checkout init --no-cone
git sparse-checkout set '/README.md' '/LICENSE' '/dataset/*.md' \
    '/dataset/osr_multiple_nodes/*/report.json'
git checkout master
```

### C3O — the replication dataset (Phase 7a)

Spark runtimes on EC2 across six scale-outs, **five runs per configuration**.

| | |
|---|---|
| Paper | J. Will, J. Bader, L. Thamsen, *Towards Collaborative Optimization of Cluster Configurations for Distributed Dataflow Jobs*, IEEE BigData 2020 ([arXiv:2011.07965](https://arxiv.org/abs/2011.07965)) |
| Repository | <https://github.com/dos-group/c3o-experiments> |
| Commit | `ccdbbaa4142225d7c057aeabde6cf1d09eae7efb` (branch `main`) |
| Shape | 4650 executions · 5 jobs · 2–12 instances · 4 instance types · 156 profiles |
| License | none stated in the repository; cite the paper |

```sh
make data-c3o        # five TSVs at the pinned commit, ~270 KB
```

It is the closest available analogue of Scout, and it has the one thing Scout does not:
repeated runs, so `β` gets a measurement-noise estimate instead of only an OLS standard
error (`src/replicates.py`). Its scale-out range is narrower, 2–12 against Scout's 4–48.

### SPEC MPI2007 — the stress-test dataset (Phase 7b)

Published HPC results: 13 MPI applications strong-scaled across rank counts on a fixed
cluster, two or three timed iterations each.

| | |
|---|---|
| Source | <https://www.spec.org/mpi2007/results/> — every published result, as per-result CSV |
| Suite used | MPIM2007 (medium, 13 benchmarks); MPIL2007 (large, 18) via `--suite large` |
| Shape | 446 published results · 68 systems with ≥3 distinct rank counts · ranks 8–800 |
| Pinned by | `data/spec_mpi2007/manifest.csv`, written by the fetch |

```sh
make data-spec       # ~35 min one-time: honours SPEC's published 5 s crawl delay
```

Its reason to exist is `β`. Phase 6 found that 2.79 of the 7.22 points still separating the
largest loss found from the 25 % bound are there *because* the measured exponents are
bounded away from 1 — and SPEC MPI2007 is measured data whose exponents reach 0.94 and
beyond. **SPEC fair use:** these are SPEC's published results, used only as inputs to a
fitted exponent. Nothing here is a SPEC metric or comparable to one; the fits use
per-benchmark run times, and every result id used is recorded in the manifest.

## Reproduce everything

From a clean checkout:

```sh
make venv       # the virtualenv and the dependencies
make data       # fetch Scout (the sparse checkout above), ~15 MB
make all        # every phase in order, then every figure          (~20 min)
make test       # 697 tests                                        (~3 min)
```

`make all` runs, in dependency order:

```sh
./.venv/bin/python -m src.inventory          # Phase 1: schema + workload selection
./.venv/bin/python -m src.scout_data         # Phase 2: power-law fits + diagnostics
./.venv/bin/python -m src.central            # Phase 3: (P) by KKT, vs CVXPY
./.venv/bin/python -m src.nash               # Phase 4: the equilibrium, three solvers
./.venv/bin/python -m src.verify --selftest  # Phase 5: analytic anchors
./.venv/bin/python -m src.experiments --all  # Phase 5: every sweep        (~8 min)
./.venv/bin/python -m src.headroom --all     # Phase 6: the headroom search (~7 min)
./.venv/bin/python -m src.analysis --all     # Phase 6: the analysis
./.venv/bin/python -m src.figures            # every figure, from the CSVs alone
```

Each step writes into `results/` and is independent of the ones after it, so any single one
can be re-run on its own. `make quick` runs the same shape at coarse resolution in a few
minutes — useful for smoke-testing a change, never for reported results.

Phase 7 is separate, because each of its datasets needs its own fetch:

```sh
make data-c3o && make data-spec   # the two fetches above
make phase7                       # fit both; writes results/c3o_* and results/spec_*
```

## What each phase produced

**Phase 1 — data.** `results/scout_runs.csv` (one row per run, 1242 rows),
`results/scout_profiles.csv` (node-count coverage per instance type × workload profile)
and `results/scout_inventory_report.txt`. A run is usable iff it completed and records
input bytes: 789 of 1242. The workload-selection rule and the schema are in
[`docs/phase1_data_inventory.md`](docs/phase1_data_inventory.md).

**Phase 2 — valuations.** Fits `log T_i(x) = c_i + beta_i log x` per workload profile into
`results/fit_diagnostics.csv` and `results/fit_observed_vs_fitted.csv`. 95 of 106 profiles
have `beta_i` in `(0,1)` and are usable as users; on the default type `r4.large` it is 11
of 12. [`docs/phase2_valuation_fitting.md`](docs/phase2_valuation_fitting.md).

**Phase 3 — centralized optimum.** (P) solved by KKT (one monotone root-find for
`lambda*`), cross-checked against CVXPY; residuals at machine precision.
[`docs/phase3_central_optimum.md`](docs/phase3_central_optimum.md),
`results/central_check.txt`.

**Phase 4 — the bidding game.** The equilibrium as a nested root-find, with a uniqueness
proof and two independent corroborating solvers; every start of every solver lands on the
same profile. [`docs/phase4_nash_equilibrium.md`](docs/phase4_nash_equilibrium.md),
`results/nash_check.txt`.

**Phase 5 — experiments.** The sweeps above, every instance verified.
[`docs/phase5_experiments.md`](docs/phase5_experiments.md),
`results/table_summary.md`, `results/experiments_log.txt`, `results/exp_*.csv`,
`results/fig_*.png`.

**Phase 6 — headroom, analysis and the write-up.** What the valuation family admits with
`β` free (the ceiling is the full 25 %, in a double limit nothing in the data reaches), why
the loss is where it is (demand withholding, and the `1/[(1−β)(2−β)]` exponent gap), and the
decomposition of the distance to the bound.
[`docs/phase6_headroom_analysis.md`](docs/phase6_headroom_analysis.md),
`results/table_headroom.md`, `results/headroom_log.txt`, `results/analysis_log.txt`,
`results/exp_headroom.csv`, `results/exp_analysis*.csv`.

## Layout

| Path | Contents |
|---|---|
| `docs/explanation.md` | **The written explanation — start here** |
| `plan.md` | Full project plan, Phases 0–6, with each phase's outcome recorded |
| `Makefile` | `make all` reproduces every CSV and figure, in order |
| `src/inventory.py` | Scout loader, schema inventory, workload selection rule |
| `src/scout_data.py` | Power-law throughput fits and their diagnostics |
| `src/valuations.py` | The valuation family `v_i(x) = a_i (x/r_i)^beta_i` |
| `src/central.py` | The centralized benchmark (P): KKT solver + CVXPY cross-check |
| `src/nash.py` | The proportional-bidding equilibrium: nested root-find + 2 checks |
| `src/experiments.py` | Instances, the sweeps, the summary and headline tables |
| `src/headroom.py` | What the valuation family admits with `beta` free (Phase 6) |
| `src/analysis.py` | The mechanism, the `n = 2` closed forms, the gap decomposition |
| `src/verify.py` | Every per-instance correctness check, in one place |
| `src/figures.py` | Figures and tables, from `results/*.csv` alone |
| `tests/` | 697 tests, one file per module |
| `data/scout/` | Raw download (git-ignored, re-fetchable) |
| `results/` | Generated CSVs, reports, figures |
| `docs/` | The explanation, plus the per-phase findings behind it |

Large sweep CSVs are written gzipped (`.csv.gz`); `pandas.read_csv` opens them directly.
