# Efficiency Loss under Proportional Bidding with Scout Workload Data

Convex Optimization project — Yuyang Zhang & Shao Lin Tan.

**Research question.** How much social welfare does proportional bidding lose relative to
centralized allocation, when each user's valuation is fitted from *measured* cloud workload
performance instead of assumed? The largest loss found in our experiments is compared against
the 25% worst-case benchmark of Johari & Tsitsiklis (2004).

> Status: Phases 0–5 of `plan.md` are complete — data inventory, valuation fitting, the
> centralized optimum, the proportional-bidding equilibrium, and the experiments, with
> 528 tests. Phase 6 is the final write-up (`docs/explanation.md`).

## Headline result

Over **63 849 verified instances** — every weight vector, workload subset, capacity and
EC2 instance type the sweeps tested — the largest efficiency loss found was **17.8 %**,
about 71 % of the 25 % worst-case bound. Three numbers, because the answer depends on how
much licence the fitted model is given:

| | `L` | % of the 25% bound |
|---|---|---|
| equal weights, 11 `r4.large` workloads, `C = 44` | **0.37 %** | 1.5 % |
| largest found, any weights / subset / capacity / instance type | **17.78 %** | 71.1 % |
| largest found with **every share inside the measured node counts** | **6.88 %** | 27.5 % |

No instance violated the bound and no instance failed verification. The gap between the
second and third rows is extrapolation: the loss-maximizing allocations put users far
outside the 4–48 node range Scout measured. Details, caveats and figures in
[`docs/phase5_experiments.md`](docs/phase5_experiments.md).

![Largest loss per sweep](results/fig_summary.png)

## Setup

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

## Data

Scout: large-scale performance data of Hadoop and Spark on AWS EC2.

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

## Reproduce everything

From a clean checkout, after the fetch above:

```sh
./.venv/bin/python -m src.inventory          # Phase 1: schema + workload selection
./.venv/bin/python -m src.scout_data         # Phase 2: power-law fits + diagnostics
./.venv/bin/python -m src.central            # Phase 3: (P) by KKT, vs CVXPY
./.venv/bin/python -m src.nash               # Phase 4: the equilibrium, three solvers
./.venv/bin/python -m src.verify --selftest  # Phase 5: analytic anchors
./.venv/bin/python -m src.experiments --all  # Phase 5: every sweep   (~8 min)
./.venv/bin/python -m src.figures            # Phase 5: every figure, from the CSVs alone
./.venv/bin/python -m pytest tests           # 528 tests                (~1.5 min)
```

Each step writes into `results/` and is independent of the ones after it. Add `--quick` to
`src.experiments` for a coarse smoke run in under a minute (not the reported results).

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

## Layout

| Path | Contents |
|---|---|
| `plan.md` | Full project plan, Phases 0–6 |
| `src/inventory.py` | Scout loader, schema inventory, workload selection rule |
| `src/scout_data.py` | Power-law throughput fits and their diagnostics |
| `src/valuations.py` | The valuation family `v_i(x) = a_i (x/r_i)^beta_i` |
| `src/central.py` | The centralized benchmark (P): KKT solver + CVXPY cross-check |
| `src/nash.py` | The proportional-bidding equilibrium: nested root-find + 2 checks |
| `src/experiments.py` | Instances, the sweeps, the summary and headline tables |
| `src/verify.py` | Every per-instance correctness check, in one place |
| `src/figures.py` | Figures and tables, from `results/*.csv` alone |
| `tests/` | 528 tests, one file per module |
| `data/scout/` | Raw download (git-ignored, re-fetchable) |
| `results/` | Generated CSVs, reports, figures |
| `docs/` | Per-phase findings; `explanation.md` is Phase 6 |

Large sweep CSVs are written gzipped (`.csv.gz`); `pandas.read_csv` opens them directly.
