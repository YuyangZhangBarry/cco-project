# Efficiency Loss under Proportional Bidding with Scout Workload Data

Convex Optimization project — Yuyang Zhang & Shao Lin Tan.

**Research question.** How much social welfare does proportional bidding lose relative to
centralized allocation, when each user's valuation is fitted from *measured* cloud workload
performance instead of assumed? The largest loss found in our experiments is compared against
the 25% worst-case benchmark of Johari & Tsitsiklis (2004).

> Status: Phases 0–2 of `plan.md` are complete (environment, data inventory, valuation
> fitting). The solvers, experiments, and full write-up are Phases 3–6 and are not built yet.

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

## Inventory the data

```sh
./.venv/bin/python -m src.inventory
```

Writes `results/scout_runs.csv` (one row per run, 1242 rows), `results/scout_profiles.csv`
(node-count coverage per instance type × workload profile), and
`results/scout_inventory_report.txt` (the printed report). Findings and the resulting workload
selection rule are recorded in [`docs/phase1_data_inventory.md`](docs/phase1_data_inventory.md).

## Fit the valuations

```sh
./.venv/bin/python -m src.scout_data      # all instance types
./.venv/bin/python -m pytest tests        # 63 tests
```

Fits `log T_i(x) = c_i + beta_i log x` per workload profile and writes
`results/fit_diagnostics.csv` (one row per profile) and
`results/fit_observed_vs_fitted.csv` (one row per observation). 95 of 106 profiles have
`beta_i` in `(0,1)` and are usable as users; on the default instance type `r4.large` it is
11 of 12. Details in [`docs/phase2_valuation_fitting.md`](docs/phase2_valuation_fitting.md).

## Layout

| Path | Contents |
|---|---|
| `plan.md` | Full project plan, Phases 0–6 |
| `src/inventory.py` | Scout loader, schema inventory, workload selection rule |
| `src/scout_data.py` | Power-law throughput fits and their diagnostics |
| `src/valuations.py` | The valuation family `v_i(x) = a_i (x/r_i)^beta_i` |
| `tests/` | Unit tests for the fits and the valuation shape |
| `data/scout/` | Raw download (git-ignored, re-fetchable) |
| `results/` | Generated CSVs, reports, figures |
| `docs/` | Written findings and explanation |
