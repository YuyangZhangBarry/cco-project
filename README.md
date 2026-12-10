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

### C3O — the replication dataset 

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

### SPEC MPI2007 — the stress-test dataset 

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
