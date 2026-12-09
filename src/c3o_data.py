"""Phase 7a: the C3O experiment data as a second source of fitted valuations.

The replication dataset. C3O measures the same *kind* of thing Scout does -- one
distributed-dataflow job, one EC2 instance type, several cluster sizes, wall-clock runtime
-- so Phases 3-6 can run on it unchanged. What it adds over Scout:

  * **five runs per configuration** (Scout has exactly one), so ``beta_i`` finally carries a
    measurement-noise estimate rather than only an OLS standard error; see
    :func:`bootstrap_beta`;
  * **155 eligible profiles against Scout's 12**, because each job was measured at many
    input settings, so the ``n``-sweep is no longer capped by the dozen workloads one
    instance type offers.

What it costs: the scale-out range is ``2-12`` instances, narrower than Scout's ``4-48``,
so the extrapolation-free loss is measured over a *narrower* window, not a wider one.

Source
------
``https://github.com/dos-group/c3o-experiments`` at commit :data:`COMMIT`, the experiment
data for Will, Bader & Thamsen, *Towards Collaborative Optimization of Cluster
Configurations for Distributed Dataflow Jobs*, IEEE BigData 2020 (arXiv:2011.07965). Five
TSVs, one per job, ~270 KB total. ``make data-c3o`` fetches them; see ``README.md``
"Data".

Record structure
----------------
One row per execution. Every file carries ``instance_count``, ``machine_type``, ``slots``,
``memory``, ``data_size_MB`` and ``gross_runtime``; the remaining columns are that job's
input parameters and differ per job (``pagerank`` has ``pages``/``links``/
``convergence_criterion``, ``kmeans`` has ``features``/``observations``/``k``, and so on),
so this module discovers them rather than hard-coding them.

How C3O's columns map onto the Scout-named identity fields of
:class:`~src.scout_data.WorkloadFit`:

===============  ==========================  ======================================
``WorkloadFit``  C3O                          why
===============  ==========================  ======================================
``vm_type``      ``machine_type``             the hardware held fixed across a profile
``workload``     the job (file name)          the application
``framework``    ``"spark"`` (constant)       C3O is Spark throughout; see FRAMEWORK
``datasize``     the input-parameter setting  "input setting held fixed per workload"
===============  ==========================  ======================================

The last row is the one worth reading twice. In Scout ``datasize`` takes two values
(``bigdata``/``huge``); here it is a canonical ``key=value;...`` rendering of the job's
input parameters, which plays exactly the same role -- it is what is held fixed while the
cluster size varies -- and is what turns 5 jobs into 155 profiles.

Throughput
----------
``T_i(x) = data_size_MB / median(gross_runtime at x)``, in MB/s. Two caveats, both of
which leave ``beta_i`` untouched because ``data_size_MB`` is constant within a profile by
construction (it is part of the profile key):

  * for the iterative jobs (``kmeans``, ``sgd``, ``pagerank``) bytes-per-second is not a
    meaningful throughput -- the work is ``iterations x data``, not ``data``. The number is
    a per-profile constant over runtime, which is all the fit uses;
  * the aggregation across the five repeats is the median by default (robust to
    stragglers, and what the C3O paper reports); ``--aggregate mean`` is available and the
    spread is recorded per observation either way.

Usage
-----
    python -m src.c3o_data --fetch           # download the TSVs (needs network)
    python -m src.c3o_data                   # print report, write results/c3o_*.csv
    python -m src.c3o_data --machine-type m4.2xlarge
    python -m src.c3o_data --no-write
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.inventory import MIN_NODE_COUNTS
from src.replicates import (
    AGGREGATE_CHOICES,
    AGGREGATE_RULE,
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
    aggregate as _aggregate,
    bootstrap_beta as _bootstrap_beta,
)
from src.scout_data import REFERENCE_CHOICES, REFERENCE_RULE, WorkloadFit, fit_observations

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "c3o"
RESULTS = ROOT / "results"

#: Pinned commit of dos-group/c3o-experiments (HEAD of ``main``, 2021-01-06). The
#: repository has not changed since the paper; pinning it anyway so a re-fetch years from
#: now reproduces these artifacts byte for byte.
COMMIT = "ccdbbaa4142225d7c057aeabde6cf1d09eae7efb"
RAW_URL = "https://raw.githubusercontent.com/dos-group/c3o-experiments/{commit}/{name}.tsv"

#: One TSV per job.
JOBS = ("grep", "kmeans", "pagerank", "sgd", "sort")

#: Columns that are *not* input parameters: the resource axis, the response, and the two
#: fields determined by ``machine_type`` (asserted in :func:`load_runs`).
NON_PARAM_COLUMNS = ("instance_count", "gross_runtime", "machine_type", "slots", "memory")

#: C3O is Spark throughout -- the paper's subject is "distributed dataflow jobs" run on
#: Spark, and the TSVs carry no framework column to contradict it. Recorded as a constant
#: rather than invented per row so the assumption is visible in one place.
FRAMEWORK = "spark"

#: Default instance type: the one covering all five jobs with the most eligible profiles
#: (109 of 155). ``m4.2xlarge`` also covers all five, with 35 -- the two give Phase 7 the
#: instance-type sensitivity axis Phase 5 had.
DEFAULT_MACHINE_TYPE = "r4.2xlarge"

# -- fetch ---------------------------------------------------------------------


def tsv_path(job: str) -> Path:
    return DATA_DIR / f"{job}.tsv"


def fetch(force: bool = False) -> list[Path]:
    """Download the five TSVs at :data:`COMMIT` into ``data/c3o/``.

    Idempotent: an existing file is left alone unless ``force``.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for job in JOBS:
        dest = tsv_path(job)
        if dest.exists() and not force:
            continue
        url = RAW_URL.format(commit=COMMIT, name=job)
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (pinned host)
            body = resp.read()
        if not body.startswith(b"instance_count\t"):
            raise RuntimeError(f"{url} did not return a C3O TSV (got {body[:60]!r})")
        dest.write_bytes(body)
        written.append(dest)
    return written


def _require_data() -> None:
    missing = [j for j in JOBS if not tsv_path(j).exists()]
    if missing:
        raise FileNotFoundError(
            f"missing C3O data for {missing} in {DATA_DIR}. Run `make data-c3o` "
            f"(or `python -m src.c3o_data --fetch`); see README.md \"Data\"."
        )


# -- load ----------------------------------------------------------------------


def _param_label(row: pd.Series, params: list[str]) -> str:
    """Canonical ``key=value;...`` rendering of one job's input setting.

    Sorted by key so the label is independent of column order, and integral floats are
    printed without a trailing ``.0`` so ``k=10`` does not become ``k=10.0``.
    """
    parts = []
    for p in params:
        v = row[p]
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        parts.append(f"{p}={v}")
    return ";".join(parts)


def load_runs() -> pd.DataFrame:
    """One row per execution, with the profile identity resolved.

    Columns: ``dataset, vm_type, workload, framework, datasize, nodes, runtime_s,
    data_size_mb, throughput_mbps`` plus ``job`` and ``param_label`` as readable aliases
    of ``workload``/``datasize``.
    """
    _require_data()
    frames = []
    for job in JOBS:
        raw = pd.read_csv(tsv_path(job), sep="\t")
        params = sorted(c for c in raw.columns if c not in NON_PARAM_COLUMNS)
        if not params or "data_size_MB" not in params:
            raise ValueError(f"{job}.tsv: unexpected columns {list(raw.columns)}")

        # slots and memory are *totals*: 8 executor slots and a fixed amount of RAM per
        # 2xlarge instance (4 per xlarge), times instance_count. So they are the same
        # resource axis in different units, not independent configuration -- which is
        # exactly what makes `C = n * q` in instance counts meaningful here, the way
        # Phase 1 established it for Scout. Verified rather than assumed.
        for field in ("slots", "memory"):
            per_instance = raw[field] / raw["instance_count"]
            spread = per_instance.groupby(raw["machine_type"]).nunique()
            if (spread > 1).any():
                raise ValueError(
                    f"{job}.tsv: {field} is not proportional to instance_count within a "
                    f"machine_type ({spread.to_dict()}); the resource axis is then not "
                    f"instance_count alone and the C = n*q anchoring breaks"
                )

        out = pd.DataFrame(
            {
                "dataset": "c3o",
                "vm_type": raw["machine_type"],
                "workload": job,
                "framework": FRAMEWORK,
                "datasize": raw.apply(_param_label, axis=1, params=params),
                "nodes": raw["instance_count"].astype(int),
                "runtime_s": raw["gross_runtime"].astype(float),
                "data_size_mb": raw["data_size_MB"].astype(float),
            }
        )
        frames.append(out)

    runs = pd.concat(frames, ignore_index=True)
    if not np.all(np.isfinite(runs["runtime_s"])) or (runs["runtime_s"] <= 0).any():
        bad = runs[~(runs["runtime_s"] > 0)]
        raise ValueError(f"{len(bad)} C3O runs have non-positive runtime:\n{bad.head()}")
    runs["throughput_mbps"] = runs["data_size_mb"] / runs["runtime_s"]
    runs["job"] = runs["workload"]
    runs["param_label"] = runs["datasize"]
    return runs


PROFILE_KEYS = ["vm_type", "workload", "framework", "datasize"]


def profile_coverage(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate profile: coverage, replicate counts, eligibility.

    Eligible iff at least :data:`~src.inventory.MIN_NODE_COUNTS` distinct instance counts,
    the same rule Phase 1 applied to Scout.
    """
    rows = []
    for keys, g in runs.groupby(PROFILE_KEYS, sort=True):
        per_count = g.groupby("nodes")["runtime_s"]
        counts = sorted(g["nodes"].unique())
        reps = per_count.size()
        # Coefficient of variation of runtime across the repeats at one configuration:
        # C3O's own measurement noise, which Scout cannot report at all.
        cv = (per_count.std(ddof=1) / per_count.mean()).dropna()
        rows.append(
            dict(
                zip(PROFILE_KEYS, keys),
                n_runs=len(g),
                n_node_counts=len(counts),
                min_nodes=min(counts),
                max_nodes=max(counts),
                node_counts=",".join(map(str, counts)),
                reps_min=int(reps.min()),
                reps_max=int(reps.max()),
                cv_runtime_median=float(cv.median()) if len(cv) else float("nan"),
                cv_runtime_max=float(cv.max()) if len(cv) else float("nan"),
                data_size_mb=float(g["data_size_mb"].iloc[0]),
                eligible=len(counts) >= MIN_NODE_COUNTS,
            )
        )
    return pd.DataFrame(rows)


def fit_profile(
    runs: pd.DataFrame,
    reference_rule: str = REFERENCE_RULE,
    aggregate: str = AGGREGATE_RULE,
) -> WorkloadFit:
    """Fit one C3O profile: collapse the repeats at each instance count, then OLS."""
    keys = {k: runs[k].iloc[0] for k in PROFILE_KEYS}
    for k in PROFILE_KEYS:
        if runs[k].nunique() != 1:
            raise ValueError(f"fit_profile got mixed {k}: {sorted(runs[k].unique())}")
    if runs["data_size_mb"].nunique() != 1:
        # data_size_MB is part of the profile key, so this is unreachable from load_runs;
        # it would mean the throughput denominator moved under the fit.
        raise ValueError(f"{keys}: data_size_MB varies within the profile")

    grouped = runs.groupby("nodes")["throughput_mbps"]
    nodes = np.array(sorted(grouped.groups), dtype=int)
    tput = np.array([_aggregate(grouped.get_group(x), aggregate) for x in nodes])
    return fit_observations(nodes, tput, dataset="c3o", reference_rule=reference_rule,
                            **keys)


def fit_all(
    runs: pd.DataFrame | None = None,
    machine_type: str | None = DEFAULT_MACHINE_TYPE,
    reference_rule: str = REFERENCE_RULE,
    aggregate: str = AGGREGATE_RULE,
) -> list[WorkloadFit]:
    """Fit every eligible C3O profile; ``machine_type=None`` fits all instance types."""
    if runs is None:
        runs = load_runs()
    cov = profile_coverage(runs)
    eligible = cov[cov["eligible"]][PROFILE_KEYS]
    usable = runs.merge(eligible, on=PROFILE_KEYS)
    if machine_type is not None:
        usable = usable[usable["vm_type"] == machine_type]
        if usable.empty:
            raise ValueError(
                f"no eligible C3O profiles for machine_type={machine_type!r}; "
                f"known types: {sorted(runs['vm_type'].unique())}"
            )
    return [
        fit_profile(g, reference_rule, aggregate)
        for _, g in usable.groupby(PROFILE_KEYS, sort=True)
    ]


def admissible_fits(fits: list[WorkloadFit]) -> list[WorkloadFit]:
    """The subset usable as users: ``0 < beta_i < 1``."""
    return [f for f in fits if f.admissible]


# -- what the replicates buy: a measurement-noise estimate for beta -------------


def bootstrap_beta(
    profile_runs: pd.DataFrame,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    aggregate: str = AGGREGATE_RULE,
) -> dict[str, float]:
    """:func:`src.replicates.bootstrap_beta` over one profile's five-run configurations.

    This is the thing Scout cannot do -- see that module's docstring for why the ratio of
    the bootstrap and OLS standard errors is the number worth reading.
    """
    grouped = profile_runs.groupby("nodes")["throughput_mbps"]
    nodes = sorted(grouped.groups)
    samples = [grouped.get_group(x).to_numpy(dtype=float) for x in nodes]
    return _bootstrap_beta(nodes, samples, n_boot=n_boot, seed=seed, rule=aggregate)


# -- artifacts -----------------------------------------------------------------


def diagnostics_table(
    fits: list[WorkloadFit],
    runs: pd.DataFrame,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    aggregate: str = AGGREGATE_RULE,
) -> pd.DataFrame:
    """Phase 2's diagnostics plus the replicate columns -- ``results/c3o_fit_*.csv``.

    Deliberately the same column names as ``results/fit_diagnostics.csv`` wherever the
    quantity is the same, so the two datasets can be concatenated and compared without a
    rename step.
    """
    from src.scout_data import diagnostics_table as scout_diagnostics

    diag = scout_diagnostics(fits)
    cov = profile_coverage(runs).set_index(PROFILE_KEYS)
    extra = []
    for _, row in diag.iterrows():
        key = tuple(row[k] for k in PROFILE_KEYS)
        c = cov.loc[key]
        sel = runs
        for k, v in zip(PROFILE_KEYS, key):
            sel = sel[sel[k] == v]
        extra.append(
            {
                "n_runs": int(c["n_runs"]),
                "reps_min": int(c["reps_min"]),
                "reps_max": int(c["reps_max"]),
                "cv_runtime_median": float(c["cv_runtime_median"]),
                "cv_runtime_max": float(c["cv_runtime_max"]),
                "data_size_mb": float(c["data_size_mb"]),
                "aggregate_rule": aggregate,
                **bootstrap_beta(sel, n_boot=n_boot, seed=seed, aggregate=aggregate),
            }
        )
    out = pd.concat([diag.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    # Whether the run-to-run noise alone can explain the OLS scatter.
    out["beta_stderr_ratio"] = out["beta_stderr_boot"] / out["beta_stderr"]
    return out


def observed_vs_fitted_table(fits: list[WorkloadFit]) -> pd.DataFrame:
    from src.scout_data import observed_vs_fitted_table as scout_obs

    out = scout_obs(fits)
    out.insert(0, "dataset", "c3o")
    return out


def report(fits: list[WorkloadFit], diag: pd.DataFrame, cov: pd.DataFrame,
           log: Callable[[str], None] = print) -> None:
    types = sorted({f.vm_type for f in fits})
    log(f"Phase 7a -- C3O: power-law fits for {len(fits)} eligible profiles "
          f"across {len(types)} instance type(s): {', '.join(types)}")
    log(f"Source: dos-group/c3o-experiments @ {COMMIT[:12]}")
    log(f"Reference count rule: r_i = {REFERENCE_RULE}(X_i); "
          f"repeats collapsed by {diag['aggregate_rule'].iloc[0] if len(diag) else '-'}")
    log("")

    log("== Inventory ==")
    log(f"  executions                 {int(cov['n_runs'].sum()):5d}")
    log(f"  candidate profiles         {len(cov):5d}")
    log(f"  eligible (>= {MIN_NODE_COUNTS} counts)    {int(cov['eligible'].sum()):5d}")
    observed = sorted({int(v) for s in cov['node_counts'] for v in s.split(',')})
    log(f"  instance counts observed   {observed}")
    log(f"  repeats per configuration  {int(cov['reps_min'].min())}-{int(cov['reps_max'].max())}")
    log(f"  runtime CV across repeats  median {cov['cv_runtime_median'].median():.4f}  "
          f"max {cov['cv_runtime_max'].max():.4f}")
    log("")
    log("  per job x instance type (candidate profiles):")
    pivot = cov.pivot_table(index="workload", columns="vm_type", values="eligible",
                            aggfunc="sum", fill_value=0)
    log(pivot.to_string())
    log("")

    log("== Fits ==")
    cols = ["vm_type", "workload", "datasize", "n_obs", "beta", "beta_stderr",
            "beta_stderr_boot", "r2", "rmse_log", "r_ref", "admissible"]
    with pd.option_context("display.width", 220, "display.max_rows", 200,
                           "display.max_colwidth", 44,
                           "display.float_format", lambda v: f"{v:.4g}"):
        log(diag[cols].to_string(index=False))
    log("")

    log("== Admissibility: is beta_i in (0, 1)? ==")
    log(f"  admissible   {int(diag['admissible'].sum()):3d} / {len(diag)}")
    bad = diag[~diag["beta_in_unit_interval"]]
    log(f"  excluded     {len(bad):3d}  (beta outside (0,1))")
    if not bad.empty:
        by_job = bad.groupby("workload")["beta"].agg(["size", "min", "max"])
        log("  excluded by job (beta range):")
        log(by_job.to_string())
        log("  Superlinear scaling (beta > 1) is real at the small end of C3O's range:")
        log("  a 2-instance cluster spills what a 12-instance cluster holds in memory.")
        log("  Flagged, not repaired -- the same rule Phase 2 applied to lr/spark/huge.")
    log("")

    log("== What the replicates say about beta ==")
    ok = diag[diag["admissible"]]
    if not ok.empty:
        log(f"  beta             median {ok['beta'].median():.4f}   "
              f"range [{ok['beta'].min():.4f}, {ok['beta'].max():.4f}]")
        log(f"  OLS stderr       median {ok['beta_stderr'].median():.4f}")
        log(f"  bootstrap stderr median {ok['beta_stderr_boot'].median():.4f}  "
              f"({int(ok['n_boot'].max())} resamples of the repeats)")
        log(f"  ratio boot/OLS   median {ok['beta_stderr_ratio'].median():.3f}")
        log("  A ratio well below 1 means most of Phase 2's fit scatter is shape error,")
        log("  not run-to-run noise -- i.e. the power law, not the measurement, is the")
        log("  binding approximation. Above 1 means the opposite.")
        log(f"  R^2              median {ok['r2'].median():.4f}   "
              f"min {ok['r2'].min():.4f}")
        log(f"  RMSE (log)       median {ok['rmse_log'].median():.4f}   "
              f"max {ok['rmse_log'].max():.4f}")
    log("")

    log("== Departures from monotonicity/concavity in the RAW data ==")
    log(f"  raw monotonically increasing: "
          f"{int(diag['raw_monotone_increasing'].sum())} / {len(diag)} profiles")
    log(f"  raw concave:                  "
          f"{int(diag['raw_concave'].sum())} / {len(diag)} profiles")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true",
                    help="download the TSVs into data/c3o/ and exit")
    ap.add_argument("--force", action="store_true", help="with --fetch: re-download")
    ap.add_argument("--machine-type", default=DEFAULT_MACHINE_TYPE,
                    help=f"instance type to fit (default: {DEFAULT_MACHINE_TYPE}; "
                         f"'all' fits every type)")
    ap.add_argument("--reference-rule", default=REFERENCE_RULE, choices=REFERENCE_CHOICES)
    ap.add_argument("--aggregate", default=AGGREGATE_RULE, choices=AGGREGATE_CHOICES,
                    help=f"how to collapse the repeats (default: {AGGREGATE_RULE})")
    ap.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--no-write", action="store_true", help="print report only")
    args = ap.parse_args()

    if args.fetch:
        written = fetch(force=args.force)
        print(f"data/c3o/: {len(written)} file(s) downloaded, "
              f"{len(JOBS) - len(written)} already present (commit {COMMIT[:12]})")
        return

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    runs = load_runs()
    cov = profile_coverage(runs)
    machine_type = None if args.machine_type == "all" else args.machine_type
    fits = fit_all(runs, machine_type=machine_type,
                   reference_rule=args.reference_rule, aggregate=args.aggregate)
    diag = diagnostics_table(fits, runs, n_boot=args.n_boot, seed=args.seed,
                             aggregate=args.aggregate)
    report(fits, diag, cov, log=log)

    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        runs.to_csv(RESULTS / "c3o_runs.csv.gz", index=False)
        cov.to_csv(RESULTS / "c3o_profiles.csv", index=False)
        diag.to_csv(RESULTS / "c3o_fit_diagnostics.csv", index=False)
        obs = observed_vs_fitted_table(fits)
        obs.to_csv(RESULTS / "c3o_fit_observed_vs_fitted.csv", index=False)
        (RESULTS / "c3o_log.txt").write_text("\n".join(lines) + "\n")
        print()
        print(f"Wrote results/c3o_runs.csv.gz ({len(runs)} rows)")
        print(f"Wrote results/c3o_profiles.csv ({len(cov)} rows)")
        print(f"Wrote results/c3o_fit_diagnostics.csv ({len(diag)} rows)")
        print(f"Wrote results/c3o_fit_observed_vs_fitted.csv ({len(obs)} rows)")
        print("Wrote results/c3o_log.txt")


if __name__ == "__main__":
    main()
