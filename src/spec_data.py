"""Phase 7b: SPEC MPI2007 published results as a third source of fitted valuations.

The stress test. Everything else in this project is cloud big-data analytics, where
measured scaling exponents sit well below 1 -- Scout's steepest `r4.large` fit is `0.86`,
its steepest anywhere `0.972`. Phase 6 then found that `2.79` of the `7.22` points still
separating the largest loss found from the 25% bound are there *because* `beta` is bounded
away from 1 by the data, and that the family's own supremum is reached only as
`beta -> 1`. SPEC MPI2007 is measured data that already lives near that edge: tightly
coupled HPC applications on a fixed cluster, strong-scaled across rank counts, where
`beta` runs to `0.94` and beyond.

So this dataset is not here to replicate the Scout result. It is here to answer the
question Phase 6 raised and could only answer synthetically: **what does the loss look
like on real measurements whose exponents sit where the bound is tight?**

What it also buys, against Scout:

  * **rank counts spanning 8 to 800** on a single system -- two decades, against Scout's
    one (4-48), so the "every share inside the measured range" row of the headline triple
    is finally measured over a wide window;
  * **two or three timed iterations** per benchmark -- SPEC permits either, and which was
    run is a property of the submission -- so `beta` carries a measurement-noise estimate
    (see :mod:`src.replicates`);
  * **13 applications** on the medium suite (18 on large), the same order as Scout's 12.

What it costs: SPEC's resource axis is MPI ranks on a fixed cluster, not rented VMs, so
the proposal's "shared capacity in VM-equivalent units" reads as cores. And superlinear
scaling (`beta > 1`) is common here for an honest physical reason -- fewer ranks means
more memory and cache per rank -- so admissibility excludes more profiles than it did on
Scout.

Source
------
``https://www.spec.org/mpi2007/results/`` -- every published MPI2007 result, each available
as a per-result CSV. Results are immutable once published; new ones are appended, so
:func:`fetch` writes a ``manifest.csv`` pinning exactly the set it downloaded.

**SPEC fair use.** These are SPEC's published results, reproduced here only as inputs to a
fitted exponent. Nothing in this project is a SPEC metric or comparable to one: the fits
use the per-benchmark *run times* from the full results table, and the derived ``beta_i``
is ours, not SPEC's. The manifest records every result id used so each can be cited.

**Politeness.** ``https://www.spec.org/robots.txt`` asks for a 5 second crawl delay, which
is :data:`CRAWL_DELAY_S` and the default. One suite is then a ~35 minute one-time
download; the cache is checked first, so a re-run fetches nothing. ``--limit`` and
``--sleep`` exist for smoke tests, not for bulk fetching.

Record structure
----------------
Each result CSV carries a validity flag, a *Full Results Table* with one row per
(benchmark, iteration), a *Selected Results Table* with SPEC's chosen median iteration,
and a long metadata block. This module reads the full table (so every timed iteration is
available as a replicate) and the ``BENCHMARK DETAILS`` block (which gives ``Base Ranks
Run``, the authoritative rank count, plus the compilers and MPI library).

A **series** is the unit that corresponds to Scout's "one instance type": one sponsor, one
system, one software stack, measured at several rank counts. It is keyed on a fingerprint
of the metadata (:data:`FINGERPRINT_FIELDS`) rather than on the system name alone, because
the same machine was often re-submitted years later with a new compiler -- which is a
different scaling curve, not another point on the same one.

How SPEC's fields map onto the Scout-named identity fields of
:class:`~src.scout_data.WorkloadFit`:

===============  ===========================  =====================================
``WorkloadFit``  SPEC MPI2007                  why
===============  ===========================  =====================================
``vm_type``      the series (hardware+stack)   the hardware held fixed across a profile
``workload``     the benchmark (``104.milc``)  the application
``framework``    ``"mpi"`` (constant)          the programming model, as Scout has hadoop/spark
``datasize``     the suite (``mref``/``lref``) the input size, as Scout has bigdata/huge
===============  ===========================  =====================================

Throughput
----------
``T_i(x) = 1 / median(run time over the iterations at x)``. Each benchmark has one fixed
problem size, so inverse run time *is* throughput up to a per-benchmark constant, and the
constant cancels out of ``beta_i`` entirely. SPEC's own ``Base Ratio`` column is
proportional to the same thing; it is deliberately not used, so that no number here is a
restatement of a SPEC metric.

Usage
-----
    python -m src.spec_data --fetch                   # ~35 min, honours the crawl delay
    python -m src.spec_data --fetch --suite both
    python -m src.spec_data                           # report, write results/spec_*.csv
    python -m src.spec_data --series "..."            # fit one series only
    python -m src.spec_data --no-write
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import re
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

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
DATA_DIR = ROOT / "data" / "spec_mpi2007"
CSV_DIR = DATA_DIR / "results"
MANIFEST = DATA_DIR / "manifest.csv"
RESULTS = ROOT / "results"

BASE_URL = "https://www.spec.org/mpi2007/results/"

#: The two suites and the input-size tag each one becomes. ``mref``/``lref`` are SPEC's
#: own names for the medium and large reference workloads.
SUITES = {"medium": ("mpim2007.html", "mref"), "large": ("mpil2007.html", "lref")}
DEFAULT_SUITE = "medium"

#: ``https://www.spec.org/robots.txt``: "Crawl-delay: 5". Honoured by default.
CRAWL_DELAY_S = 5.0

#: Result ids as they appear in the index: ``res2008q2/mpi2007-20080604-00045``.
RESULT_RE = re.compile(r"res\d{4}q\d/mpi2007-\d{8}-\d{5}")

#: SPEC is MPI throughout; recorded as a constant so the assumption is visible once.
FRAMEWORK = "mpi"

#: What makes two results points on the *same* scaling curve. Deliberately includes the
#: software: the same cluster re-submitted with a newer compiler or MPI library is a
#: different curve, and merging the two would attribute a toolchain change to scaling.
#: ``Total Cores`` and ``Total Compute Nodes`` are excluded -- they are the resource axis.
FINGERPRINT_FIELDS = (
    "System Vendor",
    "System Name",
    "Test sponsor",
    "Hardware avail",
    "Software avail",
    "Type of System",
    "C Compiler",
    "C++ Compiler",
    "Fortran Compiler",
    "Base Pointers",
    "MPI Library",
    "Other MPI Info",
)

#: Benchmark ids look like ``104.milc``, ``132.zeusmp2``.
BENCHMARK_RE = re.compile(r"^\d{3}\.\w")


# -- fetch ---------------------------------------------------------------------


def _flushing_print(msg: str = "") -> None:
    """The fetch is a ~35 minute loop; unbuffered progress or it looks hung."""
    print(msg, flush=True)


def _get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            # Identify the client. spec.org serves /results/ to anyone, but a request
            # with a provenance string is the courteous form for a bulk read.
            "User-Agent": (
                "CSCI675-efficiency-loss-study/1.0 "
                "(academic use of published SPEC results; one-time cache fill)"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (pinned host)
        return resp.read()


def index_result_ids(suite: str = DEFAULT_SUITE, refresh: bool = False) -> list[str]:
    """Every published result id for one suite, from its cached index page.

    The index's HTML table columns are not parsed -- only the result paths, by regex.
    Everything else (rank count, hardware, software) is read from the result CSVs
    themselves, which are the authoritative source and need no column guessing.
    """
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {sorted(SUITES)}")
    page, _ = SUITES[suite]
    cached = DATA_DIR / f"index_{page}"
    if refresh or not cached.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(_get(BASE_URL + page))
    text = html.unescape(cached.read_text(encoding="utf-8", errors="replace"))
    return sorted(set(RESULT_RE.findall(text)))


def fetch(
    suites: Iterable[str] = (DEFAULT_SUITE,),
    sleep: float = CRAWL_DELAY_S,
    limit: int | None = None,
    refresh_index: bool = False,
    log: Callable[[str], None] = _flushing_print,
) -> pd.DataFrame:
    """Cache every result CSV for the given suites, then write ``manifest.csv``.

    Resumable and idempotent: an already-cached CSV costs no request. ``sleep`` is the
    pause between requests and defaults to SPEC's published crawl delay.
    """
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    rows, fetched = [], 0
    for suite in suites:
        ids = index_result_ids(suite, refresh=refresh_index)
        if limit is not None:
            ids = ids[:limit]
        log(f"{suite}: {len(ids)} published results in the index")
        for i, rid in enumerate(ids, 1):
            name = rid.split("/")[-1]
            dest = CSV_DIR / f"{name}.csv"
            if not dest.exists():
                if fetched and sleep:
                    time.sleep(sleep)
                body = _get(BASE_URL + rid + ".csv")
                if not body.lstrip().startswith(b"valid"):
                    raise RuntimeError(
                        f"{rid}.csv did not look like a SPEC result CSV "
                        f"(got {body[:60]!r})"
                    )
                dest.write_bytes(body)
                fetched += 1
                if fetched % 25 == 0:
                    log(f"  {fetched} downloaded ({i}/{len(ids)} of {suite})")
            rows.append({"suite": suite, "result_id": rid, "file": dest.name,
                         "url": BASE_URL + rid + ".csv"})
    manifest = pd.DataFrame(rows).sort_values(["suite", "result_id"], ignore_index=True)
    manifest.to_csv(MANIFEST, index=False)
    log(f"cached {len(manifest)} results ({fetched} newly downloaded); wrote {MANIFEST}")
    return manifest


def _require_data() -> pd.DataFrame:
    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"no SPEC MPI2007 manifest at {MANIFEST}. Run `make data-spec` "
            f"(or `python -m src.spec_data --fetch`); see README.md \"Data\"."
        )
    manifest = pd.read_csv(MANIFEST)
    missing = [f for f in manifest["file"] if not (CSV_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} result CSVs named in the manifest are missing from "
            f"{CSV_DIR} (first: {missing[0]}). Re-run `make data-spec`."
        )
    return manifest


# -- parse ---------------------------------------------------------------------


def parse_result(path: Path) -> dict:
    """One result CSV into ``{valid, suite, meta, runs}``.

    ``runs`` is a list of ``(benchmark, ranks, run_time)`` from the *Full* results table,
    so all timed iterations survive as replicates. ``meta`` carries the metadata block and
    the ``BENCHMARK DETAILS`` fields, with continuation rows (an empty first field, used
    for the second line of a compiler name) folded into the preceding key.
    """
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8", errors="replace"))))

    valid, suite, meta, runs = None, None, {}, []
    in_details, last_key, seen_full = False, None, False
    for row in rows:
        if not row or all(not c.strip() for c in row):
            continue
        head = row[0].strip()

        if valid is None and head == "valid":
            valid = row[1].strip() == "1"
            continue
        if head == "Full Results Table":
            seen_full = True
            continue
        if head in ("Selected Results Table", "General Notes", "Submit Notes",
                    "Base Compiler Invocation", "Peak Compiler Invocation"):
            # Everything the fits need has been seen by now; the compiler-invocation
            # tables repeat benchmark ids and would otherwise be mistaken for runs.
            seen_full = False
            in_details = False
            continue
        if head == "BENCHMARK DETAILS":
            in_details, last_key = True, None
            continue

        m = re.match(r"^SPECmpi([ML])_(base|peak)2007$", head)
        if m and suite is None:
            suite = {"M": "mref", "L": "lref"}[m.group(1)]
            continue

        if seen_full and BENCHMARK_RE.match(head) and len(row) >= 6:
            ranks, run_time, status = row[1].strip(), row[2].strip(), row[5].strip()
            if status != "S":  # non-successful iteration: excluded, not repaired
                continue
            try:
                runs.append((head, int(float(ranks)), float(run_time)))
            except ValueError:
                continue
            continue

        if in_details or head.endswith(":"):
            key = head.rstrip(":")
            if not key and last_key and len(row) > 1:
                meta[last_key] = f"{meta[last_key]} {row[1].strip()}".strip()
                continue
            if len(row) > 1 and key:
                meta[key] = row[1].strip()
                last_key = key

    return {"valid": bool(valid), "suite": suite, "meta": meta, "runs": runs,
            "result_id": path.stem}


def _slug(text: str, width: int = 44) -> str:
    out = re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")
    return out[:width].rstrip("-")


def load_runs(manifest: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (series, benchmark, rank count, iteration).

    Columns: ``dataset, vm_type, workload, framework, datasize, nodes, runtime_s,
    throughput_per_s`` plus ``series_label``/``benchmark`` as readable aliases and
    ``result_id`` for provenance.

    Series labels are assigned deterministically: fingerprints are sorted, grouped by
    slugified system name, and numbered, so ``SGI-Altix-ICE-8200EX...#1`` names the same
    configuration on every run.
    """
    if manifest is None:
        manifest = _require_data()

    parsed, skipped = [], {"invalid": 0, "no_runs": 0, "no_suite": 0, "no_ranks": 0}
    for _, row in manifest.iterrows():
        res = parse_result(CSV_DIR / row["file"])
        if not res["valid"]:
            skipped["invalid"] += 1
            continue
        if not res["runs"]:
            skipped["no_runs"] += 1
            continue
        if res["suite"] is None:
            skipped["no_suite"] += 1
            continue
        if "Base Ranks Run" not in res["meta"]:
            skipped["no_ranks"] += 1
            continue
        parsed.append(res)

    # Fingerprint -> series label, assigned over the sorted fingerprints so the label is
    # stable across runs and independent of manifest order.
    prints = sorted({
        (p["suite"], tuple(p["meta"].get(f, "") for f in FINGERPRINT_FIELDS))
        for p in parsed
    })
    labels, counters = {}, {}
    for suite, fp in prints:
        system = dict(zip(FINGERPRINT_FIELDS, fp)).get("System Name", "unknown")
        slug = _slug(system)
        counters[slug] = counters.get(slug, 0) + 1
        labels[(suite, fp)] = f"{slug}#{counters[slug]}"

    rows, series_rows, rank_mismatches = [], [], 0
    for p in parsed:
        fp = tuple(p["meta"].get(f, "") for f in FINGERPRINT_FIELDS)
        label = labels[(p["suite"], fp)]
        ranks_declared = int(float(p["meta"]["Base Ranks Run"]))
        series_rows.append({
            "vm_type": label,
            "datasize": p["suite"],
            "result_id": p["result_id"],
            "ranks": ranks_declared,
            **{f: p["meta"].get(f, "") for f in FINGERPRINT_FIELDS},
            "total_compute_nodes": p["meta"].get("Total Compute Nodes", ""),
            "total_cores": p["meta"].get("Total Cores", ""),
        })
        for bench, ranks, run_time in p["runs"]:
            if ranks != ranks_declared:
                # Every timed row in a base run should be at `Base Ranks Run`. Counted and
                # reported rather than silently reconciled; the row's own value is kept,
                # since that is what the benchmark actually ran at.
                rank_mismatches += 1
            rows.append({
                "dataset": "spec_mpi2007",
                "vm_type": label,
                "workload": bench,
                "framework": FRAMEWORK,
                "datasize": p["suite"],
                "nodes": ranks,
                "runtime_s": run_time,
                "result_id": p["result_id"],
            })

    runs = pd.DataFrame(rows)
    if runs.empty:
        raise ValueError(f"no usable SPEC runs parsed from {CSV_DIR} (skipped {skipped})")
    if (runs["runtime_s"] <= 0).any():
        raise ValueError("SPEC run times must be positive")
    runs["throughput_per_s"] = 1.0 / runs["runtime_s"]
    runs["series_label"] = runs["vm_type"]
    runs["benchmark"] = runs["workload"]
    runs.attrs["skipped"] = skipped
    runs.attrs["rank_mismatches"] = rank_mismatches
    runs.attrs["series"] = pd.DataFrame(series_rows)
    return runs


PROFILE_KEYS = ["vm_type", "workload", "framework", "datasize"]


def profile_coverage(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate profile: rank coverage, iterations, eligibility."""
    rows = []
    for keys, g in runs.groupby(PROFILE_KEYS, sort=True):
        per_rank = g.groupby("nodes")["runtime_s"]
        counts = sorted(g["nodes"].unique())
        reps = per_rank.size()
        cv = (per_rank.std(ddof=1) / per_rank.mean()).dropna()
        rows.append(
            dict(
                zip(PROFILE_KEYS, keys),
                n_runs=len(g),
                n_results=int(g["result_id"].nunique()),
                n_node_counts=len(counts),
                min_nodes=min(counts),
                max_nodes=max(counts),
                rank_span=max(counts) / min(counts),
                node_counts=",".join(map(str, counts)),
                reps_min=int(reps.min()),
                reps_max=int(reps.max()),
                cv_runtime_median=float(cv.median()) if len(cv) else float("nan"),
                cv_runtime_max=float(cv.max()) if len(cv) else float("nan"),
                eligible=len(counts) >= MIN_NODE_COUNTS,
            )
        )
    return pd.DataFrame(rows)


def fit_profile(
    runs: pd.DataFrame,
    reference_rule: str = REFERENCE_RULE,
    aggregate: str = AGGREGATE_RULE,
) -> WorkloadFit:
    """Fit one SPEC profile: collapse the iterations at each rank count, then OLS."""
    keys = {k: runs[k].iloc[0] for k in PROFILE_KEYS}
    for k in PROFILE_KEYS:
        if runs[k].nunique() != 1:
            raise ValueError(f"fit_profile got mixed {k}: {sorted(runs[k].unique())}")
    grouped = runs.groupby("nodes")["throughput_per_s"]
    nodes = np.array(sorted(grouped.groups), dtype=int)
    tput = np.array([_aggregate(grouped.get_group(x), aggregate) for x in nodes])
    return fit_observations(nodes, tput, dataset="spec_mpi2007",
                            reference_rule=reference_rule, **keys)


def fit_all(
    runs: pd.DataFrame | None = None,
    series: str | None = None,
    reference_rule: str = REFERENCE_RULE,
    aggregate: str = AGGREGATE_RULE,
) -> list[WorkloadFit]:
    """Fit every eligible SPEC profile; ``series=None`` fits every series."""
    if runs is None:
        runs = load_runs()
    cov = profile_coverage(runs)
    eligible = cov[cov["eligible"]][PROFILE_KEYS]
    usable = runs.merge(eligible, on=PROFILE_KEYS)
    if series is not None:
        usable = usable[usable["vm_type"] == series]
        if usable.empty:
            raise ValueError(
                f"no eligible SPEC profiles for series={series!r}; see "
                f"results/spec_series.csv for the labels"
            )
    return [
        fit_profile(g, reference_rule, aggregate)
        for _, g in usable.groupby(PROFILE_KEYS, sort=True)
    ]


def admissible_fits(fits: list[WorkloadFit]) -> list[WorkloadFit]:
    """The subset usable as users: ``0 < beta_i < 1``."""
    return [f for f in fits if f.admissible]


def bootstrap_beta(
    profile_runs: pd.DataFrame,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    aggregate: str = AGGREGATE_RULE,
) -> dict[str, float]:
    """:func:`src.replicates.bootstrap_beta` over one profile's timed iterations."""
    grouped = profile_runs.groupby("nodes")["throughput_per_s"]
    nodes = sorted(grouped.groups)
    samples = [grouped.get_group(x).to_numpy(dtype=float) for x in nodes]
    return _bootstrap_beta(nodes, samples, n_boot=n_boot, seed=seed, rule=aggregate)


# -- which series to carry forward ---------------------------------------------


def series_table(runs: pd.DataFrame, diag: pd.DataFrame) -> pd.DataFrame:
    """One row per series: coverage and how many of its profiles are admissible.

    This is Phase 7b's analogue of Phase 1's "which instance type?" table. The choice
    matters the same way: a series is a candidate workload set, and `n` is capped by how
    many of its benchmarks have an admissible exponent.
    """
    rows = []
    for label, g in diag.groupby("vm_type", sort=True):
        ranks = sorted({int(v) for s in g["node_counts"] for v in s.split(",")})
        ok = g[g["admissible"]]
        rows.append({
            "vm_type": label,
            "datasize": g["datasize"].iloc[0],
            "n_profiles": len(g),
            "n_admissible": int(g["admissible"].sum()),
            "n_rank_counts": len(ranks),
            "min_ranks": min(ranks),
            "max_ranks": max(ranks),
            "rank_span": max(ranks) / min(ranks),
            "beta_median": float(ok["beta"].median()) if len(ok) else float("nan"),
            "beta_max": float(ok["beta"].max()) if len(ok) else float("nan"),
            "r2_median": float(ok["r2"].median()) if len(ok) else float("nan"),
            "rank_counts": ",".join(map(str, ranks)),
        })
    out = pd.DataFrame(rows)
    # The Phase 1 criterion, in order: enough admissible users first, then the widest
    # measured range (which is what the extrapolation-free row of the headline needs).
    return out.sort_values(["n_admissible", "rank_span", "n_rank_counts"],
                           ascending=False, ignore_index=True)


def recommended_series(series: pd.DataFrame, min_users: int = 2) -> pd.Series | None:
    """The series Phase 7b should carry forward, by the Phase 1 criterion."""
    ok = series[series["n_admissible"] >= min_users]
    return None if ok.empty else ok.iloc[0]


# -- artifacts -----------------------------------------------------------------


def diagnostics_table(
    fits: list[WorkloadFit],
    runs: pd.DataFrame,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    aggregate: str = AGGREGATE_RULE,
) -> pd.DataFrame:
    """Phase 2's diagnostics plus the iteration-based columns."""
    from src.scout_data import diagnostics_table as scout_diagnostics

    diag = scout_diagnostics(fits)
    cov = profile_coverage(runs).set_index(PROFILE_KEYS)
    grouped = {k: g for k, g in runs.groupby(PROFILE_KEYS, sort=True)}
    extra = []
    for _, row in diag.iterrows():
        key = tuple(row[k] for k in PROFILE_KEYS)
        c = cov.loc[key]
        extra.append({
            "n_runs": int(c["n_runs"]),
            "n_results": int(c["n_results"]),
            "rank_span": float(c["rank_span"]),
            "reps_min": int(c["reps_min"]),
            "reps_max": int(c["reps_max"]),
            "cv_runtime_median": float(c["cv_runtime_median"]),
            "cv_runtime_max": float(c["cv_runtime_max"]),
            "aggregate_rule": aggregate,
            **bootstrap_beta(grouped[key], n_boot=n_boot, seed=seed, aggregate=aggregate),
        })
    out = pd.concat([diag.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    out["beta_stderr_ratio"] = out["beta_stderr_boot"] / out["beta_stderr"]
    return out


def observed_vs_fitted_table(fits: list[WorkloadFit]) -> pd.DataFrame:
    from src.scout_data import observed_vs_fitted_table as scout_obs

    out = scout_obs(fits)
    out.insert(0, "dataset", "spec_mpi2007")
    return out


def report(runs: pd.DataFrame, diag: pd.DataFrame, cov: pd.DataFrame,
           series: pd.DataFrame, log: Callable[[str], None] = print) -> None:
    log(f"Phase 7b -- SPEC MPI2007: power-law fits for {len(diag)} eligible profiles "
        f"across {diag['vm_type'].nunique()} series")
    log(f"Source: {BASE_URL} (see data/spec_mpi2007/manifest.csv for every result id)")
    log(f"Reference count rule: r_i = {REFERENCE_RULE}(X_i); iterations collapsed by "
        f"{diag['aggregate_rule'].iloc[0] if len(diag) else '-'}")
    log("")

    log("== Inventory ==")
    log(f"  results cached             {runs['result_id'].nunique():5d}")
    log(f"  skipped while parsing      {runs.attrs.get('skipped', {})}")
    log(f"  timed iterations           {len(runs):5d}")
    log(f"  rows off `Base Ranks Run`  {runs.attrs.get('rank_mismatches', 0):5d}")
    log(f"  benchmarks                 {runs['workload'].nunique():5d}")
    log(f"  series (hardware+stack)    {runs['vm_type'].nunique():5d}")
    log(f"  candidate profiles         {len(cov):5d}")
    log(f"  eligible (>= {MIN_NODE_COUNTS} counts)    {int(cov['eligible'].sum()):5d}")
    log(f"  rank counts observed       {min(cov['min_nodes'])} .. {max(cov['max_nodes'])}")
    log(f"  iterations per rank count  {int(cov['reps_min'].min())}-"
        f"{int(cov['reps_max'].max())}")
    log(f"  run-time CV across them    median {cov['cv_runtime_median'].median():.5f}  "
        f"max {cov['cv_runtime_max'].max():.5f}")
    log("")

    log("== Series, by number of admissible users then rank span ==")
    cols = ["vm_type", "datasize", "n_profiles", "n_admissible", "n_rank_counts",
            "min_ranks", "max_ranks", "beta_median", "beta_max", "r2_median"]
    with pd.option_context("display.width", 220, "display.max_rows", 40,
                           "display.max_colwidth", 46,
                           "display.float_format", lambda v: f"{v:.4g}"):
        log(series[cols].head(25).to_string(index=False))
    if len(series) > 25:
        log(f"  ... {len(series) - 25} further series in results/spec_series_summary.csv")
    log("")

    pick = recommended_series(series)
    if pick is not None:
        log("== Recommended series for Phase 7b's experiments ==")
        log(f"  {pick['vm_type']}  ({pick['datasize']})")
        log(f"  {pick['n_admissible']} admissible users of {pick['n_profiles']} "
            f"benchmarks, ranks {pick['min_ranks']}-{pick['max_ranks']} "
            f"({pick['n_rank_counts']} counts, span {pick['rank_span']:.0f}x)")
        log(f"  beta median {pick['beta_median']:.4f}, max {pick['beta_max']:.4f}, "
            f"R^2 median {pick['r2_median']:.4f}")
        log("  Criterion, as in Phase 1: admissible users first, then the widest measured")
        log("  range -- the second is what the extrapolation-free loss is measured over.")
        log("")

    log("== Admissibility: is beta_i in (0, 1)? ==")
    log(f"  admissible   {int(diag['admissible'].sum()):4d} / {len(diag)}")
    bad = diag[~diag["beta_in_unit_interval"]]
    log(f"  excluded     {len(bad):4d}  (beta outside (0,1))")
    if not bad.empty:
        over = bad[bad["beta"] >= 1.0]
        log(f"    of which beta >= 1 (superlinear): {len(over)}")
        log("    Real, not noise: fewer ranks means more memory and cache per rank, so")
        log("    some applications beat linear scaling. Excluded because v would not be")
        log("    concave -- the same rule Phase 2 applied to lr/spark/huge.")
        worst = bad.nlargest(5, "beta")[["vm_type", "workload", "beta", "r2"]]
        log("    steepest excluded:")
        with pd.option_context("display.max_colwidth", 46,
                               "display.float_format", lambda v: f"{v:.4g}"):
            log(worst.to_string(index=False))
    log("")

    log("== Where beta sits, against Scout ==")
    ok = diag[diag["admissible"]]
    if not ok.empty:
        qs = ok["beta"].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        log("  beta deciles (admissible): " +
            "  ".join(f"p{int(q*100)}={v:.3f}" for q, v in qs.items()))
        log(f"  fraction with beta > 0.90:  {float((ok['beta'] > 0.90).mean()):.3f}")
        log(f"  fraction with beta > 0.95:  {float((ok['beta'] > 0.95).mean()):.3f}")
        log("  For comparison, Scout r4.large: 11 admissible fits, beta median 0.741,")
        log("  max 0.856 (results/fit_diagnostics.csv). Phase 6 attributed 2.79 of the")
        log("  7.22 remaining points to beta being bounded away from 1 -- this is the")
        log("  dataset that tests what happens when it is not.")
        log(f"  R^2            median {ok['r2'].median():.4f}   min {ok['r2'].min():.4f}")
        log(f"  RMSE (log)     median {ok['rmse_log'].median():.4f}   "
            f"max {ok['rmse_log'].max():.4f}")
    log("")

    log("== What the iterations say about beta ==")
    if not ok.empty:
        log(f"  OLS stderr       median {ok['beta_stderr'].median():.4f}")
        log(f"  bootstrap stderr median {ok['beta_stderr_boot'].median():.4f}  "
            f"({int(ok['n_boot'].max())} resamples of the iterations)")
        log(f"  ratio boot/OLS   median {ok['beta_stderr_ratio'].median():.3f}")
        log("  See src/replicates.py: below 1 means Phase 2's fit error was mostly the")
        log("  power law being approximate, not the measurement being noisy.")
    log("")

    log("== Departures from monotonicity/concavity in the RAW data ==")
    log(f"  raw monotonically increasing: "
        f"{int(diag['raw_monotone_increasing'].sum())} / {len(diag)} profiles")
    log(f"  raw concave:                  "
        f"{int(diag['raw_concave'].sum())} / {len(diag)} profiles")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true",
                    help="cache the result CSVs and exit (slow: honours the crawl delay)")
    ap.add_argument("--suite", default=DEFAULT_SUITE,
                    choices=[*SUITES, "both"],
                    help=f"which suite to fetch/report (default: {DEFAULT_SUITE})")
    ap.add_argument("--sleep", type=float, default=CRAWL_DELAY_S,
                    help=f"seconds between requests (default: {CRAWL_DELAY_S}, SPEC's "
                         f"published crawl delay -- lower it only for a smoke test)")
    ap.add_argument("--limit", type=int, default=None,
                    help="with --fetch: cache only the first N results of each suite")
    ap.add_argument("--refresh-index", action="store_true",
                    help="with --fetch: re-download the index pages")
    ap.add_argument("--series", default=None, help="fit one series only (default: all)")
    ap.add_argument("--reference-rule", default=REFERENCE_RULE, choices=REFERENCE_CHOICES)
    ap.add_argument("--aggregate", default=AGGREGATE_RULE, choices=AGGREGATE_CHOICES)
    ap.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--no-write", action="store_true", help="print report only")
    args = ap.parse_args()

    suites = list(SUITES) if args.suite == "both" else [args.suite]

    if args.fetch:
        fetch(suites, sleep=args.sleep, limit=args.limit,
              refresh_index=args.refresh_index)
        return

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    manifest = _require_data()
    manifest = manifest[manifest["suite"].isin(suites)]
    if manifest.empty:
        raise SystemExit(
            f"the manifest holds no {args.suite} results; "
            f"run `python -m src.spec_data --fetch --suite {args.suite}`"
        )
    runs = load_runs(manifest)
    cov = profile_coverage(runs)
    fits = fit_all(runs, series=args.series, reference_rule=args.reference_rule,
                   aggregate=args.aggregate)
    diag = diagnostics_table(fits, runs, n_boot=args.n_boot, seed=args.seed,
                             aggregate=args.aggregate)
    series = series_table(runs, diag)
    report(runs, diag, cov, series, log=log)

    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        runs.drop(columns=["series_label", "benchmark"]).to_csv(
            RESULTS / "spec_runs.csv.gz", index=False)
        cov.to_csv(RESULTS / "spec_profiles.csv", index=False)
        runs.attrs["series"].to_csv(RESULTS / "spec_series.csv", index=False)
        series.to_csv(RESULTS / "spec_series_summary.csv", index=False)
        diag.to_csv(RESULTS / "spec_fit_diagnostics.csv", index=False)
        obs = observed_vs_fitted_table(fits)
        obs.to_csv(RESULTS / "spec_fit_observed_vs_fitted.csv.gz", index=False)
        (RESULTS / "spec_log.txt").write_text("\n".join(lines) + "\n")
        print()
        print(f"Wrote results/spec_runs.csv.gz ({len(runs)} rows)")
        print(f"Wrote results/spec_profiles.csv ({len(cov)} rows)")
        print(f"Wrote results/spec_series.csv ({len(runs.attrs['series'])} rows)")
        print(f"Wrote results/spec_series_summary.csv ({len(series)} rows)")
        print(f"Wrote results/spec_fit_diagnostics.csv ({len(diag)} rows)")
        print(f"Wrote results/spec_fit_observed_vs_fitted.csv.gz ({len(obs)} rows)")
        print("Wrote results/spec_log.txt")


if __name__ == "__main__":
    main()
