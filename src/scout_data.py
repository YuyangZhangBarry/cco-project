"""Phase 2: turn Scout runs into power-law throughput fits.

Builds on :mod:`src.inventory` (which parses ``report.json`` and applies the Phase 1
usability filter) rather than re-reading the dataset. For each eligible workload profile
this module

  1. collects the usable node counts ``X_i`` and the throughputs
     ``T_i(x) = input_size / elapsed_time`` measured at each ``x in X_i``
     (Scout has one run per configuration, so there is nothing to average);
  2. fits ``log T_i(x) = c_i + beta_i * log x`` by ordinary least squares -- the
     proposal's "increasing concave power law by least squares on the log scale";
  3. picks a reference count ``r_i in X_i`` (default: the smallest observed count) and
     defines the normalized shape ``f_i(x) = (x / r_i) ** beta_i``, so ``f_i(r_i) = 1``
     by construction regardless of ``c_i``;
  4. records the diagnostics the proposal promises: fit error, whether ``beta_i`` lands
     in ``(0, 1)``, and departures from monotonicity/concavity in the **raw** data.

A profile is **admissible** as a user iff its fitted ``beta_i`` lies strictly in
``(0, 1)``: ``v_i(x) = a_i (x/r_i)**beta_i`` is increasing and concave only then, and
every downstream derivation (KKT in Phase 3, the uniqueness proof in Phase 4) assumes it.
Profiles that fail are flagged and excluded here, not silently repaired.

Usage:
    python -m src.scout_data              # print report, write results/fit_*.csv
    python -m src.scout_data --no-write   # print report only
    python -m src.scout_data --vm-type m4.large
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.inventory import MIN_NODE_COUNTS, PROFILE_KEYS, load_runs, profile_coverage

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: Default instance type -- Phase 1's recommendation: 12 eligible profiles over the
#: widest node-count range (10 counts spanning 4-48 nodes).
DEFAULT_VM_TYPE = "r4.large"

#: How the reference count ``r_i`` is chosen out of ``X_i``.
#:
#: ``"min"`` (default) takes the smallest observed node count. Rationale: it is the one
#: count essentially every profile shares, it makes ``f_i`` an interpolation-weighted
#: speedup curve relative to the smallest measured cluster, and the normalization
#: ``f_i(r_i) = 1`` then reads as "``a_i`` is the value of running user ``i`` at the
#: smallest cluster Scout measured". The choice is a pure reparameterization: changing
#: ``r_i`` rescales ``a_i`` by ``(r_new/r_old)**beta_i`` and leaves ``beta_i``, hence the
#: shape of the allocation problem, untouched -- see ``REFERENCE_CHOICES``.
REFERENCE_RULE = "min"
REFERENCE_CHOICES = ("min", "max", "median")

#: Significance level for the "is beta_i distinguishable from flat scaling?" flag.
#: Diagnostic only -- admissibility is decided by ``0 < beta_i < 1`` alone, per plan.md
#: step 10.
BETA_SIGNIF_ALPHA = 0.05


@dataclass(frozen=True)
class WorkloadFit:
    """One fitted workload profile: the Phase 2 output consumed by Phases 3-5."""

    vm_type: str
    workload: str
    framework: str
    datasize: str

    #: Observed usable node counts, ascending, and the throughput measured at each.
    nodes: np.ndarray
    throughput_bps: np.ndarray

    #: log T = c + beta * log x
    beta: float
    c: float
    beta_stderr: float
    beta_pvalue: float

    #: Fit error on the log scale (the scale the least-squares problem is posed on).
    r2: float
    rmse_log: float
    max_abs_resid_log: float

    #: Reference count and the rule that chose it.
    r_ref: float
    reference_rule: str

    #: Raw-data shape, reported rather than smoothed away.
    n_incr_pairs: int
    n_incr_violations: int
    n_conc_triples: int
    n_conc_violations: int

    #: Which measured dataset the fit came from. Defaults to ``"scout"`` so every
    #: Phase 1-6 call site is unchanged; Phase 7's loaders set it to ``"c3o"`` or
    #: ``"spec_mpi2007"``. Downstream phases never branch on it -- it exists so an
    #: artifact row can say where its ``beta_i`` was measured.
    dataset: str = "scout"

    label: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "label", f"{self.workload}/{self.framework}/{self.datasize}"
        )

    # -- admissibility ---------------------------------------------------------

    @property
    def beta_in_unit_interval(self) -> bool:
        """``v_i`` is increasing and strictly concave iff ``0 < beta_i < 1``."""
        return 0.0 < self.beta < 1.0

    @property
    def admissible(self) -> bool:
        return self.beta_in_unit_interval

    @property
    def beta_significant(self) -> bool:
        """Is ``beta_i`` distinguishable from 0 (no scaling at all)? Diagnostic only."""
        return bool(self.beta_pvalue < BETA_SIGNIF_ALPHA)

    # -- fitted curves ---------------------------------------------------------

    def throughput_fit(self, x: np.ndarray | float) -> np.ndarray | float:
        """Fitted absolute throughput ``exp(c) * x**beta`` (bytes/s)."""
        return np.exp(self.c + self.beta * np.log(x))

    def f(self, x: np.ndarray | float) -> np.ndarray | float:
        """Normalized shape ``f_i(x) = (x/r_i)**beta_i``; ``f_i(0) = 0``, ``f_i(r_i) = 1``.

        Mirrors :meth:`src.valuations.Valuation.f`; kept here so a fit can be plotted
        against its own data without constructing a valuation.
        """
        x = np.asarray(x, dtype=float)
        safe = np.where(x > 0.0, x, 1.0)  # keep log finite; the 0 branch is discarded
        out = np.where(x > 0.0, np.exp(self.beta * (np.log(safe) - np.log(self.r_ref))), 0.0)
        return out if out.ndim else float(out)

    @property
    def observed_range(self) -> tuple[float, float]:
        """``[min X_i, max X_i]`` -- outside this, ``f_i`` extrapolates (Phase 5)."""
        return float(self.nodes.min()), float(self.nodes.max())


def _ols_loglog(nodes: np.ndarray, throughput: np.ndarray) -> dict[str, float]:
    """OLS of ``log T`` on ``log x`` with the standard error of the slope."""
    x = np.log(nodes.astype(float))
    y = np.log(throughput.astype(float))
    n = x.size
    design = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    c, beta = float(coef[0]), float(coef[1])

    resid = y - (c + beta * x)
    rss = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    dof = n - 2

    # Slope standard error: sigma^2 / sum (log x - mean log x)^2.
    sxx = float(((x - x.mean()) ** 2).sum())
    if dof > 0 and sxx > 0 and rss > 0:
        sigma2 = rss / dof
        se = float(np.sqrt(sigma2 / sxx))
        pvalue = float(2.0 * stats.t.sf(abs(beta) / se, dof))
    else:
        # Exact fit (rss == 0) or no spare degrees of freedom: the slope carries no
        # usable uncertainty estimate. Report it as such instead of inventing one.
        se = 0.0 if rss == 0.0 and dof > 0 else float("nan")
        pvalue = 0.0 if se == 0.0 else float("nan")

    return {
        "beta": beta,
        "c": c,
        "beta_stderr": se,
        "beta_pvalue": pvalue,
        # R^2 is undefined when log T is constant; report nan rather than 0 or 1.
        "r2": float(1.0 - rss / tss) if tss > 0 else float("nan"),
        "rmse_log": float(np.sqrt(rss / n)),
        "max_abs_resid_log": float(np.abs(resid).max()),
    }


def _raw_shape(nodes: np.ndarray, throughput: np.ndarray) -> dict[str, int]:
    """Count monotonicity and concavity violations in the raw ``(x, T)`` points.

    Concavity on an unequally spaced grid is judged by divided differences: the secant
    slopes ``(T[k+1]-T[k]) / (x[k+1]-x[k])`` must be non-increasing. A positive change in
    consecutive slopes is a departure from concavity.
    """
    dt = np.diff(throughput)
    dx = np.diff(nodes.astype(float))
    slopes = dt / dx
    dslope = np.diff(slopes)
    return {
        "n_incr_pairs": int(dt.size),
        "n_incr_violations": int((dt <= 0).sum()),
        "n_conc_triples": int(dslope.size),
        "n_conc_violations": int((dslope > 0).sum()),
    }


def _reference_count(nodes: np.ndarray, rule: str) -> float:
    if rule == "min":
        return float(nodes.min())
    if rule == "max":
        return float(nodes.max())
    if rule == "median":
        # Snap to an actually observed count: the proposal requires r_i in X_i.
        return float(nodes[int(np.searchsorted(nodes, np.median(nodes)))])
    raise ValueError(f"unknown reference rule {rule!r}; choose from {REFERENCE_CHOICES}")


def fit_observations(
    nodes: np.ndarray | Sequence[float],
    throughput: np.ndarray | Sequence[float],
    *,
    vm_type: str,
    workload: str,
    framework: str,
    datasize: str,
    dataset: str = "scout",
    reference_rule: str = REFERENCE_RULE,
) -> WorkloadFit:
    """Fit one profile from its ``(x, T(x))`` points, whatever dataset they came from.

    This is the single OLS path in the repo. Phase 7's loaders
    (:mod:`src.c3o_data`, :mod:`src.spec_data`) call it directly so that a ``beta_i``
    measured on C3O or SPEC MPI2007 is computed by exactly the same code as a ``beta_i``
    measured on Scout -- otherwise a cross-dataset comparison would also be comparing two
    fitting implementations. The four identity fields keep their Scout names across
    datasets; each loader's docstring states what it maps onto them.

    One observation per ``x``: aggregating replicates is each loader's decision (Scout has
    none, C3O has five runs per configuration, SPEC MPI2007 three iterations), so it
    happens before this call and is recorded there.
    """
    ident = {"vm_type": vm_type, "workload": workload, "framework": framework,
             "datasize": datasize}
    nodes = np.asarray(nodes)
    tput = np.asarray(throughput, dtype=float)
    if nodes.shape != tput.shape or nodes.ndim != 1:
        raise ValueError(f"{ident}: need matching 1-D x and T, got "
                         f"{nodes.shape} and {tput.shape}")
    order = np.argsort(nodes)
    nodes, tput = nodes[order], tput[order]
    if np.any(np.diff(nodes) == 0):
        raise ValueError(f"{ident}: duplicate node counts {nodes.tolist()}")
    if nodes.size < MIN_NODE_COUNTS:
        raise ValueError(f"{ident}: only {nodes.size} node counts, need {MIN_NODE_COUNTS}")
    if np.any(nodes <= 0):
        raise ValueError(f"{ident}: non-positive node counts {nodes.tolist()}")
    if not np.all(np.isfinite(tput)) or np.any(tput <= 0):
        raise ValueError(f"{ident}: non-positive or non-finite throughput {tput}")

    return WorkloadFit(
        **ident,
        dataset=dataset,
        nodes=nodes,
        throughput_bps=tput,
        r_ref=_reference_count(nodes, reference_rule),
        reference_rule=reference_rule,
        **_ols_loglog(nodes, tput),
        **_raw_shape(nodes, tput),
    )


def fit_profile(
    runs: pd.DataFrame, reference_rule: str = REFERENCE_RULE
) -> WorkloadFit:
    """Fit one workload profile from its usable runs (one row per node count)."""
    keys = {k: runs[k].iloc[0] for k in ["vm_type", *PROFILE_KEYS]}
    for k, v in keys.items():
        if runs[k].nunique() != 1:
            raise ValueError(f"fit_profile got mixed {k}: {sorted(runs[k].unique())}")

    obs = runs.sort_values("nodes")
    if obs["nodes"].duplicated().any():
        # Phase 1 established Scout has exactly one run per configuration; if that ever
        # changes, averaging has to be a deliberate decision, not a silent groupby.
        raise ValueError(f"{keys}: duplicate node counts {obs['nodes'].tolist()}")

    return fit_observations(
        obs["nodes"].to_numpy(),
        obs["throughput_bps"].to_numpy(dtype=float),
        **keys,
        reference_rule=reference_rule,
    )


def fit_all(
    runs: pd.DataFrame | None = None,
    vm_type: str | None = None,
    reference_rule: str = REFERENCE_RULE,
) -> list[WorkloadFit]:
    """Fit every eligible workload profile, optionally restricted to one instance type.

    ``vm_type=None`` fits all nine instance types, which is what the Phase 5 sensitivity
    sweep over workload sets needs.
    """
    if runs is None:
        runs = load_runs()
    eligible = profile_coverage(runs)
    eligible = eligible[eligible["eligible"]][["vm_type", *PROFILE_KEYS]]
    usable = runs[runs["usable"]].merge(eligible, on=["vm_type", *PROFILE_KEYS])
    if vm_type is not None:
        usable = usable[usable["vm_type"] == vm_type]
        if usable.empty:
            raise ValueError(
                f"no eligible profiles for vm_type={vm_type!r}; "
                f"known types: {sorted(runs['vm_type'].unique())}"
            )
    return [
        fit_profile(g, reference_rule)
        for _, g in usable.groupby(["vm_type", *PROFILE_KEYS], sort=True)
    ]


def admissible_fits(fits: list[WorkloadFit]) -> list[WorkloadFit]:
    """The subset usable as users: ``0 < beta_i < 1``."""
    return [f for f in fits if f.admissible]


def diagnostics_table(fits: list[WorkloadFit]) -> pd.DataFrame:
    """One row per fitted profile -- the contents of ``results/fit_diagnostics.csv``."""
    rows = []
    for f in fits:
        lo, hi = f.observed_range
        rows.append(
            {
                "dataset": f.dataset,
                "vm_type": f.vm_type,
                "workload": f.workload,
                "framework": f.framework,
                "datasize": f.datasize,
                "label": f.label,
                "n_obs": int(f.nodes.size),
                "min_nodes": lo,
                "max_nodes": hi,
                "node_counts": ",".join(map(str, f.nodes.tolist())),
                "beta": f.beta,
                "beta_stderr": f.beta_stderr,
                "beta_pvalue": f.beta_pvalue,
                "c": f.c,
                "r_ref": f.r_ref,
                "reference_rule": f.reference_rule,
                "r2": f.r2,
                "rmse_log": f.rmse_log,
                "max_abs_resid_log": f.max_abs_resid_log,
                "throughput_at_r_ref_bps": float(f.throughput_fit(f.r_ref)),
                "beta_in_unit_interval": f.beta_in_unit_interval,
                "beta_significant": f.beta_significant,
                "admissible": f.admissible,
                "n_incr_pairs": f.n_incr_pairs,
                "n_incr_violations": f.n_incr_violations,
                "raw_monotone_increasing": f.n_incr_violations == 0,
                "n_conc_triples": f.n_conc_triples,
                "n_conc_violations": f.n_conc_violations,
                "raw_concave": f.n_conc_violations == 0,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["vm_type", "workload", "framework", "datasize"], ignore_index=True
    )


def observed_vs_fitted_table(fits: list[WorkloadFit]) -> pd.DataFrame:
    """Per-observation table: measured throughput, fitted throughput, log residual.

    ``f_observed`` is the measured throughput normalized at the reference count,
    ``T_i(x)/T_i(r_i)``; ``f_fitted`` is ``f_i(x) = (x/r_i)**beta_i``. Comparing those two
    columns is the like-for-like check of the normalized shape the valuations use, and
    they agree exactly at ``x = r_i`` by construction.
    """
    rows = []
    for f in fits:
        t_at_ref = float(f.throughput_bps[f.nodes == f.r_ref][0])
        fitted = np.asarray(f.throughput_fit(f.nodes.astype(float)), dtype=float)
        for x, t_obs, t_fit in zip(f.nodes, f.throughput_bps, fitted):
            rows.append(
                {
                    "vm_type": f.vm_type,
                    "label": f.label,
                    "nodes": int(x),
                    "throughput_obs_bps": float(t_obs),
                    "throughput_fit_bps": float(t_fit),
                    "resid_log": float(np.log(t_obs) - np.log(t_fit)),
                    "rel_error": float(t_fit / t_obs - 1.0),
                    "f_observed": float(t_obs / t_at_ref),
                    "f_fitted": float(f.f(float(x))),
                    "admissible": f.admissible,
                }
            )
    return pd.DataFrame(rows)


def report(fits: list[WorkloadFit], diag: pd.DataFrame) -> None:
    vms = sorted({f.vm_type for f in fits})
    print(f"Phase 2 -- power-law fits for {len(fits)} eligible workload profiles "
          f"across {len(vms)} instance type(s): {', '.join(vms)}")
    print(f"Reference count rule: r_i = {REFERENCE_RULE}(X_i)")
    print()

    print("== Fits ==")
    cols = ["vm_type", "label", "n_obs", "beta", "beta_stderr", "beta_pvalue", "r2",
            "rmse_log", "max_abs_resid_log", "r_ref", "admissible"]
    show = diag[cols].copy()
    with pd.option_context("display.width", 200, "display.float_format",
                           lambda v: f"{v:.4g}"):
        print(show.to_string(index=False))
    print()

    print("== Admissibility: is beta_i in (0, 1)? ==")
    bad = diag[~diag["beta_in_unit_interval"]]
    print(f"  admissible   {int(diag['admissible'].sum()):3d} / {len(diag)}")
    print(f"  excluded     {len(bad):3d}  (beta outside (0,1): v_i would not be both "
          f"increasing and concave)")
    if not bad.empty:
        print(bad[["vm_type", "label", "beta", "beta_pvalue", "r2"]].to_string(index=False))
    print()

    print("== Fit quality among admissible profiles ==")
    ok = diag[diag["admissible"]]
    if not ok.empty:
        print(f"  R^2            min {ok['r2'].min():.4f}   median "
              f"{ok['r2'].median():.4f}   max {ok['r2'].max():.4f}")
        print(f"  RMSE (log)     min {ok['rmse_log'].min():.4f}   median "
              f"{ok['rmse_log'].median():.4f}   max {ok['rmse_log'].max():.4f}")
        print(f"  max |resid|    worst {ok['max_abs_resid_log'].max():.4f} log units "
              f"(= factor {np.exp(ok['max_abs_resid_log'].max()):.2f})")
        weak = ok[~ok["beta_significant"]]
        print(f"  beta not distinguishable from 0 at alpha={BETA_SIGNIF_ALPHA}: "
              f"{len(weak)} profile(s)")
        if not weak.empty:
            print("    These pass the (0,1) rule but their measured throughput barely")
            print("    responds to node count; carry them as a Phase 5 sensitivity axis.")
            print(weak[["vm_type", "label", "beta", "beta_stderr", "beta_pvalue", "r2"]]
                  .to_string(index=False))
    print()

    print("== Departures from monotonicity/concavity in the RAW data ==")
    print("  (reported per profile, not smoothed away; the power-law fit imposes both)")
    raw = diag[["vm_type", "label", "n_incr_violations", "n_incr_pairs",
                "n_conc_violations", "n_conc_triples", "admissible"]]
    print(f"  raw data monotonically increasing: "
          f"{int(diag['raw_monotone_increasing'].sum())} / {len(diag)} profiles")
    print(f"  raw data concave (non-increasing secant slopes): "
          f"{int(diag['raw_concave'].sum())} / {len(diag)} profiles")
    print(raw.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vm-type", default=None,
                    help="restrict to one EC2 instance type (default: all)")
    ap.add_argument("--reference-rule", default=REFERENCE_RULE, choices=REFERENCE_CHOICES,
                    help=f"how to pick r_i out of X_i (default: {REFERENCE_RULE})")
    ap.add_argument("--no-write", action="store_true", help="print report only")
    args = ap.parse_args()

    fits = fit_all(vm_type=args.vm_type, reference_rule=args.reference_rule)
    diag = diagnostics_table(fits)
    report(fits, diag)

    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        diag.to_csv(RESULTS / "fit_diagnostics.csv", index=False)
        obs = observed_vs_fitted_table(fits)
        obs.to_csv(RESULTS / "fit_observed_vs_fitted.csv", index=False)
        print()
        print(f"Wrote results/fit_diagnostics.csv ({len(diag)} rows)")
        print(f"Wrote results/fit_observed_vs_fitted.csv ({len(obs)} rows)")


if __name__ == "__main__":
    main()
