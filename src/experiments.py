"""Phase 5, steps 19-22: the experiments that answer the research question.

An **instance** (step 19) is three things:

* a **workload set** -- a list of Phase 2 fits, each contributing ``(beta_i, r_i)`` and an
  observed node-count range ``[min X_i, max X_i]``;
* a **capacity** ``C > 0``, in continuous VM-equivalent units;
* a **weight vector** ``a`` on the simplex, ``a_i > 0`` and ``sum_i a_i = 1``. The
  normalization is harmless by the scale invariance that :mod:`src.verify` checks per
  instance, and ``a_i`` is the experimenter-assigned value of user ``i``'s throughput at
  its reference cluster size ``r_i`` -- it is *not* fitted from the data.

Evaluating an instance means solving (P) (:mod:`src.central`), solving the bidding game
(:mod:`src.nash`), forming ``L = 1 - W(x_NE) / W(x_OPT)``, and recording **coverage**:
the fraction of users whose share lands inside their own observed node-count range. A
share outside that range is the model extrapolating a power law past the data it was
fitted on, so coverage is carried on every row and is the subject of its own sweep.

**Choosing ``C`` in relation to the observed node counts** (step 19). Scout measured these
workloads at node counts in ``X_i``, so the only capacities with any measurement behind
them are those that put users near those counts. Every capacity in this module is
therefore written as ``C = n * q`` with ``q`` a *per-user node count*: at ``C = n q`` the
equal split gives every user exactly ``q`` nodes. The baseline is ``q = median_i r_i``,
which on ``r4.large`` is 4 nodes and ``C = 44`` -- the capacity Phases 3 and 4 reported
on, so their numbers carry over unchanged.

**What the sweeps are, and what they are not.** Steps 21-22 search over weight vectors,
workload subsets, ``n``, and ``C``. The number reported is the **largest loss found among
the tested instances**. It is a search over a finite tested set, not a proof of a worst
case; the only proved bound here is the 25% of Johari & Tsitsiklis (2004), which every
instance is checked against in :mod:`src.verify`.

Usage:
    python -m src.experiments --all          # every sweep, every CSV, the run log
    python -m src.experiments --all --quick  # same shape, coarse grids (for smoke tests)
    python -m src.experiments --sweep simplex_n2 --sweep dirichlet
    python -m src.experiments --list
"""

from __future__ import annotations

import argparse
import itertools
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.central import solve_central
from src.nash import solve_nash
from src.c3o_data import DEFAULT_MACHINE_TYPE as C3O_MACHINE_TYPE
from src.c3o_data import fit_all as c3o_fit_all
from src.scout_data import DEFAULT_VM_TYPE, WorkloadFit, fit_all
from src.spec_data import fit_all as spec_fit_all
from src.valuations import Valuation, efficiency_loss, from_fits
from src.verify import LOSS_HI, SCALE_FACTORS, Verification, verify_instance

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: Base seed. Every sweep derives its own generator from this plus ``crc32`` of its name,
#: so sweeps can be run individually, in any order, and in separate processes and still
#: reproduce.
SEED = 20261206

#: The Johari-Tsitsiklis reference line that every summary table is read against.
BENCHMARK = LOSS_HI

#: Phase 7: the measured datasets these sweeps can run on. Each entry is
#: ``(fit_all, default hardware label, artifact prefix)``, keyed by the ``dataset`` field
#: :class:`~src.scout_data.WorkloadFit` carries. Everything below this line is
#: dataset-agnostic already -- the sweeps consume ``WorkloadFit``s and nothing else -- so
#: the registry is the whole of the generalization.
#:
#: Scout's prefix is empty on purpose: the committed Phase 5 artifacts keep their names and
#: their contents, and ``tests/test_experiments.py`` asserts the defaults are unchanged.
DATASETS: dict[str, tuple[Callable[..., list[WorkloadFit]], str | None, str]] = {
    "scout": (fit_all, DEFAULT_VM_TYPE, ""),
    "c3o": (c3o_fit_all, C3O_MACHINE_TYPE, "c3o_"),
    "spec_mpi2007": (spec_fit_all, None, "spec_"),
}

#: Scout is the proposal's dataset and the one every headline number comes from.
DEFAULT_DATASET = "scout"

#: Cap on the number of users a sweep runs on, so a cross-dataset comparison is not also a
#: comparison of ``n``. Phase 6 showed ``n`` moves the loss on its own (1.08 of the 7.22
#: remaining points), so running C3O's 76 admissible profiles against Scout's 11 would
#: confound the exponents with the user count -- the one thing Phase 7 is trying to
#: separate. 12 is the largest admissible set Scout offers on any instance type, so Scout
#: is never capped and its artifacts are unchanged.
#:
#: Two sweeps are also combinatorial in the set size: ``simplex_n2`` enumerates all pairs
#: and ``simplex_n3`` all triples, which at 76 users is 567k and 10.7M instances.
MAX_USERS = 12


def stratified_subset(fits: Sequence[WorkloadFit], k: int = MAX_USERS
                      ) -> list[WorkloadFit]:
    """At most ``k`` profiles, evenly spaced along the sorted ``beta``.

    Deterministic, and chosen to preserve the *spread* of the fitted exponents rather than
    a random sample of them: Phase 6 found the spread is the single largest term in the gap
    to the bound (3.29 of 7.22 points), so a subsample that collapsed it would understate
    the loss for a reason that has nothing to do with the dataset. Both ends are always
    kept, so the steepest and flattest workloads survive.
    """
    fits = list(fits)
    if len(fits) <= k:
        return fits
    if k < 2:
        raise ValueError(f"need k >= 2 users, got {k}")
    order = sorted(range(len(fits)), key=lambda i: (fits[i].beta, fits[i].label))
    picks = np.unique(np.linspace(0, len(order) - 1, k).round().astype(int))
    return [fits[order[i]] for i in picks]

#: Fraction of instances in a large sweep that get the **full** step-23 verification
#: (CVXPY cross-check, deviation scan, scale invariance). The cheap checks -- feasibility
#: of both allocations, KKT stationarity, the equilibrium FOC and share rule, and the
#: ``0 <= L <= 0.25`` bound -- run on *every* instance in every sweep, because they come
#: essentially free from quantities the solvers already computed. The three sampled ones
#: cost ~100x a solve between them (CVXPY alone is ~100x), which is the only reason they
#: are sampled rather than universal.
VERIFY_SAMPLE_RATE = 0.02

#: Small sweeps (at most this many instances) get the full verification on every instance.
VERIFY_ALL_BELOW = 200

#: Frames longer than this are written gzipped. Keeps the committed ``results/`` to a few
#: megabytes instead of forty, without dropping a single row or column.
LARGE_CSV_ROWS = 2000

#: The companion byte rule for the same decision -- see the comment at the write site.
#: 512 KB sits above every plain Phase 5 artifact and below every oversized Phase 7 one.
LARGE_CSV_BYTES = 512 * 1024

#: Grid resolutions. ``n = 2`` is swept as ``a_1 = k / (K+1)``, ``k = 1..K``; ``n = 3`` on
#: the lattice ``a_i = k_i / K`` with ``k_i >= 1`` and ``sum_i k_i = K``, which has
#: ``(K-1)(K-2)/2`` interior points. The fine ``n = 3`` grid is used only for the two
#: triples that get plotted as heatmaps.
GRID_N2 = 199
GRID_N3_COARSE = 16
GRID_N3_FINE = 48

#: Dirichlet concentrations for ``n > 3``. Below 1 the draws are concentrated on a few
#: users (which is where the loss is large), above 1 they cluster near equal weights; the
#: spread is deliberate, since the sweep is a search and not an average over a prior.
DIRICHLET_ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0)
DIRICHLET_SAMPLES = 400

#: Nelder-Mead refinement. The simplex interior is parameterized by
#: ``a = softmax(0, z_1, ..., z_{n-1})``, which is an unconstrained ``R^(n-1)`` and keeps
#: every weight strictly positive; fixing the first coordinate at 0 removes the shift
#: redundancy of softmax (the same redundancy as the scale invariance of ``a``).
#: ``Z_MAX`` caps the weight ratio at ``e**25 ~ 7e10``, well inside the conditioning the
#: Phase 4 tests pin (weights from ``1e-12`` to ``1``), and a refinement that ends on the
#: cap is reported as such instead of being presented as an interior maximum.
#:
#: Ending on the cap is not a numerical accident here and is worth reading, not just
#: flagging: driving ``a_i`` to zero removes user ``i`` from the instance, so the maximum
#: of ``L`` over the ``n``-user simplex can be approached on its boundary, where the
#: instance degenerates into a smaller one. That is why every refinement row also carries
#: the weight spread and the number of users still carrying meaningful weight.
Z_MAX = 25.0
NM_MAXFEV_PER_USER = 300   # budget scales with the dimension being searched
NM_MAXFEV_CAP = 3000
NM_XATOL = 1e-5            # on log-weight differences
NM_FATOL = 1e-11           # on L, which is reported to six decimals

#: Smooth penalty weight for the extrapolation-constrained search (step 22). The penalty
#: is the total log-distance by which shares fall outside their observed node-count
#: ranges, so it is continuous, zero exactly on the feasible set, and commensurate with
#: ``L in [0, 0.25]`` at this weight.
COVERAGE_PENALTY = 10.0


def sweep_rng(name: str, seed: int = SEED) -> np.random.Generator:
    """The generator a named sweep draws from: ``(seed, crc32(name))``.

    ``crc32`` and not ``hash``: Python salts string hashing per process, so a
    ``hash``-derived seed would make every run of this module irreproducible -- and
    quietly so, since each individual run would still be internally consistent. Deriving
    the stream from the sweep's *name* rather than from its position is what lets a single
    sweep be re-run on its own and reproduce the rows it contributed to a full run.
    """
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


# -- step 19: the instance -----------------------------------------------------


@dataclass(frozen=True)
class Instance:
    """A workload set, a capacity, and a weight vector on the simplex."""

    fits: tuple[WorkloadFit, ...]
    weights: np.ndarray
    capacity: float
    sweep: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if len(self.fits) < 2:
            raise ValueError(f"an instance needs n >= 2 users, got {len(self.fits)}")
        a = np.asarray(self.weights, dtype=float)
        if a.shape != (len(self.fits),):
            raise ValueError(
                f"expected {len(self.fits)} weights, got shape {a.shape}"
            )
        if np.any(a <= 0.0) or not np.all(np.isfinite(a)):
            raise ValueError(f"weights must be finite and strictly positive, got {a}")
        if not (self.capacity > 0.0 and np.isfinite(self.capacity)):
            raise ValueError(f"need C > 0, got {self.capacity!r}")
        object.__setattr__(self, "weights", a / a.sum())  # the sum a_i = 1 normalization

    @property
    def n(self) -> int:
        return len(self.fits)

    @property
    def vals(self) -> list[Valuation]:
        return from_fits(list(self.fits), self.weights)

    @property
    def labels(self) -> list[str]:
        return [f.label for f in self.fits]

    @property
    def vm_types(self) -> list[str]:
        return sorted({f.vm_type for f in self.fits})

    @property
    def workload_set(self) -> str:
        """Identifies the workload set independently of the weights and the capacity."""
        return "+".join(f"{f.vm_type}:{f.label}" for f in self.fits)

    def with_weights(self, a: Sequence[float]) -> "Instance":
        return Instance(self.fits, np.asarray(a, dtype=float), self.capacity,
                        self.sweep, self.note)

    def with_capacity(self, capacity: float) -> "Instance":
        return Instance(self.fits, self.weights, float(capacity), self.sweep, self.note)


def observed_node_counts(fits: Sequence[WorkloadFit]) -> np.ndarray:
    """The union of node counts Scout actually measured across these workloads."""
    return np.array(sorted({int(x) for f in fits for x in f.nodes.tolist()}), dtype=float)


def default_capacity(fits: Sequence[WorkloadFit]) -> float:
    """``C = n * median_i r_i`` -- the baseline capacity rule (see the module docstring).

    The equal split then hands every user the median reference cluster size, which on
    ``r4.large`` is 4 nodes, giving ``C = 44``: the capacity Phases 3 and 4 reported.
    """
    return float(len(fits) * np.median([f.r_ref for f in fits]))


def capacity_grid(fits: Sequence[WorkloadFit], n_points: int | None = None
                  ) -> np.ndarray:
    """Capacities ``C = n q`` with the per-user count ``q`` spanning the observed range.

    With ``n_points=None`` the grid is exactly the observed node counts, so every capacity
    in it is one at which the equal split lands on a configuration Scout measured. With
    ``n_points`` set, ``q`` is log-spaced over ``[min, max]`` of those counts instead --
    denser, for a readable loss-vs-``C`` curve -- and the observed counts are merged in.
    """
    counts = observed_node_counts(fits)
    n = len(fits)
    if n_points is None:
        q = counts
    else:
        q = np.unique(np.concatenate([
            np.geomspace(counts.min(), counts.max(), int(n_points)), counts,
        ]))
    return n * q


def coverage(fits: Sequence[WorkloadFit], x: Sequence[float]) -> dict[str, float]:
    """Is each user's share inside the node-count range its power law was fitted on?

    ``f_i`` was fitted on ``X_i``; evaluating it at ``x_i < min X_i`` or ``x_i > max X_i``
    is extrapolation, and step 19 requires that to be recorded rather than assumed away.
    ``excess_log`` is the total log-distance outside the ranges -- zero exactly when every
    share is inside, and the smooth penalty the constrained search of step 22 minimizes.
    """
    x = np.asarray(x, dtype=float)
    lo = np.array([f.nodes.min() for f in fits], dtype=float)
    hi = np.array([f.nodes.max() for f in fits], dtype=float)
    below, above = x < lo, x > hi
    with np.errstate(divide="ignore"):
        excess = (np.where(below, np.log(lo) - np.log(np.maximum(x, 1e-300)), 0.0)
                  + np.where(above, np.log(x) - np.log(hi), 0.0))
    return {
        "coverage": float(np.mean(~(below | above))),
        "n_below": int(below.sum()),
        "n_above": int(above.sum()),
        "excess_log": float(excess.sum()),
    }


# -- evaluating one instance ---------------------------------------------------


#: The identity columns of a row -- the ones that are known without solving anything.
#: Everything else is a measurement, and :func:`_unrepresentable_row` sets all of them to
#: ``nan``/``False`` when an instance turns out to be beyond double precision.
#: ``tests/test_experiments.py`` asserts the two key sets agree.
ROW_IDENTITY_FIELDS = ("sweep", "note", "vm_types", "n", "capacity", "capacity_per_user",
                       "labels", "betas", "weights")
ROW_MEASURED_FIELDS = (
    "loss", "welfare_opt", "welfare_ne", "lambda_star", "price_star", "total_bid",
    "share_opt_min", "share_opt_max", "share_ne_min", "share_ne_max",
    "coverage_opt", "coverage_ne", "coverage_both", "excess_log",
    "n_below_opt", "n_above_opt", "n_below_ne", "n_above_ne",
    "opt_capacity_rel", "ne_capacity_rel", "kkt_stationarity_rel", "ne_foc_rel",
    "cvxpy_x_abs_diff_over_c", "max_deviation_gain_rel", "scale_loss_abs_diff",
    "cvxpy_unavailable",
)


def _identity_row(inst: Instance) -> dict:
    return {
        "sweep": inst.sweep,
        "note": inst.note,
        "vm_types": ",".join(inst.vm_types),
        "n": inst.n,
        "capacity": inst.capacity,
        "capacity_per_user": inst.capacity / inst.n,
        "labels": ";".join(inst.labels),
        "betas": ";".join(f"{f.beta:.6f}" for f in inst.fits),
        "weights": ";".join(f"{w:.9g}" for w in inst.weights),
    }


def _unrepresentable_row(inst: Instance, full_verify: bool, exc: Exception) -> dict:
    """The row for an instance double precision cannot represent.

    Phase 6 met this wall on Scout at ``beta = 0.999``, where the optimum's smallest share
    underflows to exactly zero and ``verify`` fails the instance on ``opt_positive``; the
    convention it set is that such a row is **marked**, not dropped and not repaired. Phase
    7 meets it far sooner, because C3O's admissible exponents span ``0.022`` to ``0.989``
    and the share spread goes as ``1/(1 - beta)``: at a skewed weight vector some
    equilibrium bid underflows to exactly ``0``.

    So the instance is recorded with ``loss = nan`` and ``verified = False``, and the
    exception text goes on the row. A ``nan`` loss is excluded from every maximum, median
    and bound check downstream -- it is not a loss of zero, and must never be read as one.
    """
    row = _identity_row(inst)
    row.update({k: np.nan for k in ROW_MEASURED_FIELDS})
    row.update({
        "inside_observed_range": False,
        "verified": False,
        "verify_full": full_verify,
        "verify_failures": f"unrepresentable: {type(exc).__name__}: {exc}",
        "verify_notes": "instance beyond double precision; see _unrepresentable_row",
    })
    return row


def evaluate(inst: Instance, *, full_verify: bool = False) -> dict:
    """Solve both allocations, form ``L``, measure coverage, and verify -- one CSV row.

    Every row carries its own verification verdict. ``full_verify=False`` still runs the
    cheap half of step 23 (feasibility of both allocations, KKT stationarity, the
    equilibrium FOC and share rule, ``W(x_NE) <= W(x_OPT)``, and ``0 <= L <= 0.25``);
    ``full_verify=True`` adds the CVXPY cross-check, the unilateral-deviation scan, and
    scale invariance. ``verify_skipped`` records which of the three was not run, so a row
    never claims more than was checked.

    An instance the solvers cannot represent in double precision is recorded rather than
    raised -- see :func:`_unrepresentable_row`.
    """
    try:
        return _evaluate(inst, full_verify=full_verify)
    except (ValueError, FloatingPointError, ZeroDivisionError) as exc:
        return _unrepresentable_row(inst, full_verify, exc)


def _evaluate(inst: Instance, *, full_verify: bool = False) -> dict:
    vals = inst.vals
    c = inst.capacity
    opt = solve_central(vals, c)
    ne = solve_nash(vals, c)
    v: Verification = verify_instance(
        vals, c, opt, ne,
        cvxpy=full_verify, deviation=full_verify,
        scale_factors=SCALE_FACTORS if full_verify else (),
    )

    cov_opt = coverage(inst.fits, opt.x)
    cov_ne = coverage(inst.fits, ne.x)
    row: dict = {
        **_identity_row(inst),
        "loss": v.metrics["loss"],
        "welfare_opt": opt.welfare,
        "welfare_ne": ne.welfare,
        "lambda_star": opt.lam,
        "price_star": ne.price,
        "total_bid": ne.total_bid,
        "share_opt_min": float(opt.x.min() / c),
        "share_opt_max": float(opt.x.max() / c),
        "share_ne_min": float(ne.x.min() / c),
        "share_ne_max": float(ne.x.max() / c),
        # Coverage: step 19's extrapolation bookkeeping, for both allocations.
        "coverage_opt": cov_opt["coverage"],
        "coverage_ne": cov_ne["coverage"],
        "coverage_both": min(cov_opt["coverage"], cov_ne["coverage"]),
        "inside_observed_range": cov_opt["coverage"] == 1.0 and cov_ne["coverage"] == 1.0,
        "n_below_opt": cov_opt["n_below"], "n_above_opt": cov_opt["n_above"],
        "n_below_ne": cov_ne["n_below"], "n_above_ne": cov_ne["n_above"],
        "excess_log": cov_opt["excess_log"] + cov_ne["excess_log"],
        # Residuals, so a CSV reader can re-check the tolerances without re-solving.
        "opt_capacity_rel": v.metrics["opt_capacity_rel"],
        "ne_capacity_rel": v.metrics["ne_capacity_rel"],
        "kkt_stationarity_rel": v.metrics["kkt_stationarity_rel"],
        "ne_foc_rel": v.metrics["ne_foc_rel"],
        "verified": v.passed,
        # The three sampled checks are skipped exactly when ``verify_full`` is False, so
        # that column *is* the record of what was checked; repeating their names on every
        # row cost more bytes than the whole rest of a grid sweep's CSV. The assertion
        # below keeps the two in step if the set of sampled checks ever changes.
        "verify_full": full_verify,
        "verify_failures": v.failure_summary,
    }
    assert full_verify or set(v.skipped) == {
        "cvxpy_agrees", "no_profitable_deviation", "scale_invariance"
    }, v.skipped
    for key in ("cvxpy_x_abs_diff_over_c", "max_deviation_gain_rel",
                "scale_loss_abs_diff", "cvxpy_unavailable"):
        row[key] = v.metrics.get(key, np.nan)
    row["verify_notes"] = " | ".join(v.notes)
    return row


def loss_of(inst: Instance) -> float:
    """``L`` only -- the inner loop of the grids and of the Nelder-Mead refinement."""
    vals = inst.vals
    return efficiency_loss(vals, solve_nash(vals, inst.capacity).x,
                           solve_central(vals, inst.capacity).x)


def allocation_rows(inst: Instance, tag: str) -> list[dict]:
    """Per-user rows for the ``x_OPT`` vs ``x_NE`` figure of step 24."""
    vals = inst.vals
    opt, ne = solve_central(vals, inst.capacity), solve_nash(vals, inst.capacity)
    loss = efficiency_loss(vals, ne.x, opt.x)
    rows = []
    for i, f in enumerate(inst.fits):
        rows.append({
            "tag": tag,
            "sweep": inst.sweep,
            "note": inst.note,
            "n": inst.n,
            "capacity": inst.capacity,
            "loss": loss,
            "user": i,
            "vm_type": f.vm_type,
            "label": f.label,
            "beta": f.beta,
            "r_ref": f.r_ref,
            "min_nodes": float(f.nodes.min()),
            "max_nodes": float(f.nodes.max()),
            "weight": float(inst.weights[i]),
            "x_opt": float(opt.x[i]),
            "x_ne": float(ne.x[i]),
            "share_opt": float(opt.x[i] / inst.capacity),
            "share_ne": float(ne.x[i] / inst.capacity),
            "b_ne": float(ne.b[i]),
            "v_opt": float(vals[i].v(float(opt.x[i]))),
            "v_ne": float(vals[i].v(float(ne.x[i]))),
            "inside_opt": bool(f.nodes.min() <= opt.x[i] <= f.nodes.max()),
            "inside_ne": bool(f.nodes.min() <= ne.x[i] <= f.nodes.max()),
        })
    return rows


# -- running a batch of instances ---------------------------------------------


@dataclass
class SweepResult:
    """One sweep: its rows, how many were fully verified, and what failed."""

    name: str
    frame: pd.DataFrame
    seconds: float
    n_full_verify: int
    #: Instances where the full check ran but no conic solver returned a point, so the
    #: CVXPY corroboration of (P) was unavailable. Not a failure; see
    #: :class:`src.central.CrossCheckUnavailable`.
    n_cvxpy_unavailable: int = 0

    @property
    def failures(self) -> pd.DataFrame:
        return self.frame[~self.frame["verified"]]

    @property
    def max_loss(self) -> float:
        return float(self.frame["loss"].max()) if len(self.frame) else float("nan")

    @property
    def argmax(self) -> pd.Series:
        return self.frame.loc[self.frame["loss"].idxmax()]


def run_batch(name: str, instances: Iterable[Instance], *, rng: np.random.Generator,
              verify_rate: float = VERIFY_SAMPLE_RATE, log: Callable[[str], None] = print,
              ) -> SweepResult:
    """Evaluate every instance, verify a reproducible sample fully, and report failures.

    The sample is drawn from ``rng`` rather than by striding, so it does not line up with
    any structure in the sweep (a grid's symmetry axis, say). Sweeps of at most
    :data:`VERIFY_ALL_BELOW` instances are verified in full throughout.
    """
    instances = list(instances)
    full_flags = np.zeros(len(instances), dtype=bool)
    if len(instances) <= VERIFY_ALL_BELOW:
        full_flags[:] = True
    else:
        k = max(1, int(round(verify_rate * len(instances))))
        full_flags[rng.choice(len(instances), size=k, replace=False)] = True

    t0 = time.perf_counter()
    rows = [evaluate(inst, full_verify=bool(flag))
            for inst, flag in zip(instances, full_flags)]
    dt = time.perf_counter() - t0
    frame = pd.DataFrame(rows)

    bad = frame[~frame["verified"]] if len(frame) else frame
    unavailable = int(frame["cvxpy_unavailable"].fillna(0).sum()) if len(frame) else 0
    log(f"  {name:<26} {len(frame):>7d} instances  {dt:7.1f}s  "
        f"max L = {frame['loss'].max() if len(frame) else float('nan'):.6f}  "
        f"full-verified {int(full_flags.sum())}  failures {len(bad)}")
    if len(bad):
        log(f"  *** {len(bad)} instance(s) FAILED verification in sweep {name!r}:")
        for _, r in bad.head(10).iterrows():
            log(f"      n={r['n']} C={r['capacity']:g} L={r['loss']:.6g} "
                f"a=[{r['weights']}] failed: {r['verify_failures']}")
        if len(bad) > 10:
            log(f"      ... and {len(bad) - 10} more (all rows are in the CSV)")
    if unavailable:
        # Reported, never silent: on these instances no conic solver returned a point, so
        # the CVXPY corroboration of the KKT optimum was not obtained. The KKT point's own
        # stationarity and capacity residuals were still checked, as on every other row.
        log(f"      {unavailable} of {int(full_flags.sum())} full checks could not get a "
            f"CVXPY cross-check (no conic solver returned a point); see verify_notes")
    return SweepResult(name=name, frame=frame, seconds=dt,
                       n_full_verify=int(full_flags.sum()),
                       n_cvxpy_unavailable=unavailable)


# -- step 21: the weight simplex ----------------------------------------------


def simplex_grid_n2(k: int = GRID_N2) -> np.ndarray:
    """``k`` interior points of the 2-simplex: ``a_1 = j/(k+1)``, ``j = 1..k``."""
    a1 = np.arange(1, k + 1, dtype=float) / (k + 1)
    return np.column_stack([a1, 1.0 - a1])


def simplex_grid_n3(k: int = GRID_N3_COARSE) -> np.ndarray:
    """Interior lattice of the 3-simplex: ``a = (i, j, k-i-j)/k`` with all parts ``>= 1``.

    ``(k-1)(k-2)/2`` points, evenly spaced in barycentric coordinates -- the natural
    "regular grid" on a simplex, and the one the heatmap of step 24 plots.
    """
    pts = [(i / k, j / k, (k - i - j) / k)
           for i in range(1, k) for j in range(1, k - i)]
    return np.array(pts, dtype=float)


def dirichlet_weights(rng: np.random.Generator, n: int, alpha: float, size: int,
                      floor: float = 1e-9) -> np.ndarray:
    """``size`` draws from ``Dirichlet(alpha, ..., alpha)``, floored off the boundary.

    The floor matters: a Dirichlet draw at ``alpha = 0.1`` can underflow a coordinate to
    exactly 0, which is outside the model (``a_i > 0``). Flooring at ``1e-9`` and
    renormalizing keeps the draw a legitimate interior point, and ``1e-9`` is still three
    orders of magnitude below the smallest weight any reported maximum uses.
    """
    a = rng.dirichlet(np.full(n, float(alpha)), size=int(size))
    a = np.clip(a, floor, None)
    return a / a.sum(axis=1, keepdims=True)


def weights_for_target_optimum(fits: Sequence[WorkloadFit],
                               x_target: Sequence[float]) -> np.ndarray:
    """The weight vector that makes ``x_target`` the centralized optimum of (P).

    Inverting KKT stationarity. At the optimum ``a_i beta_i r_i**(-beta_i)
    x_i**(beta_i - 1) = lambda`` for a common ``lambda``, so fixing ``lambda = 1`` gives

        a_i = r_i**beta_i * x_i**(1 - beta_i) / beta_i,

    and normalizing to the simplex is harmless by scale invariance (which only rescales
    ``lambda``). Every ``a_i`` is positive whenever every ``x_i`` is, so the result is a
    legitimate interior weight vector, and ``solve_central`` applied to it returns
    ``x_target`` exactly as long as ``sum_i x_target_i = C``.

    This is what makes the extrapolation-constrained search of step 22 tractable: rather
    than sampling weights and hoping the resulting shares land inside the observed
    node-count ranges, it samples *allocations* inside those ranges and solves back for the
    weights that would produce them.
    """
    x = np.asarray(x_target, dtype=float)
    if x.shape != (len(fits),):
        raise ValueError(f"expected {len(fits)} target shares, got shape {x.shape}")
    if np.any(x <= 0.0) or not np.all(np.isfinite(x)):
        raise ValueError(f"target shares must be finite and strictly positive, got {x}")
    log_a = np.array([
        f.beta * np.log(f.r_ref) + (1.0 - f.beta) * np.log(xi) - np.log(f.beta)
        for f, xi in zip(fits, x)
    ])
    log_a -= log_a.max()
    a = np.exp(log_a)
    return a / a.sum()


def feasible_optimum_weights(fits: Sequence[WorkloadFit], capacity: float,
                             rng: np.random.Generator, size: int,
                             alpha: float = 1.0) -> list[np.ndarray]:
    """Weight vectors whose centralized optimum lies inside every observed node-count range.

    Samples ``x = lo + (C - sum_i lo_i) * u`` with ``u`` Dirichlet on the simplex, which
    covers exactly the allocations that respect every lower bound and exhaust the capacity;
    draws violating an upper bound are discarded. :func:`weights_for_target_optimum` then
    turns each surviving allocation into the weight vector that produces it.

    Returns an empty list when the box is empty for this capacity -- ``C < sum_i min X_i``
    (not enough capacity to put everyone inside their range) or ``C > sum_i max X_i`` (too
    much to avoid pushing someone past theirs). Those are facts about the instance, not
    failures of the sampler, and the caller logs them as such.
    """
    lo = np.array([f.nodes.min() for f in fits], dtype=float)
    hi = np.array([f.nodes.max() for f in fits], dtype=float)
    slack = float(capacity) - float(lo.sum())
    if slack <= 0.0 or float(capacity) > float(hi.sum()):
        return []
    u = rng.dirichlet(np.full(len(fits), float(alpha)), size=int(size))
    x = lo + slack * u
    keep = np.all(x <= hi, axis=1)
    return [weights_for_target_optimum(fits, row) for row in x[keep]]


def _z_from_weights(a: np.ndarray) -> np.ndarray:
    log_a = np.log(np.asarray(a, dtype=float))
    return np.clip(log_a[1:] - log_a[0], -Z_MAX, Z_MAX)


def _weights_from_z(z: Sequence[float]) -> np.ndarray:
    full = np.concatenate([[0.0], np.clip(np.asarray(z, dtype=float), -Z_MAX, Z_MAX)])
    full -= full.max()                      # softmax, computed stably
    w = np.exp(full)
    return w / w.sum()


def refine_weights(inst: Instance, *, penalize_extrapolation: bool = False,
                   maxfev: int | None = None) -> dict:
    """Nelder-Mead on the simplex interior, starting from ``inst``'s weights (step 21).

    Sharpens the maximum a grid or a Dirichlet sample located. The objective is ``-L``,
    optionally plus :data:`COVERAGE_PENALTY` times the total log-distance by which shares
    fall outside their observed node-count ranges -- which is how the
    extrapolation-constrained search of step 22 is posed as an unconstrained one.

    ``hit_bound`` reports whether the returned point sits on the ``Z_MAX`` cap; if it does,
    the maximum found is a boundary artefact of the parameterization and is reported as a
    searched value rather than as an interior optimum.
    """
    def objective(z: np.ndarray) -> float:
        cand = inst.with_weights(_weights_from_z(z))
        vals = cand.vals
        opt = solve_central(vals, cand.capacity)
        ne = solve_nash(vals, cand.capacity)
        obj = -efficiency_loss(vals, ne.x, opt.x)
        if penalize_extrapolation:
            obj += COVERAGE_PENALTY * (coverage(cand.fits, opt.x)["excess_log"]
                                       + coverage(cand.fits, ne.x)["excess_log"])
        return obj

    if maxfev is None:
        maxfev = min(NM_MAXFEV_CAP, NM_MAXFEV_PER_USER * inst.n)
    z0 = _z_from_weights(inst.weights)
    res = minimize(objective, z0, method="Nelder-Mead",
                   options={"maxfev": int(maxfev), "xatol": NM_XATOL,
                            "fatol": NM_FATOL, "disp": False})
    z = np.clip(np.asarray(res.x, dtype=float), -Z_MAX, Z_MAX)
    best = inst.with_weights(_weights_from_z(z))
    a = best.weights
    return {
        "instance": best,
        "loss": loss_of(best),
        "loss_start": loss_of(inst),
        "objective": float(res.fun),
        "nfev": int(res.nfev),
        "maxfev": int(maxfev),
        "converged": bool(res.nfev < maxfev),
        "hit_bound": bool(np.any(np.abs(z) >= Z_MAX - 1e-9)),
        "min_weight": float(a.min()),
        "max_weight": float(a.max()),
        "weight_ratio": float(a.max() / a.min()),
        # How many users still carry weight worth anything: the rest have been pushed to
        # the simplex boundary, where the instance is effectively a smaller one.
        "n_effective": int((a >= 1e-6).sum()),
    }


def refine_best(result: SweepResult, instances: Sequence[Instance], *,
                group: str | None = None, penalize_extrapolation: bool = False,
                mask: Sequence[bool] | None = None, maxfev: int | None = None,
                log: Callable[[str], None] = print) -> list[dict]:
    """Refine the best instance of a sweep, or the best within each value of ``group``.

    ``instances`` must be the same list, in the same order, that produced
    ``result.frame`` -- the refinement needs the :class:`Instance` behind the winning row,
    which the CSV row cannot reconstruct on its own.

    ``mask`` restricts which rows may be *started from*. The extrapolation-constrained
    search uses it to start from the best row that is already feasible, which is what makes
    the penalized refinement a local refinement of the constrained maximum rather than a
    walk from an infeasible point that merely ends up feasible.
    """
    frame = result.frame
    if len(frame) != len(instances):
        raise ValueError(
            f"refine_best needs the instances that produced the frame: got "
            f"{len(instances)} instances for {len(frame)} rows"
        )
    if mask is not None:
        frame = frame[np.asarray(mask, dtype=bool)]
        if frame.empty:
            log("      refine: no rows satisfy the restriction; nothing to refine")
            return []
    keys = [None] if group is None else list(dict.fromkeys(frame[group].tolist()))
    out = []
    for key in keys:
        sub = frame if key is None else frame[frame[group] == key]
        if sub.empty:
            continue
        idx = int(sub["loss"].idxmax())
        ref = refine_weights(instances[idx], penalize_extrapolation=penalize_extrapolation,
                             maxfev=maxfev)
        best: Instance = ref["instance"]
        row = evaluate(best, full_verify=True)
        row.update({
            "sweep": f"{result.name}:refined",
            "note": best.note or (str(key) if key is not None else ""),
            "refined_from": result.name,
            "group": "" if key is None else str(key),
            "loss_grid": ref["loss_start"],
            "loss_refined": ref["loss"],
            "loss_gain": ref["loss"] - ref["loss_start"],
            "nm_nfev": ref["nfev"],
            "nm_maxfev": ref["maxfev"],
            "nm_converged": ref["converged"],
            "nm_hit_bound": ref["hit_bound"],
            "min_weight": ref["min_weight"],
            "max_weight": ref["max_weight"],
            "weight_ratio": ref["weight_ratio"],
            "n_effective": ref["n_effective"],
            "penalized_extrapolation": penalize_extrapolation,
        })
        out.append(row)
        tail = f"{ref['nfev']} evals, n_eff {ref['n_effective']}/{best.n}"
        if penalize_extrapolation:
            # The penalized objective is not L, so an unannotated "L went down" line would
            # read as a failed refinement. What matters here is whether the point is
            # feasible and what L it attains there.
            tail += (", inside observed ranges"
                     if row["inside_observed_range"] else
                     f", STILL EXTRAPOLATING (coverage {row['coverage_both']:.2f})")
        if ref["hit_bound"]:
            tail += ", hit weight cap"
        log(f"      refine {result.name}"
            + (f"[{key}]" if key is not None else "")
            + f": L {ref['loss_start']:.6f} -> {ref['loss']:.6f} ({tail})")
    return out


# -- the sweeps ----------------------------------------------------------------
#
# Each returns ``(SweepResult, instances)`` so the caller can refine the winner, and each
# writes exactly one CSV. The workload set they run on by default is the Phase 2
# admissible set on the default instance type.


def admissible(vm_type: str | None = None,
               dataset: str = DEFAULT_DATASET) -> list[WorkloadFit]:
    """The admissible profiles (``0 < beta_i < 1``) for one hardware configuration.

    ``vm_type=None`` takes the dataset's own default (Scout ``r4.large``, C3O
    ``r4.2xlarge``, SPEC MPI2007 the series :func:`src.spec_data.recommended_series`
    picks). Phase 2's admissibility rule is applied identically to all three -- a foreign
    dataset never relaxes it.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    loader, default_hw, _ = DATASETS[dataset]
    hw = default_hw if vm_type is None else vm_type
    if dataset == "spec_mpi2007" and hw is None:
        # SPEC has no fixed default: which series carries the most admissible users is a
        # property of whatever subset of the published results has been cached, so it is
        # resolved from the data rather than hard-coded.
        from src.spec_data import (diagnostics_table, load_runs, recommended_series,
                                   series_table)
        runs = load_runs()
        fits = spec_fit_all(runs)
        pick = recommended_series(series_table(
            runs, diagnostics_table(fits, runs, n_boot=1)))
        if pick is None:
            raise ValueError("no SPEC series has >= 2 admissible profiles")
        hw = str(pick["vm_type"])
        return [f for f in fits if f.vm_type == hw and f.admissible]
    kw = {"machine_type": hw} if dataset == "c3o" else (
        {"series": hw} if dataset == "spec_mpi2007" else {"vm_type": hw})
    return [f for f in loader(**kw) if f.admissible]


#: Phase 2 flagged ``lr/spark/bigdata`` on ``r4.large``: it passes the ``0 < beta < 1``
#: rule at ``beta = 0.066`` but its slope is not distinguishable from zero (``p = 0.47``),
#: i.e. the measurements do not establish that it scales with node count at all. Phase 2
#: asked for the headline sweep to be run with and without it, so every headline sweep
#: here carries both workload-set variants.
WEAK_BETA_LABEL = "lr/spark/bigdata"


def workload_variants(fits: Sequence[WorkloadFit]) -> list[tuple[str, list[WorkloadFit]]]:
    """``[("all", fits), ("strong_beta", fits without the flagged profile)]``."""
    strong = [f for f in fits if f.label != WEAK_BETA_LABEL]
    variants = [("all", list(fits))]
    if len(strong) != len(fits) and len(strong) >= 2:
        variants.append(("strong_beta", strong))
    return variants


def sweep_baseline(fits: Sequence[WorkloadFit], *, rng: np.random.Generator,
                   log: Callable[[str], None] = print,
                   ) -> tuple[SweepResult, list[Instance]]:
    """Step 20: equal weights ``a_i = 1/n``, over the whole capacity grid.

    The baseline the weight sweeps have to beat, and the row that reproduces the Phase 3
    and Phase 4 headline numbers (``C = 44`` on ``r4.large``).
    """
    instances = [
        Instance(tuple(sub), np.full(len(sub), 1.0 / len(sub)), float(c),
                 sweep="baseline", note=f"{name}:equal_weights")
        for name, sub in workload_variants(fits)
        for c in capacity_grid(sub)
    ]
    return run_batch("baseline", instances, rng=rng, log=log), instances


def sweep_symmetric(fits: Sequence[WorkloadFit], *, rng: np.random.Generator,
                    sizes: Sequence[int] = (2, 3, 5, 11),
                    log: Callable[[str], None] = print,
                    ) -> tuple[SweepResult, list[Instance]]:
    """Step 20's sanity case: ``n`` copies of one workload with equal weights.

    Identical users and equal weights must give ``x_NE = x_OPT = C/n`` and ``L = 0``. Run
    for every admissible workload, so the check is not a property of one lucky ``beta``.
    """
    instances = [
        Instance(tuple([f] * n), np.full(n, 1.0 / n), default_capacity([f] * n),
                 sweep="symmetric", note=f"{f.label} x{n}")
        for f in fits for n in sizes
    ]
    return run_batch("symmetric", instances, rng=rng, log=log), instances


def sweep_simplex_n2(fits: Sequence[WorkloadFit], *, rng: np.random.Generator,
                     grid: int = GRID_N2, log: Callable[[str], None] = print,
                     ) -> tuple[SweepResult, list[Instance]]:
    """Step 21, ``n = 2``: every pair of workloads against a regular grid in ``a_1``."""
    instances = []
    for i, j in itertools.combinations(range(len(fits)), 2):
        pair = (fits[i], fits[j])
        c = default_capacity(pair)
        for a in simplex_grid_n2(grid):
            # No ``note``: the workload pair is already the ``labels`` column, and on a
            # 10945-row grid a second copy of it is the largest thing in the CSV.
            instances.append(Instance(pair, a, c, sweep="simplex_n2"))
    return run_batch("simplex_n2", instances, rng=rng, log=log), instances


def sweep_simplex_n3(fits: Sequence[WorkloadFit], *, rng: np.random.Generator,
                     grid: int = GRID_N3_COARSE, log: Callable[[str], None] = print,
                     ) -> tuple[SweepResult, list[Instance]]:
    """Step 21, ``n = 3``: every triple of workloads against a regular simplex lattice."""
    lattice = simplex_grid_n3(grid)
    instances = []
    for idx in itertools.combinations(range(len(fits)), 3):
        trio = tuple(fits[k] for k in idx)
        c = default_capacity(trio)
        for a in lattice:
            instances.append(Instance(trio, a, c, sweep="simplex_n3"))
    return run_batch("simplex_n3", instances, rng=rng, log=log), instances


def sweep_simplex_n3_fine(triples: Sequence[Sequence[WorkloadFit]], *,
                          rng: np.random.Generator, grid: int = GRID_N3_FINE,
                          log: Callable[[str], None] = print,
                          ) -> tuple[SweepResult, list[Instance]]:
    """A fine lattice on a few chosen triples -- the data behind the step-24 heatmap."""
    lattice = simplex_grid_n3(grid)
    instances = []
    for trio in triples:
        trio = tuple(trio)
        c = default_capacity(trio)
        for a in lattice:
            instances.append(Instance(trio, a, c, sweep="simplex_n3_fine"))
    return run_batch("simplex_n3_fine", instances, rng=rng, log=log), instances


def sweep_dirichlet(fits: Sequence[WorkloadFit], *, rng: np.random.Generator,
                    alphas: Sequence[float] = DIRICHLET_ALPHAS,
                    samples: int = DIRICHLET_SAMPLES,
                    log: Callable[[str], None] = print,
                    ) -> tuple[SweepResult, list[Instance]]:
    """Step 21, ``n > 3``: Dirichlet sampling of the simplex, both workload variants.

    This is the headline sweep: the full admissible workload set at the baseline capacity,
    searched over weight vectors.
    """
    instances = []
    for name, sub in workload_variants(fits):
        c = default_capacity(sub)
        for alpha in alphas:
            for a in dirichlet_weights(rng, len(sub), alpha, samples):
                instances.append(Instance(tuple(sub), a, c, sweep="dirichlet",
                                          note=f"{name}:alpha={alpha:g}"))
    return run_batch("dirichlet", instances, rng=rng, log=log), instances


def sweep_vm_types(*, rng: np.random.Generator, alpha: float = 0.3,
                   samples: int = 300, dataset: str = DEFAULT_DATASET,
                   max_users: int = MAX_USERS, log: Callable[[str], None] = print,
                   ) -> tuple[SweepResult, list[Instance]]:
    """Step 22, workload set: the same search run on each hardware configuration.

    The fitted exponents differ by instance type (``m4.2xlarge`` reaches ``beta = 0.97``
    against ``0.86`` on ``r4.large``), and the loss grows with ``beta``, so this is the
    sensitivity axis with the most leverage on the headline number.

    Each configuration's set is capped by :func:`stratified_subset` for the reason in
    :data:`MAX_USERS`: this sweep's whole point is to vary the *exponents* while holding
    everything else fixed, and on C3O the admissible set runs from 8 profiles on
    ``c4.2xlarge`` to 76 on ``r4.2xlarge``, which would vary ``n`` by a factor of nine at
    the same time. No Scout type has more than 12, so Scout is unaffected.
    """
    loader, _, _ = DATASETS[dataset]
    all_fits = loader(**({"machine_type": None} if dataset == "c3o" else {}))
    vms = sorted({f.vm_type for f in all_fits})
    instances = []
    for vm in vms:
        sub = [f for f in all_fits if f.vm_type == vm and f.admissible]
        if len(sub) < 2:
            log(f"      skipping {vm}: only {len(sub)} admissible profile(s)")
            continue
        if len(sub) > max_users:
            log(f"      {vm}: capping {len(sub)} admissible profiles to {max_users}")
            sub = stratified_subset(sub, max_users)
        c = default_capacity(sub)
        for a in dirichlet_weights(rng, len(sub), alpha, samples):
            instances.append(Instance(tuple(sub), a, c, sweep="vm_type", note=vm))
    return run_batch("vm_type", instances, rng=rng, log=log), instances


def sweep_n_users(fits: Sequence[WorkloadFit], *, rng: np.random.Generator,
                  subsets_per_n: int = 20, samples: int = 50, alpha: float = 0.3,
                  log: Callable[[str], None] = print,
                  ) -> tuple[SweepResult, list[Instance]]:
    """Step 22, ``n``: random workload subsets of each size, each with sampled weights.

    All subsets are used when there are at most ``subsets_per_n`` of them (so ``n = 2`` and
    ``n = 11`` are exhaustive in the subset, not sampled), and a random sample otherwise.
    """
    idx = range(len(fits))
    instances = []
    for n in range(2, len(fits) + 1):
        combos = list(itertools.combinations(idx, n))
        if len(combos) > subsets_per_n:
            picks = rng.choice(len(combos), size=subsets_per_n, replace=False)
            combos = [combos[int(p)] for p in picks]
        for combo in combos:
            sub = tuple(fits[k] for k in combo)
            c = default_capacity(sub)
            for a in dirichlet_weights(rng, n, alpha, samples):
                instances.append(Instance(sub, a, c, sweep="n_users", note=f"n={n}"))
    return run_batch("n_users", instances, rng=rng, log=log), instances


#: One entry of the capacity sweep: a name, the workload set it applies to, and the
#: weights. The workload set travels *with* the weights -- the "strong_beta" variant drops
#: a profile from the middle of the list, so a weight vector cannot be matched to a
#: workload set by length or by position.
CapacityCase = tuple[str, Sequence[WorkloadFit], np.ndarray]


def sweep_capacity(cases: Sequence[CapacityCase], *, rng: np.random.Generator,
                   n_points: int = 40, log: Callable[[str], None] = print,
                   ) -> tuple[SweepResult, list[Instance]]:
    """Step 22, ``C``: the loss along the capacity axis at fixed weight vectors.

    Phase 4 proved ``L`` is *exactly* independent of ``C`` when all ``beta_i`` coincide, so
    this curve measures how much the spread of the fitted exponents actually buys. The
    cases passed in are the equal split plus whatever the weight sweeps found, so the curve
    is read at both the baseline and the maximum.
    """
    instances = []
    for name, sub, a in cases:
        a = np.asarray(a, dtype=float)
        sub = list(sub)
        if a.size != len(sub):
            raise ValueError(f"capacity case {name!r}: {a.size} weights for "
                             f"{len(sub)} workloads")
        for c in capacity_grid(sub, n_points=n_points):
            instances.append(Instance(tuple(sub), a, float(c), sweep="capacity",
                                      note=name))
    return run_batch("capacity", instances, rng=rng, log=log), instances


#: Concentrations for the extrapolation-constrained search. All well above 1, because the
#: feasible region -- every share inside its own ``[min X_i, max X_i]`` -- is a
#: neighbourhood of the equal split, and a Dirichlet(0.3) draw essentially never lands in
#: it. The equal-weight vector itself is included explicitly as a seed.
EXTRAPOLATION_ALPHAS = (3.0, 10.0, 30.0)


def sweep_extrapolation(frames: Sequence[pd.DataFrame], fits: Sequence[WorkloadFit], *,
                        rng: np.random.Generator, subsets_per_n: int = 6,
                        samples: int = 20,
                        alphas: Sequence[float] = EXTRAPOLATION_ALPHAS,
                        capacities_per_subset: int = 3,
                        log: Callable[[str], None] = print,
                        ) -> tuple[SweepResult, list[Instance], pd.DataFrame]:
    """Step 22, extrapolation on/off: the loss when *no* share leaves the observed ranges.

    Two halves, because either alone would be misleading:

    * **restriction** -- the rows of the weight sweeps whose both allocations already sit
      inside every user's observed node-count range. This is literally "repeat the headline
      sweep with extrapolation off", but the headline sweeps were designed to maximize
      ``L``, which pushes shares to the ends of ``(0, C)``; the surviving set is therefore
      small, and can be empty.
    * **search** -- a sweep aimed *at* the feasible region, since the restriction alone
      would report "nothing found" and say little. Three things target it: concentrations
      well above 1 (the feasible region is a neighbourhood of the equal split), the
      equal-weight vector as an explicit seed, and capacities whose equal split sits inside
      the observed node-count range rather than at its edge. The best feasible point of
      each subset size is then refined against the penalized objective of
      :func:`refine_weights`, which is how "maximize ``L`` subject to no extrapolation" is
      posed as an unconstrained problem.

    Returns the search sweep, its instances, and the restricted rows.
    """
    restricted = pd.concat(
        [f[f["inside_observed_range"]] for f in frames if len(f)], ignore_index=True
    ) if frames else pd.DataFrame()
    log(f"      extrapolation-free rows among the weight sweeps: {len(restricted)}"
        + (f", max L = {restricted['loss'].max():.6f}" if len(restricted) else ""))

    instances = []
    n_empty_box = 0
    for n in range(2, len(fits) + 1):
        combos = list(itertools.combinations(range(len(fits)), n))
        if len(combos) > subsets_per_n:
            picks = rng.choice(len(combos), size=subsets_per_n, replace=False)
            combos = [combos[int(p)] for p in picks]
        for combo in combos:
            sub = tuple(fits[k] for k in combo)
            counts = observed_node_counts(sub)
            # Per-user node counts strictly inside the observed range: at C = n q the equal
            # split gives every user q nodes, and the endpoints q = min and q = max are
            # exactly the two capacities at which no allocation can be interior.
            grid = np.geomspace(counts.min(), counts.max(),
                                capacities_per_subset + 2)[1:-1]
            for q in grid:
                c = float(n * q)
                targeted = feasible_optimum_weights(sub, c, rng, samples * len(alphas))
                if not targeted:
                    n_empty_box += 1
                vectors = [np.full(n, 1.0 / n), *targeted]
                # A few plain Dirichlet draws as well, so the CSV shows what the untargeted
                # sampler finds at the same subsets and capacities.
                for alpha in alphas:
                    vectors.extend(dirichlet_weights(rng, n, alpha, samples))
                for a in vectors:
                    instances.append(Instance(sub, a, c, sweep="extrapolation_search",
                                              note=f"n={n}"))
    if n_empty_box:
        log(f"      {n_empty_box} (subset, C) pair(s) admit no interior allocation at all "
            f"(C outside [sum_i min X_i, sum_i max X_i])")
    res = run_batch("extrapolation_search", instances, rng=rng, log=log)
    return res, instances, restricted


# -- summary -------------------------------------------------------------------


#: The four numbers the write-up quotes, and what each one is restricted to. Keeping them
#: in one place is the point: "the largest loss we found" is only meaningful alongside what
#: was allowed to vary, and in particular alongside whether the winning instance relies on
#: shares outside the node-count ranges the power laws were fitted on.
HEADLINE_ROWS = (
    ("baseline_equal_weights",
     "equal weights on the default instance type at the baseline capacity"),
    ("largest_default_vm",
     "largest loss found on the default instance type, any n, C, and weights"),
    # ``{hw}`` is filled with however many hardware configurations the run covered --
    # Scout's nine EC2 instance types, C3O's four, or however many SPEC series are cached.
    ("largest_overall",
     "largest loss found over every tested instance, all {hw} hardware configurations"),
    ("largest_no_extrapolation",
     "largest loss found with every share of both allocations inside its own "
     "observed node-count range"),
)


def headline(frames: Sequence[pd.DataFrame], vm_type: str,
             baseline_capacity: float, n_baseline: int) -> pd.DataFrame:
    """The four headline numbers, each with the instance that produced it.

    ``frames`` is every instance-level frame of the run; they share the schema
    :func:`evaluate` writes, so they concatenate directly.
    """
    rows = [f for f in frames if len(f)]
    if not rows:
        return pd.DataFrame()
    allrows = pd.concat(rows, ignore_index=True, sort=False)
    # A nan loss is an instance double precision could not represent, not a loss of zero
    # (see _unrepresentable_row). It takes part in no maximum and no bound check.
    n_unrepresentable = int(allrows["loss"].isna().sum())
    allrows = allrows[allrows["loss"].notna()]
    if allrows.empty:
        return pd.DataFrame()

    masks = {
        "baseline_equal_weights": (
            (allrows["sweep"] == "baseline")
            & (allrows["note"] == "all:equal_weights")
            & (allrows["capacity"] == baseline_capacity)
            & (allrows["n"] == n_baseline)
        ),
        "largest_default_vm": allrows["vm_types"] == vm_type,
        "largest_overall": pd.Series(True, index=allrows.index),
        "largest_no_extrapolation": allrows["inside_observed_range"].astype(bool),
    }
    n_hw = allrows["vm_types"].nunique()
    out = []
    for name, what in HEADLINE_ROWS:
        what = what.format(hw=n_hw) if "{hw}" in what else what
        sub = allrows[masks[name]]
        if sub.empty:
            out.append({"headline": name, "what": what, "instances_considered": 0,
                        "loss": np.nan, "loss_pct": np.nan,
                        "fraction_of_benchmark": np.nan,
                        "unrepresentable_excluded": n_unrepresentable})
            continue
        best = sub.loc[sub["loss"].idxmax()]
        out.append({
            "headline": name,
            "what": what,
            "instances_considered": len(sub),
            "unrepresentable_excluded": n_unrepresentable,
            "loss": float(best["loss"]),
            "loss_pct": 100.0 * float(best["loss"]),
            "benchmark_pct": 100.0 * BENCHMARK,
            "fraction_of_benchmark": float(best["loss"]) / BENCHMARK,
            "sweep": best["sweep"],
            "note": best["note"],
            "n": int(best["n"]),
            "capacity": float(best["capacity"]),
            "capacity_per_user": float(best["capacity_per_user"]),
            "vm_types": best["vm_types"],
            "labels": best["labels"],
            "betas": best["betas"],
            "weights": best["weights"],
            "coverage_opt": float(best["coverage_opt"]),
            "coverage_ne": float(best["coverage_ne"]),
            "inside_observed_range": bool(best["inside_observed_range"]),
            "share_opt_min": float(best["share_opt_min"]),
            "share_opt_max": float(best["share_opt_max"]),
            "share_ne_min": float(best["share_ne_min"]),
            "share_ne_max": float(best["share_ne_max"]),
            "verified": bool(best["verified"]),
        })
    return pd.DataFrame(out)


def summarize(results: Sequence[SweepResult], extra: Sequence[pd.DataFrame] = ()
              ) -> pd.DataFrame:
    """Step 24's summary table: the max loss per sweep against the 0.25 benchmark."""
    rows = []
    frames = [(r.name, r.frame, r.seconds, r.n_full_verify) for r in results]
    for f in extra:
        # An extra frame can hold rows from several sweeps (``exp_refine`` holds one row
        # per refinement), so it is split on its own ``sweep`` column rather than labelled
        # by its first row.
        for name, sub in f.groupby("sweep", sort=True):
            frames.append((str(name), sub, float("nan"),
                           int(sub["verify_full"].sum()) if "verify_full" in sub else 0))
    for name, frame, seconds, n_full in frames:
        if not len(frame):
            continue
        # Instances double precision could not represent carry loss = nan. They stay in
        # the row count and in ``verification_failures`` -- they are failures, and hiding
        # them would be the one thing this project does not do -- but they take part in no
        # maximum, median or bound check: a nan loss is unknown, not zero.
        scored = frame[frame["loss"].notna()]
        base = {
            "sweep": name,
            "instances": len(frame),
            "seconds": seconds,
            "full_verified": n_full,
            "verification_failures": int((~frame["verified"]).sum()),
            "unrepresentable": len(frame) - len(scored),
            "cvxpy_unavailable": (int(frame["cvxpy_unavailable"].fillna(0).sum())
                                  if "cvxpy_unavailable" in frame else 0),
            "benchmark": BENCHMARK,
        }
        if not len(scored):
            rows.append({**base, "max_loss": float("nan"),
                         "all_within_benchmark": True})
            continue
        best = scored.loc[scored["loss"].idxmax()]
        frame = scored
        rows.append({
            **base,
            "max_loss": float(frame["loss"].max()),
            "max_loss_pct": 100.0 * float(frame["loss"].max()),
            "median_loss": float(frame["loss"].median()),
            "min_loss": float(frame["loss"].min()),
            "benchmark": BENCHMARK,
            "max_loss_over_benchmark": float(frame["loss"].max()) / BENCHMARK,
            "all_within_benchmark": bool((frame["loss"] <= BENCHMARK).all()),
            "argmax_n": int(best["n"]),
            "argmax_capacity": float(best["capacity"]),
            "argmax_vm_types": best["vm_types"],
            "argmax_note": best["note"],
            "argmax_labels": best["labels"],
            "argmax_betas": best["betas"],
            "argmax_weights": best["weights"],
            "argmax_coverage_both": float(best["coverage_both"]),
            "rows_inside_observed_range": int(frame["inside_observed_range"].sum()),
        })
    return pd.DataFrame(rows)


# -- the driver ----------------------------------------------------------------


SWEEP_NAMES = ("baseline", "symmetric", "simplex_n2", "simplex_n3", "dirichlet",
               "vm_type", "n_users", "capacity", "extrapolation")


def run_all(sweeps: Sequence[str] = SWEEP_NAMES, *, vm_type: str | None = None,
            dataset: str = DEFAULT_DATASET, max_users: int = MAX_USERS,
            seed: int = SEED, quick: bool = False, write: bool = True,
            log: Callable[[str], None] = print) -> dict[str, pd.DataFrame]:
    """Run the requested sweeps, write one CSV each plus the summary, return the frames.

    ``quick=True`` keeps the shape of every sweep and shrinks the grids and sample counts;
    it is what the end-to-end test runs, and it is not what the committed CSVs come from.

    ``dataset`` selects one of :data:`DATASETS`. Scout is the default and its artifacts
    keep their names; Phase 7's datasets write under a prefix (``c3o_exp_*``,
    ``spec_exp_*``) so no Phase 5 CSV is ever overwritten by a Phase 7 run.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    _, _, prefix = DATASETS[dataset]
    full = admissible(vm_type, dataset=dataset)
    fits = stratified_subset(full, max_users)
    hw = ",".join(sorted({f.vm_type for f in fits}))
    # Quick mode exists so the end-to-end test exercises every code path in seconds; it
    # shrinks the grids, the sample counts and the refinement budget, and the CSVs it
    # writes are explicitly not the reported results.
    nm_maxfev = 200 if quick else None
    log(f"Phase 5 -- experiments on {dataset}/{hw}: {len(fits)} admissible workload "
        f"profiles, baseline C = {default_capacity(fits):g} "
        f"(= n x median r_i, so the equal split is "
        f"{default_capacity(fits) / len(fits):g} nodes/user)")
    log(f"  seed {seed}{'  [QUICK MODE: coarse grids]' if quick else ''}")
    if len(fits) != len(full):
        betas = np.array(sorted(f.beta for f in fits))
        log(f"  capped from {len(full)} admissible profiles to {len(fits)} by "
            f"stratified_subset (see MAX_USERS): beta spans "
            f"[{betas.min():.4f}, {betas.max():.4f}], "
            f"full set [{min(f.beta for f in full):.4f}, "
            f"{max(f.beta for f in full):.4f}]")
    log(f"  observed node counts: "
        f"{[int(q) for q in observed_node_counts(fits)]}")
    log("")

    out: dict[str, pd.DataFrame] = {}
    results: list[SweepResult] = []
    refined: list[dict] = []
    reps: list[dict] = []          # per-user allocation rows for the figures
    weight_sweep_frames: list[pd.DataFrame] = []
    want = set(sweeps)

    def rng_for(name: str) -> np.random.Generator:
        return sweep_rng(name, seed)

    if "baseline" in want:
        res, insts = sweep_baseline(fits, rng=rng_for("baseline"), log=log)
        results.append(res)
        out["exp_baseline"] = res.frame
        base = next(i for i in insts
                    if i.note.startswith("all:") and i.capacity == default_capacity(fits))
        reps += allocation_rows(base, "baseline_equal_weights")

    if "symmetric" in want:
        res, _ = sweep_symmetric(fits, rng=rng_for("symmetric"),
                                 sizes=(2, 3) if quick else (2, 3, 5, len(fits)), log=log)
        results.append(res)
        out["exp_symmetric"] = res.frame
        worst = res.frame["loss"].abs().max()
        log(f"      step 20 sanity: max |L| over {len(res.frame)} symmetric instances = "
            f"{worst:.3e} (expected 0)")

    if "simplex_n2" in want:
        res, insts = sweep_simplex_n2(fits, rng=rng_for("simplex_n2"),
                                      grid=19 if quick else GRID_N2, log=log)
        results.append(res)
        # a_1 is the sweep's own axis; carried explicitly so the figure needs no parsing.
        res.frame["a1"] = [i.weights[0] for i in insts]
        res.frame["a2"] = [i.weights[1] for i in insts]
        out["exp_sweep_n2"] = res.frame
        weight_sweep_frames.append(res.frame)
        refined += refine_best(res, insts, maxfev=nm_maxfev, log=log)
        reps += allocation_rows(insts[int(res.frame["loss"].idxmax())], "max_loss_n2")

    if "simplex_n3" in want:
        res, insts = sweep_simplex_n3(fits, rng=rng_for("simplex_n3"),
                                      grid=8 if quick else GRID_N3_COARSE, log=log)
        results.append(res)
        for k in range(3):
            res.frame[f"a{k + 1}"] = [i.weights[k] for i in insts]
        out["exp_sweep_n3"] = res.frame
        weight_sweep_frames.append(res.frame)
        refined += refine_best(res, insts, maxfev=nm_maxfev, log=log)
        reps += allocation_rows(insts[int(res.frame["loss"].idxmax())], "max_loss_n3")

        # The fine lattice for the heatmap: the winning triple, plus a "typical" triple
        # (the one whose grid maximum is closest to the median over triples) so the figure
        # shows both the extreme and the ordinary case.
        per_triple = res.frame.groupby("labels")["loss"].max()
        winner = str(per_triple.idxmax())
        typical = str((per_triple - per_triple.median()).abs().idxmin())
        chosen = [t for t in dict.fromkeys([winner, typical])]
        by_labels = {";".join(i.labels): i.fits for i in insts}
        fres, finsts = sweep_simplex_n3_fine([by_labels[t] for t in chosen],
                                             rng=rng_for("simplex_n3_fine"),
                                             grid=12 if quick else GRID_N3_FINE, log=log)
        results.append(fres)
        for k in range(3):
            fres.frame[f"a{k + 1}"] = [i.weights[k] for i in finsts]
        out["exp_sweep_n3_fine"] = fres.frame
        log(f"      fine heatmap triples: max-loss {winner!r}, typical {typical!r}")

    capacity_cases: list[CapacityCase] = [
        ("equal_weights", list(fits), np.full(len(fits), 1.0 / len(fits)))
    ]

    if "dirichlet" in want:
        res, insts = sweep_dirichlet(
            fits, rng=rng_for("dirichlet"),
            alphas=(0.3, 1.0) if quick else DIRICHLET_ALPHAS,
            samples=40 if quick else DIRICHLET_SAMPLES, log=log)
        results.append(res)
        out["exp_sweep_dirichlet"] = res.frame
        weight_sweep_frames.append(res.frame)
        # One refinement per workload-set variant, so the "with and without the flagged
        # weak-beta profile" comparison Phase 2 asked for is made at each one's own maximum.
        res.frame["variant"] = [i.note.split(":")[0] for i in insts]
        refined += refine_best(res, insts, group="variant", maxfev=nm_maxfev, log=log)
        for variant in dict.fromkeys(res.frame["variant"]):
            sub = res.frame[res.frame["variant"] == variant]
            idx = int(sub["loss"].idxmax())
            ref = refine_weights(insts[idx], maxfev=nm_maxfev)
            best: Instance = ref["instance"]
            capacity_cases.append((f"max_loss_{variant}", list(best.fits), best.weights))
            reps += allocation_rows(best, f"max_loss_dirichlet_{variant}")

    if "vm_type" in want:
        res, insts = sweep_vm_types(rng=rng_for("vm_type"),
                                    samples=40 if quick else 300,
                                    dataset=dataset, max_users=max_users, log=log)
        results.append(res)
        res.frame["vm"] = res.frame["note"]
        out["exp_sweep_vm_type"] = res.frame
        refined += refine_best(res, insts, group="vm", maxfev=nm_maxfev, log=log)
        reps += allocation_rows(insts[int(res.frame["loss"].idxmax())], "max_loss_vm_type")

    if "n_users" in want:
        res, insts = sweep_n_users(
            fits, rng=rng_for("n_users"),
            subsets_per_n=4 if quick else 20, samples=10 if quick else 50, log=log)
        results.append(res)
        res.frame["n_label"] = res.frame["n"]
        out["exp_sweep_n_users"] = res.frame
        weight_sweep_frames.append(res.frame)
        refined += refine_best(res, insts, group="n_label", maxfev=nm_maxfev, log=log)

    if "capacity" in want:
        res, _ = sweep_capacity(capacity_cases, rng=rng_for("capacity"),
                                n_points=12 if quick else 40, log=log)
        results.append(res)
        out["exp_sweep_capacity"] = res.frame
        for name in dict.fromkeys(res.frame["note"]):
            sub = res.frame[res.frame["note"] == name]
            log(f"      L vs C at {name}: [{sub['loss'].min():.6f}, "
                f"{sub['loss'].max():.6f}] over C in [{sub['capacity'].min():g}, "
                f"{sub['capacity'].max():g}]  (spread "
                f"{sub['loss'].max() - sub['loss'].min():.2e})")

    if "extrapolation" in want:
        res, insts, restricted = sweep_extrapolation(
            weight_sweep_frames, fits, rng=rng_for("extrapolation"),
            subsets_per_n=2 if quick else 6, samples=6 if quick else 20,
            capacities_per_subset=2 if quick else 3, log=log)
        results.append(res)
        res.frame["n_label"] = res.frame["n"]
        out["exp_sweep_extrapolation_search"] = res.frame
        if len(restricted):
            restricted = restricted.copy()
            restricted["sweep"] = "extrapolation_restricted"
            out["exp_sweep_extrapolation_restricted"] = restricted
        feasible = res.frame[res.frame["inside_observed_range"]]
        log(f"      search: {len(feasible)} / {len(res.frame)} instances kept every share "
            f"inside the observed ranges"
            + (f", max L = {feasible['loss'].max():.6f}" if len(feasible) else ""))
        refined += refine_best(res, insts, group="n_label",
                               penalize_extrapolation=True,
                               mask=res.frame["inside_observed_range"].to_numpy(),
                               maxfev=nm_maxfev, log=log)
        if len(feasible):
            reps += allocation_rows(insts[int(feasible["loss"].idxmax())],
                                    "max_loss_no_extrapolation")

    if refined:
        out["exp_refine"] = pd.DataFrame(refined)
    if reps:
        out["exp_allocations"] = pd.DataFrame(reps)

    extra = [out[k] for k in ("exp_refine", "exp_sweep_extrapolation_restricted")
             if k in out]
    summary = summarize(results, extra=extra)
    out["exp_summary"] = summary

    instance_frames = [r.frame for r in results] + extra
    head = headline(instance_frames, hw, default_capacity(fits), len(fits))
    if len(head):
        out["exp_headline"] = head

    log("")
    log("== Summary: largest loss found per sweep, against the 25% benchmark ==")
    cols = ["sweep", "instances", "max_loss", "max_loss_pct", "median_loss",
            "max_loss_over_benchmark", "verification_failures", "argmax_n",
            "argmax_coverage_both"]
    with pd.option_context("display.width", 200, "display.float_format",
                           lambda v: f"{v:.6g}"):
        log(summary[cols].to_string(index=False))
    log("")
    log(f"  instances evaluated           {int(summary['instances'].sum())}")
    log(f"  verification failures         {int(summary['verification_failures'].sum())}")
    log(f"  all losses within [0, {BENCHMARK}]  "
        f"{bool(summary['all_within_benchmark'].all())}")

    log("")
    log(f"== Headline: efficiency loss against the "
        f"{100 * BENCHMARK:.0f}% Johari-Tsitsiklis benchmark ==")
    for _, r in head.iterrows():
        if not np.isfinite(r["loss"]):
            log(f"  {r['headline']:<26} none found ({r['what']})")
            continue
        log(f"  {r['headline']:<26} L = {r['loss']:.6f} = {r['loss_pct']:6.2f}%  "
            f"({r['fraction_of_benchmark']:5.1%} of the benchmark)  "
            f"over {r['instances_considered']} instance(s)")
        log(f"  {'':<26} {r['what']}")
        log(f"  {'':<26} n = {int(r['n'])}, C = {r['capacity']:g} "
            f"({r['capacity_per_user']:g} nodes/user), {r['vm_types']}, "
            f"sweep {r['sweep']}{(' [' + str(r['note']) + ']') if r['note'] else ''}")
        log(f"  {'':<26} coverage: OPT {r['coverage_opt']:.2f}, NE {r['coverage_ne']:.2f}"
            + ("  (no extrapolation)" if r["inside_observed_range"]
               else "  (relies on extrapolation)"))
        log(f"  {'':<26} betas   {r['betas']}")
        log(f"  {'':<26} weights {r['weights']}")
    log("")
    log("  Every number above is the largest loss among the TESTED instances -- a search")
    log("  over a finite set of weight vectors, workload subsets, capacities and instance")
    log("  types, not a proof of a worst case. The 25% is the proved bound, and every one")
    log(f"  of the {int(summary['instances'].sum())} instances was checked against it.")

    if write:
        RESULTS.mkdir(exist_ok=True)
        log("")
        for name, frame in out.items():
            # The grid sweeps run to tens of thousands of rows; gzipped they are ~6x
            # smaller, and `pandas.read_csv` opens them transparently by extension, so
            # nothing downstream has to know. Small frames stay plain text so they can be
            # read with `head`.
            # Gzip on either rule: too many rows, or too many bytes. The byte rule is
            # there for Phase 7 -- C3O's `labels` column is a job name plus its whole
            # input-parameter setting, so a 2000-row C3O sweep is 3 MB where the same
            # 2000 Scout rows are 300 KB, and the row rule alone would leave it plain.
            # No Scout artifact crosses the byte threshold (its largest plain CSV is
            # exp_headroom.csv at 249 KB), so Phase 5's file names are unchanged.
            text = frame.to_csv(index=False, float_format="%.10g")
            gz = len(frame) > LARGE_CSV_ROWS or len(text.encode()) > LARGE_CSV_BYTES
            path = RESULTS / f"{prefix}{name}.csv{'.gz' if gz else ''}"
            if gz:
                frame.to_csv(path, index=False, float_format="%.10g")
            else:
                path.write_text(text)
            log(f"  wrote results/{path.name} ({len(frame)} rows, "
                f"{path.stat().st_size / 1024:.0f} KB"
                + (", gzipped" if gz else "") + ")")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5: the experiments.")
    ap.add_argument("--all", action="store_true", help="run every sweep")
    ap.add_argument("--sweep", action="append", default=[], choices=SWEEP_NAMES,
                    help="run only this sweep (repeatable)")
    ap.add_argument("--list", action="store_true", help="list the sweep names and exit")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASETS),
                    help=f"which measured dataset to run on (default: {DEFAULT_DATASET})")
    ap.add_argument("--vm-type", default=None,
                    help="hardware configuration within the dataset "
                         "(default: the dataset's own)")
    ap.add_argument("--max-users", type=int, default=MAX_USERS,
                    help=f"cap on the workload-set size (default: {MAX_USERS})")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quick", action="store_true",
                    help="coarse grids and small samples (smoke test, not for results)")
    ap.add_argument("--no-write", action="store_true", help="print only, write no CSVs")
    args = ap.parse_args()

    if args.list:
        print("\n".join(SWEEP_NAMES))
        return
    sweeps = tuple(args.sweep) if args.sweep else SWEEP_NAMES
    if not args.all and not args.sweep:
        ap.error("pass --all to run every sweep, or --sweep NAME (repeatable)")

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.perf_counter()
    run_all(sweeps, vm_type=args.vm_type, dataset=args.dataset,
            max_users=args.max_users, seed=args.seed, quick=args.quick,
            write=not args.no_write, log=log)
    log("")
    log(f"total wall clock: {time.perf_counter() - t0:.1f}s")
    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        prefix = DATASETS[args.dataset][2]
        name = f"{prefix}experiments_log.txt"
        (RESULTS / name).write_text("\n".join(lines) + "\n")
        print(f"\nWrote results/{name}")


if __name__ == "__main__":
    main()
