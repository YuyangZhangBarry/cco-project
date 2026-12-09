"""Phase 6, step 25: how much of the 25% the valuation family itself admits.

Phase 5 reports a largest loss found of ``17.78%``, i.e. 71% of the Johari-Tsitsiklis
benchmark. That number is ambiguous on its own. It could mean *measured workloads get most
of the way to the worst case*, or merely *the Phase 5 search got 71% of the way*. This
module settles which, by asking what the valuation family

    v_i(x) = a_i (x / r_i) ** beta_i ,     0 < beta_i < 1

itself admits when ``beta`` is **free** rather than fitted, and then by re-running the same
search with ``beta`` capped at the largest exponent Scout's fits actually produce.

**Four searches**, all of them searches and reported as such:

``family_ceiling``
    The family's own ceiling, at a **common** exponent: a grid over ``(n, beta)``, each
    cell maximizing ``L`` over the weight simplex. The maximizing weight vector found is
    always *one big user and ``n-1`` equal small ones* (:func:`ceiling_common_beta`
    searches the group size ``k`` and Nelder-Mead on the full simplex never improves on
    ``k = 1``), which is also the shape of the Johari-Tsitsiklis worst case.

``linear_limit``
    The ``beta -> 1`` edge of that grid, in **closed form**. Direct solving stops at
    ``beta = 0.998`` for arithmetic reasons given in :data:`BETA_MAX_SOLVED`, so the limit
    is derived instead (:func:`linear_limit`) and the solved rows at ``0.998`` are reported
    against it. The limit is ``1/4 - Theta(1/n)``: the family's supremum is the full
    ``25%``, approached only as ``beta -> 1`` *and* ``n -> inf``, and attained nowhere.

``fitted_caps``
    The ceiling at the exponents the data permits: ``beta <= 0.9724`` (the largest fit
    anywhere in Scout), ``<= 0.9398`` (the largest on the instance types whose measured
    node counts span 4-48), ``<= 0.8557`` (the largest on the default ``r4.large``). This
    is what ``17.78%`` must be read against.

``fitted_vectors``
    The same weight search run on each instance type's **actual fitted exponent vector**,
    which is an independent re-derivation of the Phase 5 per-type maxima from a different
    starting procedure. It is the piece that separates "the search fell short" from "the
    workloads fall short": if this reproduces Phase 5's numbers, the Phase 5 search was
    effectively exhaustive and the remaining gap belongs to the data.

``window``
    All of the above with **extrapolation off**, so the ``6.88%`` of Phase 5 gets the same
    treatment as the ``17.78%``: every share of both allocations is required to lie inside
    the measured node-count window (:data:`WINDOW_LO`, :data:`WINDOW_HI`). The search is
    posed in *share* space -- pick the allocation inside the window, solve back for the
    weights that make it optimal (:func:`weights_for_target_optimum`) -- which is the same
    trick :mod:`src.experiments` uses for its constrained sweep.

**Everything here is synthetic on purpose**, and works with :class:`src.valuations.Valuation`
plus :func:`src.central.solve_central` and :func:`src.nash.solve_nash` directly rather than
with :class:`src.experiments.Instance`, which is tied to real ``WorkloadFit``s. Two facts
make the synthetic instances comparable to the fitted ones anyway:

* **``r_i`` does not restrict the search.** ``a_i`` and ``r_i`` enter ``v_i`` only through
  ``A_i = a_i r_i**(-beta_i)``, so maximizing over the weight simplex at a fixed ``r``
  covers exactly the same set of valuation profiles as maximizing over both. Every
  synthetic user therefore gets :data:`R_REF`, and a test pins the invariance.
* **Capacity follows the project's ``C = n q`` rule** with ``q = `` :data:`CAPACITY_PER_USER`
  nodes per user, so a synthetic cell sits at the same capacity as the Phase 5 baseline for
  that ``n``. At a common exponent ``L`` is provably independent of ``C`` (Phase 4), so for
  three of the four searches this is a free choice; for ``fitted_vectors``, whose exponents
  are heterogeneous, it is the capacity the Phase 5 sweep it is being compared against used,
  which is what makes that comparison like-for-like. (Phase 5 established separately that
  ``L`` moves by ``2e-3`` over a 12x range of ``C`` even then.) The ``window`` search is the
  exception: there the capacity is an output, fixed by the allocation the search picks.

Every **recorded** row is verified through :func:`src.verify.verify_instance` exactly as the
Phase 5 sweeps are -- the full check, since there are a few hundred rows and not sixty
thousand. The thousands of intermediate evaluations a Nelder-Mead or a bisection makes are
search steps, not results, and are no more verified here than in Phase 5's refinement.

Usage:
    python -m src.headroom --all             # four searches, exp_headroom.csv, the log
    python -m src.headroom --all --quick     # same shape, coarse grids (smoke test)
    python -m src.headroom --search family_ceiling --search window
    python -m src.headroom --list
"""

from __future__ import annotations

import argparse
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from src.central import solve_central
from src.experiments import (
    COVERAGE_PENALTY,
    DATASETS,
    DEFAULT_DATASET,
    MAX_USERS,
    NM_FATOL,
    NM_XATOL,
    Z_MAX,
    admissible,
    stratified_subset,
    _weights_from_z,
    _z_from_weights,
)
from src.nash import solve_nash
from src.scout_data import DEFAULT_VM_TYPE, fit_all
from src.valuations import Valuation, efficiency_loss
from src.verify import LOSS_HI, SCALE_FACTORS, Verification, verify_instance

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: Base seed, in the Phase 5 style: each search draws from ``(SEED, crc32(name))`` so it
#: can be run on its own, in any order, and reproduce the rows it contributed.
SEED = 20261208

#: The Johari-Tsitsiklis reference line every row is reported against.
BENCHMARK = LOSS_HI

#: Reference node count given to every synthetic user. Arbitrary by the ``A_i = a_i
#: r_i**(-beta_i)`` argument in the module docstring -- 4 is ``median_i r_i`` on the
#: default instance type, which is the number Phases 3-5 report at.
R_REF = 4.0

#: Nodes per user, so a synthetic cell at ``n`` users sits at ``C = n * 4`` -- the Phase 5
#: baseline capacity rule, and the capacity its ``n_users`` sweep used at each ``n``.
CAPACITY_PER_USER = 4.0

#: The exponent grid. Stops at :data:`BETA_MAX_SOLVED`; the ``beta -> 1`` edge is reached
#: in closed form by :func:`linear_limit` instead of by solving.
BETA_GRID: tuple[float, ...] = (
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998,
)

#: The user-count grid. Beyond ``n = 12`` no instance type has enough admissible profiles
#: to supply the users, so those rows are purely about the family, not about Scout; they
#: are what shows the ``1/n`` approach to the benchmark.
N_GRID: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 50, 100)

#: **The arithmetic limit on how close to linear the solvers can go.** At a common
#: exponent the optimum's share ratio is the weight ratio raised to ``1/(1 - beta)``, so at
#: the loss-maximizing ratio ``R* ~ 2`` (see :func:`linear_limit`) the smallest optimal
#: share is about ``R***(-1/(1-beta))`` of the largest: ``4e-192`` of ``C`` at
#: ``beta = 0.998``, ``7e-256`` at ``0.9985``, and **exactly zero** at ``0.999``, where
#: :func:`src.verify.verify_instance` duly fails the instance on ``opt_positive`` and
#: reports an infinite KKT residual (measured at ``n = 2, 3, 5``; larger ``n`` has a smaller
#: ``R*`` and survives a little further). That is underflow in the KKT allocation map
#: itself, not a solver defect, and no tolerance can repair it: the quantity being
#: represented is below ``DBL_MIN``. Hence ``0.998`` as the last exponent anything is
#: *solved* at, and a closed form for the limit.
BETA_MAX_SOLVED = 0.998

#: Lower bound for a *free* exponent in the window search. Well below the smallest
#: admissible fit anywhere in Scout (``0.0661``, ``r4.large: lr/spark/bigdata``), so it is
#: there to keep the parameterization finite rather than to constrain anything; the optima
#: found are interior at ``0.54-0.79``.
BETA_FREE_LO = 0.01

#: Largest group size :func:`ceiling_common_beta` enumerates when it is asked to
#: corroborate. ``k`` is the number of users sharing the *big* weight, and the finding is
#: that ``k = 1`` wins in **every** cell tested -- by 2.5 points over ``k = 2`` at
#: ``n = 12, beta = 0.972``, and never by less -- so the unsampled cells search ``k = 1``
#: only. Enumerating it everywhere would multiply the grid's cost by up to ``K_SEARCH_MAX``.
K_SEARCH_MAX = 6

#: Dimension beyond which the full-simplex Nelder-Mead corroboration is not run, and would
#: not mean anything if it were: a 3000-evaluation simplex method in 99 dimensions has not
#: explored its neighbourhood, so a null result from it would be evidence of nothing. Below
#: this it converges from the structured point in 69-575 evaluations without moving it.
CORROBORATE_MAX_N = 12

#: Bracket for the log weight ratio. Same cap as the Phase 5 refinement
#: (:data:`src.experiments.Z_MAX`), and for the same reason: beyond ``e**25`` the inner
#: bracket of :func:`src.nash.solve_nash` fails outright rather than returning a wrong
#: answer. The ratios the searches actually want are between ``e**0.07`` and ``e**2.9``.
RATIO_LOG_MAX = Z_MAX

#: Points in the pre-scan that brackets the one-dimensional ratio search. The objective is
#: smooth and single-peaked in ``log ratio`` in every cell inspected, and the ratios the
#: searches want are between ``e**0.07`` and ``e**2.9``, so a 24-point log-spaced scan
#: brackets the peak and the Brent polish (``xatol = 1e-10``) resolves it. Raising it to 60
#: moves no reported loss in its tenth decimal and triples the cost of the grid.
RATIO_SCAN_POINTS = 24

#: The measured node-count window, for the extrapolation-off search. ``[4, 48]`` is the
#: widest any instance type offers -- ``c4.large``, ``m4.large`` and ``r4.large`` all span
#: it, and the narrower types (``[4, 24]``, ``[4, 12]``) can only do worse -- so using it
#: for every synthetic user makes the constrained ceiling an upper bound for all nine. It
#: is also slightly *more* generous than the Phase 5 constrained sweep, which holds each
#: user to its own range (``min X_i`` is 6, not 4, for three profiles).
WINDOW_LO, WINDOW_HI = 4.0, 48.0

#: Nelder-Mead budgets. The **discovery** budget is for :func:`max_over_weights`, which has
#: to find the maximum over a real exponent vector's simplex and genuinely needs it (at
#: ``n = 12`` it walks from ``0.1579`` to ``0.1785`` in ~500-2800 evaluations). The
#: **corroboration** budget is for confirming a structured point is a local maximum, which
#: needs an order of magnitude less: the measured improvement over every cell tested is
#: ``-3.6e-14``, i.e. none, and every corroboration run converged inside the budget.
NM_MAXFEV_PER_USER = 250
NM_MAXFEV_CAP = 3000
CORROBORATE_MAXFEV_PER_USER = 80
CORROBORATE_MAXFEV_CAP = 1200

#: Fraction of cells that get corroborated: the group size ``k`` enumerated and
#: Nelder-Mead run over the full simplex (``family_ceiling``, ``fitted_caps``) or over all
#: ``2n`` window parameters (``window``). The corroboration costs 10-40x the structured
#: search it is checking, which is the only reason it is sampled rather than universal;
#: whether a row got it is on the row, so no row claims a check it did not get.
CORROBORATE_RATE = 0.25

#: Exponent caps the window search runs at. Not all nine instance types: the constrained
#: ceiling moves by 0.012 across the whole range of fitted caps (``0.0686`` to ``0.0791``
#: at ``n = 2``), so the four that carry an argument are enough -- the default type, the
#: steepest type whose measured range spans 4-48 nodes, the steepest type anywhere, and
#: the family's own solvable edge.
WINDOW_BETA_CAPS: tuple[str, ...] = ("r4.large", "m4.large", "m4.2xlarge")

#: Group sizes the window corner search enumerates. ``k = 1`` wins in every cell tested
#: except ``n = 12`` at ``beta <= 0.9724``, where ``k = 2`` wins by ``1.6e-04``; three is
#: therefore comfortably past where it matters, and the full ``2n``-dimensional
#: corroboration is free to move off the corner entirely if anything is there.
WINDOW_K_MAX = 3


def search_rng(name: str, seed: int = SEED) -> np.random.Generator:
    """The generator a named search draws from: ``(seed, crc32(name))``.

    Same rule and same reason as :func:`src.experiments.sweep_rng` -- ``crc32`` rather than
    ``hash``, because Python salts string hashing per process.
    """
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


# -- the synthetic family ------------------------------------------------------


def synthetic(betas: Sequence[float], weights: Sequence[float], *,
              r_ref: float = R_REF) -> list[Valuation]:
    """``n`` synthetic users with the given exponents and weights, all sharing ``r_ref``."""
    betas = np.asarray(betas, dtype=float)
    a = np.asarray(weights, dtype=float)
    if betas.shape != a.shape or betas.ndim != 1 or betas.size < 2:
        raise ValueError(
            f"need matching 1-D exponent and weight vectors with n >= 2, got "
            f"{betas.shape} and {a.shape}"
        )
    a = a / a.sum()
    return [Valuation(a=float(ai), beta=float(b), r_ref=float(r_ref), label=f"u{i}")
            for i, (b, ai) in enumerate(zip(betas, a))]


def capacity_for(n: int) -> float:
    """``C = n q`` with ``q = `` :data:`CAPACITY_PER_USER` nodes per user."""
    return float(n) * CAPACITY_PER_USER


def group_weights(n: int, k: int, log_ratio: float) -> np.ndarray:
    """``k`` users at weight ``e**log_ratio``, the other ``n - k`` at 1, normalized."""
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < n, got k={k}, n={n}")
    log_a = np.zeros(n)
    log_a[:k] = float(np.clip(log_ratio, -RATIO_LOG_MAX, RATIO_LOG_MAX))
    log_a -= log_a.max()
    a = np.exp(log_a)
    return a / a.sum()


#: Log-weight given to a user outside the carrying subset in :func:`subset_weights`:
#: ``e**-20`` of the big weight, which is far enough onto the simplex boundary that the
#: user has left the instance (its share is ``1e-9`` of ``C`` or less) and still a clear
#: 5 units inside :data:`RATIO_LOG_MAX`. The margin matters: a start placed *on* the cap
#: has those coordinates clipped by :func:`src.experiments._z_from_weights`, so the
#: Nelder-Mead refinement that follows cannot move them, and it then misses up to
#: ``2.9e-04`` of loss at ``n = 12``.
SUBSET_LOG_OUTSIDE = -20.0


def subset_weights(n: int, subset: Sequence[int], log_ratio: float,
                   log_outside: float = SUBSET_LOG_OUTSIDE) -> np.ndarray:
    """``subset[0]`` big, the rest of ``subset`` at 1, everyone outside negligible.

    The shape both Phase 5 maxima have: a handful of users carrying all the weight, one of
    them several times the others, and the rest pushed onto the simplex boundary where they
    have effectively left the instance. Searching it directly is what lets
    :func:`max_over_weights` find in 500 evaluations what Nelder-Mead on the full simplex
    needs 3000 for (and, at ``n = 12``, does not reliably find at all).
    """
    subset = [int(i) for i in subset]
    if not subset or len(set(subset)) != len(subset) or not all(0 <= i < n for i in subset):
        raise ValueError(f"subset must be distinct indices in [0, {n}), got {subset}")
    log_a = np.full(n, float(log_outside))
    log_a[subset] = 0.0
    log_a[subset[0]] = float(np.clip(log_ratio, -RATIO_LOG_MAX, RATIO_LOG_MAX))
    log_a -= log_a.max()
    a = np.exp(log_a)
    return a / a.sum()


def loss_at(betas: Sequence[float], weights: Sequence[float], capacity: float, *,
            r_ref: float = R_REF) -> float:
    """``L`` for one synthetic instance -- the inner loop of every search here."""
    vals = synthetic(betas, weights, r_ref=r_ref)
    return efficiency_loss(vals, solve_nash(vals, capacity).x,
                           solve_central(vals, capacity).x)


def _loss_or_zero(betas: Sequence[float], weights: Sequence[float], capacity: float, *,
                  r_ref: float = R_REF) -> float:
    """``loss_at`` for use inside an optimizer, with solver refusals scored as 0.

    A refusal means the instance is past the arithmetic the Phase 4 solver will stand
    behind (see :data:`BETA_MAX_SOLVED` and :data:`RATIO_LOG_MAX`) -- it raises rather than
    returning a wrong number, which is the behaviour this project wants. Scoring it 0
    steers a maximizer away from the region instead of killing the search, and because the
    *returned* point is re-solved and verified, nothing scored this way can reach a row.
    """
    try:
        return loss_at(betas, weights, capacity, r_ref=r_ref)
    except (RuntimeError, ValueError, FloatingPointError):
        return 0.0


def window_excess(x: Sequence[float], lo: float = WINDOW_LO, hi: float = WINDOW_HI
                  ) -> float:
    """Total log-distance by which shares fall outside ``[lo, hi]``; 0 iff all inside.

    The synthetic counterpart of :func:`src.experiments.coverage`'s ``excess_log``, with one
    window shared by every user instead of one per workload. Continuous and zero exactly on
    the feasible set, which is what lets the constrained search be posed as an
    unconstrained one with a :data:`src.experiments.COVERAGE_PENALTY` penalty.
    """
    x = np.maximum(np.asarray(x, dtype=float), 1e-300)
    return float(np.sum(np.where(x < lo, np.log(lo) - np.log(x), 0.0)
                        + np.where(x > hi, np.log(x) - np.log(hi), 0.0)))


def weights_for_target_optimum(betas: Sequence[float], x_target: Sequence[float], *,
                               r_ref: float = R_REF) -> np.ndarray:
    """The weight vector that makes ``x_target`` the centralized optimum.

    KKT stationarity inverted, as in :func:`src.experiments.weights_for_target_optimum`:
    fixing ``lambda = 1`` in ``a_i beta_i r**(-beta_i) x_i**(beta_i - 1) = lambda`` gives

        a_i = r**beta_i * x_i**(1 - beta_i) / beta_i,

    and normalizing is harmless by scale invariance. This is what makes the window search
    tractable -- it searches *allocations* inside the measured window rather than weights
    that might happen to produce one.
    """
    betas = np.asarray(betas, dtype=float)
    x = np.asarray(x_target, dtype=float)
    if x.shape != betas.shape:
        raise ValueError(f"shape mismatch: betas {betas.shape}, target {x.shape}")
    if np.any(x <= 0.0) or not np.all(np.isfinite(x)):
        raise ValueError(f"target shares must be finite and positive, got {x}")
    log_a = betas * np.log(r_ref) + (1.0 - betas) * np.log(x) - np.log(betas)
    log_a -= log_a.max()
    a = np.exp(log_a)
    return a / a.sum()


# -- the beta -> 1 limit, in closed form ---------------------------------------


def linear_limit(n: int) -> dict:
    """The ``beta -> 1`` ceiling at ``n`` users, and the weight ratio that attains it.

    In the limit ``v_i`` is linear, ``v_i(x) = A_i x``, which is the Johari-Tsitsiklis
    worst-case ingredient and the one case the solvers here cannot reach (see
    :data:`BETA_MAX_SOLVED`). With one user at weight ``R > 1`` and ``m = n - 1`` users at
    1, writing ``s_i = x_i / C``:

    * the optimum gives everything to the largest ``A_i``, so ``W_OPT = R C``;
    * the equilibrium FOC ``v_i'(x_i)(1 - s_i) = p`` reads ``R(1 - s_1) = p`` and
      ``1 - s_j = p``, and ``sum_i s_i = 1`` then gives ``p = R m / (R m + 1)``,
      ``s_1 = ((R - 1) m + 1) / (R m + 1)`` and ``s_j = 1 / (R m + 1)``.

    Substituting and simplifying collapses to one line,

        L(R) = m (R - 1) / ( R (m R + 1) ) ,

    whose derivative vanishes at ``m R**2 - 2 m R - 1 = 0``, i.e. at

        R* = 1 + sqrt(1 + 1/m) ,      L* = m t / ( (1 + t) (m (1 + t) + 1) ),  t = R* - 1.

    At ``n = 2`` that is ``R* = 1 + sqrt 2`` and ``L* = 3 - 2 sqrt 2 = 17.157%`` -- the
    exact value the ``n = 2`` closed form of :mod:`src.analysis` approaches. As
    ``n -> inf``, ``t -> 1`` and ``L* -> 1/4`` from below, at rate ``Theta(1/n)``: the
    family's supremum is the full benchmark, and the ``n`` deficit closes slowly.

    Nothing is solved here, so nothing is verified here; the solved rows at
    ``beta = 0.998`` are what corroborate it (they come in ``2.9e-04`` to ``5.2e-04`` below,
    and closer as ``beta`` rises).
    """
    if int(n) < 2:
        raise ValueError(f"need n >= 2, got {n}")
    m = float(int(n) - 1)
    t = float(np.sqrt(1.0 + 1.0 / m))
    return {
        "n": int(n),
        "loss": m * t / ((1.0 + t) * (m * (1.0 + t) + 1.0)),
        "ratio": 1.0 + t,
        "log_ratio": float(np.log1p(t)),
    }


# -- one-dimensional ratio search ----------------------------------------------


def max_over_ratio(betas: Sequence[float], capacity: float, weight_fn: Callable,
                   *, r_ref: float = R_REF, scan_points: int = RATIO_SCAN_POINTS
                   ) -> tuple[float, np.ndarray, float, int]:
    """Maximize ``L`` over one log weight ratio, with ``weight_fn(log_ratio) -> a``.

    Scan then polish: :data:`RATIO_SCAN_POINTS` log-spaced ratios locate the peak, then a
    bounded Brent search on the bracketing interval resolves it. Returns
    ``(L, weights, log_ratio, n_evaluations)``.
    """
    grid = np.concatenate([[0.0], np.geomspace(1e-4, RATIO_LOG_MAX, int(scan_points) - 1)])
    evals = 0

    def objective(log_ratio: float) -> float:
        nonlocal evals
        evals += 1
        return -_loss_or_zero(betas, weight_fn(float(log_ratio)), capacity, r_ref=r_ref)

    scanned = np.array([objective(g) for g in grid])
    i = int(np.argmin(scanned))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(objective, bounds=(float(lo), float(hi)), method="bounded",
                          options={"xatol": 1e-10})
    log_ratio = float(res.x)
    return -float(res.fun), weight_fn(log_ratio), log_ratio, evals


# -- search 1: the family's ceiling at a common exponent -----------------------


def ceiling_common_beta(n: int, beta: float, *, capacity: float | None = None,
                        r_ref: float = R_REF, corroborate: bool = False) -> dict:
    """Largest ``L`` found over the weight simplex at ``n`` users and a common ``beta``.

    The search is over the two-group family ``group_weights(n, k, log_ratio)``: ``k`` users
    at one weight and ``n - k`` at another, maximized over the one log ratio between them.
    ``k = 1`` always; ``corroborate=True`` additionally enumerates ``k`` up to
    :data:`K_SEARCH_MAX` and, at ``n <=`` :data:`CORROBORATE_MAX_N`, runs Nelder-Mead over
    the whole ``(n-1)``-dimensional simplex from the winner.

    Two things are worth reading off the result rather than only the number: ``k_big`` is 1
    in every corroborated cell, and ``corroboration_gain`` is never positive. Together they
    say the maximizing weight vector in this family is *one big user against ``n - 1``
    equals* -- the Johari-Tsitsiklis worst-case shape, reached here from a valuation family
    fitted to measured workloads.
    """
    n = int(n)
    if n < 2:
        raise ValueError(f"need n >= 2, got {n}")
    capacity = capacity_for(n) if capacity is None else float(capacity)
    betas = np.full(n, float(beta))

    best = (-np.inf, None, np.nan, 1)
    evals = 0
    per_k: dict[int, float] = {}
    k_grid = range(1, min(n, K_SEARCH_MAX + 1)) if corroborate else (1,)
    for k in k_grid:
        loss, a, log_ratio, used = max_over_ratio(
            betas, capacity, lambda lr, k=k: group_weights(n, k, lr), r_ref=r_ref)
        evals += used
        per_k[k] = loss
        if loss > best[0]:
            best = (loss, a, log_ratio, k)
    loss, a, log_ratio, k_big = best

    gain, nfev = np.nan, 0
    if corroborate and n <= CORROBORATE_MAX_N:
        nm = _refine_weights_nm(
            betas, a, capacity, r_ref=r_ref,
            maxfev=min(CORROBORATE_MAXFEV_CAP, CORROBORATE_MAXFEV_PER_USER * n))
        gain, nfev = nm["loss"] - loss, nm["nfev"]
        if nm["loss"] > loss:
            loss, a = nm["loss"], nm["weights"]
    return {
        "n": n, "beta": float(beta), "capacity": capacity,
        "loss": float(loss), "weights": np.asarray(a, dtype=float),
        "log_ratio": float(log_ratio), "k_big": int(k_big),
        "k_searched": int(len(per_k)),
        "loss_second_best_k": (float(sorted(per_k.values())[-2])
                               if len(per_k) > 1 else float("nan")),
        "ratio_evals": int(evals),
        "corroborated": bool(corroborate),
        "corroboration_gain": float(gain),
        "corroboration_nfev": int(nfev),
    }


def _refine_weights_nm(betas: Sequence[float], weights: Sequence[float], capacity: float,
                       *, r_ref: float = R_REF, maxfev: int | None = None) -> dict:
    """Nelder-Mead on the full weight simplex from ``weights``, in the Phase 5 coordinates.

    The parameterization is :func:`src.experiments._weights_from_z` -- deliberately the
    *same* softmax-with-cap coordinates the Phase 5 refinement used, so that a comparison
    between what this module finds and what Phase 5 found is a comparison of searches and
    not of parameterizations.
    """
    n = len(np.asarray(betas, dtype=float))
    if maxfev is None:
        maxfev = min(NM_MAXFEV_CAP, NM_MAXFEV_PER_USER * n)
    res = minimize(
        lambda z: -_loss_or_zero(betas, _weights_from_z(z), capacity, r_ref=r_ref),
        _z_from_weights(np.asarray(weights, dtype=float)), method="Nelder-Mead",
        options={"maxfev": int(maxfev), "xatol": NM_XATOL, "fatol": NM_FATOL,
                 "disp": False},
    )
    a = _weights_from_z(np.clip(np.asarray(res.x, dtype=float), -Z_MAX, Z_MAX))
    return {"loss": _loss_or_zero(betas, a, capacity, r_ref=r_ref), "weights": a,
            "nfev": int(res.nfev), "maxfev": int(maxfev),
            "converged": bool(res.nfev < maxfev)}


# -- search 2: largest L over weights at a given exponent vector ---------------


def max_over_weights(betas: Sequence[float], capacity: float, *, r_ref: float = R_REF,
                     max_subset: int = 8, maxfev: int | None = None) -> dict:
    """Largest ``L`` found over the weight simplex at a **fixed** exponent vector.

    Used for the ``fitted_vectors`` search, where ``betas`` is an instance type's actual
    fitted exponent vector and the question is whether an independent search reproduces the
    Phase 5 maximum for that type.

    The starts are the :func:`subset_weights` family: for each subset size
    ``k = 2 .. max_subset``, the ``k`` steepest users carry all the weight with the
    steepest of them big, and the rest sit on the simplex boundary. One one-dimensional
    ratio search per ``k``, then Nelder-Mead on the full simplex from the best two. The
    ordering by ``beta`` is not a modelling assumption but a measured one: in both Phase 5
    maxima the surviving users are exactly the steepest ones.
    """
    betas = np.asarray(betas, dtype=float)
    n = betas.size
    if n < 2:
        raise ValueError(f"need n >= 2, got {n}")
    order = list(np.argsort(betas)[::-1])

    candidates: list[tuple[float, np.ndarray, int, float]] = []
    evals = 0
    for k in range(2, min(n, int(max_subset)) + 1):
        loss, a, log_ratio, used = max_over_ratio(
            betas, capacity,
            lambda lr, k=k: subset_weights(n, order[:k], lr), r_ref=r_ref)
        evals += used
        candidates.append((loss, a, k, log_ratio))
    candidates.sort(key=lambda c: -c[0])

    loss_structured, a, k_best, log_ratio = candidates[0]
    best_loss, best_a, nfev = loss_structured, a, 0
    for _, start, _, _ in candidates[:2]:
        nm = _refine_weights_nm(betas, start, capacity, r_ref=r_ref, maxfev=maxfev)
        nfev += nm["nfev"]
        if nm["loss"] > best_loss:
            best_loss, best_a = nm["loss"], nm["weights"]
    # ``k_subset`` and not ``k_big``: here ``k`` is how many users carry weight at all,
    # whereas in :func:`ceiling_common_beta` it is how many share the *big* weight. Two
    # different quantities, so two different column names in the CSV.
    return {
        "loss": float(best_loss), "weights": np.asarray(best_a, dtype=float),
        "loss_structured": float(loss_structured), "k_subset": int(k_best),
        "log_ratio": float(log_ratio), "ratio_evals": int(evals), "nm_nfev": int(nfev),
        "n_effective": int((np.asarray(best_a) >= 1e-6).sum()),
    }


# -- search 3: the ceiling with extrapolation off ------------------------------


def _sigmoid(u: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(u, -30.0, 30.0)))


def _logit(p: np.ndarray | float) -> np.ndarray | float:
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(p / (1.0 - p))


def window_corner(n: int, k: int, lo: float = WINDOW_LO, hi: float = WINDOW_HI
                  ) -> np.ndarray:
    """``k`` users at the top of the measured window, ``n - k`` at the bottom.

    The corner of the box ``[lo, hi]**n``, which is where every constrained maximum found
    sits: the window allows a share ratio of at most ``hi / lo`` (12 on the widest instance
    types), ``L`` is increasing in that ratio over the whole feasible range, so the search
    runs to the boundary and stops.
    """
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < n, got k={k}, n={n}")
    return np.concatenate([np.full(k, float(hi)), np.full(n - k, float(lo))])


def evaluate_in_window(betas: Sequence[float], x_target: Sequence[float], *,
                       r_ref: float = R_REF, lo: float = WINDOW_LO,
                       hi: float = WINDOW_HI) -> dict:
    """Solve the instance whose optimum is ``x_target``, and score the window penalty.

    ``x_target`` fixes the capacity (``C = sum_i x_target_i``) and, through
    :func:`weights_for_target_optimum`, the weights. The optimum is then inside the window
    by construction -- which the returned ``opt_target_rel`` re-checks against the solver
    rather than assuming -- and the only thing that can violate it is the equilibrium, so
    the penalty is effectively on ``x_NE`` alone.
    """
    x_target = np.asarray(x_target, dtype=float)
    capacity = float(x_target.sum())
    a = weights_for_target_optimum(betas, x_target, r_ref=r_ref)
    vals = synthetic(betas, a, r_ref=r_ref)
    opt = solve_central(vals, capacity)
    ne = solve_nash(vals, capacity)
    return {
        "loss": efficiency_loss(vals, ne.x, opt.x),
        "excess": window_excess(opt.x, lo, hi) + window_excess(ne.x, lo, hi),
        "weights": a, "capacity": capacity, "x_opt": opt.x, "x_ne": ne.x,
        "opt_target_rel": float(np.max(np.abs(opt.x - x_target)) / capacity),
    }


def ceiling_in_window(n: int, beta_cap: float, *, lo: float = WINDOW_LO,
                      hi: float = WINDOW_HI, r_ref: float = R_REF,
                      beta_lo: float = BETA_FREE_LO, corroborate: bool = False,
                      maxfev: int | None = None) -> dict:
    """Largest ``L`` found with every share of both allocations inside ``[lo, hi]``.

    Two nested structures, both measured rather than assumed:

    * the optimal allocation sits at a **corner** of the window box
      (:func:`window_corner`), with the group size ``k`` enumerated up to
      :data:`WINDOW_K_MAX`;
    * at that corner the maximizing exponent vector is **two-valued** -- one value on the
      ``k`` big users, one on the rest -- so the free search is two-dimensional whatever
      ``n`` is.

    ``corroborate=True`` then runs Nelder-Mead over all ``2n`` free parameters (``n`` log
    shares inside the box, ``n`` exponents) from that point. Over every cell tested the
    corroboration improves the structured answer by ``-3.6e-14`` or less, i.e. never.

    The constrained ceiling is **not** monotone in ``beta_cap``, and that is the finding,
    not a search artefact: a steep exponent makes the loss per unit of weight asymmetry
    large, but it also makes the *optimum* hyper-sensitive to that asymmetry, and a 12x
    window permits very little of it. At ``n = 8`` and above the best exponent for the
    small users is interior (``0.68``) and for the big one it stops rising at ``0.89``,
    below even ``r4.large``'s cap.
    """
    n = int(n)
    if n < 2:
        raise ValueError(f"need n >= 2, got {n}")
    beta_cap, beta_lo = float(beta_cap), float(beta_lo)

    def two_valued(theta: np.ndarray, k: int) -> np.ndarray:
        b = beta_lo + (beta_cap - beta_lo) * _sigmoid(np.asarray(theta, dtype=float))
        return np.concatenate([np.full(k, b[0]), np.full(n - k, b[1])])

    def penalized(betas: Sequence[float], x: Sequence[float]) -> float:
        try:
            got = evaluate_in_window(betas, x, r_ref=r_ref, lo=lo, hi=hi)
        except (RuntimeError, ValueError, FloatingPointError):
            return 0.0
        return -(got["loss"] - COVERAGE_PENALTY * got["excess"])

    best = (-np.inf, None, None, 1, 0)
    for k in range(1, min(n, WINDOW_K_MAX + 1)):
        x = window_corner(n, k, lo, hi)
        # Two starts: the big user's exponent at the cap with the small ones mid-range,
        # and both at the cap. The optima all have the big exponent at the cap and the
        # small one interior at 0.54-0.79, so the first start is usually already inside
        # the basin; the second exists to find out when it is not.
        for start in ([3.0, 0.0], [3.0, 3.0]):
            res = minimize(lambda th, k=k, x=x: penalized(two_valued(th, k), x),
                           np.array(start, dtype=float), method="Nelder-Mead",
                           options={"maxfev": 300, "xatol": 1e-8, "fatol": 1e-14})
            betas = two_valued(res.x, k)
            got = evaluate_in_window(betas, x, r_ref=r_ref, lo=lo, hi=hi)
            if got["excess"] <= 1e-9 and got["loss"] > best[0]:
                best = (got["loss"], betas, x, k, int(res.nfev))
    loss, betas, x_target, k_big, nfev = best
    if betas is None:
        raise RuntimeError(
            f"no window-feasible point found at n={n}, beta_cap={beta_cap}, "
            f"window [{lo}, {hi}] -- the corner search returned nothing inside"
        )

    gain, nfev_full = np.nan, 0
    if corroborate and n <= CORROBORATE_MAX_N:
        full = _refine_in_window_nm(n, beta_cap, betas, x_target, lo=lo, hi=hi,
                                    r_ref=r_ref, beta_lo=beta_lo, maxfev=maxfev)
        gain, nfev_full = full["loss"] - loss, full["nfev"]
        if full["loss"] > loss:
            loss, betas, x_target = full["loss"], full["betas"], full["x_target"]

    got = evaluate_in_window(betas, x_target, r_ref=r_ref, lo=lo, hi=hi)
    return {
        "n": n, "beta_cap": beta_cap, "loss": float(loss),
        "betas": np.asarray(betas, dtype=float), "weights": got["weights"],
        "capacity": got["capacity"], "x_target": np.asarray(x_target, dtype=float),
        "x_opt": got["x_opt"], "x_ne": got["x_ne"], "excess": got["excess"],
        "opt_target_rel": got["opt_target_rel"], "k_big": int(k_big),
        "corner_nfev": int(nfev), "corroborated": bool(corroborate),
        "corroboration_gain": float(gain), "corroboration_nfev": int(nfev_full),
        "window_lo": float(lo), "window_hi": float(hi),
    }


def _refine_in_window_nm(n: int, beta_cap: float, betas: Sequence[float],
                         x_target: Sequence[float], *, lo: float, hi: float,
                         r_ref: float, beta_lo: float, maxfev: int | None = None) -> dict:
    """Nelder-Mead over all ``2n`` window parameters, from a structured corner point."""
    if maxfev is None:
        maxfev = min(NM_MAXFEV_CAP, NM_MAXFEV_PER_USER * n)
    span = np.log(hi) - np.log(lo)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.exp(np.log(lo) + span * _sigmoid(theta[:n]))
        b = beta_lo + (beta_cap - beta_lo) * _sigmoid(theta[n:])
        return b, x

    theta0 = np.concatenate([
        _logit((np.log(np.asarray(x_target, dtype=float)) - np.log(lo)) / span),
        _logit((np.asarray(betas, dtype=float) - beta_lo) / (beta_cap - beta_lo)),
    ])

    def objective(theta: np.ndarray) -> float:
        b, x = unpack(theta)
        try:
            got = evaluate_in_window(b, x, r_ref=r_ref, lo=lo, hi=hi)
        except (RuntimeError, ValueError, FloatingPointError):
            return 0.0
        return -(got["loss"] - COVERAGE_PENALTY * got["excess"])

    res = minimize(objective, theta0, method="Nelder-Mead",
                   options={"maxfev": int(maxfev), "xatol": 1e-7, "fatol": 1e-13})
    b, x = unpack(np.asarray(res.x, dtype=float))
    got = evaluate_in_window(b, x, r_ref=r_ref, lo=lo, hi=hi)
    return {"loss": got["loss"] if got["excess"] <= 1e-9 else -np.inf,
            "betas": b, "x_target": x, "nfev": int(res.nfev),
            "converged": bool(res.nfev < maxfev)}


# -- rows ----------------------------------------------------------------------


def row(betas: Sequence[float], weights: Sequence[float], capacity: float, *,
        search: str, note: str = "", r_ref: float = R_REF, full_verify: bool = True,
        window: tuple[float, float] | None = None, extra: dict | None = None) -> dict:
    """Solve, verify and describe one synthetic instance -- one CSV row.

    Mirrors :func:`src.experiments.evaluate`: the verification verdict travels on the row,
    the residuals travel with it so a CSV reader can re-check the tolerances, and
    ``verify_failures`` names any check that failed rather than dropping the row.
    """
    betas = np.asarray(betas, dtype=float)
    vals = synthetic(betas, weights, r_ref=r_ref)
    a = np.array([v.a for v in vals])
    capacity = float(capacity)
    opt = solve_central(vals, capacity)
    ne = solve_nash(vals, capacity)
    v: Verification = verify_instance(
        vals, capacity, opt, ne,
        cvxpy=full_verify, deviation=full_verify,
        scale_factors=SCALE_FACTORS if full_verify else (),
    )

    lo, hi = window if window is not None else (WINDOW_LO, WINDOW_HI)
    excess = window_excess(opt.x, lo, hi) + window_excess(ne.x, lo, hi)
    out = {
        "search": search,
        "note": note,
        "source": "solved",
        "n": len(vals),
        "capacity": capacity,
        "capacity_per_user": capacity / len(vals),
        "r_ref": float(r_ref),
        "beta_min": float(betas.min()),
        "beta_max": float(betas.max()),
        "beta_common": float(betas.min()) if betas.min() == betas.max() else np.nan,
        "betas": ";".join(f"{b:.6f}" for b in betas),
        "weights": ";".join(f"{w:.9g}" for w in a),
        "weight_ratio": float(a.max() / a.min()),
        "n_effective": int((a >= 1e-6).sum()),
        "loss": v.metrics["loss"],
        "loss_pct": 100.0 * v.metrics["loss"],
        "benchmark": BENCHMARK,
        "fraction_of_benchmark": v.metrics["loss"] / BENCHMARK,
        "welfare_opt": opt.welfare,
        "welfare_ne": ne.welfare,
        "lambda_star": opt.lam,
        "price_star": ne.price,
        "share_opt_min": float(opt.x.min() / capacity),
        "share_opt_max": float(opt.x.max() / capacity),
        "share_ne_min": float(ne.x.min() / capacity),
        "share_ne_max": float(ne.x.max() / capacity),
        "spread_opt": float(opt.x.max() / opt.x.min()),
        "spread_ne": float(ne.x.max() / ne.x.min()),
        "window_lo": float(lo),
        "window_hi": float(hi),
        "window_excess": excess,
        "inside_window": bool(excess <= 1e-9),
        "opt_capacity_rel": v.metrics["opt_capacity_rel"],
        "ne_capacity_rel": v.metrics["ne_capacity_rel"],
        "kkt_stationarity_rel": v.metrics["kkt_stationarity_rel"],
        "ne_foc_rel": v.metrics["ne_foc_rel"],
        "verified": v.passed,
        "verify_full": bool(full_verify),
        "verify_failures": v.failure_summary,
    }
    # ``cvxpy_welfare_rel_diff`` is carried here and not in the Phase 5 rows because this
    # is where it starts to matter: at a near-linear common exponent the conic solver loses
    # accuracy against the KKT point, and the diagnosis of such a row needs the welfare
    # comparison and its sign, not only the allocation distance.
    for key in ("cvxpy_x_abs_diff_over_c", "cvxpy_welfare_rel_diff", "cvxpy_welfare_gap",
                "max_deviation_gain_rel", "scale_loss_abs_diff", "cvxpy_unavailable"):
        out[key] = v.metrics.get(key, np.nan)
    out["verify_notes"] = " | ".join(v.notes)
    if extra:
        out.update(extra)
    return out


def closed_form_row(n: int, *, search: str, note: str = "") -> dict:
    """A :func:`linear_limit` row, marked as derived and not solved.

    It carries ``source = "closed_form"``, ``verified = False`` and empty residuals, so a
    reader of the CSV can never mistake it for a verified instance. The whole point of the
    row is that the instance it describes cannot be solved in double precision.
    """
    lim = linear_limit(n)
    return {
        "search": search, "note": note, "source": "closed_form",
        "n": int(n), "capacity": capacity_for(n),
        "capacity_per_user": CAPACITY_PER_USER, "r_ref": R_REF,
        "beta_min": 1.0, "beta_max": 1.0, "beta_common": 1.0,
        "betas": "1.000000 (limit)",
        "weights": f"ratio {lim['ratio']:.9g} : 1",
        "weight_ratio": lim["ratio"], "n_effective": int(n),
        "loss": lim["loss"], "loss_pct": 100.0 * lim["loss"],
        "benchmark": BENCHMARK, "fraction_of_benchmark": lim["loss"] / BENCHMARK,
        "k_big": 1, "log_ratio": lim["log_ratio"],
        "verified": False, "verify_full": False,
        "verify_failures": "", "verify_notes": "not solved: beta = 1 limit in closed form",
        "inside_window": False,
    }


# -- Phase 7: the same searches on another dataset -----------------------------


@dataclass(frozen=True)
class Geometry:
    """The three numbers a dataset contributes to an otherwise synthetic search.

    Everything else about these searches is a property of the valuation family, not of any
    dataset -- which is why ``family_ceiling`` and ``linear_limit`` take no geometry at
    all and their rows are the same whichever dataset is being read against them.

    * ``r_ref`` is arbitrary by the ``A_i = a_i r_i**(-beta_i)`` argument in the module
      docstring (a test pins the invariance), and is carried only so a row's shares are
      reported in the same units as that dataset's node counts.
    * ``capacity_per_user`` is **not** arbitrary once the exponents differ: ``L`` is
      capacity-homogeneous only when every ``beta_i`` coincides (Phase 4), so
      ``fitted_vectors`` has to sit at the dataset's own ``C = n q``.
    * ``window`` is what "no extrapolation" means for that dataset, and it is the number
      that differs most: Scout measured 4-48 nodes, C3O 2-12 instances, SPEC MPI2007
      8-800 ranks.
    """

    dataset: str
    r_ref: float
    capacity_per_user: float
    window_lo: float
    window_hi: float
    prefix: str

    def capacity_for(self, n: int) -> float:
        return float(n) * self.capacity_per_user


def geometry_for(dataset: str = DEFAULT_DATASET) -> Geometry:
    """Read :class:`Geometry` off the dataset's own admissible fits.

    Scout's values are also available as the module constants :data:`R_REF`,
    :data:`CAPACITY_PER_USER` and :data:`WINDOW_LO`/:data:`WINDOW_HI`, and a test asserts
    the derived values reproduce them -- so the Phase 6 artifacts are unaffected by this
    being computed rather than hard-coded.
    """
    _, _, prefix = DATASETS[dataset]
    fits = [f for f in _all_fits(dataset) if f.admissible]
    if not fits:
        raise ValueError(f"{dataset}: no admissible fits to take a geometry from")
    return Geometry(
        dataset=dataset,
        # median r_i over the default hardware configuration, as Phase 5's C = n q rule.
        r_ref=float(np.median([f.r_ref for f in admissible(dataset=dataset)])),
        capacity_per_user=float(np.median([f.r_ref for f in admissible(dataset=dataset)])),
        window_lo=float(min(f.nodes.min() for f in fits)),
        window_hi=float(max(f.nodes.max() for f in fits)),
        prefix=prefix,
    )


def _all_fits(dataset: str):
    """Every eligible fit of a dataset, admissible or not."""
    loader, _, _ = DATASETS[dataset]
    return loader(**({"machine_type": None} if dataset == "c3o" else {}))


# -- the searches --------------------------------------------------------------


def vm_types(dataset: str = DEFAULT_DATASET) -> list[str]:
    """A dataset's hardware configurations, as :mod:`src.experiments` sweeps them."""
    return sorted({f.vm_type for f in _all_fits(dataset)})


#: How many hardware configurations the per-configuration searches cover, when a dataset
#: offers more. Scout offers nine instance types, so this is a no-op for it; SPEC MPI2007
#: offers 123 series, and running ``fitted_caps`` and ``fitted_vectors`` on all of them
#: would cost 14x what Phase 6 cost for a list of near-duplicate exponent caps. The nine
#: kept are the **steepest** by ``beta_max``, which is what both searches are about -- the
#: ceiling at the exponents the data permits -- and the full per-configuration exponent
#: table is in ``results/*fit_diagnostics.csv`` either way.
CONFIG_LIMIT = 9


def beta_caps(types: Sequence[str] | None = None,
              dataset: str = DEFAULT_DATASET,
              limit: int | None = CONFIG_LIMIT) -> list[dict]:
    """The largest admissible fitted exponent per instance type, with its node window.

    Read from the Phase 2 fits rather than hard-coded, so the caps the headroom is measured
    against move with the fits if the fits ever change. The tension worth noticing is in
    the two columns together: the steepest exponents in Scout sit on the instance types
    with the *narrowest* measured node ranges (``m4.2xlarge`` reaches ``beta = 0.9724``
    but was only run at 4-12 nodes), so no single instance type offers both.
    """
    out = []
    for vm in (vm_types(dataset) if types is None else types):
        fits = [f for f in _all_fits(dataset) if f.vm_type == vm and f.admissible]
        if len(fits) < 2:
            continue
        if len(fits) > MAX_USERS:
            # Same cap and same reason as the Phase 5 sweeps: a comparison across
            # hardware configurations must not also be a comparison of n.
            fits = stratified_subset(fits, MAX_USERS)
        out.append({
            "vm_type": vm,
            "n": len(fits),
            "beta_max": float(max(f.beta for f in fits)),
            "beta_min": float(min(f.beta for f in fits)),
            "beta_median": float(np.median([f.beta for f in fits])),
            "nodes_lo": float(min(f.nodes.min() for f in fits)),
            "nodes_hi": float(max(f.nodes.max() for f in fits)),
        })
    out = sorted(out, key=lambda d: -d["beta_max"])
    return out if limit is None else out[:limit]


def search_family_ceiling(*, rng: np.random.Generator, quick: bool = False,
                          log: Callable[[str], None] = print) -> list[dict]:
    """The ``(n, beta)`` grid, plus the ``beta -> 1`` closed-form column."""
    betas = BETA_GRID[::4] if quick else BETA_GRID
    ns = N_GRID[::4] if quick else N_GRID
    rows: list[dict] = []
    log(f"  family_ceiling: {len(ns)} user counts x {len(betas)} exponents "
        f"= {len(ns) * len(betas)} cells, common exponent, weights searched")
    for n in ns:
        for beta in betas:
            corroborate = bool(rng.random() < CORROBORATE_RATE)
            got = ceiling_common_beta(n, beta, corroborate=corroborate)
            rows.append(row(
                np.full(n, beta), got["weights"], got["capacity"],
                search="family_ceiling", note=f"n={n},beta={beta:g}",
                extra={k: got[k] for k in (
                    "k_big", "k_searched", "log_ratio", "loss_second_best_k",
                    "ratio_evals", "corroborated", "corroboration_gain",
                    "corroboration_nfev")},
            ))
        best = max(r["loss"] for r in rows if r["n"] == n)
        log(f"    n={n:<4} max over the exponent grid: L = {best:.6f} "
            f"({100 * best / BENCHMARK:.1f}% of the benchmark); "
            f"beta -> 1 limit {linear_limit(n)['loss']:.6f}")
    for n in ns:
        rows.append(closed_form_row(n, search="family_ceiling",
                                    note=f"n={n},beta->1 (closed form)"))
    return rows


def search_fitted_caps(*, rng: np.random.Generator, quick: bool = False,
                       geom: Geometry | None = None,
                       log: Callable[[str], None] = print) -> list[dict]:
    """The ceiling at the exponents the data permits -- the number 17.78% reads against."""
    geom = geom or geometry_for()
    caps = beta_caps(dataset=geom.dataset)
    # The user counts the dataset actually offers, plus small ones for the shape of the
    # curve. The dataset's own counts have to be in here because :mod:`src.analysis`'
    # gap decomposition needs ``M(n, beta_cap)`` at the *same* ``n`` as the configuration
    # it is decomposing -- four of Scout's nine types have 9 or 10, and SPEC MPI2007 has
    # series at 6 and 7. Taking the union keeps Scout's grid exactly as Phase 6 ran it.
    ns = ((2, 12) if quick
          else tuple(sorted({2, 3, 5, 8, 9, 10, 11, 12} | {c["n"] for c in caps})))
    rows: list[dict] = []
    log(f"  fitted_caps: {len(caps)} instance-type exponent caps x {len(ns)} user counts")
    for cap in caps:
        for n in ns:
            got = ceiling_common_beta(n, cap["beta_max"],
                                      capacity=geom.capacity_for(n), r_ref=geom.r_ref,
                                      corroborate=bool(rng.random() < CORROBORATE_RATE))
            rows.append(row(
                np.full(n, cap["beta_max"]), got["weights"], got["capacity"],
                r_ref=geom.r_ref, search="fitted_caps",
                note=f"{cap['vm_type']}:beta<={cap['beta_max']:.4f},n={n}",
                extra={"vm_type": cap["vm_type"], "beta_cap": cap["beta_max"],
                       "vm_n_admissible": cap["n"],
                       "vm_nodes_lo": cap["nodes_lo"], "vm_nodes_hi": cap["nodes_hi"],
                       **{k: got[k] for k in ("k_big", "k_searched", "log_ratio",
                                              "ratio_evals", "corroborated",
                                              "corroboration_gain")}},
            ))
        at_n = {r["n"]: r["loss"] for r in rows if r.get("vm_type") == cap["vm_type"]}
        log(f"    {cap['vm_type']:<11} beta <= {cap['beta_max']:.4f}  "
            + "  ".join(f"n={n}: {at_n[n]:.4f}" for n in ns))
    return rows


def search_fitted_vectors(*, rng: np.random.Generator, quick: bool = False,
                          geom: Geometry | None = None,
                          log: Callable[[str], None] = print) -> list[dict]:
    """The weight search at each instance type's actual fitted exponent vector.

    The comparison column ``phase5_loss`` is read from the committed Phase 5 CSVs (see
    :func:`_phase5_vm_type_maxima`) rather than recomputed. That is the point: this search
    starts somewhere else entirely -- structured subsets of the steepest users rather than
    a Dirichlet sample -- so agreement is evidence about the two searches and not about
    shared code.
    """
    geom = geom or geometry_for()
    phase5 = _phase5_vm_type_maxima(geom.prefix)
    rows: list[dict] = []
    # The same configurations fitted_caps covers, so the two searches are comparable
    # row for row (and, on SPEC MPI2007, so this does not run 123 Nelder-Mead searches).
    all_types = [c["vm_type"] for c in beta_caps(dataset=geom.dataset)]
    types = (all_types[:2] if geom.dataset != DEFAULT_DATASET
             else (DEFAULT_VM_TYPE, "m4.large")) if quick else all_types
    log(f"  fitted_vectors: {len(types)} hardware configurations, fitted exponents, "
        f"weights searched")
    for vm in types:
        fits = [f for f in _all_fits(geom.dataset) if f.vm_type == vm and f.admissible]
        if len(fits) < 2:
            continue
        if len(fits) > MAX_USERS:
            fits = stratified_subset(fits, MAX_USERS)
        betas = np.array([f.beta for f in fits])
        capacity = geom.capacity_for(len(fits))
        got = max_over_weights(betas, capacity, r_ref=geom.r_ref,
                               max_subset=4 if quick else 8)
        ref = phase5.get(vm, float("nan"))
        rows.append(row(
            betas, got["weights"], capacity, r_ref=geom.r_ref,
            search="fitted_vectors", note=vm,
            extra={"vm_type": vm, "beta_cap": float(betas.max()),
                   "labels": ";".join(f.label for f in fits),
                   "phase5_loss": ref, "loss_minus_phase5": got["loss"] - ref,
                   **{k: got[k] for k in ("loss_structured", "k_subset", "log_ratio",
                                          "ratio_evals", "nm_nfev", "n_effective")}},
        ))
        mark = "" if not np.isfinite(ref) else f"  (Phase 5: {ref:.6f}, {got['loss'] - ref:+.2e})"
        log(f"    {vm:<11} n={len(fits):<3} structured {got['loss_structured']:.6f} "
            f"-> {got['loss']:.6f}  n_eff {got['n_effective']}/{len(fits)}{mark}")
    return rows


#: Phase 5 CSVs that carry a per-row ``vm_types`` column and a loss, i.e. everything whose
#: rows can be attributed to one instance type. ``exp_allocations`` is per-user and
#: ``exp_summary``/``exp_headline`` are already aggregates, so they are not in the list.
PHASE5_LOSS_FILES = (
    "exp_baseline.csv", "exp_symmetric.csv", "exp_refine.csv",
    "exp_sweep_capacity.csv", "exp_sweep_dirichlet.csv.gz", "exp_sweep_n2.csv.gz",
    "exp_sweep_n3.csv.gz", "exp_sweep_n3_fine.csv.gz", "exp_sweep_n_users.csv.gz",
    "exp_sweep_vm_type.csv.gz", "exp_sweep_extrapolation_search.csv.gz",
)


def _phase5_vm_type_maxima(prefix: str = "") -> dict[str, float]:
    """Phase 5's largest loss found per instance type, over **every** Phase 5 sweep.

    Not just the ``vm_type`` sweep's refined row: on ``r4.large`` the ``dirichlet`` sweep
    beat it (``0.1582`` against ``0.1525``), and the comparison this search exists to make
    is against the best Phase 5 found anywhere on that workload set, not against one
    sweep's share of it. Missing files are skipped, so the search still runs on a checkout
    whose ``results/`` has not been regenerated.
    """
    best: dict[str, float] = {}
    for name in PHASE5_LOSS_FILES:
        path = RESULTS / f"{prefix}{name}"
        if not path.exists():
            continue
        frame = pd.read_csv(path, usecols=["vm_types", "loss"])
        for vm, loss in frame.groupby("vm_types")["loss"].max().items():
            # Multi-type rows (none at present) would not belong to a single type.
            if "," in str(vm):
                continue
            best[str(vm)] = max(best.get(str(vm), -np.inf), float(loss))
    return best


def search_window(*, rng: np.random.Generator, quick: bool = False,
                  geom: Geometry | None = None,
                  log: Callable[[str], None] = print) -> list[dict]:
    """The ceiling with extrapolation off: every share inside the measured node window."""
    geom = geom or geometry_for()
    caps_all = beta_caps(dataset=geom.dataset)
    by_type = {c["vm_type"]: c["beta_max"] for c in caps_all}
    # Scout's three named types are the ones whose windows span 4-48; for another dataset
    # there is no such list, so the three steepest configurations stand in for it.
    wanted = (WINDOW_BETA_CAPS if geom.dataset == DEFAULT_DATASET
              else tuple(c["vm_type"] for c in caps_all[:3]))
    caps = sorted({round(by_type[vm], 6) for vm in wanted if vm in by_type}
                  | {round(BETA_MAX_SOLVED, 6)})
    ns = (2, 5) if quick else (2, 3, 4, 5, 6, 8, 12)
    rows: list[dict] = []
    log(f"  window: {len(ns)} user counts x {len(caps)} exponent caps, shares held inside "
        f"[{geom.window_lo:g}, {geom.window_hi:g}] nodes")
    for n in ns:
        for cap in caps:
            corroborate = bool(rng.random() < CORROBORATE_RATE)
            got = ceiling_in_window(n, cap, lo=geom.window_lo, hi=geom.window_hi,
                                    r_ref=geom.r_ref, corroborate=corroborate)
            rows.append(row(
                got["betas"], got["weights"], got["capacity"], search="window",
                r_ref=geom.r_ref,
                note=f"n={n},beta<={cap:g}",
                window=(geom.window_lo, geom.window_hi),
                extra={"beta_cap": cap, "k_big": got["k_big"],
                       "corner_nfev": got["corner_nfev"],
                       "opt_target_rel": got["opt_target_rel"],
                       "corroborated": got["corroborated"],
                       "corroboration_gain": got["corroboration_gain"],
                       "corroboration_nfev": got["corroboration_nfev"]},
            ))
        at_cap = {r["beta_cap"]: r["loss"] for r in rows if r["n"] == n}
        log(f"    n={n:<3} " + "  ".join(f"<={c:.4f}: {at_cap[c]:.5f}" for c in caps))
    return rows


# -- the driver ----------------------------------------------------------------


SEARCH_NAMES = ("family_ceiling", "fitted_caps", "fitted_vectors", "window")

_SEARCHES: dict[str, Callable] = {
    "family_ceiling": search_family_ceiling,
    "fitted_caps": search_fitted_caps,
    "fitted_vectors": search_fitted_vectors,
    "window": search_window,
}


#: ``family_ceiling`` is a property of the valuation family with ``beta`` free, so its
#: rows are identical whichever dataset is being read against them. It therefore takes no
#: geometry and is not re-run per dataset.
DATASET_FREE_SEARCHES = ("family_ceiling",)


def run_all(searches: Sequence[str] = SEARCH_NAMES, *, seed: int = SEED,
            dataset: str = DEFAULT_DATASET, quick: bool = False, write: bool = True,
            log: Callable[[str], None] = print) -> pd.DataFrame:
    """Run the requested searches, write ``results/[prefix]exp_headroom.csv``.

    ``dataset`` selects one of :data:`src.experiments.DATASETS`; its geometry (capacity
    rule and measured window) comes from :func:`geometry_for`. Scout is the default and
    writes the Phase 6 artifact under its original name.
    """
    geom = geometry_for(dataset)
    caps = beta_caps(dataset=dataset)
    log("Phase 6, step 25 -- headroom: what the valuation family itself admits")
    log(f"  dataset {dataset}; seed {seed}"
        f"{'  [QUICK MODE: coarse grids]' if quick else ''}; "
        f"synthetic users at r = {geom.r_ref:g}, C = n x {geom.capacity_per_user:g}, "
        f"measured window [{geom.window_lo:g}, {geom.window_hi:g}]")
    log(f"  exponents solved up to beta = {BETA_MAX_SOLVED} "
        f"(beyond it the optimum's smallest share underflows; see BETA_MAX_SOLVED)")
    log(f"  fitted exponent caps: "
        + ", ".join(f"{c['vm_type']} {c['beta_max']:.4f} "
                    f"({c['nodes_lo']:.0f}-{c['nodes_hi']:.0f} nodes)" for c in caps[:3])
        + ", ...")
    log("")

    rows: list[dict] = []
    for name in searches:
        t0 = time.perf_counter()
        kw = {} if name in DATASET_FREE_SEARCHES else {"geom": geom}
        got = _SEARCHES[name](rng=search_rng(name, seed), quick=quick, log=log, **kw)
        rows += got
        solved = [r for r in got if r["source"] == "solved"]
        bad = [r for r in solved if not r["verified"]]
        log(f"    -> {len(got)} rows ({len(solved)} solved, {len(got) - len(solved)} "
            f"closed-form) in {time.perf_counter() - t0:.1f}s; "
            f"max L = {max(r['loss'] for r in got):.6f}; failures {len(bad)}")
        for r in bad[:10]:
            log(f"       *** FAILED verification: n={r['n']} C={r['capacity']:g} "
                f"L={r['loss']:.6g} beta={r['betas']} failed: {r['verify_failures']}")
        if len(bad) > 10:
            log(f"       ... and {len(bad) - 10} more (all rows are in the CSV)")
        log("")

    frame = pd.DataFrame(rows)
    frame.insert(0, "dataset", dataset)
    _report(frame, log=log)
    if write:
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / f"{geom.prefix}exp_headroom.csv"
        frame.to_csv(path, index=False, float_format="%.10g")
        log("")
        log(f"  wrote results/{path.name} ({len(frame)} rows, "
            f"{path.stat().st_size / 1024:.0f} KB)")
    return frame


def _report(frame: pd.DataFrame, *, log: Callable[[str], None] = print) -> None:
    """The findings, read off the frame that is about to be written."""
    solved = frame[frame["source"] == "solved"]
    log("  summary")
    log(f"    rows {len(frame)} ({len(solved)} solved, "
        f"{len(frame) - len(solved)} closed-form); verification failures "
        f"{int((~solved['verified']).sum())}; "
        f"losses outside [0, {BENCHMARK}]: "
        f"{int(((solved['loss'] < -1e-9) | (solved['loss'] > BENCHMARK + 1e-9)).sum())}")

    if "corroborated" in frame:
        # Only the corroborated cells enumerated ``k`` at all, so they are the only ones
        # that carry evidence about which group size wins; the rest searched ``k = 1``
        # because these said it was enough.
        corr = solved[solved["corroborated"].eq(True)]
        common = corr[corr["search"].isin(["family_ceiling", "fitted_caps"])]
        if len(common):
            log(f"    group size: k = 1 won in {int((common['k_big'] == 1).sum())} of "
                f"{len(common)} corroborated common-exponent cells (one big user against "
                f"n-1 equals -- the Johari-Tsitsiklis worst-case shape)")
        g = corr["corroboration_gain"].dropna()
        if len(g):
            log(f"    full-dimensional Nelder-Mead corroboration on {len(g)} cells: best "
                f"improvement {g.max():+.2e} (so the structured family is the maximum)")

    for name, sub in solved.groupby("search", sort=True):
        best = sub.loc[sub["loss"].idxmax()]
        log(f"    {name:<16} largest found {best['loss']:.6f} "
            f"({100 * best['loss'] / BENCHMARK:.1f}% of the benchmark) at n={int(best['n'])}, "
            f"beta in [{best['beta_min']:.4f}, {best['beta_max']:.4f}]")
    log("")
    log("  Every maximum above is the largest loss found among the TESTED instances of the")
    log("  family -- a search, not a proved worst case. The 25% is the proved bound, and")
    log("  every solved row was checked against it.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 6, step 25: the headroom check.")
    ap.add_argument("--all", action="store_true", help="run every search")
    ap.add_argument("--search", action="append", default=[], choices=SEARCH_NAMES,
                    help="run only this search (repeatable)")
    ap.add_argument("--list", action="store_true", help="list the search names and exit")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASETS),
                    help=f"which measured dataset's exponents and window to read "
                         f"against (default: {DEFAULT_DATASET})")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quick", action="store_true",
                    help="coarse grids (smoke test, not for reported results)")
    ap.add_argument("--no-write", action="store_true", help="print only, write nothing")
    args = ap.parse_args()

    if args.list:
        print("\n".join(SEARCH_NAMES))
        return
    if not args.all and not args.search:
        ap.error("pass --all to run every search, or --search NAME (repeatable)")
    searches = tuple(args.search) if args.search else SEARCH_NAMES

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.perf_counter()
    run_all(searches, seed=args.seed, dataset=args.dataset, quick=args.quick,
            write=not args.no_write, log=log)
    log("")
    log(f"total wall clock: {time.perf_counter() - t0:.1f}s")
    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        name = f"{DATASETS[args.dataset][2]}headroom_log.txt"
        (RESULTS / name).write_text("\n".join(lines) + "\n")
        print(f"\nWrote results/{name}")


if __name__ == "__main__":
    main()
