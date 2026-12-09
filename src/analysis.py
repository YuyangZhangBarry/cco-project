"""Phase 6, step 26: why the efficiency loss is where it is.

Phase 5 established *what* the loss is. This module establishes *why*, so the write-up can
explain the result instead of only reporting it next to the benchmark. Three questions,
each with its own committed artifact and each verified like every other instance in the
project.

**(a) The mechanism: demand withholding.** The centralized optimum equalizes marginal
values, ``v_i'(x_i) = lambda``. The equilibrium satisfies ``v_i'(x_i) (1 - x_i/C) = p``,
i.e.

    v_i'(x_i^NE) = p / (1 - s_i^NE) ,       s_i = x_i / C,

so each user's marginal value at the equilibrium sits *above* the common price by a markup
``1/(1 - s_i)`` that is strictly increasing in its own share. The reason is the
proportional rule: a user already holding a large share moves the total bid noticeably when
it bids more, so part of its extra spending goes into raising the price it pays on the share
it already has. It therefore **withholds demand**, and the more it holds the more it
withholds. Two exact consequences, both checked per instance rather than asserted:

* ``p < lambda`` always -- the equilibrium under-prices capacity relative to its social
  marginal value. One line: if ``p >= lambda`` then ``v_i'(x_i^NE) = p/(1 - s_i) > lambda =
  v_i'(x_i^OPT)`` for every ``i``, so every ``x_i^NE < x_i^OPT`` by strict monotonicity of
  ``v_i'``, and the two allocations cannot both sum to ``C``. (Phase 4 recorded the opposite,
  that no inequality holds; ``docs/phase4_nash_equilibrium.md`` now carries the correction.)
* The same comparison per user gives **single crossing**: ``x_i^NE > x_i^OPT`` exactly when
  ``s_i^NE < 1 - p/lambda``. Small users gain, large users lose, and nothing else happens.
* The spread of marginal values is ``max_i v_i' / min_i v_i' = (1 - s_min)/(1 - s_max)`` at
  the equilibrium against exactly 1 at the optimum.

The *allocation* consequence is that ``x_NE`` is a more equal division of capacity than
``x_OPT``: over every instance tested, the sorted share vector of ``x_OPT`` **majorizes**
that of ``x_NE``. Two stronger-sounding versions of that statement are **false**, and the
artifact records how often: ``x_i^NE`` does not always lie between ``x_i^OPT`` and ``C/n``,
and the compression ratio ``x_i^NE / x_i^OPT`` is not monotone in ``x_i^OPT``. Both fail
because the map from marginal value back to share has elasticity ``1/(1 - beta_i)``, which
differs across users, so a steep user and a shallow user with the same optimal share do not
move by the same amount.

**(b) Why ``beta`` sets the magnitude.** At a **common** exponent and ``n = 2`` both
allocations are closed-form and differ in exactly one place, the exponent:

    optimum      x_1/x_2 = Q ** (1 / (1 - beta))
    equilibrium  x_1/x_2 = Q ** (1 / (2 - beta)) ,     Q = (a_1 r_1**-beta)/(a_2 r_2**-beta)

The first is KKT stationarity rearranged; the second comes from the FOC with
``1 - x_1/C = x_2/C``. The gap between the exponents is

    1/(1 - beta) - 1/(2 - beta) = 1 / [ (1 - beta) (2 - beta) ] ,

which is ``0.58`` at ``beta = 0.1``, ``6.1`` at ``beta = 0.856`` and diverges as
``beta -> 1``: the optimum's asymmetry explodes while the equilibrium's stays finite, and
the welfare cost of the difference is the loss. :func:`n2_ceiling` maximizes the resulting
closed form over ``Q`` to give ``L_max(beta)``, the ``n = 2`` ceiling. ``C`` cancels from
it, which is the ``n = 2`` case of Phase 4's capacity-homogeneity result.

That curve is then checked **against the measured sweep** rather than merely plotted: for
every workload pair in Phase 5's ``simplex_n2``, the measured largest loss must lie between
``L_max(min beta_i)`` and ``L_max(max beta_i)``, since a pair with two different exponents
is bracketed by the two common-exponent instances. It does, for all 55 pairs, and tightly
at the steep end -- the analysis validating the experiment instead of restating it.

**(c) The gap to 25%, decomposed.** With :func:`src.headroom.linear_limit` giving the
family's ``beta -> 1`` ceiling ``M(n, 1)`` in closed form and ``results/exp_headroom.csv``
giving ``M(n, beta_cap)``, the distance from the largest loss found to the benchmark splits
into four non-overlapping pieces:

    0.25 - L_found  =  [0.25 - M(n, 1)]            the n deficit
                     + [M(n, 1) - M(n, beta_cap)]  the beta deficit
                     + [M(n, beta_cap) - L_fitted] the beta-spread deficit
                     + [L_fitted - L_found]        what the search missed

The first two are properties of the data -- Scout's fits are bounded away from linear and
no instance type offers more than 12 workloads. The third is the fact that a real workload
set does not consist of twelve copies of its steepest member. The fourth is the only piece
that is about this project's searches, and it is the smallest.

Usage:
    python -m src.analysis --all          # three parts, six CSVs, the log
    python -m src.analysis --all --quick  # coarse grids (smoke test)
    python -m src.analysis --part mechanism
    python -m src.analysis --list
"""

from __future__ import annotations

import argparse
import time
import zlib
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.central import solve_central
from src.experiments import admissible, default_capacity, stratified_subset
from src.headroom import (
    BETA_MAX_SOLVED,
    CAPACITY_PER_USER,
    R_REF,
    beta_caps,
    capacity_for,
    ceiling_in_window,
    linear_limit,
    max_over_weights,
    synthetic,
)
from src.nash import solve_nash
from src.experiments import DATASETS, DEFAULT_DATASET
from src.headroom import Geometry, geometry_for
from src.scout_data import DEFAULT_VM_TYPE
from src.valuations import Valuation, efficiency_loss, from_fits
from src.verify import LOSS_HI, SCALE_FACTORS, verify_instance

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: Base seed, same rule as Phases 5-6: ``(SEED, crc32(part name))``.
SEED = 20261208

#: The Johari-Tsitsiklis reference line.
BENCHMARK = LOSS_HI

#: Exponent grid for the ``n = 2`` ceiling curve ``L_max(beta)``. Dense, because this is
#: the curve ``fig_loss_vs_beta`` draws and the fitted exponents are marked on it; it costs
#: nothing, since every point is a one-dimensional maximization of a closed form.
BETA_CURVE = tuple(np.round(np.concatenate([
    np.arange(0.02, 0.90, 0.02), np.arange(0.90, 0.998, 0.005),
    [BETA_MAX_SOLVED, 0.999, 0.9999],
]), 6))

#: Exponents on the curve whose argmax instance is re-solved and compared with the closed
#: form. Capped at :data:`src.headroom.BETA_MAX_SOLVED` for the reason given there -- past
#: it the optimum's smaller share underflows and there is nothing to compare against.
BETA_CHECK = (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, BETA_MAX_SOLVED)

#: Random instances in the regularity scan of part (a). Enough that the two false claims
#: fail on hundreds of instances rather than on one lucky draw, and cheap: the cheap half
#: of the step-23 verification runs on all of them, the full check on
#: :data:`REGULARITY_FULL_VERIFY` of them.
REGULARITY_INSTANCES = 400
REGULARITY_FULL_VERIFY = 12

#: Bounds on the scan's draw, set by double precision rather than by taste. The optimum's
#: share ratio is the weight ratio raised to ``1/(1 - beta)``, so the pair ``(beta, weight
#: ratio)`` has to satisfy roughly ``log(ratio)/(1 - beta) < 709`` for the smaller shares to
#: be representable at all; at ``e**20`` of weight ratio that means ``beta < 0.97``. Above
#: the boundary the solvers raise -- :func:`src.nash.nash_residuals` on a bid that
#: underflowed to zero, :mod:`src.verify` on an optimum share of exactly 0 -- which is the
#: behaviour the project wants and not something to draw into deliberately. The *ceiling*
#: searches go right up to it on purpose (:data:`src.headroom.BETA_MAX_SOLVED`), because
#: there the weight ratio is ``~2`` and not ``e**20``.
REGULARITY_BETA_MAX = 0.95
REGULARITY_LOG_RATIO_MAX = 20.0

#: Tolerance on the majorization comparison, in units of ``C``. Partial sums of sorted
#: shares are sums of at most ``n`` quantities each known to ~1e-16 of ``C``, so this is
#: four orders of margin, and it is an absolute tolerance because the quantity compared is
#: a share and not a ratio.
MAJORIZATION_TOL = 1e-12

#: Share movement, in units of ``C``, below which a user counts as not having moved between
#: the two allocations. Same scale and same reasoning as :data:`MAJORIZATION_TOL`. Its only
#: job is to keep the degenerate case honest: at a symmetric instance the two allocations
#: are the same point, so no user moves and the single-crossing prediction has nothing to
#: predict.
SHARE_MOVE_TOL = 1e-12


def part_rng(name: str, seed: int = SEED) -> np.random.Generator:
    """``(seed, crc32(name))`` -- the Phase 5 rule, so a part reproduces on its own."""
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


# -- (a) the mechanism ---------------------------------------------------------


def withholding(vals: Sequence[Valuation], capacity: float) -> dict:
    """Both allocations, the markups, the gain/loss threshold and the compression tests.

    Everything here is read off one pair of solutions, so the per-user table and the
    instance-level verdicts cannot disagree with each other.

    The quantities, in the order the write-up uses them:

    ``markup``
        ``1/(1 - s_i^NE)``, the factor by which user ``i``'s marginal value at the
        equilibrium exceeds the price. ``markup_rel`` re-derives it from the solver's own
        ``v_i'`` and ``p`` instead, and ``markup_identity_rel`` is the disagreement between
        the two -- the FOC, re-checked.
    ``threshold``
        ``1 - p/lambda``, which lies in ``(0, 1)`` because ``p < lambda`` (proved in the
        module docstring). User ``i`` gets *more* at the equilibrium than at the optimum
        exactly when ``s_i^NE`` is below it; ``single_crossing_misses`` counts the users
        for which that prediction and the actual sign of ``x_i^NE - x_i^OPT`` disagree, and
        is 0 whenever the two solvers have converged.
    ``majorized``
        Whether the sorted shares of ``x_OPT`` majorize those of ``x_NE``: every partial
        sum of the sorted-descending shares is at least as large at the optimum. This is
        the precise sense in which the equilibrium is a *more equal* division.
    ``betweenness`` / ``ratio_monotone``
        The two stronger claims that do **not** hold in general, carried so the artifact
        records their failure rate rather than the text asserting their absence.
    """
    vals = list(vals)
    capacity = float(capacity)
    opt = solve_central(vals, capacity)
    ne = solve_nash(vals, capacity)
    n = len(vals)
    s_opt, s_ne = opt.x / capacity, ne.x / capacity

    vp_opt = np.array([v.v_prime(float(x)) for v, x in zip(vals, opt.x)])
    vp_ne = np.array([v.v_prime(float(x)) for v, x in zip(vals, ne.x)])
    markup = 1.0 / (1.0 - s_ne)
    threshold = 1.0 - ne.price / opt.lam

    # Users whose share is the same at both points are evidence for neither side of the
    # single-crossing prediction, and at a symmetric instance that is every user: the two
    # allocations coincide, so the sign of ``x_NE - x_OPT`` is rounding noise and the
    # prediction sits exactly on its own threshold. They are counted, not scored.
    moved = np.abs(ne.x - opt.x) / capacity > SHARE_MOVE_TOL
    gains = ne.x > opt.x
    predicted = s_ne < threshold
    order = np.argsort(opt.x)[::-1]
    ratio = (ne.x / opt.x)[order]
    lo = np.minimum(opt.x, capacity / n)
    hi = np.maximum(opt.x, capacity / n)
    cum_opt = np.cumsum(np.sort(s_opt)[::-1])
    cum_ne = np.cumsum(np.sort(s_ne)[::-1])

    return {
        "opt": opt, "ne": ne, "s_opt": s_opt, "s_ne": s_ne,
        "vp_opt": vp_opt, "vp_ne": vp_ne, "markup": markup,
        "markup_identity_rel": float(np.max(np.abs(vp_ne * (1.0 - s_ne) / ne.price - 1.0))),
        "price_below_lambda": bool(ne.price < opt.lam),
        "price_over_lambda": float(ne.price / opt.lam),
        "threshold": float(threshold),
        "single_crossing_misses": int(np.sum(moved & (gains != predicted))),
        "n_unmoved": int((~moved).sum()),
        "marginal_value_spread_ne": float(vp_ne.max() / vp_ne.min()),
        "marginal_value_spread_predicted": float((1.0 - s_ne.min()) / (1.0 - s_ne.max())),
        "marginal_value_spread_opt": float(vp_opt.max() / vp_opt.min()),
        "majorized": bool(np.all(cum_ne <= cum_opt + MAJORIZATION_TOL)),
        "majorization_worst": float(np.max(cum_ne - cum_opt)),
        "share_var_opt": float(s_opt.var()), "share_var_ne": float(s_ne.var()),
        "betweenness": bool(np.all((ne.x >= lo * (1 - 1e-9)) & (ne.x <= hi * (1 + 1e-9)))),
        "ratio_monotone": bool(np.all(np.diff(ratio) >= -1e-12)),
        "n_gainers": int((moved & gains).sum()),
        "loss": efficiency_loss(vals, ne.x, opt.x),
    }


def compression_rows(vals: Sequence[Valuation], capacity: float, *, instance: str,
                     labels: Sequence[str] | None = None) -> list[dict]:
    """Per-user rows for one instance: shares, markups, who gains and by how much."""
    got = withholding(vals, capacity)
    labels = list(labels) if labels is not None else [v.label or f"u{i}"
                                                     for i, v in enumerate(vals)]
    order = np.argsort(got["s_opt"])[::-1]
    rows = []
    for rank, i in enumerate(order):
        rows.append({
            "instance": instance,
            "n": len(vals),
            "capacity": capacity,
            "loss": got["loss"],
            "threshold": got["threshold"],
            "lambda_star": got["opt"].lam,
            "price_star": got["ne"].price,
            "rank_by_share_opt": rank,
            "user": int(i),
            "label": labels[i],
            "beta": vals[i].beta,
            "r_ref": vals[i].r_ref,
            "weight": vals[i].a,
            "x_opt": float(got["opt"].x[i]),
            "x_ne": float(got["ne"].x[i]),
            "share_opt": float(got["s_opt"][i]),
            "share_ne": float(got["s_ne"][i]),
            "share_ratio": float(got["s_ne"][i] / got["s_opt"][i]),
            "markup": float(got["markup"][i]),
            "v_prime_opt": float(got["vp_opt"][i]),
            "v_prime_ne": float(got["vp_ne"][i]),
            "gains_at_equilibrium": bool(got["ne"].x[i] > got["opt"].x[i]),
            "predicted_to_gain": bool(got["s_ne"][i] < got["threshold"]),
            "moved": bool(abs(got["ne"].x[i] - got["opt"].x[i]) / capacity
                          > SHARE_MOVE_TOL),
        })
    return rows


def named_instances(*, quick: bool = False, geom: Geometry | None = None,
                    log: Callable[[str], None] = print
                    ) -> list[tuple[str, list[Valuation], float, list[str]]]:
    """The instances the mechanism table is built on, with why each one is there.

    ``baseline``
        The 11 admissible ``r4.large`` profiles at equal weights and ``C = 44`` -- the
        instance Phases 3, 4 and 5 all report at, built from the **real** fitted ``r_i``,
        so the shares in the table are the ones the rest of the project quotes.
    ``largest_<vm>``
        The loss-maximizing weight vector found at that instance type's fitted exponent
        vector, from :func:`src.headroom.max_over_weights`. These are where the mechanism
        is at its strongest, and the two that matter are the default type and ``m4.large``,
        where the project's largest loss lives.
    ``window_n2``
        The extrapolation-free shape: ``n = 2`` with both shares pinned inside the measured
        node-count window. Included because the mechanism has to explain the ``6.9%`` as
        well as the ``17.8%``.
    ``symmetric``
        Five identical users at equal weights. The null case: no asymmetry, no withholding,
        no loss. It is in the table so the reader can see the mechanism switch off.
    """
    geom = geom or geometry_for()
    out: list[tuple[str, list[Valuation], float, list[str]]] = []

    fits = stratified_subset(admissible(dataset=geom.dataset))
    out.append(("baseline", from_fits(fits), default_capacity(fits),
                [f.label for f in fits]))

    caps = beta_caps(dataset=geom.dataset)
    if geom.dataset == DEFAULT_DATASET:
        # Phase 6's two: the default type and the one the project's largest loss lives on.
        types = (DEFAULT_VM_TYPE,) if quick else (DEFAULT_VM_TYPE, "m4.large")
    else:
        types = tuple(c["vm_type"] for c in caps[:1 if quick else 2])
    for vm in types:
        vm_fits = stratified_subset(admissible(vm, dataset=geom.dataset))
        betas = np.array([f.beta for f in vm_fits])
        capacity = geom.capacity_for(len(vm_fits))
        got = max_over_weights(betas, capacity, r_ref=geom.r_ref,
                               max_subset=4 if quick else 8)
        log(f"    largest_{vm}: searched weights at the fitted exponents, "
            f"L = {got['loss']:.6f} (n_eff {got['n_effective']}/{len(vm_fits)})")
        out.append((f"largest_{vm}", synthetic(betas, got["weights"], r_ref=geom.r_ref),
                    capacity, [f.label for f in vm_fits]))

    default_hw = types[0] if geom.dataset != DEFAULT_DATASET else DEFAULT_VM_TYPE
    cap = max(c["beta_max"] for c in caps if c["vm_type"] == default_hw)
    win = ceiling_in_window(2, cap, lo=geom.window_lo, hi=geom.window_hi,
                            r_ref=geom.r_ref)
    out.append(("window_n2", synthetic(win["betas"], win["weights"], r_ref=geom.r_ref),
                win["capacity"], [f"window u{i}" for i in range(2)]))

    n_sym = 5
    out.append(("symmetric", [Valuation(a=1.0 / n_sym, beta=0.6, r_ref=geom.r_ref,
                                        label=f"identical u{i}") for i in range(n_sym)],
                geom.capacity_for(n_sym), [f"identical u{i}" for i in range(n_sym)]))
    return out


def regularity_rows(*, rng: np.random.Generator, n_instances: int = REGULARITY_INSTANCES,
                    log: Callable[[str], None] = print) -> list[dict]:
    """How often each compression claim holds, over random instances of the family.

    The exponents, the weights and ``n`` are all drawn, with the Dirichlet concentration
    itself drawn from a spread of values -- the point is coverage of the instance space,
    not a prior over it. Each instance gets the cheap half of the step-23 verification
    (feasibility, KKT stationarity, the equilibrium FOC and share rule, the bound) and
    :data:`REGULARITY_FULL_VERIFY` of them get the full check.

    **The draw is bounded to where the solvers stand behind their answer**, which is a
    statement about double precision and not a convenience. The optimum's share ratio is
    the weight ratio raised to ``1/(1 - beta)``, so an unbounded draw produces instances
    whose smaller shares are below ``DBL_MIN``; the solvers then raise (they are built to)
    and the scan would die on them. :data:`REGULARITY_BETA_MAX` and
    :data:`REGULARITY_LOG_RATIO_MAX` keep the draw inside, a refusal is caught and counted
    rather than crashing, and the count is logged -- so a scan that started skipping draws
    could not pass for a complete one.
    """
    full = set(rng.choice(int(n_instances), size=min(REGULARITY_FULL_VERIFY,
                                                     int(n_instances)), replace=False))
    rows: list[dict] = []
    refused = 0
    for t in range(int(n_instances)):
        n = int(rng.integers(2, 13))
        betas = rng.uniform(0.05, REGULARITY_BETA_MAX, n)
        alpha = float(rng.choice([0.2, 0.5, 1.0, 3.0]))
        log_a = np.log(np.maximum(rng.dirichlet(np.full(n, alpha)), 1e-300))
        log_a = np.clip(log_a - log_a.max(), -REGULARITY_LOG_RATIO_MAX, 0.0)
        a = np.exp(log_a)
        vals = synthetic(betas, a / a.sum())
        capacity = capacity_for(n)
        try:
            got = withholding(vals, capacity)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            refused += 1
            log(f"      draw {t} refused by a solver and skipped: {exc}")
            continue
        is_full = t in full
        v = verify_instance(vals, capacity, got["opt"], got["ne"],
                            cvxpy=is_full, deviation=is_full,
                            scale_factors=SCALE_FACTORS if is_full else ())
        rows.append({
            "instance": t, "n": n, "alpha": alpha, "capacity": capacity,
            "beta_min": float(betas.min()), "beta_max": float(betas.max()),
            "weight_ratio": float(a.max() / a.min()),
            "loss": got["loss"],
            "markup_identity_rel": got["markup_identity_rel"],
            "price_below_lambda": got["price_below_lambda"],
            "price_over_lambda": got["price_over_lambda"],
            "threshold": got["threshold"],
            "single_crossing_misses": got["single_crossing_misses"],
            "n_unmoved": got["n_unmoved"],
            "majorized": got["majorized"],
            "majorization_worst": got["majorization_worst"],
            "share_var_opt": got["share_var_opt"],
            "share_var_ne": got["share_var_ne"],
            "variance_falls": bool(got["share_var_ne"] <= got["share_var_opt"]),
            "marginal_value_spread_ne": got["marginal_value_spread_ne"],
            "spread_formula_rel": abs(got["marginal_value_spread_ne"]
                                      / got["marginal_value_spread_predicted"] - 1.0),
            "betweenness": got["betweenness"],
            "ratio_monotone": got["ratio_monotone"],
            "n_gainers": got["n_gainers"],
            "verified": v.passed, "verify_full": is_full,
            "verify_failures": v.failure_summary,
        })
    if refused:
        log(f"      {refused} of {int(n_instances)} draws were refused by a solver and "
            f"are not in the scan (see REGULARITY_BETA_MAX)")
    return rows


def part_mechanism(*, rng: np.random.Generator, quick: bool = False,
                   geom: Geometry | None = None,
                   log: Callable[[str], None] = print) -> dict[str, pd.DataFrame]:
    """Part (a): the per-instance withholding table and the regularity scan."""
    log("  (a) mechanism: demand withholding, v_i'(x_i) = p / (1 - s_i)")
    rows: list[dict] = []
    for name, vals, capacity, labels in named_instances(quick=quick, geom=geom, log=log):
        rows += compression_rows(vals, capacity, instance=name, labels=labels)
        got = withholding(vals, capacity)
        big = np.argsort(got["s_opt"])[::-1][:2]
        log(f"    {name:<18} n={len(vals):<3} L={got['loss']:.6f}  "
            f"p/lambda={got['price_over_lambda']:.4f}  threshold={got['threshold']:.4f}  "
            f"gainers {got['n_gainers']}/{len(vals) - got['n_unmoved']} moved  "
            f"two largest shares {100 * got['s_opt'][big[0]]:.1f}%/"
            f"{100 * got['s_opt'][big[1]]:.1f}% -> {100 * got['s_ne'][big[0]]:.1f}%/"
            f"{100 * got['s_ne'][big[1]]:.1f}%")

    n_reg = min(40, REGULARITY_INSTANCES) if quick else REGULARITY_INSTANCES
    reg = pd.DataFrame(regularity_rows(rng=rng, n_instances=n_reg, log=log))
    log(f"    regularity over {len(reg)} random instances "
        f"({int(reg['verify_full'].sum())} fully verified, "
        f"{int((~reg['verified']).sum())} verification failures):")
    for claim, col in (("the FOC markup identity", "markup_identity_rel"),
                       ("the marginal-value spread formula", "spread_formula_rel")):
        log(f"      {claim:<36} worst relative residual {reg[col].max():.2e}")
    for claim, col in (("p < lambda", "price_below_lambda"),
                       ("single crossing at 1 - p/lambda",
                        "single_crossing_misses"),
                       ("x_OPT majorizes x_NE", "majorized"),
                       ("share variance falls", "variance_falls"),
                       ("x_NE between x_OPT and C/n  [FALSE]", "betweenness"),
                       ("x_NE/x_OPT monotone in x_OPT [FALSE]", "ratio_monotone")):
        held = int((reg[col] == 0).sum()) if col == "single_crossing_misses" \
            else int(reg[col].sum())
        log(f"      {claim:<36} holds on {held}/{len(reg)}")
    return {"exp_analysis_compression": pd.DataFrame(rows),
            "exp_analysis_regularity": reg}


# -- (b) the n = 2 closed form -------------------------------------------------


def n2_log_welfare(log_ratio: float | np.ndarray, log_q: float,
                   beta: float) -> float | np.ndarray:
    """``log W`` at the ``n = 2`` allocation with ``x_1/x_2 = e**log_ratio``, up to a
    constant.

    With ``A_i = a_i r_i**(-beta)`` and ``Q = A_1/A_2``, writing ``rho = x_1/x_2``,

        W = A_2 C**beta ( Q rho**beta + 1 ) / (1 + rho)**beta ,

    and the factor ``A_2 C**beta`` is common to both allocations, so it cancels from ``L``.
    Evaluated in logs with ``logaddexp`` because ``rho`` at the optimum is ``Q**(1/(1-beta))``
    -- ``1e300`` and beyond for the exponents this curve is drawn at, where the direct form
    overflows to ``nan`` (which is exactly how the first version of this was caught).
    """
    u = np.asarray(log_ratio, dtype=float)
    return np.logaddexp(log_q + beta * u, 0.0) - beta * np.logaddexp(0.0, u)


def n2_loss(log_q: float | np.ndarray, beta: float) -> float | np.ndarray:
    """``L`` at ``n = 2``, a common exponent, and weight-and-reference ratio ``e**log_q``.

    The two closed forms of the module docstring substituted into
    ``L = 1 - W(x_NE)/W(x_OPT)``: the optimum has ``log rho = log Q / (1 - beta)`` and the
    equilibrium ``log Q / (2 - beta)``. ``expm1`` keeps the small-``Q`` end accurate, where
    ``L`` falls off like ``log Q ** 2``.
    """
    log_q = np.asarray(log_q, dtype=float)
    if not 0.0 < beta < 1.0:
        raise ValueError(f"need 0 < beta < 1, got {beta}")
    opt = n2_log_welfare(log_q / (1.0 - beta), log_q, beta)
    ne = n2_log_welfare(log_q / (2.0 - beta), log_q, beta)
    out = -np.expm1(ne - opt)
    return out if out.ndim else float(out)


def exponent_gap(beta: float) -> float:
    """``1/[(1-beta)(2-beta)]`` -- the distance between the two closed-form exponents."""
    return 1.0 / ((1.0 - beta) * (2.0 - beta))


def n2_ceiling(beta: float, *, scan_points: int = 4000) -> dict:
    """``L_max(beta)``: the largest ``n = 2`` loss over the weight ratio, and the argmax.

    One-dimensional and closed-form, so it is maximized directly: a log-spaced scan in
    ``log Q`` to bracket the peak, then Brent to ``1e-13``. ``log Q*`` runs from ``2.91`` at
    ``beta = 0.05`` down to ``log(1 + sqrt 2) = 0.8814`` as ``beta -> 1``, where
    ``L_max -> 3 - 2 sqrt 2`` -- the ``n = 2`` case of :func:`src.headroom.linear_limit`,
    and the reason this function needs no special handling near 1 even though the solvers
    do.
    """
    grid = np.concatenate([[1e-9], np.geomspace(1e-6, 1e3, int(scan_points) - 1)])
    values = n2_loss(grid, beta)
    i = int(np.nanargmax(values))
    res = minimize_scalar(lambda lq: -float(n2_loss(lq, beta)),
                          bounds=(float(grid[max(i - 1, 0)]),
                                  float(grid[min(i + 1, len(grid) - 1)])),
                          method="bounded", options={"xatol": 1e-13})
    # The share ratios are reported in **logs**. ``Q**(1/(1-beta))`` is ``1e191`` at
    # beta = 0.998 and overflows outright past it, which is the same wall
    # :data:`src.headroom.BETA_MAX_SOLVED` describes -- and the reason the curve itself is
    # evaluated with ``logaddexp`` rather than directly.
    return {"beta": float(beta), "loss": -float(res.fun), "log_q": float(res.x),
            "log_ratio_opt": float(res.x) / (1.0 - beta),
            "log_ratio_ne": float(res.x) / (2.0 - beta),
            "exponent_gap": exponent_gap(float(beta))}


def n2_solver_check(beta: float, log_q: float, *, capacity: float | None = None) -> dict:
    """Solve the ``n = 2`` argmax instance and compare with the closed form.

    The weight vector realizing ``Q = e**log_q`` at a common ``r`` is ``a = (Q, 1)``
    normalized. Both the loss and the two share ratios are compared -- the ratios in logs,
    since the optimum's is ``1e191`` at the largest exponent checked -- and the instance
    goes through the full step-23 verification, so a row of the curve is not merely a
    formula.
    """
    capacity = capacity_for(2) if capacity is None else float(capacity)
    a = np.array([np.exp(float(log_q)), 1.0])
    vals = synthetic([beta, beta], a / a.sum())
    opt = solve_central(vals, capacity)
    ne = solve_nash(vals, capacity)
    v = verify_instance(vals, capacity, opt, ne)
    closed = float(n2_loss(log_q, beta))
    return {
        "loss_solved": efficiency_loss(vals, ne.x, opt.x),
        "loss_closed_form": closed,
        "loss_abs_diff": abs(efficiency_loss(vals, ne.x, opt.x) - closed),
        "log_ratio_opt_rel_diff": abs(float(np.log(opt.x[0]) - np.log(opt.x[1]))
                                      / (log_q / (1.0 - beta)) - 1.0),
        "log_ratio_ne_rel_diff": abs(float(np.log(ne.x[0]) - np.log(ne.x[1]))
                                     / (log_q / (2.0 - beta)) - 1.0),
        "verified": v.passed, "verify_failures": v.failure_summary,
    }


def fitted_exponents(dataset: str = DEFAULT_DATASET) -> pd.DataFrame:
    """Every admissible fitted exponent, with its ``n = 2`` ceiling -- the curve's marks."""
    loader, _, _ = DATASETS[dataset]
    rows = []
    for f in loader(**({"machine_type": None} if dataset == "c3o" else {})):
        if not f.admissible:
            continue
        rows.append({"vm_type": f.vm_type, "label": f.label, "beta": f.beta,
                     "r_ref": f.r_ref, "nodes_lo": float(f.nodes.min()),
                     "nodes_hi": float(f.nodes.max()),
                     "n2_ceiling": n2_ceiling(f.beta)["loss"]})
    return pd.DataFrame(rows).sort_values("beta", ignore_index=True)


def n2_pair_bracket(*, prefix: str = "", log: Callable[[str], None] = print
                    ) -> pd.DataFrame:
    """Phase 5's measured ``n = 2`` maxima against the closed-form bracket.

    A pair with exponents ``beta_1 < beta_2`` is not a common-exponent instance, so
    ``L_max`` does not apply to it directly; what applies is the bracket
    ``[L_max(beta_1), L_max(beta_2)]``. Checking it is the step that makes the closed form
    a prediction about the measured sweep rather than a parallel calculation: the sweep's
    per-pair maximum has to land inside, for every pair, and it does.

    Reads ``results/exp_sweep_n2.csv.gz`` -- Phase 5's committed grid over the ``n = 2``
    simplex, three capacities per pair.
    """
    path = RESULTS / f"{prefix}exp_sweep_n2.csv.gz"
    if not path.exists():
        log(f"    no {path.name}; skipping the measured-pair bracket "
            f"(run python -m src.experiments --all first)")
        return pd.DataFrame()
    frame = pd.read_csv(path, usecols=["labels", "betas", "vm_types", "loss"])
    grouped = frame.groupby(["vm_types", "labels", "betas"], dropna=False)["loss"]
    cache: dict[float, float] = {}

    def ceiling(beta: float) -> float:
        if beta not in cache:
            cache[beta] = n2_ceiling(beta)["loss"]
        return cache[beta]

    rows = []
    for (vm, labels, betas), loss in grouped.max().items():
        b = sorted(float(x) for x in str(betas).split(";"))
        lo, hi = ceiling(b[0]), ceiling(b[1])
        rows.append({
            "vm_types": vm, "labels": labels,
            "beta_lo": b[0], "beta_hi": b[1],
            "measured_max": float(loss),
            "ceiling_at_beta_lo": lo, "ceiling_at_beta_hi": hi,
            "inside_bracket": bool(lo - 1e-9 <= loss <= hi + 1e-9),
            "measured_over_upper": float(loss) / hi,
            "instances": int(grouped.count().loc[(vm, labels, betas)]),
        })
    return pd.DataFrame(rows).sort_values("measured_max", ascending=False,
                                          ignore_index=True)


def part_beta(*, rng: np.random.Generator, quick: bool = False,
              geom: Geometry | None = None,
              log: Callable[[str], None] = print) -> dict[str, pd.DataFrame]:
    """Part (b): the ``n = 2`` ceiling curve, its solver checks, and the pair bracket."""
    log("  (b) why beta sets the magnitude: the n = 2 closed forms")
    betas = BETA_CURVE[::6] if quick else BETA_CURVE
    # The checked exponents are snapped onto the curve grid, so the comparison columns land
    # on rows that exist however coarse the grid is.
    wanted = BETA_CHECK[::4] if quick else BETA_CHECK
    # Only grid points the solvers can actually take: snapping a check onto an exponent
    # above BETA_MAX_SOLVED would "fail" the comparison on an instance whose optimum has
    # underflowed, which is a statement about double precision and not about the formula.
    grid = np.asarray([b for b in betas if b <= BETA_MAX_SOLVED], dtype=float)
    checks = {}
    for b in wanted:
        if not len(grid):
            break
        on_grid = float(grid[int(np.abs(grid - b).argmin())])
        checks[on_grid] = n2_solver_check(on_grid, n2_ceiling(on_grid)["log_q"])
    rows = []
    for beta in betas:
        got = n2_ceiling(beta)
        chk = checks.get(beta, {})
        rows.append({
            "beta": got["beta"],
            "loss_max": got["loss"],
            "loss_max_pct": 100.0 * got["loss"],
            "fraction_of_benchmark": got["loss"] / BENCHMARK,
            "log_q_star": got["log_q"],
            "q_star": float(np.exp(got["log_q"])),
            "log_share_ratio_opt": got["log_ratio_opt"],
            "log_share_ratio_ne": got["log_ratio_ne"],
            "exponent_opt": 1.0 / (1.0 - got["beta"]),
            "exponent_ne": 1.0 / (2.0 - got["beta"]),
            "exponent_gap": got["exponent_gap"],
            "linear_limit": linear_limit(2)["loss"],
            "solver_checked": bool(chk),
            **{f"check_{k}": v for k, v in chk.items()},
        })
    curve = pd.DataFrame(rows)

    worst = curve["check_loss_abs_diff"].dropna()
    worst_ratio = pd.concat([curve["check_log_ratio_opt_rel_diff"],
                             curve["check_log_ratio_ne_rel_diff"]]).dropna()
    log(f"    closed form vs solvers on {len(worst)} exponents: worst |L| difference "
        f"{worst.max():.2e}, worst share-ratio difference {worst_ratio.max():.2e}, "
        f"verification failures "
        f"{int((~curve['check_verified'].dropna().astype(bool)).sum())}")
    log(f"    L_max(beta): {100 * float(curve['loss_max'].iloc[0]):.2f}% at beta = "
        f"{curve['beta'].iloc[0]:.2f}, {100 * float(curve['loss_max'].iloc[-1]):.2f}% at "
        f"beta = {curve['beta'].iloc[-1]:.4f}; beta -> 1 limit "
        f"{100 * linear_limit(2)['loss']:.4f}% (= 3 - 2 sqrt 2)")
    for beta in (0.1, 0.856):
        close = curve.iloc[(curve["beta"] - beta).abs().idxmin()]
        log(f"      at beta = {close['beta']:.3f}: exponent gap "
            f"1/[(1-b)(2-b)] = {close['exponent_gap']:.2f}, "
            f"L_max = {100 * close['loss_max']:.2f}%")

    geom = geom or geometry_for()
    marks = fitted_exponents(geom.dataset)
    log(f"    fitted exponents: {len(marks)} admissible, beta from {marks['beta'].min():.4f} "
        f"to {marks['beta'].max():.4f}; the n = 2 ceiling at the largest is "
        f"{100 * marks['n2_ceiling'].max():.2f}%")

    pairs = n2_pair_bracket(prefix=geom.prefix, log=log)
    if len(pairs):
        log(f"    measured n = 2 pairs: {len(pairs)} pairs, "
            f"{int((~pairs['inside_bracket']).sum())} outside the closed-form bracket; "
            f"measured/upper median {pairs['measured_over_upper'].median():.4f}, "
            f"max {pairs['measured_over_upper'].max():.4f}")
        top = pairs.iloc[0]
        log(f"      steepest pair beta = ({top['beta_lo']:.4f}, {top['beta_hi']:.4f}): "
            f"measured {100 * top['measured_max']:.3f}% inside "
            f"[{100 * top['ceiling_at_beta_lo']:.3f}%, "
            f"{100 * top['ceiling_at_beta_hi']:.3f}%]")
    return {"exp_analysis": curve, "exp_analysis_pairs": pairs,
            "exp_analysis_fitted_betas": marks}


# -- (c) the gap to 25%, decomposed -------------------------------------------


def headroom_ceiling(frame: pd.DataFrame, n: int, beta_cap: float,
                     tol: float = 5e-4) -> float:
    """``M(n, beta_cap)`` read out of ``results/exp_headroom.csv``.

    Looks in the ``fitted_caps`` rows first -- they are solved at exactly the fitted caps --
    and falls back to the nearest ``family_ceiling`` exponent at that ``n`` within ``tol``.
    Returns ``nan`` rather than guessing when the cell is not in the artifact, so a missing
    cell shows up as a blank in the decomposition instead of as a wrong number.
    """
    if not len(frame):
        return float("nan")
    at_n = frame[(frame["n"] == int(n)) & (frame["source"] == "solved")]
    exact = at_n[(at_n["search"] == "fitted_caps")
                 & ((at_n["beta_max"] - beta_cap).abs() <= 1e-9)]
    if len(exact):
        return float(exact["loss"].max())
    common = at_n[(at_n["search"] == "family_ceiling")
                  & ((at_n["beta_max"] - beta_cap).abs() <= tol)]
    return float(common["loss"].max()) if len(common) else float("nan")


def gap_rows(*, quick: bool = False, prefix: str = "",
             log: Callable[[str], None] = print) -> list[dict]:
    """The four deficits, per hardware configuration, from the committed artifacts.

    The pieces are defined in the module docstring. Each row carries them separately plus
    their sum, which must equal ``0.25 - L_found`` by construction -- ``residual`` is that
    identity's residual and is there so an arithmetic slip cannot hide.

    ``prefix`` selects the dataset's headroom artifact. The ``family_ceiling`` rows are
    **not** re-run per dataset -- with ``beta`` free that search is a property of the
    valuation family, not of any data -- so when the dataset's own artifact has none, the
    fallback ``M(n, beta)`` lookup reads Scout's. That is a shared row, not a borrowed
    one.
    """
    path = RESULTS / f"{prefix}exp_headroom.csv"
    headroom = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not len(headroom):
        log(f"    no {path.name}; run python -m src.headroom --all first")
        return []
    if not (headroom["search"] == "family_ceiling").any():
        shared = RESULTS / "exp_headroom.csv"
        if shared.exists():
            base = pd.read_csv(shared)
            headroom = pd.concat(
                [headroom, base[base["search"] == "family_ceiling"]],
                ignore_index=True, sort=False)
    fitted = headroom[headroom["search"] == "fitted_vectors"]
    rows = []
    for _, r in fitted.iterrows():
        n, cap = int(r["n"]), float(r["beta_cap"])
        l_fitted, l_phase5 = float(r["loss"]), float(r.get("phase5_loss", np.nan))
        l_found = max(l_fitted, l_phase5) if np.isfinite(l_phase5) else l_fitted
        m_linear = linear_limit(n)["loss"]
        m_cap = headroom_ceiling(headroom, n, cap)
        rows.append({
            "vm_type": r["vm_type"], "n": n, "beta_cap": cap,
            "beta_min": float(r["beta_min"]),
            "benchmark": BENCHMARK,
            "ceiling_linear_limit": m_linear,
            "ceiling_at_beta_cap": m_cap,
            "loss_fitted_vector_search": l_fitted,
            "loss_phase5": l_phase5,
            "loss_found": l_found,
            "n_deficit": BENCHMARK - m_linear,
            "beta_deficit": m_linear - m_cap,
            "beta_spread_deficit": m_cap - l_fitted,
            "search_deficit": l_fitted - l_phase5,
            "total_gap": BENCHMARK - l_phase5,
            "residual": (BENCHMARK - l_phase5)
            - ((BENCHMARK - m_linear) + (m_linear - m_cap)
               + (m_cap - l_fitted) + (l_fitted - l_phase5)),
        })
    return rows


def part_gap(*, rng: np.random.Generator, quick: bool = False,
             geom: Geometry | None = None,
             log: Callable[[str], None] = print) -> dict[str, pd.DataFrame]:
    """Part (c): the decomposition of the distance from the largest loss found to 25%."""
    log("  (c) the gap to 25%, decomposed into an n deficit, a beta deficit, "
        "a beta-spread deficit and what the search missed")
    geom = geom or geometry_for()
    frame = pd.DataFrame(gap_rows(quick=quick, prefix=geom.prefix, log=log))
    if not len(frame):
        return {"exp_analysis_gap": frame}
    frame = frame.sort_values("loss_found", ascending=False, ignore_index=True)
    log(f"    {'vm_type':<12}{'n':>3} {'cap':>7} {'found':>8} {'n def':>8} "
        f"{'b def':>8} {'spread':>8} {'search':>8} {'resid':>9}")
    for _, r in frame.iterrows():
        log(f"    {r['vm_type']:<12}{int(r['n']):>3} {r['beta_cap']:>7.4f} "
            f"{r['loss_found']:>8.4f} {r['n_deficit']:>8.4f} {r['beta_deficit']:>8.4f} "
            f"{r['beta_spread_deficit']:>8.4f} {r['search_deficit']:>8.4f} "
            f"{r['residual']:>9.1e}")
    best = frame.iloc[0]
    log(f"    worst case over the instance types: {best['vm_type']} at "
        f"L = {100 * best['loss_found']:.2f}%, which is "
        f"{100 * best['loss_found'] / BENCHMARK:.1f}% of the benchmark. Of the remaining "
        f"{100 * best['total_gap']:.2f} points:")
    for name, key in (("n bounded by the workloads available (n = %d)" % int(best["n"]),
                       "n_deficit"),
                      ("beta bounded away from 1 by the data (cap %.4f)" % best["beta_cap"],
                       "beta_deficit"),
                      ("the fitted exponents are spread, not all at the cap",
                       "beta_spread_deficit"),
                      ("what the Phase 5 search missed", "search_deficit")):
        log(f"      {100 * best[key]:>6.2f} points  {name}")
    return {"exp_analysis_gap": frame}


# -- the driver ----------------------------------------------------------------


PART_NAMES = ("mechanism", "beta", "gap")

_PARTS: dict[str, Callable] = {
    "mechanism": part_mechanism,
    "beta": part_beta,
    "gap": part_gap,
}


def run_all(parts: Sequence[str] = PART_NAMES, *, seed: int = SEED,
            dataset: str = DEFAULT_DATASET, quick: bool = False,
            write: bool = True, log: Callable[[str], None] = print
            ) -> dict[str, pd.DataFrame]:
    """Run the requested parts, write one CSV each, return the frames.

    ``dataset`` selects one of :data:`src.experiments.DATASETS`. Scout is the default and
    writes the Phase 6 artifacts under their original names; another dataset writes under
    its prefix, so no Phase 6 CSV is overwritten by a Phase 7 run.
    """
    geom = geometry_for(dataset)
    log("Phase 6, step 26 -- analysis: why the loss is where it is")
    log(f"  dataset {dataset}; seed {seed}"
        f"{'  [QUICK MODE: coarse grids]' if quick else ''}; "
        f"synthetic users at r = {geom.r_ref:g}, C = n x {geom.capacity_per_user:g}")
    log("")

    out: dict[str, pd.DataFrame] = {}
    for name in parts:
        t0 = time.perf_counter()
        out.update(_PARTS[name](rng=part_rng(name, seed), quick=quick, geom=geom,
                                log=log))
        log(f"    -> {time.perf_counter() - t0:.1f}s")
        log("")

    if write:
        RESULTS.mkdir(exist_ok=True)
        for name, frame in out.items():
            if not len(frame):
                log(f"  skipped results/{name}.csv (empty)")
                continue
            path = RESULTS / f"{geom.prefix}{name}.csv"
            frame.to_csv(path, index=False, float_format="%.10g")
            log(f"  wrote results/{path.name} ({len(frame)} rows, "
                f"{path.stat().st_size / 1024:.0f} KB)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 6, step 26: the analysis.")
    ap.add_argument("--all", action="store_true", help="run every part")
    ap.add_argument("--part", action="append", default=[], choices=PART_NAMES,
                    help="run only this part (repeatable)")
    ap.add_argument("--list", action="store_true", help="list the part names and exit")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASETS),
                    help=f"which measured dataset to analyse (default: {DEFAULT_DATASET})")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quick", action="store_true",
                    help="coarse grids (smoke test, not for reported results)")
    ap.add_argument("--no-write", action="store_true", help="print only, write nothing")
    args = ap.parse_args()

    if args.list:
        print("\n".join(PART_NAMES))
        return
    if not args.all and not args.part:
        ap.error("pass --all to run every part, or --part NAME (repeatable)")
    parts = tuple(args.part) if args.part else PART_NAMES

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.perf_counter()
    run_all(parts, seed=args.seed, dataset=args.dataset, quick=args.quick,
            write=not args.no_write, log=log)
    log("")
    log(f"total wall clock: {time.perf_counter() - t0:.1f}s")
    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        name = f"{DATASETS[args.dataset][2]}analysis_log.txt"
        (RESULTS / name).write_text("\n".join(lines) + "\n")
        print(f"\nWrote results/{name}")


if __name__ == "__main__":
    main()
