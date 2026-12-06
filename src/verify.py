"""Phase 5, step 23: every per-instance correctness check in one place.

An *instance* is a workload set, a capacity ``C``, and a weight vector ``a`` (see
:mod:`src.experiments`). Before any efficiency loss computed from an instance is allowed
into a results CSV, the instance goes through :func:`verify_instance`, which re-derives
everything the two solvers claim:

1. **Feasibility** of both allocations: ``x_i > 0`` and ``sum_i x_i = C`` (the capacity
   constraint binds at both points -- at the optimum because ``v_i'(0+) = +inf`` and ``W``
   is increasing, at the equilibrium because the proportional rule hands out all of ``C``
   whenever some bid is positive).
2. **KKT residuals at ``x_OPT``** and agreement with CVXPY (:mod:`src.central`).
3. **Equilibrium conditions at ``x_NE``**, recomputed from the bids alone, plus the
   **unilateral deviation scan** of step 23: for every user, the exact best response and a
   log-spaced grid of alternative bids, neither of which may beat the equilibrium payoff.
4. **Scale invariance**: ``a -> t a`` leaves ``x_OPT``, ``x_NE`` and ``L`` unchanged. This
   is what licenses the ``sum_i a_i = 1`` normalization the simplex sweeps rely on, so it
   is checked on instances rather than assumed.
5. **The bound** ``0 <= L <= 0.25``. The power-law family satisfies the Johari-Tsitsiklis
   hypotheses (``v_i`` continuous, strictly increasing, strictly concave, ``v_i(0) = 0``),
   so a violation here is a bug in this repo and not a discovery; it is flagged as loudly
   as the code can manage.

Failures are **recorded, not swallowed**: every check returns a named boolean and a
metric, :class:`Verification` collects the human-readable failure messages, and callers
choose between ``raise_on_fail=True`` (tests) and logging the failures into the sweep CSV
and the run log (:mod:`src.experiments`). Nothing silently passes.

Usage:
    python -m src.verify --selftest     # analytic anchors + random instances, writes a log
    python -m src.verify --instances 50
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from src.central import (
    CentralSolution,
    CrossCheckUnavailable,
    cross_check,
    kkt_residuals,
    solve_central,
)
from src.nash import (
    NashSolution,
    max_deviation_gain,
    nash_residuals,
    solve_nash,
)
from src.valuations import Valuation, efficiency_loss, scale_weights, welfare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# -- tolerances ---------------------------------------------------------------
#
# Each is set from what the Phase 3/4 solvers actually deliver (figures quoted in
# docs/phase3_central_optimum.md and docs/phase4_nash_equilibrium.md), with enough margin
# that a harder instance is not a false alarm, and still far tighter than anything that
# could move an efficiency loss in its fourth decimal place.

#: ``|sum_i x_i - C| / C`` for either allocation. Both solvers report ~1e-15.
FEASIBILITY_TOL = 1e-10

#: ``max_i |v_i'(x_i) - lambda*| / lambda*`` at ``x_OPT``. Phase 3 worst case: 3.3e-15.
KKT_STATIONARITY_TOL = 1e-9

#: ``max_i |FOC_i|`` at ``x_NE``, and the proportional-rule residual
#: ``max_i |C b_i / B - x_i| / C``. Phase 4 worst case: 9.3e-15.
NASH_FOC_TOL = 1e-9
SHARE_RULE_TOL = 1e-12

#: Best unilateral deviation gain, relative to the payoff scale ``max_i |u_i|``. Phase 4
#: worst case over 200 instances: 5.3e-15. The grid in
#: :func:`src.nash.max_deviation_gain` is finite, so this can only ever be an upper bound
#: on "no user wants to move"; the exact best response it also evaluates is not.
DEVIATION_TOL = 1e-8

#: Scale invariance, with ``a -> t a``: the allocations compared in units of ``C`` (as
#: everywhere in Phases 3-4 -- shares span tens of orders of magnitude, so a coordinate at
#: ``1e-40 C`` has no meaningful relative error) and ``L`` compared absolutely, since it is
#: the quantity reported and lives in ``[0, 0.25]``. Measured worst case over the
#: 100-instance selftest (seed 20261206): ``3.2e-14`` on the allocation and ``2.8e-14`` on
#: ``L``, over factors ``t`` spanning ``1e-8`` to ``1e8``. This is not machine epsilon --
#: ``t`` enters through ``log a_i``, so a round-trip over 16 orders of magnitude costs a
#: couple of digits -- hence the factor of ~300 of margin below rather than ~30.
SCALE_XTOL = 1e-11
SCALE_LOSS_TOL = 1e-11

#: Multipliers used for the scale-invariance check. Spread wide on purpose: ``t = 1e-8``
#: and ``t = 1e8`` move every bid and the whole welfare scale by 16 orders of magnitude
#: between them, and neither allocation may budge.
SCALE_FACTORS: tuple[float, ...] = (1e-8, 1e-3, 7.0, 1e8)

#: The Johari-Tsitsiklis benchmark, and the roundoff slack allowed on each end of it. ``L``
#: is formed as ``1 - W_NE/W_OPT`` from two welfares computed to ~1e-15 relatively, so a
#: symmetric instance can land a few ulps below zero; anything beyond this slack is a bug.
LOSS_LO, LOSS_HI = 0.0, 0.25
LOSS_SLACK = 1e-9

#: CVXPY is ~100x the cost of the KKT route and brings in a conic solver, so the sweeps
#: verify it on a sample. These are :func:`src.central.cross_check`'s own calibrated
#: tolerances; named here so the sample's verdict is reported in the same terms.
CVXPY_CHECK = True


@dataclass(frozen=True)
class Verification:
    """The verdict on one instance: named checks, named metrics, and the failure list."""

    checks: dict[str, bool]
    metrics: dict[str, float]
    skipped: tuple[str, ...] = ()
    messages: dict[str, str] = field(default_factory=dict)
    #: Things that could not be checked, with the reason -- as distinct from checks that
    #: ran and failed. Currently only a conic solver refusing to return a point at all.
    notes: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    @property
    def failures(self) -> list[str]:
        """One message per failed check, in the order the checks were run."""
        return [self.messages.get(k, k) for k, ok in self.checks.items() if not ok]

    @property
    def failure_summary(self) -> str:
        """Compact, CSV-safe: the names of the failed checks, or ``""`` if none failed."""
        return "|".join(k for k, ok in self.checks.items() if not ok)

    def raise_if_failed(self, context: str = "") -> "Verification":
        if not self.passed:
            head = f"verification failed{' for ' + context if context else ''}:"
            raise AssertionError("\n  ".join([head, *self.failures]))
        return self


def _feasibility(x: np.ndarray, capacity: float, tag: str,
                 checks: dict[str, bool], metrics: dict[str, float],
                 messages: dict[str, str]) -> None:
    """``x_i > 0`` and ``sum_i x_i = C`` -- asserted for both allocations.

    Strict positivity is the right check rather than ``x_i >= 0``: at both points every
    share is provably interior (``v_i'(0+) = +inf`` at the optimum, and a zero bid is never
    a best response in the game), so a zero coordinate means underflow rather than a corner
    solution, and it would silently remove a user from the welfare comparison.
    """
    cap_rel = float(abs(x.sum() - capacity) / capacity)
    min_x = float(x.min())
    metrics[f"{tag}_capacity_rel"] = cap_rel
    metrics[f"{tag}_min_share"] = min_x / capacity

    checks[f"{tag}_capacity_binds"] = cap_rel <= FEASIBILITY_TOL
    messages[f"{tag}_capacity_binds"] = (
        f"{tag}: |sum_i x_i - C| / C = {cap_rel:.3e} exceeds {FEASIBILITY_TOL:.0e}"
    )
    checks[f"{tag}_positive"] = bool(np.all(x > 0.0)) and bool(np.all(np.isfinite(x)))
    messages[f"{tag}_positive"] = (
        f"{tag}: min_i x_i = {min_x:.3e} is not strictly positive and finite; every share "
        f"is interior in this model, so this is underflow, not a corner solution"
    )


def verify_instance(
    vals: Sequence[Valuation],
    capacity: float,
    opt: CentralSolution | None = None,
    ne: NashSolution | None = None,
    *,
    cvxpy: bool = CVXPY_CHECK,
    deviation: bool = True,
    scale_factors: Sequence[float] = SCALE_FACTORS,
    raise_on_fail: bool = False,
    context: str = "",
) -> Verification:
    """Run every step-23 check on one instance and report what passed.

    ``opt`` and ``ne`` may be passed in to avoid re-solving; they are then verified as
    given, which is the point -- the checks never recompute the thing they are checking.
    The three expensive pieces (``cvxpy``, ``deviation``, ``scale_factors``) can each be
    switched off for a sweep that verifies them on a sample; whatever is switched off is
    listed in :attr:`Verification.skipped` rather than quietly omitted.
    """
    if len(vals) < 2:
        raise ValueError(f"an instance needs n >= 2 users, got {len(vals)}")
    opt = opt if opt is not None else solve_central(vals, capacity)
    ne = ne if ne is not None else solve_nash(vals, capacity)

    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    messages: dict[str, str] = {}
    skipped: list[str] = []
    reasons: list[str] = []   # why something could not be checked, as opposed to failed

    # 1 -- feasibility of both allocations.
    _feasibility(opt.x, capacity, "opt", checks, metrics, messages)
    _feasibility(ne.x, capacity, "ne", checks, metrics, messages)

    # 2 -- KKT at x_OPT.
    kkt = kkt_residuals(vals, opt.x, opt.lam, capacity)
    metrics["kkt_stationarity_rel"] = kkt["stationarity_rel"]
    checks["kkt_stationarity"] = kkt["stationarity_rel"] <= KKT_STATIONARITY_TOL
    messages["kkt_stationarity"] = (
        f"x_OPT: max_i |v_i'(x_i) - lambda*| / lambda* = {kkt['stationarity_rel']:.3e} "
        f"exceeds {KKT_STATIONARITY_TOL:.0e}; the optimum does not equalize marginal values"
    )

    if cvxpy:
        try:
            cc = cross_check(vals, capacity, raise_on_fail=False)
        except CrossCheckUnavailable as exc:
            # No conic solver returned a point. That is not evidence against the KKT
            # solution -- whose own residuals are checked above at ~1e-15 -- so it must not
            # fail the instance; nor may it quietly pass. It is recorded as unavailable,
            # counted in the sweep (``cvxpy_unavailable`` on the row), and named in
            # ``skipped`` with the reason, so no row claims a cross-check it did not get.
            metrics["cvxpy_unavailable"] = 1.0
            skipped.append("cvxpy_agrees(no solver returned a point)")
            reasons.append(f"CVXPY cross-check unavailable: {exc}")
        else:
            metrics["cvxpy_unavailable"] = 0.0
            metrics["cvxpy_x_abs_diff_over_c"] = float(cc["x_abs_diff_over_c"])
            metrics["cvxpy_welfare_rel_diff"] = float(cc["welfare_rel_diff"])
            metrics["cvxpy_welfare_gap"] = float(cc["welfare_gap_kkt_minus_cvxpy"])
            checks["cvxpy_agrees"] = bool(cc["agrees"])
            messages["cvxpy_agrees"] = (
                f"CVXPY disagrees with the KKT optimum: max_i |x_cvx - x_kkt| / C = "
                f"{cc['x_abs_diff_over_c']:.3e}, relative welfare difference "
                f"{cc['welfare_rel_diff']:.3e}, signed gap "
                f"{cc['welfare_gap_kkt_minus_cvxpy']:+.3e} ({cc['solver']})"
            )
    else:
        skipped.append("cvxpy_agrees")

    # 3 -- the equilibrium conditions, recomputed from the bids alone.
    res = nash_residuals(vals, ne.x, ne.b, capacity)
    metrics["ne_foc_rel"] = res["foc_rel"]
    metrics["ne_share_rule_rel"] = res["share_rule_rel"]
    checks["ne_foc"] = res["foc_rel"] <= NASH_FOC_TOL
    messages["ne_foc"] = (
        f"x_NE: max_i |v_i'(x_i)(C/B)(1 - x_i/C) - 1| = {res['foc_rel']:.3e} exceeds "
        f"{NASH_FOC_TOL:.0e}; the profile does not satisfy the equilibrium FOC"
    )
    checks["ne_share_rule"] = res["share_rule_rel"] <= SHARE_RULE_TOL
    messages["ne_share_rule"] = (
        f"x_NE: max_i |C b_i / B - x_i| / C = {res['share_rule_rel']:.3e} exceeds "
        f"{SHARE_RULE_TOL:.0e}; shares and bids are inconsistent with the proportional rule"
    )

    if deviation:
        # Step 23's deviation scan. Phase 4 already wrote and tested this; calling it is
        # deliberate (docs/phase4_nash_equilibrium.md, "Carried into Phase 5", item 2).
        dev = max_deviation_gain(vals, ne.b, capacity)
        metrics["max_deviation_gain_rel"] = dev["max_gain_rel"]
        metrics["max_deviation_gain_best_response"] = dev["max_gain_best_response"]
        metrics["max_deviation_gain_grid"] = dev["max_gain_grid"]
        checks["no_profitable_deviation"] = dev["max_gain_rel"] <= DEVIATION_TOL
        messages["no_profitable_deviation"] = (
            f"x_NE is not an equilibrium: some user gains "
            f"{dev['max_gain_rel']:.3e} of the payoff scale by changing only its own bid "
            f"(best response {dev['max_gain_best_response']:+.3e}, grid "
            f"{dev['max_gain_grid']:+.3e}, tol {DEVIATION_TOL:.0e})"
        )
    else:
        skipped.append("no_profitable_deviation")

    # 4 -- scale invariance of both allocations and of L.
    loss = efficiency_loss(vals, ne.x, opt.x)
    if len(scale_factors):
        worst_x, worst_l, worst_t = 0.0, 0.0, 1.0
        for t in scale_factors:
            scaled = scale_weights(vals, float(t))
            s_opt = solve_central(scaled, capacity)
            s_ne = solve_nash(scaled, capacity)
            dx = max(float(np.max(np.abs(s_opt.x - opt.x))),
                     float(np.max(np.abs(s_ne.x - ne.x)))) / capacity
            dl = abs(efficiency_loss(scaled, s_ne.x, s_opt.x) - loss)
            if max(dx / SCALE_XTOL, dl / SCALE_LOSS_TOL) > max(
                worst_x / SCALE_XTOL, worst_l / SCALE_LOSS_TOL
            ):
                worst_t = float(t)
            worst_x, worst_l = max(worst_x, dx), max(worst_l, dl)
        metrics["scale_x_abs_diff_over_c"] = worst_x
        metrics["scale_loss_abs_diff"] = worst_l
        checks["scale_invariance"] = worst_x <= SCALE_XTOL and worst_l <= SCALE_LOSS_TOL
        messages["scale_invariance"] = (
            f"a -> t a changed the instance (worst at t = {worst_t:g}): allocations moved "
            f"{worst_x:.3e} of C (tol {SCALE_XTOL:.0e}) and L moved {worst_l:.3e} "
            f"(tol {SCALE_LOSS_TOL:.0e}); the sum a_i = 1 normalization is not harmless here"
        )
    else:
        skipped.append("scale_invariance")

    # 5 -- the bound, and the ordering it rests on.
    w_opt, w_ne = welfare(vals, opt.x), welfare(vals, ne.x)
    metrics["loss"] = loss
    metrics["welfare_opt"] = w_opt
    metrics["welfare_ne"] = w_ne
    checks["welfare_ordering"] = w_ne <= w_opt * (1.0 + LOSS_SLACK)
    messages["welfare_ordering"] = (
        f"W(x_NE) = {w_ne:.12g} exceeds W(x_OPT) = {w_opt:.12g}; the 'optimum' is not "
        f"optimal, which is a bug in the KKT derivation or its solver"
    )
    checks["loss_in_bound"] = (
        LOSS_LO - LOSS_SLACK <= loss <= LOSS_HI + LOSS_SLACK
    )
    messages["loss_in_bound"] = (
        f"*** L = {loss:.12g} is outside [{LOSS_LO}, {LOSS_HI}] (slack "
        f"{LOSS_SLACK:.0e}). The power-law family satisfies the Johari-Tsitsiklis "
        f"hypotheses, so this is a BUG in this repo, not a counterexample to the 25% "
        f"bound. n={len(vals)}, C={capacity:g}, "
        f"a={np.array([v.a for v in vals])}, beta={np.array([v.beta for v in vals])}"
    )

    out = Verification(checks=checks, metrics=metrics, skipped=tuple(skipped),
                       messages=messages, notes=tuple(reasons))
    if raise_on_fail:
        out.raise_if_failed(context)
    return out


# -- analytic anchors (the --selftest body) ------------------------------------
#
# These are the checks that do not depend on any solver agreeing with any other solver:
# each has a right answer known in closed form. The full versions live in tests/, with
# many more cases; what is here is the subset worth printing in a run log.


def symmetric_instance(n: int, beta: float = 0.6, capacity: float = 30.0,
                       r_ref: float = 4.0) -> tuple[list[Valuation], float]:
    """``n`` identical users with equal weights -- the step-20 sanity case."""
    return (
        [Valuation(a=1.0 / n, beta=beta, r_ref=r_ref, label=f"sym{i}") for i in range(n)],
        capacity,
    )


def check_symmetric(n: int = 5, beta: float = 0.6, capacity: float = 30.0) -> dict[str, float]:
    """Identical users and equal weights give ``x_NE = x_OPT = C/n`` and ``L = 0``.

    Step 20's verification. Both allocations are pinned by symmetry alone: ``W`` is
    symmetric and strictly concave so its maximizer is the equal split, and the
    equilibrium condition ``g_i(x_i) = p`` with one common ``g`` and one common ``p``
    forces one common share.
    """
    vals, c = symmetric_instance(n, beta, capacity)
    opt, ne = solve_central(vals, c), solve_nash(vals, c)
    equal = c / n
    return {
        "n": float(n),
        "opt_max_dev_from_equal_split": float(np.max(np.abs(opt.x - equal)) / c),
        "ne_max_dev_from_equal_split": float(np.max(np.abs(ne.x - equal)) / c),
        "loss": efficiency_loss(vals, ne.x, opt.x),
        # p* = g(C/n) = v'(C/n)(1 - 1/n), with no root-find involved.
        "price_rel_err": abs(
            ne.price - float(vals[0].v_prime(equal)) * (1.0 - 1.0 / n)
        ) / ne.price,
    }


#: The hand-computed instance of docs/phase4_nash_equilibrium.md: ``beta_i = 1/2``,
#: ``r_i = 1``, ``a = (8/9, 1/9)``, ``C = 10``. With a common exponent the equilibrium
#: shares solve ``(x_1/x_2)**(2 - beta) = a_1/a_2``, i.e. ``(x_1/x_2)**1.5 = 8``, so
#: ``x_NE = (8, 2)``; the optimum splits as ``a_i**(1/(1-beta)) = a_i**2``, i.e. ``64:1``,
#: so ``x_OPT = (128/13, 2/13)``. Then ``W_NE = 17 sqrt(2)/9``,
#: ``W_OPT = 5 sqrt(26)/9`` and ``L = 1 - 17/(5 sqrt(13))`` exactly.
HAND_INSTANCE_LOSS = 1.0 - 17.0 / (5.0 * np.sqrt(13.0))


def hand_instance() -> tuple[list[Valuation], float]:
    return (
        [Valuation(a=8.0 / 9.0, beta=0.5, r_ref=1.0, label="hand1"),
         Valuation(a=1.0 / 9.0, beta=0.5, r_ref=1.0, label="hand2")],
        10.0,
    )


def check_hand_instance() -> dict[str, float]:
    """The one instance whose equilibrium, optimum and loss were computed by hand."""
    vals, c = hand_instance()
    opt, ne = solve_central(vals, c), solve_nash(vals, c)
    return {
        "x_ne_err_over_c": float(np.max(np.abs(ne.x - np.array([8.0, 2.0])))) / c,
        "x_opt_err_over_c": float(
            np.max(np.abs(opt.x - np.array([128.0 / 13.0, 2.0 / 13.0])))
        ) / c,
        "price_rel_err": abs(ne.price - np.sqrt(2.0) / 45.0) / ne.price,
        "welfare_ne_rel_err": abs(ne.welfare - 17.0 * np.sqrt(2.0) / 9.0) / ne.welfare,
        "welfare_opt_rel_err": abs(opt.welfare - 5.0 * np.sqrt(26.0) / 9.0) / opt.welfare,
        "loss": efficiency_loss(vals, ne.x, opt.x),
        "loss_abs_err": abs(efficiency_loss(vals, ne.x, opt.x) - HAND_INSTANCE_LOSS),
    }


def check_capacity_homogeneity(beta: float = 0.7, n: int = 4, capacity: float = 12.0,
                               t: float = 37.0, seed: int = 20261206) -> dict[str, float]:
    """With a **common** exponent, ``C -> tC`` scales both allocations by ``t`` and leaves
    ``L`` exactly unchanged.

    ``g_i(tx; tC) = t**(beta-1) g_i(x; C)`` and (P) is homogeneous the same way, so this is
    an exact prediction rather than a numerical coincidence -- and it is the reason the
    loss-vs-``C`` sweep of step 22 is flat whenever the fitted exponents happen to coincide.
    """
    rng = np.random.default_rng(seed)
    a = rng.dirichlet(np.full(n, 1.0))
    refs = rng.choice([4.0, 8.0, 16.0], size=n)
    vals = [Valuation(a=float(ai), beta=beta, r_ref=float(r), label=f"h{i}")
            for i, (ai, r) in enumerate(zip(a, refs))]
    lo_opt, lo_ne = solve_central(vals, capacity), solve_nash(vals, capacity)
    hi_opt, hi_ne = solve_central(vals, t * capacity), solve_nash(vals, t * capacity)
    return {
        "opt_scaling_err": float(np.max(np.abs(hi_opt.x - t * lo_opt.x))) / (t * capacity),
        "ne_scaling_err": float(np.max(np.abs(hi_ne.x - t * lo_ne.x))) / (t * capacity),
        "loss_abs_diff": abs(
            efficiency_loss(vals, hi_ne.x, hi_opt.x)
            - efficiency_loss(vals, lo_ne.x, lo_opt.x)
        ),
        "price_rel_err": abs(hi_ne.price - t ** (beta - 1.0) * lo_ne.price) / hi_ne.price,
    }


def selftest(n_random: int = 25, seed: int = 20261206,
             verbose: bool = True) -> tuple[bool, list[str]]:
    """The analytic anchors plus full verification of random admissible instances.

    Returns ``(passed, lines)``; the caller prints or writes ``lines``. Random instances
    come from :func:`src.central.random_instance`, which is deliberately harsher than
    anything the sweeps run (Dirichlet(0.5) weights, so optimal shares span tens of orders
    of magnitude).
    """
    from src.central import random_instance

    lines: list[str] = ["Phase 5 -- src.verify selftest", ""]
    ok = True

    lines.append("== Step 20: symmetric instances (identical users, equal weights) ==")
    lines.append("   expect x_NE = x_OPT = C/n and L = 0, with p* = v'(C/n)(1 - 1/n)")
    for n in (2, 3, 7, 11):
        m = check_symmetric(n=n)
        good = (m["opt_max_dev_from_equal_split"] <= 1e-12
                and m["ne_max_dev_from_equal_split"] <= 1e-12
                and abs(m["loss"]) <= LOSS_SLACK
                and m["price_rel_err"] <= 1e-12)
        ok &= good
        lines.append(
            f"   n = {n:2d}   |x_OPT - C/n|/C = {m['opt_max_dev_from_equal_split']:.2e}   "
            f"|x_NE - C/n|/C = {m['ne_max_dev_from_equal_split']:.2e}   "
            f"L = {m['loss']:+.2e}   p* err = {m['price_rel_err']:.2e}   "
            f"{'ok' if good else 'FAIL'}"
        )

    lines += ["", "== The hand-computed instance (beta = 1/2, a = (8/9, 1/9), C = 10) ==",
              f"   closed form: x_NE = (8, 2), x_OPT = (128/13, 2/13), "
              f"L = 1 - 17/(5 sqrt 13) = {HAND_INSTANCE_LOSS:.12f}"]
    m = check_hand_instance()
    good = (m["x_ne_err_over_c"] <= 1e-12 and m["x_opt_err_over_c"] <= 1e-12
            and m["loss_abs_err"] <= 1e-12 and m["price_rel_err"] <= 1e-12
            and m["welfare_ne_rel_err"] <= 1e-12 and m["welfare_opt_rel_err"] <= 1e-12)
    ok &= good
    lines.append(
        f"   computed  L = {m['loss']:.12f}   |dL| = {m['loss_abs_err']:.2e}   "
        f"|dx_NE|/C = {m['x_ne_err_over_c']:.2e}   |dx_OPT|/C = {m['x_opt_err_over_c']:.2e}"
        f"   {'ok' if good else 'FAIL'}"
    )

    lines += ["", "== Capacity homogeneity at a common exponent (C -> tC scales x by t) =="]
    m = check_capacity_homogeneity()
    good = (m["opt_scaling_err"] <= 1e-12 and m["ne_scaling_err"] <= 1e-12
            and m["loss_abs_diff"] <= 1e-12 and m["price_rel_err"] <= 1e-12)
    ok &= good
    lines.append(
        f"   t = 37   |x(tC) - t x(C)|/(tC): OPT {m['opt_scaling_err']:.2e}, "
        f"NE {m['ne_scaling_err']:.2e}   |dL| = {m['loss_abs_diff']:.2e}   "
        f"p* err = {m['price_rel_err']:.2e}   {'ok' if good else 'FAIL'}"
    )

    lines += ["", f"== Full verification of {n_random} random instances "
                  f"(n in [2, 12], C in [1, 500], seed {seed}) =="]
    rng = np.random.default_rng(seed)
    worst: dict[str, float] = {}
    losses: list[float] = []
    n_failed = 0
    for k in range(n_random):
        n = int(rng.integers(2, 13))
        vals, capacity = random_instance(rng, n)
        v = verify_instance(vals, capacity, context=f"random instance {k} (n={n})")
        losses.append(v.metrics["loss"])
        for key, val in v.metrics.items():
            if key.startswith(("welfare", "loss")) or key.endswith("min_share"):
                continue
            worst[key] = max(worst.get(key, 0.0), float(val))
        if not v.passed:
            n_failed += 1
            ok = False
            lines.append(f"   instance {k} (n = {n}, C = {capacity:g}) FAILED:")
            lines += [f"     {msg}" for msg in v.failures]
    loss = np.array(losses)
    lines += [
        f"   instances failing verification: {n_failed} / {n_random}",
        "   worst residual over all of them:",
        *[f"     {k:<34} {v:.3e}" for k, v in sorted(worst.items())],
        f"   L over the same instances: [{loss.min():.6f}, {loss.max():.6f}], "
        f"median {np.median(loss):.6f}",
        f"   all inside [0, 0.25]: {bool(np.all((loss >= 0.0) & (loss <= 0.25)))}",
    ]

    lines += ["", f"SELFTEST {'PASSED' if ok else 'FAILED'}"]
    if verbose:
        print("\n".join(lines))
    return ok, lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true",
                    help="run the analytic anchors and random-instance verification")
    ap.add_argument("--instances", type=int, default=25,
                    help="random instances to verify in the selftest (default: 25)")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--no-write", action="store_true", help="print only")
    args = ap.parse_args()

    ok, lines = selftest(n_random=args.instances, seed=args.seed)
    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "verify_selftest.txt").write_text("\n".join(lines) + "\n")
        print("\nWrote results/verify_selftest.txt")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
