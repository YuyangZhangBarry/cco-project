"""Phase 3 steps 12-14: the KKT solution of (P), and CVXPY agreement.

The analytic anchors used here:

* **Symmetric instance.** Identical users with equal weights must split evenly,
  ``x_i = C/n``, by symmetry of (P) and uniqueness of its maximizer.
* **Common exponent.** If every ``beta_i = beta``, stationarity gives
  ``x_i = (beta/lambda)**(1/(1-beta)) * q_i`` with ``q_i = (a_i r_i**-beta)**(1/(1-beta))``,
  so the optimum is available in closed form, ``x_i = C q_i / sum_j q_j``, with no
  root-find at all. That is the strongest available check on the solver.
* **Optimality.** ``W(x_OPT)`` must beat ``W`` at every randomly drawn feasible point.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.central import (
    CROSS_CHECK_WTOL,
    CROSS_CHECK_XTOL,
    CVXPY_SOLVER,
    CVXPY_SOLVER_OPTS,
    CentralSolution,
    random_instance,
    allocation_at,
    cross_check,
    kkt_residuals,
    lambda_bracket,
    log_allocation_at,
    solve_central,
    solve_central_cvxpy,
)
from src.valuations import Valuation, scale_weights, welfare

CAPACITIES = [1e-3, 0.5, 8.0, 44.0, 1e4]


def equal_beta_closed_form(vals, capacity: float) -> np.ndarray:
    """``x_i = C q_i / sum_j q_j``, valid only when all ``beta_i`` coincide."""
    beta = vals[0].beta
    assert all(v.beta == beta for v in vals)
    q = np.array([(v.a * v.r_ref ** (-beta)) ** (1.0 / (1.0 - beta)) for v in vals])
    return capacity * q / q.sum()


# -- the analytic anchors ------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 7])
@pytest.mark.parametrize("capacity", CAPACITIES)
def test_symmetric_instance_splits_evenly(n: int, capacity: float) -> None:
    vals = [Valuation(a=1.0 / n, beta=0.6, r_ref=4.0, label=f"u{i}") for i in range(n)]
    sol = solve_central(vals, capacity)
    assert np.allclose(sol.x, capacity / n, rtol=1e-12)
    assert sol.welfare == pytest.approx(welfare(vals, sol.x), rel=1e-15)


@pytest.mark.parametrize("beta", [0.1, 0.4238, 0.6657, 0.8557, 0.95])
@pytest.mark.parametrize("capacity", CAPACITIES)
def test_common_exponent_matches_closed_form(beta: float, capacity: float) -> None:
    a = np.array([0.05, 0.15, 0.3, 0.5])
    refs = np.array([4.0, 6.0, 16.0, 48.0])
    vals = [Valuation(a=float(ai), beta=beta, r_ref=float(r), label=f"u{i}")
            for i, (ai, r) in enumerate(zip(a, refs))]
    sol = solve_central(vals, capacity)
    assert np.allclose(sol.x, equal_beta_closed_form(vals, capacity), rtol=1e-11)


def test_hand_computed_two_user_instance() -> None:
    """``beta = 1/2``, ``r = 1``: stationarity gives ``x_i proportional to a_i**2``.

    With ``a = (1/4, 3/4)`` the ratio is ``(1/3)**2 = 1/9``, so ``C = 10`` splits as
    ``x = (1, 9)``, ``lambda = a_1 / (2 sqrt(x_1)) = 1/8``, and
    ``W = (1/4) * 1 + (3/4) * 3 = 2.5``.
    """
    vals = [Valuation(a=0.25, beta=0.5, r_ref=1.0, label="small"),
            Valuation(a=0.75, beta=0.5, r_ref=1.0, label="big")]
    sol = solve_central(vals, 10.0)
    assert np.allclose(sol.x, [1.0, 9.0], rtol=1e-12)
    assert sol.lam == pytest.approx(0.125, rel=1e-12)
    assert sol.welfare == pytest.approx(2.5, rel=1e-12)


# -- the KKT system itself -----------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_kkt_conditions_hold(seed: int) -> None:
    rng = np.random.default_rng(seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 13)))
    sol = solve_central(vals, capacity)
    res = kkt_residuals(vals, sol.x, sol.lam, capacity)
    assert res["stationarity_rel"] < 1e-12, res   # v_i'(x_i) = lambda for every i
    assert res["capacity_rel"] < 1e-12, res       # the constraint binds
    assert res["min_x"] > 0.0                     # interior, since v_i'(0+) = +inf
    assert sol.lam > 0.0
    assert abs(sol.capacity_residual) < 1e-12


@pytest.mark.parametrize("seed", range(12))
def test_optimum_beats_random_feasible_points(seed: int) -> None:
    rng = np.random.default_rng(1000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 8)))
    sol = solve_central(vals, capacity)
    for _ in range(300):
        y = rng.dirichlet(np.full(len(vals), rng.choice([0.3, 1.0, 5.0]))) * capacity
        assert welfare(vals, y) <= sol.welfare * (1.0 + 1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_bracket_contains_the_root(seed: int) -> None:
    """The bracket of step 13 is a theorem, so check it as one, not just as a hint."""
    rng = np.random.default_rng(2000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 10)))
    lo, hi = lambda_bracket(vals, capacity)
    assert 0.0 < lo <= hi
    s_lo = float(np.exp(log_allocation_at(vals, np.log(lo))).sum())
    s_hi = float(np.exp(log_allocation_at(vals, np.log(hi))).sum())
    assert s_lo >= capacity * (1.0 - 1e-12)
    assert s_hi <= capacity * (1.0 + 1e-12)
    assert lo <= solve_central(vals, capacity).lam <= hi


def test_allocation_is_strictly_decreasing_in_lambda() -> None:
    """``S(lambda)`` strictly decreasing is what makes ``lambda*`` unique."""
    vals = [Valuation(a=0.2, beta=0.3, r_ref=4.0), Valuation(a=0.3, beta=0.7, r_ref=12.0),
            Valuation(a=0.5, beta=0.9, r_ref=48.0)]
    lam = np.geomspace(1e-8, 1e8, 200)
    totals = np.array([allocation_at(vals, float(m)).sum() for m in lam])
    assert np.all(np.diff(totals) < 0.0)
    per_user = np.array([allocation_at(vals, float(m)) for m in lam])
    assert np.all(np.diff(per_user, axis=0) < 0.0)


@pytest.mark.parametrize("capacity", CAPACITIES)
def test_more_capacity_raises_every_share_and_lowers_lambda(capacity: float) -> None:
    vals = [Valuation(a=0.2, beta=0.42, r_ref=4.0), Valuation(a=0.3, beta=0.66, r_ref=6.0),
            Valuation(a=0.5, beta=0.86, r_ref=4.0)]
    small = solve_central(vals, capacity)
    large = solve_central(vals, capacity * 2.0)
    assert np.all(large.x > small.x)
    assert large.lam < small.lam
    assert large.welfare > small.welfare


@pytest.mark.parametrize("seed", range(6))
def test_scale_invariance_of_the_optimum(seed: int) -> None:
    """Scaling all ``a_i`` by ``t`` leaves ``x_OPT`` alone and scales ``lambda*``, ``W``.

    This is what licenses the ``sum a_i = 1`` normalization of the Phase 5 sweeps.
    """
    rng = np.random.default_rng(3000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 10)))
    base = solve_central(vals, capacity)
    for t in (1e-6, 0.5, 7.3, 1e6):
        scaled = solve_central(scale_weights(vals, t), capacity)
        assert np.allclose(scaled.x, base.x, rtol=1e-11)
        assert scaled.lam == pytest.approx(t * base.lam, rel=1e-11)
        assert scaled.welfare == pytest.approx(t * base.welfare, rel=1e-11)


def test_single_user_takes_everything() -> None:
    val = Valuation(a=1.0, beta=0.5, r_ref=4.0)
    sol = solve_central([val], 9.0)
    assert sol.x == pytest.approx([9.0])
    assert sol.lam == pytest.approx(float(val.v_prime(9.0)))


def test_wide_weight_and_exponent_spread_still_solves() -> None:
    """Conditioning check: ``x_i`` spans many orders of magnitude here."""
    vals = [Valuation(a=1e-8, beta=0.95, r_ref=48.0), Valuation(a=1.0, beta=0.05, r_ref=4.0),
            Valuation(a=1e-3, beta=0.5, r_ref=6.0)]
    sol = solve_central(vals, 100.0)
    res = kkt_residuals(vals, sol.x, sol.lam, 100.0)
    assert res["stationarity_rel"] < 1e-10, res
    assert res["capacity_rel"] < 1e-12, res


# -- the CVXPY cross-check -----------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_cvxpy_agrees_with_kkt(seed: int) -> None:
    rng = np.random.default_rng(4000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 9)))
    out = cross_check(vals, capacity)  # raises on disagreement
    assert out["agrees"]
    assert out["x_abs_diff_over_c"] <= CROSS_CHECK_XTOL
    assert out["welfare_rel_diff"] <= CROSS_CHECK_WTOL
    assert out["welfare_gap_kkt_minus_cvxpy"] >= -CROSS_CHECK_WTOL


def test_cvxpy_agrees_on_the_hand_computed_instance() -> None:
    vals = [Valuation(a=0.25, beta=0.5, r_ref=1.0), Valuation(a=0.75, beta=0.5, r_ref=1.0)]
    cvx = solve_central_cvxpy(vals, 10.0)
    assert np.allclose(cvx.x, [1.0, 9.0], atol=1e-6)
    assert cvx.welfare == pytest.approx(2.5, rel=1e-8)
    assert cvx.lam == pytest.approx(0.125, rel=1e-6)


def test_cross_check_reports_instead_of_raising_when_asked() -> None:
    vals = [Valuation(a=0.4, beta=0.5, r_ref=4.0), Valuation(a=0.6, beta=0.8, r_ref=6.0)]
    out = cross_check(vals, 12.0, xtol=0.0, wtol=0.0, raise_on_fail=False)
    assert out["agrees"] is False
    with pytest.raises(AssertionError, match="disagree"):
        cross_check(vals, 12.0, xtol=0.0, wtol=0.0)


# -- input validation ----------------------------------------------------------


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_rejects_bad_capacity(bad: float) -> None:
    vals = [Valuation(a=0.5, beta=0.5, r_ref=4.0)] * 2
    with pytest.raises(ValueError, match="C > 0"):
        solve_central(vals, bad)


def test_rejects_empty_user_set() -> None:
    with pytest.raises(ValueError, match="at least one user"):
        solve_central([], 10.0)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_allocation_at_rejects_nonpositive_lambda(bad: float) -> None:
    with pytest.raises(ValueError, match="lambda > 0"):
        allocation_at([Valuation(a=1.0, beta=0.5, r_ref=4.0)], bad)


def test_kkt_residuals_shape_mismatch() -> None:
    vals = [Valuation(a=0.5, beta=0.5, r_ref=4.0)] * 2
    with pytest.raises(ValueError, match="expected 2 allocations"):
        kkt_residuals(vals, [1.0], 1.0, 2.0)


def test_solution_metadata() -> None:
    vals = [Valuation(a=0.4, beta=0.5, r_ref=4.0), Valuation(a=0.6, beta=0.8, r_ref=6.0)]
    sol = solve_central(vals, 12.0)
    assert isinstance(sol, CentralSolution)
    assert sol.n == 2 and sol.method == "kkt" and sol.capacity == 12.0


# -- the solver fallback chain (added in Phase 5) ------------------------------
#
# Phase 5's sweeps found an instance Clarabel refuses outright. The cross-check is
# corroboration, not the primary solver, so the right behaviour is to try another solver
# and -- if none returns a point -- to say so rather than to pass or to fail the instance.


def test_the_chain_starts_with_the_primary_solver() -> None:
    from src.central import CVXPY_SOLVER_CHAIN, solver_tolerances

    name, opts, xtol, wtol = CVXPY_SOLVER_CHAIN[0]
    assert name == CVXPY_SOLVER
    assert opts == CVXPY_SOLVER_OPTS
    assert (xtol, wtol) == (CROSS_CHECK_XTOL, CROSS_CHECK_WTOL)
    assert len(CVXPY_SOLVER_CHAIN) >= 2, "a chain of one is not a fallback"
    # Every later entry is a looser standard, and says so.
    for _n, _o, x, w in CVXPY_SOLVER_CHAIN[1:]:
        assert x >= xtol and w >= wtol
    assert solver_tolerances("cvxpy:CLARABEL:optimal") == (xtol, wtol)
    assert solver_tolerances("cvxpy:SCS:optimal") == CVXPY_SOLVER_CHAIN[1][2:]
    # An uncalibrated solver is held to the strict standard, not excused.
    assert solver_tolerances("cvxpy:MYSTERY:optimal") == (xtol, wtol)


def test_the_chain_falls_through_a_failing_solver(monkeypatch) -> None:
    """A solver that cannot express the problem must not end the cross-check.

    OSQP is a QP solver: it cannot take the power cones ``cp.power(x, beta)``
    canonicalizes to, so putting it first exercises the fallback for real rather than
    through a stub.
    """
    import src.central as central

    vals, capacity = random_instance(np.random.default_rng(5), 4)
    monkeypatch.setattr(central, "CVXPY_SOLVER_CHAIN",
                        (("OSQP", {}, 1e-4, 1e-8), *central.CVXPY_SOLVER_CHAIN))
    sol = central.solve_central_cvxpy(vals, capacity)
    assert "OSQP" not in sol.method
    kkt = solve_central(vals, capacity)
    assert np.max(np.abs(sol.x - kkt.x)) / capacity < CROSS_CHECK_XTOL


def test_cross_check_unavailable_when_no_solver_returns_a_point(monkeypatch) -> None:
    import src.central as central

    vals, capacity = random_instance(np.random.default_rng(5), 4)
    monkeypatch.setattr(central, "CVXPY_SOLVER_CHAIN", (("OSQP", {}, 1e-4, 1e-8),))
    with pytest.raises(central.CrossCheckUnavailable, match="the KKT solution is unaffected"):
        central.solve_central_cvxpy(vals, capacity)
    # The message must carry enough to find the instance again.
    try:
        central.solve_central_cvxpy(vals, capacity)
    except central.CrossCheckUnavailable as exc:
        for piece in ("n=4", "C=", "a in", "beta in", "OSQP"):
            assert piece in str(exc)


def test_cross_check_unavailable_is_a_runtime_error() -> None:
    """Callers that only know about RuntimeError keep working."""
    from src.central import CrossCheckUnavailable

    assert issubclass(CrossCheckUnavailable, RuntimeError)


def test_naming_a_solver_still_tries_only_that_one(monkeypatch) -> None:
    from src.central import CrossCheckUnavailable, solve_central_cvxpy as solve

    vals, capacity = random_instance(np.random.default_rng(5), 3)
    with pytest.raises(CrossCheckUnavailable, match="OSQP"):
        solve(vals, capacity, solver="OSQP")
    assert "SCS" in solve(vals, capacity, solver="SCS").method


def test_the_scs_fallback_clears_its_own_calibrated_tolerance() -> None:
    """The fallback is judged at *its* accuracy, which is looser and documented as such.

    Holding SCS to Clarabel's `1e-8` welfare tolerance would make a successful
    corroboration read as a disagreement: measured over the harsh random instances, SCS
    reaches ~5e-6 relatively on ``W``, not 1e-10.
    """
    from src.central import solver_tolerances

    xtol, wtol = solver_tolerances("cvxpy:SCS:optimal")
    assert xtol > CROSS_CHECK_XTOL and wtol > CROSS_CHECK_WTOL
    for n in (3, 6, 10):
        vals, capacity = random_instance(np.random.default_rng(100 + n), n)
        kkt = solve_central(vals, capacity)
        scs = solve_central_cvxpy(vals, capacity, solver="SCS")
        assert np.max(np.abs(scs.x - kkt.x)) / capacity < xtol
        assert abs(scs.welfare - kkt.welfare) / kkt.welfare < wtol
        out = cross_check(vals, capacity, solver="SCS", raise_on_fail=False)
        assert out["agrees"], out
        assert (out["xtol"], out["wtol"]) == (xtol, wtol)


def test_cross_check_reports_which_tolerance_it_used() -> None:
    vals, capacity = random_instance(np.random.default_rng(42), 5)
    out = cross_check(vals, capacity)
    assert CVXPY_SOLVER in str(out["solver"])
    assert (out["xtol"], out["wtol"]) == (CROSS_CHECK_XTOL, CROSS_CHECK_WTOL)
    # An explicit tolerance still wins over the per-solver default.
    strict = cross_check(vals, capacity, xtol=0.0, wtol=0.0, raise_on_fail=False)
    assert not strict["agrees"]
    assert (strict["xtol"], strict["wtol"]) == (0.0, 0.0)
