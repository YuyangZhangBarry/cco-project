"""Phase 5 step 23: the per-instance verification itself.

A verifier that always says "passed" is worse than no verifier, so the tests here come in
two halves:

* the **analytic anchors** -- instances whose loss, prices and allocations are known in
  closed form, which :mod:`src.verify` must confirm;
* the **negative controls** -- deliberately wrong inputs (an allocation that violates
  capacity, a bid profile that is not an equilibrium, a weight vector that is not a
  rescaling, a loss outside the bound) which it must *reject*. Those are the tests that
  establish the checks are wired to anything at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.central import random_instance, solve_central
from src.nash import NashSolution, solve_nash
from src.valuations import Valuation, efficiency_loss
from src.verify import (
    DEVIATION_TOL,
    HAND_INSTANCE_LOSS,
    LOSS_HI,
    Verification,
    check_capacity_homogeneity,
    check_hand_instance,
    check_symmetric,
    hand_instance,
    selftest,
    symmetric_instance,
    verify_instance,
)

SEED = 20261206


def instance(n: int, seed: int = SEED):
    return random_instance(np.random.default_rng(seed), n)


# -- the analytic anchors ------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 7, 11])
def test_symmetric_instance_has_zero_loss(n: int) -> None:
    """Step 20's sanity case: identical users, equal weights, even split, no loss."""
    m = check_symmetric(n=n)
    assert m["opt_max_dev_from_equal_split"] == pytest.approx(0.0, abs=1e-12)
    assert m["ne_max_dev_from_equal_split"] == pytest.approx(0.0, abs=1e-12)
    assert m["loss"] == pytest.approx(0.0, abs=1e-12)
    assert m["price_rel_err"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("beta", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("capacity", [1e-2, 30.0, 1e4])
def test_symmetric_instance_verifies_across_the_family(n: int, beta: float,
                                                       capacity: float) -> None:
    vals, c = symmetric_instance(n, beta=beta, capacity=capacity)
    v = verify_instance(vals, c)
    assert v.passed, v.failures
    assert v.metrics["loss"] == pytest.approx(0.0, abs=1e-12)


def test_hand_computed_instance() -> None:
    """``beta = 1/2``, ``a = (8/9, 1/9)``, ``C = 10``: every quantity in closed form."""
    m = check_hand_instance()
    assert m["x_ne_err_over_c"] == pytest.approx(0.0, abs=1e-12)
    assert m["x_opt_err_over_c"] == pytest.approx(0.0, abs=1e-12)
    assert m["price_rel_err"] == pytest.approx(0.0, abs=1e-12)
    assert m["welfare_ne_rel_err"] == pytest.approx(0.0, abs=1e-12)
    assert m["welfare_opt_rel_err"] == pytest.approx(0.0, abs=1e-12)
    assert m["loss"] == pytest.approx(HAND_INSTANCE_LOSS, abs=1e-12)
    # The closed form itself, spelled out independently of src.verify's constant.
    assert HAND_INSTANCE_LOSS == pytest.approx(0.05700966641, abs=1e-10)


def test_hand_instance_passes_full_verification() -> None:
    vals, c = hand_instance()
    assert verify_instance(vals, c).passed


@pytest.mark.parametrize("beta", [0.2, 0.7, 0.95])
def test_capacity_homogeneity_at_a_common_exponent(beta: float) -> None:
    """``C -> tC`` scales both allocations by ``t`` and leaves ``L`` exactly alone."""
    m = check_capacity_homogeneity(beta=beta)
    assert m["opt_scaling_err"] == pytest.approx(0.0, abs=1e-12)
    assert m["ne_scaling_err"] == pytest.approx(0.0, abs=1e-12)
    assert m["loss_abs_diff"] == pytest.approx(0.0, abs=1e-12)
    assert m["price_rel_err"] == pytest.approx(0.0, abs=1e-12)


# -- random instances ----------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 5, 8, 12])
def test_random_instances_pass_every_check(n: int) -> None:
    vals, c = instance(n)
    v = verify_instance(vals, c, context=f"n={n}")
    assert v.passed, v.failures
    assert not v.skipped
    assert 0.0 <= v.metrics["loss"] <= LOSS_HI


def test_selftest_passes_and_reports() -> None:
    ok, lines = selftest(n_random=6, seed=SEED, verbose=False)
    assert ok
    assert lines[-1] == "SELFTEST PASSED"
    assert any("hand-computed" in ln for ln in lines)


# -- what the toggles actually switch off --------------------------------------


def test_cheap_path_skips_exactly_the_three_expensive_checks() -> None:
    vals, c = instance(4)
    cheap = verify_instance(vals, c, cvxpy=False, deviation=False, scale_factors=())
    assert cheap.passed
    assert set(cheap.skipped) == {"cvxpy_agrees", "no_profitable_deviation",
                                  "scale_invariance"}
    # The cheap half is not empty: feasibility, KKT, the FOC, the share rule, the welfare
    # ordering and the bound all still ran.
    assert set(cheap.checks) == {
        "opt_capacity_binds", "opt_positive", "ne_capacity_binds", "ne_positive",
        "kkt_stationarity", "ne_foc", "ne_share_rule", "welfare_ordering",
        "loss_in_bound",
    }
    full = verify_instance(vals, c)
    assert set(full.checks) > set(cheap.checks)


def test_passed_solutions_are_verified_as_given_not_recomputed() -> None:
    """Handing in a corrupted solution must fail, or the checks are decorative."""
    vals, c = instance(3)
    opt, ne = solve_central(vals, c), solve_nash(vals, c)
    bad = NashSolution(x=ne.x * 1.5, b=ne.b, price=ne.price, welfare=ne.welfare,
                       capacity=c, method="corrupted")
    v = verify_instance(vals, c, opt, bad, cvxpy=False, deviation=False,
                        scale_factors=())
    assert not v.passed
    assert "ne_capacity_binds" in v.failure_summary
    assert "ne_share_rule" in v.failure_summary


# -- negative controls ---------------------------------------------------------


def test_non_equilibrium_bids_are_rejected_by_the_deviation_scan() -> None:
    """Perturb one bid: the FOC and the deviation scan must both object."""
    vals, c = instance(3)
    ne = solve_nash(vals, c)
    b = ne.b.copy()
    b[0] *= 1.4
    x = c * b / b.sum()
    perturbed = NashSolution(x=x, b=b, price=float(b.sum() / c),
                             welfare=float(sum(v.v(xi) for v, xi in zip(vals, x))),
                             capacity=c, method="perturbed")
    v = verify_instance(vals, c, ne=perturbed, cvxpy=False, scale_factors=())
    assert not v.passed
    assert "ne_foc" in v.failure_summary
    assert "no_profitable_deviation" in v.failure_summary
    assert v.metrics["max_deviation_gain_rel"] > DEVIATION_TOL


def test_a_suboptimal_allocation_fails_the_kkt_check() -> None:
    """Move capacity between two users at the optimum: stationarity breaks."""
    vals, c = instance(4)
    opt = solve_central(vals, c)
    x = opt.x.copy()
    step = 0.1 * min(x[0], x[1])
    x[0] += step
    x[1] -= step
    from src.central import CentralSolution

    bad = CentralSolution(x=x, welfare=float(sum(v.v(xi) for v, xi in zip(vals, x))),
                          lam=opt.lam, capacity=c, method="perturbed")
    v = verify_instance(vals, c, opt=bad, cvxpy=False, deviation=False,
                        scale_factors=())
    assert not v.passed
    assert "kkt_stationarity" in v.failure_summary
    # Capacity still binds -- the perturbation was deliberately feasible, so this is a
    # test of stationarity alone.
    assert v.checks["opt_capacity_binds"]


def test_welfare_ordering_and_bound_catch_a_wrong_optimum() -> None:
    """If the 'optimum' is below the equilibrium, both the ordering and L must object."""
    vals, c = instance(3)
    from src.central import CentralSolution

    opt, ne = solve_central(vals, c), solve_nash(vals, c)
    # The equal split is feasible but suboptimal; here it is *worse* than the equilibrium.
    equal = np.full(len(vals), c / len(vals))
    fake = CentralSolution(
        x=equal, welfare=float(sum(v.v(xi) for v, xi in zip(vals, equal))),
        lam=opt.lam, capacity=c, method="equal-split",
    )
    loss = efficiency_loss(vals, ne.x, equal)
    assert loss < 0.0, "pick an instance where the equilibrium beats the equal split"
    v = verify_instance(vals, c, opt=fake, ne=ne, cvxpy=False, deviation=False,
                        scale_factors=())
    assert not v.passed
    assert "welfare_ordering" in v.failure_summary
    assert "loss_in_bound" in v.failure_summary


def test_the_loss_bound_message_says_it_is_a_bug_not_a_discovery() -> None:
    """The one check whose failure must not be read as a result."""
    vals, c = instance(3)
    from src.central import CentralSolution

    ne = solve_nash(vals, c)
    equal = np.full(len(vals), c / len(vals))
    fake = CentralSolution(x=equal, welfare=1e-9, lam=1.0, capacity=c, method="fake")
    v = verify_instance(vals, c, opt=fake, ne=ne, cvxpy=False, deviation=False,
                        scale_factors=())
    msg = next(m for m in v.failures if "Johari" in m)
    assert "BUG in this repo" in msg
    assert "not a counterexample" in msg


def test_zero_shares_are_rejected_as_underflow() -> None:
    from src.central import CentralSolution

    vals, c = instance(3)
    opt = solve_central(vals, c)
    x = opt.x.copy()
    x[-1] = 0.0
    x[0] += opt.x[-1]
    bad = CentralSolution(x=x, welfare=opt.welfare, lam=opt.lam, capacity=c,
                          method="zeroed")
    v = verify_instance(vals, c, opt=bad, cvxpy=False, deviation=False,
                        scale_factors=())
    assert not v.checks["opt_positive"]
    assert "underflow" in next(m for m in v.failures if "min_i x_i" in m)


# -- the Verification container ------------------------------------------------


def test_verification_reports_failures_in_check_order() -> None:
    v = Verification(
        checks={"a": True, "b": False, "c": False},
        metrics={},
        messages={"b": "b broke", "c": "c broke"},
    )
    assert not v.passed
    assert v.failures == ["b broke", "c broke"]
    assert v.failure_summary == "b|c"
    with pytest.raises(AssertionError, match="b broke"):
        v.raise_if_failed("the context")


def test_verification_without_a_message_falls_back_to_the_check_name() -> None:
    v = Verification(checks={"nameless": False}, metrics={})
    assert v.failures == ["nameless"]


def test_passing_verification_raises_nothing_and_returns_itself() -> None:
    v = Verification(checks={"a": True}, metrics={})
    assert v.passed
    assert v.raise_if_failed() is v
    assert v.failure_summary == ""


def test_raise_on_fail_is_honoured() -> None:
    vals, c = instance(3)
    from src.central import CentralSolution

    opt = solve_central(vals, c)
    bad = CentralSolution(x=opt.x * 2.0, welfare=opt.welfare, lam=opt.lam, capacity=c,
                          method="bad")
    with pytest.raises(AssertionError, match="verification failed for n=3"):
        verify_instance(vals, c, opt=bad, cvxpy=False, deviation=False,
                        scale_factors=(), raise_on_fail=True, context="n=3")


# -- input validation ----------------------------------------------------------


def test_single_user_instance_is_rejected() -> None:
    with pytest.raises(ValueError, match="n >= 2"):
        verify_instance([Valuation(a=1.0, beta=0.5, r_ref=4.0)], 10.0)


# -- an unavailable cross-check is recorded, not swallowed and not a failure ----


def test_an_unavailable_cvxpy_cross_check_does_not_fail_the_instance(monkeypatch) -> None:
    """No conic solver returns a point: the KKT residuals still stand, so the instance
    passes -- but the row must say the corroboration was not obtained."""
    import src.central as central

    monkeypatch.setattr(central, "CVXPY_SOLVER_CHAIN", (("OSQP", {}, 1e-4, 1e-8),))
    vals, c = instance(4)
    v = verify_instance(vals, c)
    assert v.passed, v.failures
    assert "cvxpy_agrees" not in v.checks
    assert any(s.startswith("cvxpy_agrees(") for s in v.skipped)
    assert v.metrics["cvxpy_unavailable"] == 1.0
    assert any("cross-check unavailable" in note for note in v.notes)
    assert any("KKT solution is unaffected" in note for note in v.notes)


def test_an_available_cross_check_records_zero_unavailable() -> None:
    vals, c = instance(4)
    v = verify_instance(vals, c)
    assert v.metrics["cvxpy_unavailable"] == 0.0
    assert v.checks["cvxpy_agrees"]
    assert v.notes == ()


def test_the_sweep_row_carries_the_unavailable_flag(monkeypatch) -> None:
    import src.central as central
    from src.experiments import Instance, admissible, default_capacity, evaluate
    import numpy as np

    monkeypatch.setattr(central, "CVXPY_SOLVER_CHAIN", (("OSQP", {}, 1e-4, 1e-8),))
    fits = admissible()
    inst = Instance(tuple(fits[:3]), np.full(3, 1 / 3), default_capacity(fits[:3]))
    row = evaluate(inst, full_verify=True)
    assert row["verified"]
    assert row["cvxpy_unavailable"] == 1.0
    assert "cross-check unavailable" in row["verify_notes"]
