"""Phase 4 steps 15-18: the equilibrium characterization, its uniqueness, and the solver.

The analytic anchors used here:

* **Symmetric instance.** Identical users with equal weights must split evenly,
  ``x_i = C/n``, with ``p* = g(C/n) = v'(C/n)(1 - 1/n)`` and zero efficiency loss -- the
  sanity case the proposal calls for (Phase 5 step 20).
* **Two users, common exponent.** With ``beta_i = beta`` the FOC pair is solvable by hand.
  Capacity binds, so ``1 - x_1/C = x_2/C``, and dividing the two FOCs kills ``p``:

      a_1 r_1**-beta x_1**(beta-1) x_2 = a_2 r_2**-beta x_2**(beta-1) x_1
      =>  (x_1 / x_2)**(2 - beta) = (a_1 r_1**-beta) / (a_2 r_2**-beta),

  which with ``x_1 + x_2 = C`` pins both shares in closed form, no root-find at all. That
  is the strongest available check on the solver (:func:`two_user_closed_form`). Note the
  contrast with the centralized optimum, where the same hypothesis gives
  ``x_i proportional to (a_i r_i**-beta)**(1/(1-beta))`` -- *same* exponent family, *different*
  exponent, which is exactly where the efficiency loss comes from.
* **One instance done entirely by hand.** ``beta = 1/2``, ``r_i = 1``, ``a = (8/9, 1/9)``,
  ``C = 10``: the ratio above is ``8**(2/3) = 4``, so ``x_NE = (8, 2)``,
  ``p* = sqrt(2)/45``, and ``L = 1 - 17/(5 sqrt(13))``. See
  :func:`test_hand_computed_two_user_instance`.
* **Equilibrium means equilibrium.** No user may gain from any unilateral bid, checked
  against both the exact best response and a dense log-spaced grid.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.central import random_instance, solve_central
from src.nash import (
    CROSS_CHECK_PTOL,
    CROSS_CHECK_XTOL,
    NashSolution,
    best_response,
    cross_check_nash,
    default_start,
    demand,
    g,
    log_gap,
    log_price_bracket,
    log_share,
    logit_demand,
    logit_from_log_gap,
    logit_from_log_share,
    logit_of_share,
    logit_tilted_demand,
    max_deviation_gain,
    nash_residuals,
    payoff,
    random_starts,
    solve_nash,
    solve_nash_best_response,
    solve_nash_fsolve,
    tilted_bracket,
    tilted_demand,
)
from src.valuations import Valuation, efficiency_loss, scale_weights, welfare

CAPACITIES = [1e-3, 0.5, 8.0, 44.0, 1e4]

#: A pinned instance on which the *undamped* best-response dynamics diverge. Asymmetric,
#: two users, both exponents near 1 -- see ``_BR_DAMPING`` in :mod:`src.nash`.
DIVERGENT_PAIR = [
    Valuation(a=0.8210032209714357, beta=0.8952619628217929, r_ref=4.0, label="hot"),
    Valuation(a=0.17899677902856426, beta=0.8087225601574275, r_ref=24.0, label="cold"),
]
DIVERGENT_CAPACITY = 379.087641594676


def two_user_closed_form(vals, capacity: float) -> np.ndarray:
    """``x_NE`` for two users sharing one exponent -- derived in the module docstring."""
    assert len(vals) == 2 and vals[0].beta == vals[1].beta
    beta = vals[0].beta
    kappa = (vals[0].a * vals[0].r_ref ** -beta) / (vals[1].a * vals[1].r_ref ** -beta)
    ratio = kappa ** (1.0 / (2.0 - beta))        # x_1 / x_2
    return capacity * np.array([ratio, 1.0]) / (1.0 + ratio)


# -- the analytic anchors ------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 7])
@pytest.mark.parametrize("capacity", CAPACITIES)
def test_symmetric_instance_splits_evenly(n: int, capacity: float) -> None:
    vals = [Valuation(a=1.0 / n, beta=0.6, r_ref=4.0, label=f"u{i}") for i in range(n)]
    ne = solve_nash(vals, capacity)
    assert np.allclose(ne.x, capacity / n, rtol=1e-12)
    assert ne.price == pytest.approx(g(vals[0], capacity / n, capacity), rel=1e-12)
    assert np.allclose(ne.b, ne.price * capacity / n, rtol=1e-12)
    assert ne.total_bid == pytest.approx(ne.price * capacity, rel=1e-12)
    assert ne.welfare == pytest.approx(welfare(vals, ne.x), rel=1e-15)


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("capacity", CAPACITIES)
def test_symmetric_instance_has_zero_efficiency_loss(n: int, capacity: float) -> None:
    """Phase 5 step 20's sanity case: identical users, equal weights, nothing lost."""
    vals = [Valuation(a=1.0 / n, beta=0.42, r_ref=6.0, label=f"u{i}") for i in range(n)]
    ne = solve_nash(vals, capacity)
    opt = solve_central(vals, capacity)
    assert np.allclose(ne.x, opt.x, rtol=1e-11)
    assert efficiency_loss(vals, ne.x, opt.x) == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("beta", [0.1, 0.4238, 0.6657, 0.8557, 0.95])
@pytest.mark.parametrize("capacity", CAPACITIES)
def test_two_users_match_the_closed_form(beta: float, capacity: float) -> None:
    vals = [Valuation(a=0.3, beta=beta, r_ref=4.0, label="u0"),
            Valuation(a=0.7, beta=beta, r_ref=48.0, label="u1")]
    ne = solve_nash(vals, capacity)
    assert np.allclose(ne.x, two_user_closed_form(vals, capacity), rtol=1e-11)


@pytest.mark.parametrize("seed", range(20))
def test_two_user_closed_form_over_random_pairs(seed: int) -> None:
    rng = np.random.default_rng(5000 + seed)
    beta = float(rng.uniform(0.05, 0.95))
    a = rng.dirichlet([1.0, 1.0])
    refs = rng.choice([4.0, 6.0, 12.0, 48.0], size=2)
    capacity = float(rng.uniform(1.0, 400.0))
    vals = [Valuation(a=float(ai), beta=beta, r_ref=float(r))
            for ai, r in zip(a, refs)]
    ne = solve_nash(vals, capacity)
    expected = two_user_closed_form(vals, capacity)
    assert np.max(np.abs(ne.x - expected)) / capacity < 1e-13


def test_hand_computed_two_user_instance() -> None:
    """``beta = 1/2``, ``r = 1``, ``a = (8/9, 1/9)``, ``C = 10``.

    The share ratio is ``(a_1/a_2)**(1/(2-beta)) = 8**(2/3) = 4``, so ``x_NE = (8, 2)``.
    The FOC of the second user, ``a_2 (x_1/C) = 2 p sqrt(x_2)``, then gives
    ``p* = (1/9)(8/10)/(2 sqrt 2) = sqrt(2)/45``, and ``b = p* x``.

    Welfare: ``W(x_NE) = (8 sqrt 8 + sqrt 2)/9 = 17 sqrt 2 / 9``. The centralized optimum
    of the same instance splits as ``x_i proportional to a_i**2``, i.e. ``64:1``, so
    ``x_OPT = (128/13, 2/13)`` and ``W(x_OPT) = 65 sqrt 2/(9 sqrt 13) = 5 sqrt 26 / 9``.
    Hence ``L = 1 - 17 sqrt 2 / (5 sqrt 26) = 1 - 17/(5 sqrt 13) = 0.05700967...``.
    """
    vals = [Valuation(a=8.0 / 9.0, beta=0.5, r_ref=1.0, label="big"),
            Valuation(a=1.0 / 9.0, beta=0.5, r_ref=1.0, label="small")]
    ne = solve_nash(vals, 10.0)
    assert np.allclose(ne.x, [8.0, 2.0], rtol=1e-12)
    assert ne.price == pytest.approx(np.sqrt(2.0) / 45.0, rel=1e-12)
    assert np.allclose(ne.b, np.sqrt(2.0) / 45.0 * np.array([8.0, 2.0]), rtol=1e-12)
    assert ne.welfare == pytest.approx(17.0 * np.sqrt(2.0) / 9.0, rel=1e-12)

    opt = solve_central(vals, 10.0)
    assert np.allclose(opt.x, [128.0 / 13.0, 2.0 / 13.0], rtol=1e-12)
    assert opt.welfare == pytest.approx(5.0 * np.sqrt(26.0) / 9.0, rel=1e-12)
    assert efficiency_loss(vals, ne.x, opt.x) == pytest.approx(
        1.0 - 17.0 / (5.0 * np.sqrt(13.0)), rel=1e-12
    )


# -- the equilibrium conditions themselves -------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_equilibrium_conditions_hold(seed: int) -> None:
    rng = np.random.default_rng(6000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 13)))
    ne = solve_nash(vals, capacity)
    res = nash_residuals(vals, ne.x, ne.b, capacity)
    assert res["foc_rel"] < 1e-12, res          # g_i(x_i) = p* for every i
    assert res["capacity_rel"] < 1e-12, res     # the shares exhaust C
    assert res["share_rule_rel"] < 1e-12, res   # b and x are consistent
    assert res["min_x"] > 0.0 and res["min_b"] > 0.0   # nobody sits out
    assert res["price"] == pytest.approx(ne.price, rel=1e-14)
    assert ne.price > 0.0
    assert abs(ne.capacity_residual) < 1e-12


@pytest.mark.parametrize("seed", range(12))
def test_no_user_gains_from_a_unilateral_deviation(seed: int) -> None:
    """The defining property of an equilibrium, checked without using the FOC."""
    rng = np.random.default_rng(7000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 8)))
    ne = solve_nash(vals, capacity)
    dev = max_deviation_gain(vals, ne.b, capacity)
    assert dev["max_gain_rel"] < 1e-10, dev
    assert dev["max_gain_best_response"] < 1e-10 * max(dev["payoff_scale"], 1e-300)


@pytest.mark.parametrize("seed", range(8))
def test_every_user_earns_a_positive_payoff(seed: int) -> None:
    """``u_i > 0`` at equilibrium: bidding is worth it, which is why ``b_i > 0``."""
    rng = np.random.default_rng(7500 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 10)))
    ne = solve_nash(vals, capacity)
    total = ne.total_bid
    for val, bi in zip(vals, ne.b):
        assert payoff(val, float(bi), total - float(bi), capacity) > 0.0


@pytest.mark.parametrize("seed", range(10))
def test_best_response_reproduces_the_equilibrium_bids(seed: int) -> None:
    rng = np.random.default_rng(8000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 10)))
    ne = solve_nash(vals, capacity)
    total = ne.total_bid
    for i, val in enumerate(vals):
        x_br, b_br = best_response(val, total - float(ne.b[i]), capacity)
        assert b_br == pytest.approx(float(ne.b[i]), rel=1e-10)
        assert abs(x_br - float(ne.x[i])) / capacity < 1e-12


def test_best_response_is_the_argmax_of_the_payoff() -> None:
    """Checks the concavity argument of step 15, not just the stationary point."""
    val = Valuation(a=0.4, beta=0.63, r_ref=6.0)
    capacity = 30.0
    for b_others in (1e-4, 0.01, 1.0, 5.0, 100.0):
        _, b_star = best_response(val, b_others, capacity)
        best = payoff(val, b_star, b_others, capacity)
        grid = np.geomspace(b_star * 1e-6, b_star * 1e6, 4001)
        on_grid = max(payoff(val, float(bi), b_others, capacity) for bi in grid)
        assert best >= on_grid - 1e-12 * abs(best)   # the grid straddles b_star itself
        assert best > 0.0


# -- monotonicity: the structure the uniqueness proof rests on -----------------


def test_g_is_a_strictly_decreasing_bijection() -> None:
    val = Valuation(a=0.3, beta=0.7, r_ref=12.0)
    capacity = 20.0
    x = capacity * (1.0 / (1.0 + np.exp(-np.linspace(-30.0, 30.0, 400))))
    vals_g = np.array([g(val, float(xi), capacity) for xi in x])
    assert np.all(vals_g > 0.0)
    assert np.all(np.diff(vals_g) < 0.0)
    # and the inverse round-trips over the whole range
    for m in np.geomspace(vals_g.min(), vals_g.max(), 60):
        x_m = tilted_demand(val, float(m), capacity, tilt=1.0)
        assert g(val, x_m, capacity) == pytest.approx(float(m), rel=1e-10)


@pytest.mark.parametrize("tilt", [1.0, 2.0])
@pytest.mark.parametrize("seed", range(6))
def test_inner_bracket_contains_the_root(tilt: float, seed: int) -> None:
    """The bracket of :func:`tilted_bracket` is a theorem, so check it as one."""
    rng = np.random.default_rng(9000 + seed)
    vals, capacity = random_instance(rng, 3)
    val = vals[0]
    for log_m in np.linspace(-60.0, 60.0, 25):
        lo, hi = tilted_bracket(val, float(log_m), capacity, tilt)
        assert lo < hi
        u = logit_tilted_demand(val, float(log_m), capacity, tilt)
        assert lo <= u <= hi
        # The share stays strictly inside (0, C) *as a logit* at every scale. Materialized
        # as a float it need not: at log m = -60 this user's share is within 1e-23 of C, so
        # `x` rounds to exactly C while `log_gap(u)` still reports the true gap. That gap
        # is why the solver carries u rather than x.
        assert log_share(u) < 0.0 and log_gap(u) < 0.0
        x = capacity * np.exp(log_share(u))
        assert 0.0 < x <= capacity


def test_demand_and_total_demand_decrease_in_the_price() -> None:
    """``S(p)`` strictly decreasing is what makes ``p*`` unique."""
    vals = [Valuation(a=0.2, beta=0.3, r_ref=4.0), Valuation(a=0.3, beta=0.7, r_ref=12.0),
            Valuation(a=0.5, beta=0.9, r_ref=48.0)]
    capacity = 24.0
    prices = np.geomspace(1e-8, 1e8, 200)
    per_user = np.array([[demand(v, float(p), capacity) for v in vals] for p in prices])
    assert np.all(per_user > 0.0) and np.all(per_user < capacity)
    assert np.all(np.diff(per_user, axis=0) < 0.0)
    assert np.all(np.diff(per_user.sum(axis=1)) < 0.0)


@pytest.mark.parametrize("seed", range(8))
def test_price_bracket_contains_the_root(seed: int) -> None:
    """``[min_i g_i(C/n), max_i g_i(C/n)]`` brackets ``p*``, and ``S`` straddles ``C``."""
    rng = np.random.default_rng(10_000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 10)))
    t_lo, t_hi = log_price_bracket(vals, capacity)
    assert t_lo <= t_hi
    s_lo = sum(demand(v, float(np.exp(t_lo)), capacity) for v in vals)
    s_hi = sum(demand(v, float(np.exp(t_hi)), capacity) for v in vals)
    assert s_lo >= capacity * (1.0 - 1e-12)
    assert s_hi <= capacity * (1.0 + 1e-12)
    assert np.exp(t_lo) <= solve_nash(vals, capacity).price <= np.exp(t_hi)


@pytest.mark.parametrize("seed", range(6))
def test_scale_invariance_of_the_equilibrium(seed: int) -> None:
    """Scaling all ``a_i`` by ``t`` leaves ``x_NE`` alone and scales ``p*``, ``b``, ``W``.

    The equilibrium half of what licenses the ``sum a_i = 1`` normalization of Phase 5.
    """
    rng = np.random.default_rng(11_000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 10)))
    base = solve_nash(vals, capacity)
    for t in (1e-6, 0.5, 7.3, 1e6):
        scaled = solve_nash(scale_weights(vals, t), capacity)
        assert np.max(np.abs(scaled.x - base.x)) / capacity < 1e-12
        assert scaled.price == pytest.approx(t * base.price, rel=1e-11)
        assert np.allclose(scaled.b, t * base.b, rtol=1e-10)
        assert scaled.welfare == pytest.approx(t * base.welfare, rel=1e-11)


@pytest.mark.parametrize("beta", [0.25, 0.7])
def test_common_exponent_makes_the_loss_independent_of_capacity(beta: float) -> None:
    """With every ``beta_i = beta``, ``C -> tC`` scales both allocations by ``t``.

    ``g_i(tx; tC) = t**(beta-1) g_i(x; C)``, so the clearing condition maps to itself with
    ``p* -> t**(beta-1) p*``; the same homogeneity holds for (P). So ``L`` depends on the
    weights and exponents but not on ``C`` -- a prediction Phase 5's loss-vs-``C`` sweep
    must reproduce exactly in this special case, and only approximately otherwise.
    """
    vals = [Valuation(a=0.2, beta=beta, r_ref=4.0), Valuation(a=0.3, beta=beta, r_ref=6.0),
            Valuation(a=0.5, beta=beta, r_ref=16.0)]
    base_c = 12.0
    base_ne = solve_nash(vals, base_c)
    base_loss = efficiency_loss(vals, base_ne.x, solve_central(vals, base_c).x)
    for t in (0.01, 0.5, 3.0, 250.0):
        ne = solve_nash(vals, t * base_c)
        assert np.allclose(ne.x, t * base_ne.x, rtol=1e-11)
        assert ne.price == pytest.approx(t ** (beta - 1.0) * base_ne.price, rel=1e-10)
        loss = efficiency_loss(vals, ne.x, solve_central(vals, t * base_c).x)
        assert loss == pytest.approx(base_loss, rel=1e-10)


# -- the equilibrium against the optimum ---------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_loss_is_between_zero_and_one_quarter(seed: int) -> None:
    """The Johari-Tsitsiklis bound. The power-law family satisfies their hypotheses
    (``v_i`` continuous, concave, strictly increasing, ``v_i(0) = 0``), so a violation
    here would be a bug in this repo and not a discovery."""
    rng = np.random.default_rng(12_000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 13)))
    ne = solve_nash(vals, capacity)
    opt = solve_central(vals, capacity)
    loss = efficiency_loss(vals, ne.x, opt.x)
    assert -1e-12 <= loss <= 0.25, (loss, len(vals), capacity)
    assert ne.welfare <= opt.welfare * (1.0 + 1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_the_equilibrium_fails_to_equalize_marginal_values(seed: int) -> None:
    """Where the loss comes from, stated as the one thing that is always true.

    At the optimum every ``v_i'(x_i) = lambda*``: marginal social values are equalized.
    At the equilibrium ``v_i'(x_i) = p* / (1 - x_i/C)``, so a user holding a large share
    is charged an effective marginal price *above* ``p*`` and stops short. Marginal values
    are therefore equalized at the optimum and spread apart at the equilibrium, by exactly
    the factor ``(1 - x_i/C)``, and the spread vanishes only when all shares coincide --
    which is the symmetric case with zero loss.

    (``p* < lambda*`` always, which this docstring previously denied. Phase 6 proves it in
    one line: if ``p* >= lambda*`` then ``v_i'(x_i^NE) = p*/(1 - s_i) > lambda* =
    v_i'(x_i^OPT)`` for every ``i``, so ``x_i^NE < x_i^OPT`` for every ``i`` by strict
    monotonicity of ``v_i'``, and the two allocations cannot both sum to ``C``. See
    ``docs/phase6_headroom_analysis.md``; the assertion is below.)
    """
    rng = np.random.default_rng(16_000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 8)))
    ne = solve_nash(vals, capacity)
    opt = solve_central(vals, capacity)

    mv_opt = np.array([float(v.v_prime(float(xi))) for v, xi in zip(vals, opt.x)])
    mv_ne = np.array([float(v.v_prime(float(xi))) for v, xi in zip(vals, ne.x)])
    assert mv_opt.max() / mv_opt.min() == pytest.approx(1.0, rel=1e-10)
    assert mv_ne.max() / mv_ne.min() > 1.0 + 1e-9
    assert np.allclose(mv_ne * (1.0 - ne.x / capacity), ne.price, rtol=1e-10)
    assert ne.price < opt.lam
    assert efficiency_loss(vals, ne.x, opt.x) > 0.0


def test_the_equilibrium_holds_back_the_biggest_user() -> None:
    """A concrete instance of the mechanism above: ``x_NE`` is compressed towards the
    equal split relative to ``x_OPT``, because the ``(1 - x_i/C)`` factor bites hardest on
    whoever would receive the most capacity."""
    vals = [Valuation(a=0.5, beta=0.2, r_ref=4.0, label="flat"),
            Valuation(a=0.5, beta=0.9, r_ref=4.0, label="steep")]
    capacity = 10.0
    ne = solve_nash(vals, capacity)
    opt = solve_central(vals, capacity)
    assert efficiency_loss(vals, ne.x, opt.x) > 1e-3
    big = int(np.argmax(opt.x))
    assert ne.x[big] < opt.x[big]
    assert ne.x[1 - big] > opt.x[1 - big]


# -- step 18: the corroborating solvers ----------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_three_solvers_agree_from_several_starts(seed: int) -> None:
    rng = np.random.default_rng(13_000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 9)))
    out = cross_check_nash(vals, capacity, n_starts=4, seed=seed)  # raises on disagreement
    assert out["agrees"]
    assert out["x_abs_diff_over_c"] <= CROSS_CHECK_XTOL
    assert out["price_rel_diff"] <= CROSS_CHECK_PTOL
    assert out["alt_foc_rel"] < 1e-10
    assert out["starts"] == 5


def test_cross_check_reports_instead_of_raising_when_asked() -> None:
    vals = [Valuation(a=0.4, beta=0.5, r_ref=4.0), Valuation(a=0.6, beta=0.8, r_ref=6.0)]
    out = cross_check_nash(vals, 12.0, n_starts=1, xtol=0.0, ptol=0.0,
                           raise_on_fail=False)
    assert out["agrees"] is False
    with pytest.raises(AssertionError, match="disagree"):
        cross_check_nash(vals, 12.0, n_starts=1, xtol=0.0, ptol=0.0)


@pytest.mark.parametrize("solver", [solve_nash_best_response, solve_nash_fsolve])
def test_corroborating_solvers_hit_the_hand_computed_instance(solver) -> None:
    vals = [Valuation(a=8.0 / 9.0, beta=0.5, r_ref=1.0),
            Valuation(a=1.0 / 9.0, beta=0.5, r_ref=1.0)]
    alt = solver(vals, 10.0)
    assert np.allclose(alt.x, [8.0, 2.0], rtol=1e-9)
    assert alt.price == pytest.approx(np.sqrt(2.0) / 45.0, rel=1e-9)


def test_damping_rescues_dynamics_that_otherwise_diverge() -> None:
    """Uniqueness of the equilibrium does not make the dynamics stable.

    On :data:`DIVERGENT_PAIR` the undamped round-robin best-response map settles into a
    growing 2-cycle and never converges, while the equilibrium itself is perfectly well
    behaved -- the nested root-find and ``fsolve`` both find it, and the damped iteration
    converges to the same point. Damping cannot change *what* is computed: ``log`` is
    injective, so the damped map has exactly the fixed points of the undamped one.
    """
    vals, capacity = DIVERGENT_PAIR, DIVERGENT_CAPACITY
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_nash_best_response(vals, capacity, damping=1.0, adaptive=False,
                                 max_rounds=400)

    ref = solve_nash(vals, capacity)
    damped = solve_nash_best_response(vals, capacity, damping=0.5, adaptive=False)
    recovered = solve_nash_best_response(vals, capacity, damping=1.0, adaptive=True)
    for alt in (damped, recovered, solve_nash_fsolve(vals, capacity)):
        assert np.max(np.abs(alt.x - ref.x)) / capacity < CROSS_CHECK_XTOL
        assert alt.price == pytest.approx(ref.price, rel=CROSS_CHECK_PTOL)


@pytest.mark.parametrize("seed", range(4))
def test_best_response_iteration_converges_from_extreme_starts(seed: int) -> None:
    rng = np.random.default_rng(14_000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 7)))
    ref = solve_nash(vals, capacity)
    for b0 in random_starts(vals, capacity, rng, 3, spread=12.0):
        alt = solve_nash_best_response(vals, capacity, b0=b0)
        assert np.max(np.abs(alt.x - ref.x)) / capacity < CROSS_CHECK_XTOL


def test_default_start_is_positive_and_instance_scaled() -> None:
    vals = [Valuation(a=1e-8, beta=0.9, r_ref=48.0), Valuation(a=1.0, beta=0.1, r_ref=4.0)]
    start = np.exp(default_start(vals, 100.0))
    assert np.all(start > 0.0) and np.all(np.isfinite(start))
    assert start[0] < start[1]          # the tiny-weight user starts with a tiny bid


# -- conditioning --------------------------------------------------------------


def test_wide_weight_and_exponent_spread_still_solves() -> None:
    """``x_NE`` spans dozens of orders of magnitude here, and one user holds nearly all
    of ``C`` -- the regime the logit share coordinate exists for."""
    vals = [Valuation(a=1e-12, beta=0.95, r_ref=48.0, label="tiny"),
            Valuation(a=1.0, beta=0.05, r_ref=4.0, label="huge"),
            Valuation(a=1e-6, beta=0.5, r_ref=6.0, label="small")]
    ne = solve_nash(vals, 100.0)
    res = nash_residuals(vals, ne.x, ne.b, 100.0)
    assert res["foc_rel"] < 1e-10, res
    assert res["capacity_rel"] < 1e-12, res
    assert res["min_x"] > 0.0
    assert ne.x.max() / 100.0 > 0.99     # the "huge" user takes essentially everything


def test_logit_projections_are_consistent_and_stable() -> None:
    """``log(x/C)`` and ``log(1 - x/C)`` must both survive their own extreme."""
    for u in (-700.0, -40.0, -1.0, 0.0, 1.0, 40.0, 700.0):
        s, gap = log_share(u), log_gap(u)
        assert s < 0.0 and gap < 0.0
        assert np.logaddexp(s, gap) == pytest.approx(0.0, abs=1e-12)  # shares sum to 1
        assert s - gap == pytest.approx(u, abs=1e-10)                 # that *is* the logit
        assert logit_from_log_share(s) == pytest.approx(u, abs=1e-9)
        assert logit_from_log_gap(gap) == pytest.approx(u, abs=1e-9)


def test_logit_of_share_round_trips() -> None:
    capacity = 7.0
    for frac in (1e-12, 1e-3, 0.5, 0.999, 1.0 - 1e-12):
        u = logit_of_share(frac * capacity, capacity)
        assert capacity * np.exp(log_share(u)) == pytest.approx(frac * capacity, rel=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_demand_inverts_g_over_the_whole_price_bracket(seed: int) -> None:
    rng = np.random.default_rng(15_000 + seed)
    vals, capacity = random_instance(rng, int(rng.integers(2, 8)))
    t_lo, t_hi = log_price_bracket(vals, capacity)
    for t in np.linspace(t_lo, t_hi, 9):
        for val in vals:
            u = logit_demand(val, float(t), capacity)
            assert np.isfinite(u)
            # the residual, re-evaluated: log g_i(x_i(p)) must be log p
            from src.nash import log_tilted
            assert log_tilted(val, u, capacity, 1.0) == pytest.approx(float(t), abs=1e-12)


# -- input validation ----------------------------------------------------------


def test_rejects_a_single_user() -> None:
    with pytest.raises(ValueError, match="n >= 2"):
        solve_nash([Valuation(a=1.0, beta=0.5, r_ref=4.0)], 10.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_rejects_bad_capacity(bad: float) -> None:
    vals = [Valuation(a=0.5, beta=0.5, r_ref=4.0)] * 2
    with pytest.raises(ValueError, match="C > 0"):
        solve_nash(vals, bad)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_best_response_needs_positive_rival_bids(bad: float) -> None:
    with pytest.raises(ValueError, match="B_-i > 0"):
        best_response(Valuation(a=1.0, beta=0.5, r_ref=4.0), bad, 10.0)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_demand_rejects_nonpositive_price(bad: float) -> None:
    with pytest.raises(ValueError, match="m > 0"):
        demand(Valuation(a=1.0, beta=0.5, r_ref=4.0), bad, 10.0)


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.5])
def test_best_response_iteration_rejects_bad_damping(bad: float) -> None:
    vals = [Valuation(a=0.5, beta=0.5, r_ref=4.0)] * 2
    with pytest.raises(ValueError, match="0 < damping <= 1"):
        solve_nash_best_response(vals, 10.0, damping=bad)


@pytest.mark.parametrize("solver", [solve_nash_best_response, solve_nash_fsolve])
def test_corroborating_solvers_reject_bad_starts(solver) -> None:
    vals = [Valuation(a=0.5, beta=0.5, r_ref=4.0)] * 2
    for bad in ([0.0, 1.0], [1.0, -1.0], [1.0]):
        with pytest.raises(ValueError, match="starting bids"):
            solver(vals, 10.0, b0=bad)


def test_g_is_defined_only_strictly_inside_the_capacity() -> None:
    val = Valuation(a=1.0, beta=0.5, r_ref=4.0)
    for bad in (0.0, -1.0, 10.0, 11.0):
        with pytest.raises(ValueError, match="0 < x < C"):
            g(val, bad, 10.0)


def test_nash_residuals_rejects_mismatched_input() -> None:
    vals = [Valuation(a=0.5, beta=0.5, r_ref=4.0)] * 2
    with pytest.raises(ValueError, match="expected 2 shares and bids"):
        nash_residuals(vals, [1.0], [1.0, 1.0], 2.0)
    with pytest.raises(ValueError, match="bid must be positive"):
        nash_residuals(vals, [1.0, 1.0], [0.0, 2.0], 2.0)


def test_payoff_rejects_negative_bids() -> None:
    val = Valuation(a=1.0, beta=0.5, r_ref=4.0)
    with pytest.raises(ValueError, match="non-negative"):
        payoff(val, -1.0, 1.0, 10.0)
    assert payoff(val, 0.0, 1.0, 10.0) == 0.0   # sitting out is worth exactly zero


def test_solution_metadata() -> None:
    vals = [Valuation(a=0.4, beta=0.5, r_ref=4.0), Valuation(a=0.6, beta=0.8, r_ref=6.0)]
    ne = solve_nash(vals, 12.0)
    assert isinstance(ne, NashSolution)
    assert ne.n == 2 and ne.method == "nested-root" and ne.capacity == 12.0
    assert ne.total_bid == pytest.approx(ne.price * 12.0, rel=1e-13)
