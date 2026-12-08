"""Phase 6 step 25: the headroom search over the valuation family.

What is worth testing here is not that a search returns a number -- any search does -- but
the four claims the headroom result rests on:

* **the closed form for the ``beta -> 1`` ceiling is right.** ``linear_limit`` is derived
  by hand in its docstring, so it gets checked against a direct maximization of the same
  expression, against the exact value ``3 - 2 sqrt 2`` at ``n = 2``, and against the
  solvers at the largest exponent they can take.
* **the searches search what they claim to.** The structured families are exercised
  directly: the two-group weights reduce to the ``n = 2`` closed form, the window search's
  optimum really is the optimum of (P) it says it is, and the group size that wins is 1.
* **the arithmetic boundary is real and detected.** ``BETA_MAX_SOLVED`` is a claim about
  double precision, and the test asserts both halves of it: ``0.998`` verifies and
  ``0.999`` fails loudly on an underflowed optimum rather than quietly returning garbage.
* **``r_i`` and ``C`` do not restrict the synthetic search**, which is what licenses using
  one reference count and one capacity rule for every cell.

The sweeps' own drivers are exercised on monkeypatched one-cell grids: the full run takes
minutes and is a CLI artifact, not a unit.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import headroom as H
from src.central import solve_central
from src.nash import solve_nash
from src.valuations import efficiency_loss
from src.verify import LOSS_HI, verify_instance

#: The exact ``n = 2`` linear-limit ceiling, ``3 - 2 sqrt 2``, and its weight ratio.
N2_LIMIT = 3.0 - 2.0 * np.sqrt(2.0)
N2_RATIO = 1.0 + np.sqrt(2.0)


# -- the beta -> 1 closed form -------------------------------------------------


def test_linear_limit_at_two_users_is_three_minus_two_root_two() -> None:
    got = H.linear_limit(2)
    assert got["loss"] == pytest.approx(N2_LIMIT, rel=1e-15)
    assert got["ratio"] == pytest.approx(N2_RATIO, rel=1e-15)
    assert got["log_ratio"] == pytest.approx(np.log(N2_RATIO), rel=1e-15)


@pytest.mark.parametrize("n", [2, 3, 4, 7, 12, 50, 1000])
def test_linear_limit_is_the_maximum_of_the_expression_it_came_from(n: int) -> None:
    """``L(R) = m(R-1)/(R(mR+1))`` maximized by scan, against the closed-form argmax.

    The derivation in :func:`src.headroom.linear_limit` differentiates that expression by
    hand; this is the check that the hand-differentiation is right.
    """
    m = n - 1.0
    grid = np.geomspace(1.0001, 1e4, 400_000)
    direct = m * (grid - 1.0) / (grid * (m * grid + 1.0))
    got = H.linear_limit(n)
    assert got["loss"] >= direct.max() - 1e-12
    assert got["loss"] == pytest.approx(direct.max(), rel=1e-6)
    assert grid[int(direct.argmax())] == pytest.approx(got["ratio"], rel=1e-4)


def test_linear_limit_rises_to_a_quarter_but_never_reaches_it() -> None:
    losses = [H.linear_limit(n)["loss"] for n in (2, 3, 5, 10, 100, 10_000, 10_000_000)]
    assert all(a < b for a, b in zip(losses, losses[1:])), losses
    assert losses[-1] < 0.25
    assert losses[-1] == pytest.approx(0.25, abs=1e-7)
    # The approach is Theta(1/n): ten times the users closes ten times less of the gap.
    gap = [0.25 - H.linear_limit(n)["loss"] for n in (100, 1000, 10_000)]
    for a, b in zip(gap, gap[1:]):
        assert a / b == pytest.approx(10.0, rel=0.02)


@pytest.mark.parametrize("n", [2, 3, 8, 20])
def test_the_solvers_approach_the_linear_limit_from_below(n: int) -> None:
    """At the largest solvable exponent, the searched ceiling sits just under the limit."""
    limit = H.linear_limit(n)["loss"]
    got = H.ceiling_common_beta(n, H.BETA_MAX_SOLVED)
    assert got["loss"] < limit
    assert limit - got["loss"] < 1e-3
    assert got["log_ratio"] == pytest.approx(H.linear_limit(n)["log_ratio"], rel=0.05)


def test_linear_limit_rejects_a_single_user() -> None:
    with pytest.raises(ValueError, match="n >= 2"):
        H.linear_limit(1)


# -- the arithmetic boundary ---------------------------------------------------


def test_the_largest_solvable_exponent_verifies() -> None:
    """``BETA_MAX_SOLVED`` is a claim about double precision; this is its first half."""
    for n in (2, 3, 5, 12):
        got = H.ceiling_common_beta(n, H.BETA_MAX_SOLVED)
        vals = H.synthetic(np.full(n, H.BETA_MAX_SOLVED), got["weights"])
        v = verify_instance(vals, got["capacity"], cvxpy=False, deviation=False,
                            scale_factors=())
        assert v.passed, (n, v.failures)
        assert 0.0 < v.metrics["opt_min_share"] < 1e-100


def test_past_the_boundary_the_optimum_underflows_and_is_caught() -> None:
    """The second half: at ``beta = 0.999`` the KKT map underflows, and ``verify`` says so.

    This is the test that makes :data:`src.headroom.BETA_MAX_SOLVED` a measurement rather
    than a guess -- and the one that would fail first if someone raised it.
    """
    n = 2
    ratio = H.linear_limit(n)["ratio"]
    a = np.array([ratio, 1.0])
    vals = H.synthetic(np.full(n, 0.999), a / a.sum())
    v = verify_instance(vals, H.capacity_for(n), cvxpy=False, deviation=False,
                        scale_factors=())
    assert not v.passed
    assert "opt_positive" in v.failure_summary
    assert v.metrics["opt_min_share"] == 0.0
    assert not np.isfinite(v.metrics["kkt_stationarity_rel"])


# -- what the synthetic instances do and do not depend on ----------------------


@pytest.mark.parametrize("beta", [0.3, 0.7, 0.95])
@pytest.mark.parametrize("n", [2, 5])
def test_the_ceiling_does_not_depend_on_the_reference_count(n: int, beta: float) -> None:
    """``a_i`` and ``r_i`` enter only through ``a_i r_i**(-beta_i)``.

    So maximizing over the weight simplex at one ``r`` covers the same valuation profiles
    as at any other -- the claim that licenses giving every synthetic user ``R_REF``.
    """
    base = H.ceiling_common_beta(n, beta)["loss"]
    for r_ref in (1.0, 48.0, 1e4):
        assert H.ceiling_common_beta(n, beta, r_ref=r_ref)["loss"] == pytest.approx(
            base, abs=1e-12)


@pytest.mark.parametrize("beta", [0.2, 0.856])
def test_the_common_exponent_ceiling_does_not_depend_on_capacity(beta: float) -> None:
    """Phase 4's capacity-homogeneity result, re-checked where this module relies on it."""
    base = H.ceiling_common_beta(4, beta)["loss"]
    for capacity in (0.5, 16.0, 1e5):
        assert H.ceiling_common_beta(4, beta, capacity=capacity)["loss"] == pytest.approx(
            base, abs=1e-12)


# -- the weight families -------------------------------------------------------


def test_group_weights_are_normalized_and_two_valued() -> None:
    a = H.group_weights(6, 2, 1.5)
    assert a.sum() == pytest.approx(1.0)
    assert len(set(np.round(a, 12))) == 2
    assert a.max() / a.min() == pytest.approx(np.exp(1.5))


def test_group_weights_clip_at_the_solver_conditioning_cap() -> None:
    a = H.group_weights(3, 1, 1e6)
    assert a.max() / a.min() == pytest.approx(np.exp(H.RATIO_LOG_MAX), rel=1e-9)


@pytest.mark.parametrize("k", [0, 4])
def test_group_weights_reject_an_impossible_group_size(k: int) -> None:
    with pytest.raises(ValueError, match="1 <= k < n"):
        H.group_weights(4, k, 1.0)


def test_subset_weights_put_the_outsiders_on_the_boundary_but_not_on_the_cap() -> None:
    """Outsiders must be negligible *and* still inside the cap, or the refinement is stuck.

    The second half is the bug :data:`src.headroom.SUBSET_LOG_OUTSIDE` documents: a start
    sitting on the cap has those coordinates clipped, so Nelder-Mead cannot move them.
    """
    a = H.subset_weights(6, [3, 1], 1.0)
    assert a.sum() == pytest.approx(1.0)
    assert a[3] > a[1] > a[0]
    assert a[0] / a[3] < 1e-8
    assert np.log(a.max() / a.min()) < H.RATIO_LOG_MAX - 1.0


@pytest.mark.parametrize("subset", [[], [1, 1], [9]])
def test_subset_weights_reject_a_bad_subset(subset: list[int]) -> None:
    with pytest.raises(ValueError, match="distinct indices"):
        H.subset_weights(4, subset, 1.0)


def test_synthetic_rejects_mismatched_or_tiny_profiles() -> None:
    with pytest.raises(ValueError, match="n >= 2"):
        H.synthetic([0.5], [1.0])
    with pytest.raises(ValueError, match="n >= 2"):
        H.synthetic([0.5, 0.5], [1.0])


# -- the common-exponent ceiling ----------------------------------------------


def test_one_big_user_wins_the_group_size_search() -> None:
    """``k = 1`` is the finding that lets the unsampled cells search ``k = 1`` only."""
    for n, beta in ((5, 0.856), (8, 0.972385), (12, 0.5)):
        got = H.ceiling_common_beta(n, beta, corroborate=True)
        assert got["k_big"] == 1, (n, beta)
        assert got["k_searched"] > 1
        assert got["loss"] > got["loss_second_best_k"]


def test_the_full_simplex_corroboration_finds_nothing_better() -> None:
    """Nelder-Mead over all ``n-1`` weight coordinates does not beat the structured point."""
    for n, beta in ((3, 0.9), (5, 0.7), (8, 0.856)):
        got = H.ceiling_common_beta(n, beta, corroborate=True)
        assert got["corroboration_gain"] <= 1e-12, (n, beta, got["corroboration_gain"])
        assert got["corroboration_nfev"] > 0


def test_the_ceiling_rises_with_the_exponent_and_with_n() -> None:
    by_beta = [H.ceiling_common_beta(5, b)["loss"] for b in (0.2, 0.5, 0.8, 0.95)]
    assert all(a < b for a, b in zip(by_beta, by_beta[1:])), by_beta
    by_n = [H.ceiling_common_beta(n, 0.9)["loss"] for n in (2, 3, 5, 10, 20)]
    assert all(a < b for a, b in zip(by_n, by_n[1:])), by_n


@pytest.mark.parametrize("n", [2, 4, 9])
@pytest.mark.parametrize("beta", [0.1, 0.6, 0.9])
def test_every_searched_ceiling_stays_inside_the_bound(n: int, beta: float) -> None:
    got = H.ceiling_common_beta(n, beta)
    assert 0.0 <= got["loss"] <= LOSS_HI
    assert got["loss"] <= H.linear_limit(n)["loss"] + 1e-12


def test_the_two_user_ceiling_matches_the_known_value() -> None:
    """``beta = 0.5`` at ``n = 2``: ``5.7191%``, from the closed form of :mod:`src.analysis`."""
    assert H.ceiling_common_beta(2, 0.5)["loss"] == pytest.approx(0.0571906, abs=1e-6)


def test_ceiling_rejects_a_single_user() -> None:
    with pytest.raises(ValueError, match="n >= 2"):
        H.ceiling_common_beta(1, 0.5)


# -- the fitted-exponent-vector search ----------------------------------------


def test_max_over_weights_reproduces_the_common_exponent_ceiling() -> None:
    """With every exponent equal, the subset search must find the two-group maximum."""
    for n, beta in ((4, 0.8), (6, 0.9)):
        structured = H.ceiling_common_beta(n, beta)["loss"]
        got = H.max_over_weights(np.full(n, beta), H.capacity_for(n))
        assert got["loss"] == pytest.approx(structured, abs=2e-6)


def test_max_over_weights_concentrates_on_the_steepest_users() -> None:
    betas = np.array([0.12, 0.31, 0.56, 0.60, 0.81, 0.83, 0.87, 0.94])
    got = H.max_over_weights(betas, H.capacity_for(len(betas)))
    assert 0.0 < got["loss"] <= LOSS_HI
    assert got["n_effective"] < len(betas)
    kept = np.argsort(got["weights"])[::-1][:got["n_effective"]]
    assert betas[kept].min() >= np.median(betas), betas[kept]


def test_max_over_weights_rejects_a_single_user() -> None:
    with pytest.raises(ValueError, match="n >= 2"):
        H.max_over_weights([0.5], 4.0)


# -- the window (extrapolation-off) search ------------------------------------


def test_window_excess_is_zero_exactly_on_the_window() -> None:
    assert H.window_excess([4.0, 10.0, 48.0]) == 0.0
    assert H.window_excess([2.0]) == pytest.approx(np.log(2.0))
    assert H.window_excess([96.0]) == pytest.approx(np.log(2.0))


def test_weights_for_target_optimum_really_produces_that_optimum() -> None:
    betas = np.array([0.3, 0.6, 0.9])
    target = np.array([5.0, 20.0, 40.0])
    a = H.weights_for_target_optimum(betas, target)
    vals = H.synthetic(betas, a)
    x = solve_central(vals, float(target.sum())).x
    assert np.max(np.abs(x - target)) / target.sum() < 1e-12


def test_weights_for_target_optimum_rejects_a_nonpositive_target() -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        H.weights_for_target_optimum([0.5, 0.5], [1.0, 0.0])


def test_window_corner_is_the_extreme_the_window_allows() -> None:
    x = H.window_corner(5, 2)
    assert x.tolist() == [48.0, 48.0, 4.0, 4.0, 4.0]
    assert x.max() / x.min() == pytest.approx(H.WINDOW_HI / H.WINDOW_LO)


def test_evaluate_in_window_reports_a_feasible_optimum_and_a_checked_target() -> None:
    got = H.evaluate_in_window([0.9, 0.6, 0.6], H.window_corner(3, 1))
    assert got["opt_target_rel"] < 1e-12
    assert got["capacity"] == pytest.approx(48.0 + 4.0 + 4.0)
    assert H.window_excess(got["x_opt"]) == 0.0


@pytest.mark.parametrize("n", [2, 3, 5])
def test_the_window_ceiling_is_feasible_verified_and_far_below_the_free_one(n: int
                                                                           ) -> None:
    got = H.ceiling_in_window(n, 0.8557)
    assert got["excess"] <= 1e-9
    assert H.WINDOW_LO - 1e-9 <= got["x_opt"].min()
    assert got["x_opt"].max() <= H.WINDOW_HI + 1e-9
    assert got["x_ne"].min() >= H.WINDOW_LO - 1e-9
    assert got["x_ne"].max() <= H.WINDOW_HI + 1e-9
    vals = H.synthetic(got["betas"], got["weights"])
    v = verify_instance(vals, got["capacity"], cvxpy=False, deviation=False,
                        scale_factors=())
    assert v.passed, v.failures
    # The window is the binding constraint, by a wide margin, and by a wider one as users
    # are added: the measured ratio to the unconstrained ceiling is 0.55 at n = 2, 0.44 at
    # n = 3 and 0.31 at n = 5.
    assert got["loss"] < 0.6 * H.ceiling_common_beta(n, 0.8557)["loss"]


def test_the_window_ceiling_needs_heterogeneous_exponents() -> None:
    """The small users' best exponent is interior, which is why the cap is not the answer.

    A steep exponent raises the loss per unit of weight asymmetry but also makes the
    *optimum* hyper-sensitive to it, and a 12x window permits very little asymmetry. So
    unlike the free ceiling, the constrained one is not attained at ``beta = beta_cap``
    for everyone.
    """
    got = H.ceiling_in_window(3, 0.9724)
    assert got["betas"].min() < got["betas"].max()
    assert got["betas"].min() < 0.9, got["betas"]
    flat = H.loss_at(np.full(3, 0.9724),
                     H.weights_for_target_optimum(np.full(3, 0.9724), got["x_target"]),
                     float(got["x_target"].sum()))
    assert got["loss"] > flat


def test_the_window_ceiling_falls_as_users_are_added() -> None:
    """The opposite of the free ceiling, and the reason the ``6.9%`` is an ``n = 2`` number."""
    losses = [H.ceiling_in_window(n, 0.8557)["loss"] for n in (2, 3, 4, 5)]
    assert all(a > b for a, b in zip(losses, losses[1:])), losses


def test_window_ceiling_rejects_a_single_user() -> None:
    with pytest.raises(ValueError, match="n >= 2"):
        H.ceiling_in_window(1, 0.8)


# -- rows ----------------------------------------------------------------------


def test_a_solved_row_carries_its_verification_and_its_residuals() -> None:
    got = H.ceiling_common_beta(3, 0.8)
    row = H.row(np.full(3, 0.8), got["weights"], got["capacity"], search="unit")
    assert row["source"] == "solved"
    assert row["verified"] and row["verify_failures"] == ""
    assert row["loss"] == pytest.approx(got["loss"], abs=1e-12)
    assert row["loss_pct"] == pytest.approx(100.0 * got["loss"])
    assert row["fraction_of_benchmark"] == pytest.approx(got["loss"] / LOSS_HI)
    assert row["beta_common"] == pytest.approx(0.8)
    assert row["kkt_stationarity_rel"] < 1e-9
    assert row["ne_foc_rel"] < 1e-9
    assert np.isfinite(row["cvxpy_welfare_rel_diff"])


def test_a_row_records_a_heterogeneous_profile_as_such() -> None:
    row = H.row([0.3, 0.8], [0.5, 0.5], 8.0, search="unit")
    assert np.isnan(row["beta_common"])
    assert (row["beta_min"], row["beta_max"]) == (0.3, 0.8)


def test_the_closed_form_row_is_marked_as_not_solved() -> None:
    """It describes an instance that cannot be solved in double precision; it must say so."""
    row = H.closed_form_row(12, search="unit")
    assert row["source"] == "closed_form"
    assert row["verified"] is False
    assert "not solved" in row["verify_notes"]
    assert row["loss"] == pytest.approx(H.linear_limit(12)["loss"])
    assert row["beta_min"] == row["beta_max"] == 1.0


def test_row_window_columns_follow_the_window_passed_in() -> None:
    inside = H.row([0.5, 0.5], [0.5, 0.5], 20.0, search="unit", window=(4.0, 48.0))
    assert inside["inside_window"] and inside["window_excess"] == 0.0
    outside = H.row([0.5, 0.5], [0.5, 0.5], 2.0, search="unit", window=(4.0, 48.0))
    assert not outside["inside_window"] and outside["window_excess"] > 0.0


# -- the data-side caps --------------------------------------------------------


def test_beta_caps_match_the_phase_2_fits() -> None:
    from src.scout_data import fit_all

    fits = [f for f in fit_all() if f.admissible]
    caps = H.beta_caps()
    assert [c["beta_max"] for c in caps] == sorted(
        (c["beta_max"] for c in caps), reverse=True)
    for cap in caps:
        mine = [f for f in fits if f.vm_type == cap["vm_type"]]
        assert cap["n"] == len(mine)
        assert cap["beta_max"] == pytest.approx(max(f.beta for f in mine))
        assert cap["nodes_hi"] == pytest.approx(max(f.nodes.max() for f in mine))


def test_the_steepest_exponents_sit_on_the_narrowest_node_windows() -> None:
    """The tension the headroom result turns on: no instance type offers both."""
    caps = H.beta_caps()
    steepest = caps[0]
    widest = max(caps, key=lambda c: c["nodes_hi"])
    assert steepest["vm_type"] != widest["vm_type"]
    assert steepest["nodes_hi"] < widest["nodes_hi"]
    assert steepest["beta_max"] > widest["beta_max"]


def test_the_phase5_comparison_reads_every_sweep_not_just_one() -> None:
    """On ``r4.large`` the ``dirichlet`` sweep beat the ``vm_type`` one, so both must count."""
    import pandas as pd

    maxima = H._phase5_vm_type_maxima()
    refine = H.RESULTS / "exp_refine.csv"
    if not maxima or not refine.exists():
        pytest.skip("Phase 5 CSVs not committed yet")
    frame = pd.read_csv(refine)
    sub = frame[frame["sweep"] == "vm_type:refined"]
    for _, r in sub.iterrows():
        assert maxima[str(r["group"])] >= float(r["loss"]) - 1e-12


# -- the search drivers --------------------------------------------------------


def test_each_search_driver_produces_verified_rows(monkeypatch) -> None:
    """One cell each: the drivers are covered without paying for the real grids."""
    monkeypatch.setattr(H, "BETA_GRID", (0.6,))
    monkeypatch.setattr(H, "N_GRID", (3,))
    monkeypatch.setattr(H, "WINDOW_BETA_CAPS", ("r4.large",))
    monkeypatch.setattr(H, "BETA_MAX_SOLVED", 0.6)
    silent: list[str] = []
    for name in H.SEARCH_NAMES:
        rows = H._SEARCHES[name](rng=H.search_rng(name), quick=True, log=silent.append)
        assert rows, name
        for row in rows:
            assert 0.0 <= row["loss"] <= LOSS_HI, (name, row)
            if row["source"] == "solved":
                assert row["verified"], (name, row["verify_failures"])
    assert silent


def test_run_all_writes_nothing_when_told_not_to(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(H, "BETA_GRID", (0.5,))
    monkeypatch.setattr(H, "N_GRID", (2,))
    monkeypatch.setattr(H, "RESULTS", tmp_path)
    frame = H.run_all(("family_ceiling",), quick=True, write=False, log=lambda *_: None)
    assert len(frame) == 2                      # one solved cell, one closed-form row
    assert set(frame["source"]) == {"solved", "closed_form"}
    assert not list(tmp_path.iterdir())


def test_the_search_rng_is_reproducible_and_name_derived() -> None:
    assert (H.search_rng("window").random() == H.search_rng("window").random())
    assert H.search_rng("window").random() != H.search_rng("family_ceiling").random()


# -- the loss function the searches optimize ----------------------------------


def test_loss_at_agrees_with_the_solvers_called_directly() -> None:
    betas, a = [0.4, 0.7, 0.9], [0.2, 0.3, 0.5]
    vals = H.synthetic(betas, a)
    direct = efficiency_loss(vals, solve_nash(vals, 12.0).x, solve_central(vals, 12.0).x)
    assert H.loss_at(betas, a, 12.0) == pytest.approx(direct, abs=1e-15)


def test_a_solver_refusal_scores_zero_inside_a_search(monkeypatch) -> None:
    """A search must survive an instance the solvers refuse, and must not invent a number.

    Phase 4's solvers raise rather than return a wrong answer when an instance falls
    outside the conditioning they stand behind (the inner bracket of
    :func:`src.nash.solve_nash` is the usual one). Inside an optimizer that would kill the
    search, so :func:`src.headroom._loss_or_zero` scores it 0 and steers away -- and
    because every *returned* point is re-solved and verified by :func:`src.headroom.row`,
    nothing scored this way can reach a CSV.
    """
    def refuse(*_args, **_kwargs):
        raise RuntimeError("inner bracket failed")

    monkeypatch.setattr(H, "loss_at", refuse)
    assert H._loss_or_zero([0.5, 0.5], [0.5, 0.5], 8.0) == 0.0
    with pytest.raises(RuntimeError):
        H.loss_at([0.5, 0.5], [0.5, 0.5], 8.0)
