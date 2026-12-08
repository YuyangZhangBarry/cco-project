"""Phase 6 step 26: the analysis -- the mechanism, the exponent, and the gap.

The analysis makes claims rather than measurements, so the tests are about the claims:

* **the identities are identities.** ``v_i'(x_i) = p/(1 - s_i)``, ``p < lambda``, the
  single-crossing threshold ``1 - p/lambda`` and the marginal-value spread
  ``(1 - s_min)/(1 - s_max)`` are each checked against the solvers to machine precision,
  on the fitted instances and on random ones.
* **the claims that are *not* identities are labelled correctly.** Majorization holds on
  every instance tested; coordinatewise betweenness and monotone compression do not, and
  the tests assert that they fail -- a later refactor that "fixed" them would be reporting
  something false.
* **the ``n = 2`` closed form is the closed form of the solvers' problem**, to 1e-12, and
  it survives the exponents where the solvers themselves cannot go.
* **the decomposition is arithmetic**, so it is checked as arithmetic: the four pieces sum
  to the gap exactly, on synthetic inputs where every term is known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import analysis as A
from src import headroom as H
from src.experiments import admissible, default_capacity
from src.scout_data import DEFAULT_VM_TYPE
from src.valuations import from_fits
from src.verify import LOSS_HI, symmetric_instance

N2_LIMIT = 3.0 - 2.0 * np.sqrt(2.0)


def random_profile(rng: np.random.Generator, n: int):
    betas = rng.uniform(0.05, 0.95, n)
    a = np.maximum(rng.dirichlet(np.full(n, 0.5)), 1e-10)
    return H.synthetic(betas, a), H.capacity_for(n)


# -- (a) the identities --------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 7, 11])
def test_the_equilibrium_markup_identity_is_exact(n: int) -> None:
    """``v_i'(x_i^NE) (1 - s_i) = p`` -- the FOC, which is the whole mechanism."""
    vals, capacity = random_profile(np.random.default_rng(n), n)
    got = A.withholding(vals, capacity)
    assert got["markup_identity_rel"] < 1e-12
    assert np.allclose(got["vp_ne"], got["ne"].price * got["markup"], rtol=1e-12)
    # At the optimum the markup is absent: every marginal value equals lambda.
    assert np.allclose(got["vp_opt"], got["opt"].lam, rtol=1e-9)
    assert got["marginal_value_spread_opt"] == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("n", [2, 5, 9])
def test_the_price_is_below_the_social_marginal_value(n: int) -> None:
    vals, capacity = random_profile(np.random.default_rng(100 + n), n)
    got = A.withholding(vals, capacity)
    assert got["price_below_lambda"]
    assert 0.0 < got["price_over_lambda"] < 1.0
    assert got["threshold"] == pytest.approx(1.0 - got["price_over_lambda"])


@pytest.mark.parametrize("n", [2, 4, 8, 12])
def test_single_crossing_predicts_exactly_who_gains(n: int) -> None:
    """A user gains iff its equilibrium share is below ``1 - p/lambda``. No exceptions."""
    vals, capacity = random_profile(np.random.default_rng(200 + n), n)
    got = A.withholding(vals, capacity)
    assert got["single_crossing_misses"] == 0
    assert 0 < got["n_gainers"] < n            # someone gains and someone loses
    assert 0.0 < got["threshold"] < 1.0


@pytest.mark.parametrize("n", [3, 6, 10])
def test_the_marginal_value_spread_has_a_closed_form(n: int) -> None:
    vals, capacity = random_profile(np.random.default_rng(300 + n), n)
    got = A.withholding(vals, capacity)
    assert got["marginal_value_spread_ne"] == pytest.approx(
        got["marginal_value_spread_predicted"], rel=1e-12)
    assert got["marginal_value_spread_ne"] > 1.0


def test_the_symmetric_instance_switches_the_mechanism_off() -> None:
    """No asymmetry, no withholding, no loss -- and nobody moves, so nobody is predicted to."""
    vals, capacity = symmetric_instance(5)
    got = A.withholding(vals, capacity)
    assert got["loss"] == pytest.approx(0.0, abs=1e-12)
    assert got["n_unmoved"] == 5
    assert got["n_gainers"] == 0
    assert got["single_crossing_misses"] == 0
    assert got["marginal_value_spread_ne"] == pytest.approx(1.0, rel=1e-9)


def test_the_baseline_reproduces_the_shares_phase_4_reported() -> None:
    """``r4.large``, equal weights, ``C = 44``: 23.2%/20.4% at the optimum, 17.7%/16.9% at
    the equilibrium. The same numbers the earlier phases quote, recomputed here."""
    fits = admissible(DEFAULT_VM_TYPE)
    got = A.withholding(from_fits(fits), default_capacity(fits))
    opt = np.sort(got["s_opt"])[::-1]
    ne = np.sort(got["s_ne"])[::-1]
    assert opt[0] == pytest.approx(0.232, abs=5e-4)
    assert opt[1] == pytest.approx(0.204, abs=5e-4)
    assert ne[0] == pytest.approx(0.177, abs=5e-4)
    assert ne[1] == pytest.approx(0.169, abs=5e-4)
    assert got["loss"] == pytest.approx(0.003747, abs=1e-6)


# -- (a) the claims that hold, and the ones that do not -----------------------


@pytest.mark.parametrize("seed", range(6))
def test_the_optimum_majorizes_the_equilibrium(seed: int) -> None:
    """The precise sense in which the equilibrium is a more equal division of capacity."""
    vals, capacity = random_profile(np.random.default_rng(400 + seed), int(2 + seed))
    got = A.withholding(vals, capacity)
    assert got["majorized"], got["majorization_worst"]
    assert got["share_var_ne"] <= got["share_var_opt"]


def test_the_two_stronger_compression_claims_are_false() -> None:
    """Negative control. Both of these read plausibly and neither survives a sweep.

    They fail because the map from marginal value back to share has elasticity
    ``1/(1 - beta_i)``, which differs across users: a steep user and a shallow user with
    the same optimal share do not move by the same factor. If this test ever starts
    failing, something has stopped searching the instance space, not started being true.
    """
    rows = A.regularity_rows(rng=A.part_rng("mechanism"), n_instances=60,
                             log=lambda *_: None)
    frame = pd.DataFrame(rows)
    assert not frame["betweenness"].all()
    assert not frame["ratio_monotone"].all()
    # ... while the claims the write-up does make hold on every one of them.
    assert frame["majorized"].all()
    assert frame["price_below_lambda"].all()
    assert (frame["single_crossing_misses"] == 0).all()
    assert frame["variance_falls"].all()
    assert frame["markup_identity_rel"].max() < 1e-12
    assert frame["verified"].all(), frame.loc[~frame["verified"], "verify_failures"]


def test_the_regularity_scan_verifies_a_sample_in_full() -> None:
    rows = A.regularity_rows(rng=A.part_rng("mechanism"), n_instances=20,
                             log=lambda *_: None)
    frame = pd.DataFrame(rows)
    assert 0 < int(frame["verify_full"].sum()) <= len(frame)
    assert frame["loss"].between(0.0, LOSS_HI).all()


def test_compression_rows_are_ordered_by_optimal_share() -> None:
    fits = admissible(DEFAULT_VM_TYPE)
    rows = A.compression_rows(from_fits(fits), default_capacity(fits),
                              instance="unit", labels=[f.label for f in fits])
    assert len(rows) == len(fits)
    shares = [r["share_opt"] for r in rows]
    assert shares == sorted(shares, reverse=True)
    assert [r["rank_by_share_opt"] for r in rows] == list(range(len(fits)))
    # The markup is monotone in the equilibrium share, by definition; that is the point.
    by_ne = sorted(rows, key=lambda r: r["share_ne"])
    assert [r["markup"] for r in by_ne] == sorted(r["markup"] for r in by_ne)


# -- (b) the n = 2 closed form -------------------------------------------------


@pytest.mark.parametrize("beta", [0.1, 0.4, 0.7, 0.9, 0.97, 0.998])
def test_the_closed_form_is_the_closed_form_of_the_solvers_problem(beta: float) -> None:
    got = A.n2_ceiling(beta)
    chk = A.n2_solver_check(beta, got["log_q"])
    assert chk["loss_abs_diff"] < 1e-12
    assert chk["log_ratio_opt_rel_diff"] < 1e-10
    assert chk["log_ratio_ne_rel_diff"] < 1e-10
    assert chk["verified"], chk["verify_failures"]
    assert chk["loss_solved"] == pytest.approx(got["loss"], abs=1e-12)


@pytest.mark.parametrize("beta", [0.2, 0.6, 0.95])
def test_the_closed_form_is_maximal_over_the_weight_ratio(beta: float) -> None:
    got = A.n2_ceiling(beta)
    grid = np.geomspace(1e-4, 50.0, 20_000)
    assert got["loss"] >= float(A.n2_loss(grid, beta).max()) - 1e-12


def test_the_two_share_ratio_exponents_differ_by_the_documented_gap() -> None:
    for beta in (0.1, 0.5, 0.856, 0.99):
        got = A.n2_ceiling(beta)
        assert A.exponent_gap(beta) == pytest.approx(
            1.0 / (1.0 - beta) - 1.0 / (2.0 - beta), rel=1e-15)
        assert got["log_ratio_opt"] > got["log_ratio_ne"] > 0.0
    assert A.exponent_gap(0.1) == pytest.approx(0.5848, abs=1e-4)
    assert A.exponent_gap(0.856) == pytest.approx(6.0703, abs=1e-4)
    assert A.exponent_gap(0.999) > 500.0


def test_the_ceiling_curve_rises_to_the_linear_limit() -> None:
    losses = [A.n2_ceiling(b)["loss"] for b in (0.1, 0.5, 0.8, 0.9, 0.99, 0.9999)]
    assert all(a < b for a, b in zip(losses, losses[1:])), losses
    assert losses[-1] < N2_LIMIT
    assert losses[-1] == pytest.approx(N2_LIMIT, abs=1e-4)
    assert A.n2_ceiling(0.9999)["log_q"] == pytest.approx(np.log(1.0 + np.sqrt(2.0)),
                                                          abs=1e-3)


def test_the_closed_form_survives_where_the_solvers_cannot() -> None:
    """``beta = 0.9999`` puts the optimum's share ratio past ``1e308``.

    :data:`src.headroom.BETA_MAX_SOLVED` is where solving stops; the closed form is
    evaluated in logs, so it keeps working -- which is the only reason the ``beta -> 1``
    edge of the analysis exists at all.
    """
    for beta in (0.999, 0.9999):
        value = A.n2_loss(np.log(1.0 + np.sqrt(2.0)), beta)
        assert np.isfinite(value) and 0.0 < value < LOSS_HI
    with np.errstate(over="ignore"):           # the overflow IS the thing being asserted
        assert np.exp(np.log(1.0 + np.sqrt(2.0)) / (1.0 - 0.9999)) == np.inf


def test_n2_loss_rejects_an_inadmissible_exponent() -> None:
    for beta in (0.0, 1.0, 1.5, -0.2):
        with pytest.raises(ValueError, match="0 < beta < 1"):
            A.n2_loss(1.0, beta)


def test_the_closed_form_vanishes_at_equal_weights() -> None:
    assert A.n2_loss(0.0, 0.7) == pytest.approx(0.0, abs=1e-15)
    assert A.n2_loss(1e-8, 0.7) == pytest.approx(0.0, abs=1e-14)


def test_every_fitted_exponent_gets_its_ceiling() -> None:
    marks = A.fitted_exponents()
    assert len(marks) == 95                     # Phase 2: 95 admissible profiles
    assert marks["beta"].is_monotonic_increasing
    assert marks["n2_ceiling"].is_monotonic_increasing
    assert marks["n2_ceiling"].max() < N2_LIMIT
    assert marks["beta"].max() == pytest.approx(0.972385, abs=1e-6)


def test_the_measured_pairs_sit_inside_the_closed_form_bracket() -> None:
    """The step that makes the closed form a prediction about Phase 5's sweep."""
    pairs = A.n2_pair_bracket(log=lambda *_: None)
    if not len(pairs):
        pytest.skip("results/exp_sweep_n2.csv.gz not committed yet")
    assert pairs["inside_bracket"].all(), pairs[~pairs["inside_bracket"]]
    assert (pairs["ceiling_at_beta_lo"] <= pairs["ceiling_at_beta_hi"] + 1e-15).all()
    # Tight where it matters: the steepest pair gets within a per cent of its ceiling.
    assert pairs["measured_over_upper"].max() > 0.98


# -- (c) the decomposition -----------------------------------------------------


def _headroom_frame() -> pd.DataFrame:
    """A two-row headroom artifact with every term of the decomposition known."""
    return pd.DataFrame([
        {"search": "fitted_caps", "source": "solved", "n": 12, "beta_max": 0.9,
         "beta_min": 0.9, "beta_cap": 0.9, "loss": 0.20, "vm_type": "x"},
        {"search": "fitted_vectors", "source": "solved", "n": 12, "beta_max": 0.9,
         "beta_min": 0.1, "beta_cap": 0.9, "loss": 0.17, "vm_type": "x",
         "phase5_loss": 0.16},
    ])


def test_the_four_deficits_sum_to_the_gap(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(A, "RESULTS", tmp_path)
    _headroom_frame().to_csv(tmp_path / "exp_headroom.csv", index=False)
    rows = A.gap_rows(log=lambda *_: None)
    assert len(rows) == 1
    r = rows[0]
    assert r["ceiling_at_beta_cap"] == pytest.approx(0.20)
    assert r["ceiling_linear_limit"] == pytest.approx(H.linear_limit(12)["loss"])
    assert r["n_deficit"] == pytest.approx(0.25 - H.linear_limit(12)["loss"])
    assert r["beta_deficit"] == pytest.approx(H.linear_limit(12)["loss"] - 0.20)
    assert r["beta_spread_deficit"] == pytest.approx(0.03)
    assert r["search_deficit"] == pytest.approx(0.01)
    assert r["total_gap"] == pytest.approx(0.09)
    assert abs(r["residual"]) < 1e-15
    assert r["loss_found"] == pytest.approx(0.17)


def test_a_missing_headroom_cell_is_a_blank_and_not_a_guess(tmp_path,
                                                            monkeypatch) -> None:
    monkeypatch.setattr(A, "RESULTS", tmp_path)
    frame = _headroom_frame()
    frame = frame[frame["search"] != "fitted_caps"]
    frame.to_csv(tmp_path / "exp_headroom.csv", index=False)
    r = A.gap_rows(log=lambda *_: None)[0]
    assert np.isnan(r["ceiling_at_beta_cap"])
    assert np.isnan(r["beta_deficit"])


def test_a_missing_headroom_artifact_says_what_to_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(A, "RESULTS", tmp_path)
    said: list[str] = []
    assert A.gap_rows(log=said.append) == []
    assert any("src.headroom" in line for line in said)


def test_headroom_ceiling_falls_back_to_the_nearest_common_exponent_cell() -> None:
    frame = pd.DataFrame([
        {"search": "family_ceiling", "source": "solved", "n": 5, "beta_max": 0.9,
         "loss": 0.19},
    ])
    assert A.headroom_ceiling(frame, 5, 0.9) == pytest.approx(0.19)
    assert A.headroom_ceiling(frame, 5, 0.9001) == pytest.approx(0.19)
    assert np.isnan(A.headroom_ceiling(frame, 5, 0.8))
    assert np.isnan(A.headroom_ceiling(frame, 6, 0.9))
    assert np.isnan(A.headroom_ceiling(pd.DataFrame(), 5, 0.9))


# -- the drivers ---------------------------------------------------------------


def test_the_part_rng_is_reproducible_and_name_derived() -> None:
    assert A.part_rng("gap").random() == A.part_rng("gap").random()
    assert A.part_rng("gap").random() != A.part_rng("mechanism").random()


def test_the_beta_part_writes_a_curve_a_bracket_and_the_marks(monkeypatch) -> None:
    monkeypatch.setattr(A, "BETA_CURVE", (0.3, 0.6, 0.9))
    monkeypatch.setattr(A, "BETA_CHECK", (0.6,))
    out = A.part_beta(rng=A.part_rng("beta"), log=lambda *_: None)
    curve = out["exp_analysis"]
    assert list(curve["beta"]) == [0.3, 0.6, 0.9]
    assert curve["loss_max"].is_monotonic_increasing
    assert int(curve["solver_checked"].sum()) == 1
    assert curve["check_loss_abs_diff"].dropna().max() < 1e-12
    assert curve["check_log_ratio_opt_rel_diff"].dropna().max() < 1e-10
    assert len(out["exp_analysis_fitted_betas"]) == 95


def test_the_mechanism_part_covers_every_named_instance(monkeypatch) -> None:
    monkeypatch.setattr(A, "REGULARITY_INSTANCES", 8)
    monkeypatch.setattr(A, "REGULARITY_FULL_VERIFY", 2)
    out = A.part_mechanism(rng=A.part_rng("mechanism"), quick=True, log=lambda *_: None)
    rows = out["exp_analysis_compression"]
    assert set(rows["instance"]) == {"baseline", f"largest_{DEFAULT_VM_TYPE}",
                                     "window_n2", "symmetric"}
    assert rows["share_opt"].min() > 0.0
    assert len(out["exp_analysis_regularity"]) == 8   # quick mode caps, never raises


def test_run_all_writes_nothing_when_told_not_to(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(A, "RESULTS", tmp_path)
    monkeypatch.setattr(A, "BETA_CURVE", (0.5,))
    monkeypatch.setattr(A, "BETA_CHECK", (0.5,))
    out = A.run_all(("beta",), write=False, log=lambda *_: None)
    assert "exp_analysis" in out
    assert not list(tmp_path.iterdir())
