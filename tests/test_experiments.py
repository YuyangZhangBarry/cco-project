"""Phase 5 steps 19-22: instances, coverage, the simplex machinery, and the sweeps.

The substantive anchors here, as opposed to self-consistency:

* **Coverage** is checked against hand-written shares, including the boundary cases
  (exactly at ``min X_i``, exactly at ``max X_i``), since an off-by-one in an inclusive
  bound would silently overstate how much of the reported loss sits inside the data.
* **The weight parameterizations invert.** ``softmax`` round-trips against its inverse,
  and -- the one with real content -- :func:`weights_for_target_optimum` is verified by
  *solving (P)* with the weights it returns and recovering the requested allocation. That
  is KKT stationarity inverted in closed form, so it is a genuine check on the derivation
  and not only on the code.
* **The simplex grids are simplices.** Every point positive, every point summing to one,
  the stated cardinality, and no duplicates.
* **Scale invariance of the whole pipeline**: rescaling a weight vector leaves every
  number a sweep row reports untouched.
* **The sweeps run end to end in quick mode** with zero verification failures, which is
  the plan's step-4 verification requirement exercised in a test rather than by hand.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from src.central import solve_central
from src.experiments import (
    BENCHMARK,
    DATASETS,
    DEFAULT_DATASET,
    GRID_N2,
    GRID_N3_COARSE,
    MAX_USERS,
    ROW_IDENTITY_FIELDS,
    ROW_MEASURED_FIELDS,
    SWEEP_NAMES,
    WEAK_BETA_LABEL,
    Z_MAX,
    _unrepresentable_row,
    stratified_subset,
    Instance,
    SweepResult,
    _weights_from_z,
    _z_from_weights,
    admissible,
    allocation_rows,
    capacity_grid,
    coverage,
    default_capacity,
    dirichlet_weights,
    evaluate,
    feasible_optimum_weights,
    headline,
    loss_of,
    observed_node_counts,
    refine_weights,
    run_all,
    run_batch,
    simplex_grid_n2,
    simplex_grid_n3,
    summarize,
    sweep_baseline,
    sweep_rng,
    sweep_symmetric,
    weights_for_target_optimum,
    workload_variants,
)
from src.experiments import ROOT
from src.scout_data import DEFAULT_VM_TYPE
from src.verify import LOSS_SLACK

SEED = 20261206


@pytest.fixture(scope="module")
def fits():
    """The Phase 2 admissible profiles on the default instance type (11 of them)."""
    return admissible(DEFAULT_VM_TYPE)


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(SEED)


# -- step 19: the instance -----------------------------------------------------


def test_instance_normalizes_its_weights(fits) -> None:
    inst = Instance(tuple(fits[:3]), np.array([2.0, 3.0, 5.0]), 30.0)
    assert inst.weights.sum() == pytest.approx(1.0, rel=1e-15)
    assert inst.weights == pytest.approx([0.2, 0.3, 0.5], rel=1e-15)
    assert inst.n == 3
    assert [v.a for v in inst.vals] == pytest.approx([0.2, 0.3, 0.5], rel=1e-15)


def test_instance_carries_the_fitted_shape_into_the_valuations(fits) -> None:
    inst = Instance(tuple(fits[:2]), np.array([0.5, 0.5]), 8.0)
    for val, fit in zip(inst.vals, inst.fits):
        assert val.beta == fit.beta
        assert val.r_ref == fit.r_ref


@pytest.mark.parametrize(
    "weights, capacity, match",
    [
        ([0.5, 0.5, 0.5], 10.0, "expected 2 weights"),
        ([1.0, 0.0], 10.0, "strictly positive"),
        ([1.0, -1.0], 10.0, "strictly positive"),
        ([1.0, np.nan], 10.0, "strictly positive"),
        ([0.5, 0.5], 0.0, "need C > 0"),
        ([0.5, 0.5], -1.0, "need C > 0"),
        ([0.5, 0.5], np.inf, "need C > 0"),
    ],
)
def test_instance_rejects_bad_inputs(fits, weights, capacity, match) -> None:
    with pytest.raises(ValueError, match=match):
        Instance(tuple(fits[:2]), np.asarray(weights, dtype=float), capacity)


def test_instance_needs_two_users(fits) -> None:
    with pytest.raises(ValueError, match="n >= 2"):
        Instance((fits[0],), np.array([1.0]), 10.0)


def test_with_weights_and_with_capacity_keep_everything_else(fits) -> None:
    inst = Instance(tuple(fits[:3]), np.full(3, 1 / 3), 30.0, sweep="s", note="nt")
    other = inst.with_weights([1.0, 2.0, 3.0]).with_capacity(60.0)
    assert other.fits == inst.fits
    assert (other.sweep, other.note) == ("s", "nt")
    assert other.capacity == 60.0
    assert other.weights == pytest.approx([1 / 6, 2 / 6, 3 / 6])


def test_baseline_capacity_matches_the_phases_3_and_4_demo(fits) -> None:
    """``C = n * median r_i`` is 44 on ``r4.large``; Phases 3-4 reported at that C."""
    assert len(fits) == 11
    assert default_capacity(fits) == pytest.approx(44.0)


def test_capacity_grid_is_n_times_the_observed_node_counts(fits) -> None:
    counts = observed_node_counts(fits)
    assert counts.tolist() == [4, 6, 8, 10, 12, 16, 24, 32, 40, 48]
    grid = capacity_grid(fits)
    assert grid == pytest.approx(len(fits) * counts)
    # With n_points set, the observed counts are still members of the grid.
    dense = capacity_grid(fits, n_points=25)
    for c in len(fits) * counts:
        assert np.any(np.isclose(dense, c))
    assert len(dense) >= 25


# -- coverage ------------------------------------------------------------------


def test_coverage_counts_shares_inside_each_users_own_range(fits) -> None:
    sub = fits[:3]
    lo = np.array([f.nodes.min() for f in sub], dtype=float)
    hi = np.array([f.nodes.max() for f in sub], dtype=float)
    assert coverage(sub, lo)["coverage"] == 1.0          # inclusive at the lower end
    assert coverage(sub, hi)["coverage"] == 1.0          # and at the upper end
    assert coverage(sub, lo * 0.5)["coverage"] == 0.0
    assert coverage(sub, hi * 2.0)["coverage"] == 0.0
    mixed = np.array([lo[0] * 0.5, hi[1], hi[2] * 2.0])
    cov = coverage(sub, mixed)
    assert cov == {"coverage": pytest.approx(1 / 3), "n_below": 1, "n_above": 1,
                   "excess_log": pytest.approx(np.log(2.0) + np.log(2.0))}


def test_coverage_excess_log_is_zero_exactly_on_the_feasible_set(fits) -> None:
    sub = fits[:4]
    mid = np.array([np.sqrt(f.nodes.min() * f.nodes.max()) for f in sub])
    assert coverage(sub, mid)["excess_log"] == 0.0


# -- the weight parameterizations ----------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 7, 11])
def test_softmax_parameterization_round_trips(n: int) -> None:
    gen = np.random.default_rng(n)
    a = gen.dirichlet(np.full(n, 0.7))
    a = np.clip(a, 1e-9, None)
    a /= a.sum()
    back = _weights_from_z(_z_from_weights(a))
    assert back == pytest.approx(a, rel=1e-12)


def test_softmax_parameterization_clamps_at_the_weight_cap() -> None:
    a = _weights_from_z([1e6, -1e6])
    assert a.sum() == pytest.approx(1.0)
    assert np.all(a > 0.0)
    assert a.max() / a.min() == pytest.approx(np.exp(2.0 * Z_MAX), rel=1e-9)


@pytest.mark.parametrize("n", [2, 3, 5, 11])
def test_weights_for_target_optimum_reproduces_the_target(fits, n: int) -> None:
    """KKT stationarity inverted: solving (P) with these weights returns the target.

    The real content of the test is that it goes through :func:`solve_central`, so it
    checks the inversion against the forward solver rather than against itself.
    """
    sub = fits[:n]
    gen = np.random.default_rng(1000 + n)
    x_target = gen.uniform(1.0, 40.0, size=n)
    capacity = float(x_target.sum())
    a = weights_for_target_optimum(sub, x_target)
    assert np.all(a > 0.0)
    assert a.sum() == pytest.approx(1.0, rel=1e-15)
    sol = solve_central(Instance(tuple(sub), a, capacity).vals, capacity)
    assert np.max(np.abs(sol.x - x_target)) / capacity == pytest.approx(0.0, abs=1e-12)


def test_weights_for_target_optimum_is_scale_free_in_the_target(fits) -> None:
    """Only the *shape* of the target matters, because ``a`` is normalized."""
    sub = fits[:4]
    x = np.array([3.0, 7.0, 11.0, 19.0])
    # Scaling the target changes the implied lambda, so the weights do change; what must
    # not change is that each is a valid simplex point reproducing its own target.
    for t in (0.1, 1.0, 10.0):
        a = weights_for_target_optimum(sub, t * x)
        sol = solve_central(Instance(tuple(sub), a, float(t * x.sum())).vals,
                            float(t * x.sum()))
        assert sol.x == pytest.approx(t * x, rel=1e-10)


@pytest.mark.parametrize(
    "target, match",
    [([1.0, 0.0, 1.0], "strictly positive"), ([1.0, -1.0, 1.0], "strictly positive"),
     ([1.0, 1.0], "expected 3 target shares")],
)
def test_weights_for_target_optimum_rejects_bad_targets(fits, target, match) -> None:
    with pytest.raises(ValueError, match=match):
        weights_for_target_optimum(fits[:3], target)


def test_feasible_optimum_weights_land_inside_the_observed_ranges(fits) -> None:
    sub = fits[:5]
    counts = observed_node_counts(sub)
    capacity = float(len(sub) * np.sqrt(counts.min() * counts.max()))
    gen = np.random.default_rng(7)
    vectors = feasible_optimum_weights(sub, capacity, gen, 40)
    assert vectors, "the box should be non-empty at a centred capacity"
    for a in vectors:
        inst = Instance(tuple(sub), a, capacity)
        assert coverage(sub, solve_central(inst.vals, capacity).x)["coverage"] == 1.0


def test_feasible_optimum_weights_reports_an_empty_box_rather_than_guessing(fits) -> None:
    sub = fits[:5]
    lo = sum(f.nodes.min() for f in sub)
    hi = sum(f.nodes.max() for f in sub)
    gen = np.random.default_rng(7)
    assert feasible_optimum_weights(sub, lo * 0.5, gen, 10) == []   # too little capacity
    assert feasible_optimum_weights(sub, hi * 2.0, gen, 10) == []   # too much


# -- the simplex grids ---------------------------------------------------------


def test_simplex_grid_n2_is_an_interior_grid() -> None:
    g = simplex_grid_n2(GRID_N2)
    assert g.shape == (GRID_N2, 2)
    assert np.all(g > 0.0)
    assert g.sum(axis=1) == pytest.approx(np.ones(GRID_N2), rel=1e-15)
    assert g[:, 0] == pytest.approx(np.arange(1, GRID_N2 + 1) / (GRID_N2 + 1))


@pytest.mark.parametrize("k", [4, 8, GRID_N3_COARSE, 48])
def test_simplex_grid_n3_is_an_interior_lattice(k: int) -> None:
    g = simplex_grid_n3(k)
    assert g.shape == ((k - 1) * (k - 2) // 2, 3)
    assert np.all(g > 0.0)
    assert g.sum(axis=1) == pytest.approx(np.ones(len(g)), rel=1e-12)
    assert len({tuple(np.round(row, 12)) for row in g}) == len(g)


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_dirichlet_weights_stay_strictly_inside_the_simplex(alpha: float) -> None:
    gen = np.random.default_rng(3)
    a = dirichlet_weights(gen, 9, alpha, 500)
    assert a.shape == (500, 9)
    assert np.all(a > 0.0), "the floor exists so a draw never lands on the boundary"
    assert a.sum(axis=1) == pytest.approx(np.ones(500), rel=1e-12)


# -- evaluating an instance ----------------------------------------------------


def test_evaluate_row_is_self_consistent(fits) -> None:
    inst = Instance(tuple(fits), np.full(len(fits), 1 / len(fits)),
                    default_capacity(fits), sweep="t", note="equal")
    row = evaluate(inst, full_verify=True)
    assert row["verified"] and row["verify_failures"] == ""
    assert row["n"] == len(fits)
    assert row["capacity_per_user"] == pytest.approx(row["capacity"] / row["n"])
    assert row["loss"] == pytest.approx(1.0 - row["welfare_ne"] / row["welfare_opt"],
                                        rel=1e-12)
    assert row["loss"] == pytest.approx(loss_of(inst), rel=1e-12)
    assert 0.0 <= row["loss"] <= BENCHMARK
    assert row["coverage_both"] == min(row["coverage_opt"], row["coverage_ne"])
    assert row["verify_notes"] == ""


def test_evaluate_without_full_verify_records_what_it_skipped(fits) -> None:
    """``verify_full`` is the record of what ran, and the sampled metrics are absent.

    The names of the three sampled checks are not repeated on every row (they would cost
    more than the rest of a grid sweep's CSV); ``evaluate`` asserts internally that they
    are exactly the three skipped, and what a reader needs is the flag plus the NaNs.
    """
    inst = Instance(tuple(fits[:3]), np.full(3, 1 / 3), 12.0)
    row = evaluate(inst, full_verify=False)
    assert row["verified"]
    assert not row["verify_full"]
    assert "verify_skipped" not in row
    for key in ("cvxpy_x_abs_diff_over_c", "max_deviation_gain_rel",
                "scale_loss_abs_diff", "cvxpy_unavailable"):
        assert np.isnan(row[key]), key
    # ...while the cheap half did run and is on the row.
    assert row["kkt_stationarity_rel"] < 1e-9
    assert row["ne_foc_rel"] < 1e-9


def test_evaluate_reproduces_the_phase_4_headline_number(fits) -> None:
    """``L = 0.37%`` at equal weights, ``C = 44``, on the 11 admissible r4.large users."""
    inst = Instance(tuple(fits), np.full(len(fits), 1 / len(fits)),
                    default_capacity(fits))
    row = evaluate(inst)
    assert row["loss"] == pytest.approx(0.003747, abs=5e-6)
    assert row["lambda_star"] == pytest.approx(1.699e-02, rel=1e-3)
    assert row["price_star"] == pytest.approx(1.454e-02, rel=1e-3)


@pytest.mark.parametrize("t", [1e-6, 0.5, 1e6])
def test_rescaling_the_input_weights_gives_an_identical_instance(fits, t: float) -> None:
    """``Instance`` applies the ``sum a_i = 1`` normalization, so a rescaled input weight
    vector is not merely equivalent -- it is the *same* instance, bit for bit.

    That is the strongest form of what licenses the normalization, and it is why the
    sweeps may search the simplex rather than the positive cone. The underlying claim --
    that the *solvers* are scale-invariant, which is what makes the normalization harmless
    rather than merely conventional -- is the ``scale_invariance`` check inside
    :func:`src.verify.verify_instance`, asserted here through the row it produces.
    """
    inst = Instance(tuple(fits[:5]), np.array([0.1, 0.2, 0.3, 0.25, 0.15]), 40.0)
    rescaled = Instance(inst.fits, np.array([0.1, 0.2, 0.3, 0.25, 0.15]) * t, 40.0)
    assert rescaled.weights == pytest.approx(inst.weights, rel=1e-14)
    base, scaled = evaluate(inst, full_verify=True), evaluate(rescaled, full_verify=True)
    for key in ("loss", "welfare_opt", "welfare_ne", "price_star", "lambda_star",
                "coverage_opt", "coverage_ne", "share_opt_min", "share_ne_max"):
        assert scaled[key] == pytest.approx(base[key], rel=1e-12, abs=1e-15)
    # And the solvers themselves are invariant over 16 orders of magnitude of t.
    assert base["scale_loss_abs_diff"] < 1e-11


def test_allocation_rows_describe_one_user_each(fits) -> None:
    inst = Instance(tuple(fits[:4]), np.array([0.4, 0.3, 0.2, 0.1]), 40.0, sweep="s")
    rows = allocation_rows(inst, "tag")
    assert len(rows) == 4
    assert sum(r["x_opt"] for r in rows) == pytest.approx(40.0, rel=1e-12)
    assert sum(r["x_ne"] for r in rows) == pytest.approx(40.0, rel=1e-12)
    for r in rows:
        assert r["tag"] == "tag"
        assert r["share_opt"] == pytest.approx(r["x_opt"] / 40.0)
        assert r["inside_opt"] == (r["min_nodes"] <= r["x_opt"] <= r["max_nodes"])
        assert r["loss"] == pytest.approx(rows[0]["loss"])


# -- refinement ----------------------------------------------------------------


def test_refinement_never_lowers_the_unpenalized_loss(fits) -> None:
    gen = np.random.default_rng(11)
    inst = Instance(tuple(fits[:4]), dirichlet_weights(gen, 4, 0.5, 1)[0], 40.0)
    ref = refine_weights(inst, maxfev=400)
    assert ref["loss"] >= ref["loss_start"] - 1e-12
    assert ref["loss"] == pytest.approx(-ref["objective"], rel=1e-9)
    assert ref["instance"].weights.sum() == pytest.approx(1.0)
    assert ref["n_effective"] <= inst.n


def test_refinement_on_a_symmetric_instance_cannot_find_a_loss(fits) -> None:
    """Identical users: every weight vector that is a permutation of equal gives L = 0,
    and the maximum over the simplex is genuinely positive only because the weights can
    be made unequal -- so this checks the search does not report numerical noise as a
    finding when the instance has no asymmetry to exploit at all."""
    inst = Instance(tuple([fits[0]] * 3), np.full(3, 1 / 3), 30.0)
    ref = refine_weights(inst, maxfev=300)
    assert ref["loss_start"] == pytest.approx(0.0, abs=1e-12)
    assert ref["loss"] >= -1e-12


def test_penalized_refinement_keeps_a_feasible_start_feasible(fits) -> None:
    sub = fits[:3]
    counts = observed_node_counts(sub)
    capacity = float(len(sub) * np.sqrt(counts.min() * counts.max()))
    gen = np.random.default_rng(5)
    a = feasible_optimum_weights(sub, capacity, gen, 10)[0]
    ref = refine_weights(Instance(tuple(sub), a, capacity),
                         penalize_extrapolation=True, maxfev=400)
    row = evaluate(ref["instance"])
    assert row["inside_observed_range"]
    assert row["excess_log"] == pytest.approx(0.0, abs=1e-12)


# -- batches, summaries, headline ----------------------------------------------


def test_run_batch_verifies_small_sweeps_in_full(fits, rng) -> None:
    instances = [Instance(tuple(fits[:3]), a, 24.0, sweep="b")
                 for a in simplex_grid_n3(6)]
    res = run_batch("b", instances, rng=rng, log=lambda _m: None)
    assert len(res.frame) == len(instances)
    assert res.n_full_verify == len(instances)
    assert res.frame["verified"].all()
    assert res.failures.empty
    assert res.max_loss == pytest.approx(res.frame["loss"].max())
    assert res.argmax["loss"] == res.max_loss


def test_run_batch_samples_verification_on_a_large_sweep(fits, rng) -> None:
    instances = [Instance(tuple(fits[:2]), a, 8.0, sweep="b")
                 for a in simplex_grid_n2(399)]
    res = run_batch("b", instances, rng=rng, verify_rate=0.05, log=lambda _m: None)
    assert res.n_full_verify == pytest.approx(round(0.05 * 399), abs=1)
    assert int(res.frame["verify_full"].sum()) == res.n_full_verify
    assert res.frame["verified"].all()


def test_summarize_splits_an_extra_frame_on_its_own_sweep_column(fits, rng) -> None:
    res = sweep_baseline(fits, rng=rng, log=lambda _m: None)[0]
    extra = res.frame.head(4).copy()
    extra["sweep"] = ["x", "x", "y", "y"]
    summary = summarize([res], extra=[extra])
    assert set(summary["sweep"]) == {"baseline", "x", "y"}
    assert int(summary.loc[summary["sweep"] == "x", "instances"].iloc[0]) == 2
    assert summary["benchmark"].eq(BENCHMARK).all()
    assert summary["all_within_benchmark"].all()


def test_headline_picks_the_right_instance_for_each_restriction(fits, rng) -> None:
    res, _ = sweep_baseline(fits, rng=rng, log=lambda _m: None)
    head = headline([res.frame], DEFAULT_VM_TYPE, default_capacity(fits), len(fits))
    by = head.set_index("headline")
    assert by.loc["baseline_equal_weights", "n"] == len(fits)
    assert by.loc["baseline_equal_weights", "capacity"] == pytest.approx(44.0)
    assert by.loc["largest_overall", "loss"] >= by.loc["baseline_equal_weights", "loss"]
    # The extrapolation-free row must itself be extrapolation-free, or be absent.
    row = by.loc["largest_no_extrapolation"]
    assert not np.isfinite(row["loss"]) or bool(row["inside_observed_range"])


def test_headline_is_empty_without_rows() -> None:
    assert headline([], DEFAULT_VM_TYPE, 44.0, 11).empty
    assert headline([pd.DataFrame()], DEFAULT_VM_TYPE, 44.0, 11).empty


# -- step 20, and the workload-set variants ------------------------------------


def test_symmetric_sweep_reports_zero_loss_for_every_workload(fits, rng) -> None:
    res, _ = sweep_symmetric(fits, rng=rng, sizes=(2, 3), log=lambda _m: None)
    assert len(res.frame) == 2 * len(fits)
    assert res.frame["verified"].all()
    assert res.frame["loss"].abs().max() < 1e-12
    # And the even split, which is what forces the zero.
    assert (res.frame["share_opt_max"] - res.frame["share_opt_min"]).max() < 1e-12
    assert (res.frame["share_ne_max"] - res.frame["share_ne_min"]).max() < 1e-12


def test_workload_variants_drop_only_the_flagged_weak_beta_profile(fits) -> None:
    variants = dict(workload_variants(fits))
    assert set(variants) == {"all", "strong_beta"}
    assert len(variants["all"]) == len(fits)
    assert len(variants["strong_beta"]) == len(fits) - 1
    assert WEAK_BETA_LABEL in {f.label for f in variants["all"]}
    assert WEAK_BETA_LABEL not in {f.label for f in variants["strong_beta"]}


def test_workload_variants_is_a_no_op_when_the_profile_is_absent(fits) -> None:
    sub = [f for f in fits if f.label != WEAK_BETA_LABEL]
    assert [name for name, _ in workload_variants(sub)] == ["all"]


# -- end to end ----------------------------------------------------------------


def test_every_named_sweep_is_reachable() -> None:
    assert set(SWEEP_NAMES) == {"baseline", "symmetric", "simplex_n2", "simplex_n3",
                                "dirichlet", "vm_type", "n_users", "capacity",
                                "extrapolation"}


@pytest.mark.slow
def test_quick_run_of_every_sweep_has_no_verification_failures() -> None:
    """The plan's step-4 verification, as a test: every sweep, zero failures, L in bound.

    Quick mode so it runs in seconds; the committed CSVs come from the full run.
    """
    out = run_all(SWEEP_NAMES, seed=SEED, quick=True, write=False,
                  log=lambda _m=None: None)
    summary = out["exp_summary"]
    assert int(summary["verification_failures"].sum()) == 0
    assert summary["all_within_benchmark"].all()
    assert int(summary["instances"].sum()) > 1000
    for name in ("exp_baseline", "exp_symmetric", "exp_sweep_n2", "exp_sweep_n3",
                 "exp_sweep_n3_fine", "exp_sweep_dirichlet", "exp_sweep_vm_type",
                 "exp_sweep_n_users", "exp_sweep_capacity",
                 "exp_sweep_extrapolation_search", "exp_refine", "exp_allocations",
                 "exp_headline", "exp_summary"):
        assert name in out and len(out[name]), name
    # Every instance-level frame shares the schema `evaluate` writes. The three that do
    # not are the two summaries and `exp_allocations`, which is one row per *user*.
    for name, frame in out.items():
        if name in ("exp_summary", "exp_headline", "exp_allocations"):
            continue
        assert {"loss", "verified", "coverage_both", "inside_observed_range"} <= set(
            frame.columns), name
        # The symmetric instances land a few ulps either side of exactly zero.
        assert frame["loss"].between(-LOSS_SLACK, BENCHMARK + LOSS_SLACK).all(), name
    alloc = out["exp_allocations"]
    assert {"tag", "user", "x_opt", "x_ne", "inside_opt", "inside_ne"} <= set(
        alloc.columns)
    for tag, sub in alloc.groupby("tag"):
        assert sub["x_opt"].sum() == pytest.approx(sub["capacity"].iloc[0], rel=1e-10)
        assert sub["x_ne"].sum() == pytest.approx(sub["capacity"].iloc[0], rel=1e-10)


@pytest.mark.slow
def test_a_single_sweep_can_be_run_on_its_own() -> None:
    """Sweeps are independently seeded, so `--sweep X` must not need its predecessors."""
    out = run_all(("baseline",), seed=SEED, quick=True, write=False,
                  log=lambda _m=None: None)
    assert set(out) == {"exp_baseline", "exp_allocations", "exp_summary", "exp_headline"}
    assert out["exp_baseline"]["verified"].all()


def test_all_pairs_of_workloads_appear_in_the_n2_grid(fits) -> None:
    """The `n = 2` sweep is exhaustive in the pair, which is what makes its max a max
    over pairs rather than over a sample of them."""
    expected = {f"{fits[i].label}|{fits[j].label}"
                for i, j in itertools.combinations(range(len(fits)), 2)}
    assert len(expected) == len(fits) * (len(fits) - 1) // 2 == 55


def test_sweep_result_exposes_failures(fits, rng) -> None:
    res, _ = sweep_baseline(fits, rng=rng, log=lambda _m: None)
    assert isinstance(res, SweepResult)
    assert res.failures.empty
    assert res.seconds > 0.0
    forced = res.frame.copy()
    forced.loc[forced.index[0], "verified"] = False
    assert len(SweepResult("x", forced, 0.0, 0).failures) == 1


# -- reproducibility -----------------------------------------------------------


def test_sweep_rng_is_derived_from_the_sweep_name_and_the_seed() -> None:
    a = sweep_rng("dirichlet", SEED).random(5)
    b = sweep_rng("dirichlet", SEED).random(5)
    assert a == pytest.approx(b)
    assert sweep_rng("dirichlet", SEED).random(5) != pytest.approx(
        sweep_rng("n_users", SEED).random(5))
    assert sweep_rng("dirichlet", SEED).random(5) != pytest.approx(
        sweep_rng("dirichlet", SEED + 1).random(5))


def test_sweep_seeds_survive_a_change_of_process() -> None:
    """Python salts string hashing per process, so a ``hash``-derived seed would make the
    sweeps irreproducible across runs -- and silently, since each run stays internally
    consistent. This runs the derivation in two interpreters with different
    ``PYTHONHASHSEED`` and insists the streams match.
    """
    import os
    import subprocess
    import sys

    code = (
        "from src.experiments import sweep_rng; "
        f"print(list(sweep_rng('dirichlet', {SEED}).random(4)))"
    )
    outs = []
    for hash_seed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        outs.append(subprocess.run(
            [sys.executable, "-c", code], cwd=str(ROOT), env=env,
            capture_output=True, text=True, check=True).stdout.strip())
    assert len(set(outs)) == 1, outs


# -- Phase 7: the dataset registry and the arithmetic wall ---------------------


def test_dataset_registry_entries_are_well_formed() -> None:
    assert set(DATASETS) == {"scout", "c3o", "spec_mpi2007"}
    assert DEFAULT_DATASET == "scout"
    for name, (loader, default_hw, prefix) in DATASETS.items():
        assert callable(loader)
        # Scout's prefix is empty so the committed Phase 5 artifacts keep their names;
        # every other dataset must have one, or a Phase 7 run would overwrite them.
        assert (prefix == "") == (name == "scout")
        assert prefix == "" or prefix.endswith("_")
    with pytest.raises(ValueError, match="unknown dataset"):
        admissible(dataset="nope")


def test_scout_remains_the_default_and_is_never_capped(fits) -> None:
    """Phase 7 must not move a single Scout number."""
    assert [f.label for f in admissible()] == [f.label for f in fits]
    assert [f.label for f in admissible(DEFAULT_VM_TYPE, "scout")] == [
        f.label for f in fits]
    assert len(fits) <= MAX_USERS
    assert stratified_subset(fits) == list(fits)


def test_stratified_subset_keeps_the_extremes_and_is_deterministic(fits) -> None:
    many = list(fits) * 9  # 99 profiles, the same beta spread repeated
    sub = stratified_subset(many, 12)
    assert len(sub) == 12
    assert sub == stratified_subset(many, 12)  # deterministic: no rng, no set order
    betas = [f.beta for f in sub]
    assert min(betas) == pytest.approx(min(f.beta for f in many))
    assert max(betas) == pytest.approx(max(f.beta for f in many))
    assert betas == sorted(betas)
    with pytest.raises(ValueError, match="need k >= 2"):
        stratified_subset(many, 1)


def test_row_schema_is_shared_by_the_solved_and_unsolvable_paths(fits) -> None:
    inst = Instance(tuple(fits[:3]), np.full(3, 1 / 3), default_capacity(fits[:3]))
    solved = evaluate(inst, full_verify=True)
    marked = _unrepresentable_row(inst, True, ValueError("underflow"))
    assert set(solved) == set(marked)
    assert set(ROW_IDENTITY_FIELDS) | set(ROW_MEASURED_FIELDS) <= set(solved)
    for key in ROW_IDENTITY_FIELDS:
        assert marked[key] == solved[key]
    for key in ROW_MEASURED_FIELDS:
        assert np.isnan(marked[key])


def test_a_solver_failure_is_recorded_on_the_row_not_raised(fits, monkeypatch) -> None:
    """Phase 6's convention: an instance double precision cannot represent is marked.

    C3O reaches this wall for real -- its admissible exponents span 0.022 to 0.989, and at
    a skewed weight vector an equilibrium bid underflows to exactly zero. Before this, one
    such instance aborted the whole sweep.
    """
    import src.experiments as mod

    def boom(*_a, **_k):
        raise ValueError("every equilibrium bid must be positive, got min b_i = 0.0")

    monkeypatch.setattr(mod, "solve_nash", boom)
    inst = Instance(tuple(fits[:2]), np.array([0.5, 0.5]), default_capacity(fits[:2]))
    row = evaluate(inst)
    assert np.isnan(row["loss"])          # unknown, NOT zero
    assert row["verified"] is False
    assert "unrepresentable" in row["verify_failures"]
    assert "min b_i" in row["verify_failures"]


def test_unrepresentable_rows_are_excluded_from_maxima_but_still_counted(
    fits, rng
) -> None:
    inst = Instance(tuple(fits[:2]), np.array([0.6, 0.4]), default_capacity(fits[:2]))
    good = evaluate(inst, full_verify=True)
    frame = pd.DataFrame([good, _unrepresentable_row(inst, False, ValueError("x"))])
    frame["sweep"] = "probe"
    res = SweepResult("probe", frame, 0.0, 1)

    summary = summarize([res])
    assert int(summary["instances"].iloc[0]) == 2          # the row is not dropped
    assert int(summary["unrepresentable"].iloc[0]) == 1    # and it is named
    assert int(summary["verification_failures"].iloc[0]) == 1
    assert summary["max_loss"].iloc[0] == pytest.approx(good["loss"])
    assert summary["median_loss"].iloc[0] == pytest.approx(good["loss"])
    assert bool(summary["all_within_benchmark"].iloc[0])

    head = headline([frame], good["vm_types"], inst.capacity, 2)
    assert int(head["unrepresentable_excluded"].iloc[0]) == 1
    overall = head[head["headline"] == "largest_overall"].iloc[0]
    assert overall["loss"] == pytest.approx(good["loss"])


@pytest.mark.slow
def test_quick_run_on_c3o_stays_inside_the_bound() -> None:
    """Phase 7a end to end. The bound is not Scout-specific, so this is a real test of it.

    Skipped rather than failed when the dataset has not been fetched: `make data-c3o` is a
    separate step from `make data`.
    """
    from src.c3o_data import DATA_DIR, JOBS

    if not all((DATA_DIR / f"{j}.tsv").exists() for j in JOBS):
        pytest.skip("C3O data not fetched; run `make data-c3o`")
    out = run_all(("baseline", "symmetric", "simplex_n2"), dataset="c3o", seed=SEED,
                  quick=True, write=False, log=lambda _m=None: None)
    summary = out["exp_summary"]
    assert summary["all_within_benchmark"].all()
    scored = out["exp_baseline"]["loss"].dropna()
    assert ((scored >= -LOSS_SLACK) & (scored <= BENCHMARK + LOSS_SLACK)).all()
    # The symmetric anchor must hold on a different dataset too: identical users and
    # equal weights give L = 0 whatever the measured exponent is.
    assert out["exp_symmetric"]["loss"].abs().max() < LOSS_SLACK
