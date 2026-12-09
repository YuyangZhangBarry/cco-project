"""Phase 7a: the C3O loader -- synthetic round-trip, then the real dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.c3o_data import (
    DATA_DIR,
    DEFAULT_MACHINE_TYPE,
    FRAMEWORK,
    JOBS,
    PROFILE_KEYS,
    admissible_fits,
    bootstrap_beta,
    diagnostics_table,
    fit_all,
    fit_profile,
    load_runs,
    observed_vs_fitted_table,
    profile_coverage,
)
from src.scout_data import WorkloadFit
from src.valuations import Valuation


def _synthetic(beta: float, counts=(2, 4, 6, 8, 10, 12), n_rep: int = 5,
               sigma: float = 0.0, size_mb: float = 1000.0,
               seed: int = 0) -> pd.DataFrame:
    """A C3O-shaped frame: ``n_rep`` runs per instance count on one exact power law."""
    rng = np.random.default_rng(seed)
    rows = []
    for x in counts:
        for _ in range(n_rep):
            tput = x ** beta * np.exp(sigma * rng.standard_normal())
            rows.append(
                {
                    "dataset": "c3o",
                    "vm_type": "r4.2xlarge",
                    "workload": "synthetic",
                    "framework": FRAMEWORK,
                    "datasize": "data_size_MB=1000;k=3",
                    "nodes": x,
                    "runtime_s": size_mb / tput,
                    "data_size_mb": size_mb,
                    "throughput_mbps": tput,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("beta", [0.05, 0.3, 0.6657, 0.9])
def test_recovers_exact_power_law_through_the_repeats(beta: float) -> None:
    fit = fit_profile(_synthetic(beta))
    assert fit.beta == pytest.approx(beta, rel=1e-10)
    assert fit.dataset == "c3o"
    assert fit.r_ref == 2.0  # the "min" reference rule, on C3O's 2-instance floor
    assert fit.admissible
    assert fit.f(fit.r_ref) == pytest.approx(1.0)
    assert fit.n_incr_violations == 0 and fit.n_conc_violations == 0


def test_aggregate_rule_changes_the_fit_only_through_the_repeats() -> None:
    runs = _synthetic(0.6, sigma=0.2, seed=11)
    med = fit_profile(runs, aggregate="median")
    mean = fit_profile(runs, aggregate="mean")
    assert med.beta != mean.beta            # different points, different slope
    assert abs(med.beta - mean.beta) < 0.1  # but the same curve underneath
    quiet = _synthetic(0.6, sigma=0.0)
    assert fit_profile(quiet, aggregate="median").beta == pytest.approx(
        fit_profile(quiet, aggregate="mean").beta
    )


def test_rejects_mixed_profiles_and_moving_input_size() -> None:
    a, b = _synthetic(0.4), _synthetic(0.8)
    b["datasize"] = "data_size_MB=1000;k=9"
    with pytest.raises(ValueError, match="mixed datasize"):
        fit_profile(pd.concat([a, b], ignore_index=True))
    moved = _synthetic(0.4)
    moved.loc[0, "data_size_mb"] = 2000.0
    with pytest.raises(ValueError, match="data_size_MB varies"):
        fit_profile(moved)


def test_bootstrap_needs_the_repeats() -> None:
    noisy = bootstrap_beta(_synthetic(0.6, sigma=0.2, seed=4), n_boot=500)
    assert noisy["beta_stderr_boot"] > 0.0
    single = bootstrap_beta(_synthetic(0.6, n_rep=1), n_boot=500)
    assert np.isnan(single["beta_stderr_boot"])


# -- the real dataset ---------------------------------------------------------


@pytest.fixture(scope="module")
def c3o_runs() -> pd.DataFrame:
    if not all((DATA_DIR / f"{j}.tsv").exists() for j in JOBS):
        pytest.skip("C3O data not fetched; run `make data-c3o`")
    return load_runs()


@pytest.fixture(scope="module")
def c3o_fits(c3o_runs: pd.DataFrame) -> list[WorkloadFit]:
    return fit_all(c3o_runs, machine_type=DEFAULT_MACHINE_TYPE)


def test_inventory_matches_the_published_dataset(c3o_runs: pd.DataFrame) -> None:
    # The C3O paper reports 930 configurations run five times each.
    assert len(c3o_runs) == 4650
    assert sorted(c3o_runs["nodes"].unique()) == [2, 4, 6, 8, 10, 12]
    assert sorted(c3o_runs["workload"].unique()) == sorted(JOBS)
    assert set(c3o_runs["framework"]) == {FRAMEWORK}
    assert set(c3o_runs["dataset"]) == {"c3o"}

    cov = profile_coverage(c3o_runs)
    assert len(cov) == 156
    assert int(cov["eligible"].sum()) == 155
    # Exactly five repeats at every configuration -- the thing Scout does not have.
    assert cov["reps_min"].min() == 5 and cov["reps_max"].max() == 5


def test_default_machine_type_covers_every_job(c3o_fits: list[WorkloadFit]) -> None:
    assert len(c3o_fits) == 109
    assert {f.vm_type for f in c3o_fits} == {DEFAULT_MACHINE_TYPE}
    assert {f.workload for f in c3o_fits} == set(JOBS)
    for fit in c3o_fits:
        assert fit.nodes.size >= 3
        assert np.all(np.diff(fit.nodes) > 0)
        assert np.all(fit.throughput_bps > 0)
        assert fit.r_ref == fit.nodes.min()


def test_superlinear_profiles_are_excluded_not_repaired(
    c3o_fits: list[WorkloadFit],
) -> None:
    """kmeans and sgd beat linear scaling at the 2-instance end; flagged, not clipped."""
    ok = admissible_fits(c3o_fits)
    assert len(ok) == 76
    excluded = [f for f in c3o_fits if not f.admissible]
    assert len(excluded) == 33
    assert all(f.beta > 1.0 for f in excluded)
    assert {f.workload for f in excluded} == {"kmeans", "sgd"}
    for fit in ok:
        val = Valuation.from_fit(fit, 1.0 / len(ok))
        assert val.v(fit.r_ref) == pytest.approx(val.a)


def test_shape_error_dominates_run_to_run_noise(
    c3o_fits: list[WorkloadFit], c3o_runs: pd.DataFrame
) -> None:
    """The point of the replicates: Phase 2's fit error was mostly not noise.

    If this ever flips above 1 the conclusion in ``src/replicates.py`` flips with it, so
    the assertion is on the direction, with a loose margin.
    """
    diag = diagnostics_table(c3o_fits, c3o_runs, n_boot=500, seed=0)
    ok = diag[diag["admissible"]]
    assert ok["beta_stderr_ratio"].median() < 0.6
    assert (ok["cv_runtime_median"] < 0.2).mean() > 0.9


def test_tables_are_well_formed(c3o_fits: list[WorkloadFit],
                                c3o_runs: pd.DataFrame) -> None:
    diag = diagnostics_table(c3o_fits, c3o_runs, n_boot=200, seed=0)
    assert len(diag) == len(c3o_fits)
    assert diag["admissible"].equals(diag["beta_in_unit_interval"])
    assert set(diag["dataset"]) == {"c3o"}
    assert (diag["n_runs"] == diag["n_obs"] * 5).all()
    assert not diag[PROFILE_KEYS].duplicated().any()

    obs = observed_vs_fitted_table(c3o_fits)
    assert len(obs) == sum(f.nodes.size for f in c3o_fits)
    at_ref = obs.merge(diag[["label", "r_ref"]], on="label").query("nodes == r_ref")
    assert np.allclose(at_ref["f_observed"], 1.0)
    assert np.allclose(at_ref["f_fitted"], 1.0)
