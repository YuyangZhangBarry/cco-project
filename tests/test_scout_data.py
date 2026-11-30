"""Phase 2: the fitting layer -- recovery on synthetic data, then the real Scout fits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.scout_data import (
    DEFAULT_VM_TYPE,
    WorkloadFit,
    diagnostics_table,
    fit_all,
    fit_profile,
    observed_vs_fitted_table,
)
from src.valuations import Valuation


def _synthetic(beta: float, c: float = 20.0, nodes=(4, 6, 8, 12, 16, 24, 32, 48),
               noise: np.ndarray | None = None) -> pd.DataFrame:
    x = np.asarray(nodes, dtype=float)
    log_t = c + beta * np.log(x) + (0.0 if noise is None else noise)
    return pd.DataFrame(
        {
            "vm_type": "r4.large",
            "workload": "synthetic",
            "framework": "spark",
            "datasize": "bigdata",
            "nodes": np.asarray(nodes, dtype=int),
            "throughput_bps": np.exp(log_t),
        }
    )


@pytest.mark.parametrize("beta", [0.05, 0.3, 0.6657, 0.9])
def test_recovers_exact_power_law(beta: float) -> None:
    fit = fit_profile(_synthetic(beta))
    assert fit.beta == pytest.approx(beta, rel=1e-10)
    assert fit.c == pytest.approx(20.0, rel=1e-10)
    assert fit.r2 == pytest.approx(1.0)
    assert fit.rmse_log == pytest.approx(0.0, abs=1e-12)
    assert fit.admissible
    assert fit.r_ref == 4.0  # the "min" reference rule
    assert fit.f(fit.r_ref) == pytest.approx(1.0)
    assert fit.f(0.0) == 0.0
    # Exact data is monotone and concave for beta in (0,1), so no raw violations.
    assert fit.n_incr_violations == 0
    assert fit.n_conc_violations == 0


def test_reference_rules_reparameterize_only() -> None:
    """Changing r_i rescales a_i but leaves beta_i and the allocation problem alone."""
    runs = _synthetic(0.5)
    f_min = fit_profile(runs, reference_rule="min")
    f_max = fit_profile(runs, reference_rule="max")
    assert f_min.beta == pytest.approx(f_max.beta)
    # v with weight a under r_max equals v with weight a*(r_min/r_max)**beta under r_min.
    a = 1.0
    v_max = Valuation(a=a, beta=f_max.beta, r_ref=f_max.r_ref)
    v_min = Valuation(a=a * (f_min.r_ref / f_max.r_ref) ** f_max.beta,
                      beta=f_min.beta, r_ref=f_min.r_ref)
    x = np.array([1.0, 7.0, 50.0])
    assert np.allclose(v_max.v(x), v_min.v(x))


@pytest.mark.parametrize("beta", [-0.2, 1.0, 1.3])
def test_flags_inadmissible_beta(beta: float) -> None:
    fit = fit_profile(_synthetic(beta))
    assert not fit.admissible
    assert not fit.beta_in_unit_interval
    with pytest.raises(ValueError, match="not admissible"):
        Valuation.from_fit(fit, 1.0)


def test_exactly_flat_scaling_is_caught_by_significance_not_the_interval() -> None:
    """beta = 0 fits as +-1e-16, so the (0,1) rule alone cannot catch a flat profile.

    This is why the significance flag exists alongside it, and why lr/spark/bigdata --
    admissible but indistinguishable from flat -- is carried as a sensitivity axis
    rather than treated as a well-identified user.
    """
    fit = fit_profile(_synthetic(0.0))
    assert abs(fit.beta) < 1e-12
    assert not fit.beta_significant
    assert fit.n_incr_violations == fit.n_incr_pairs  # throughput never rises


def test_detects_raw_shape_violations() -> None:
    """A dip in the measured curve must be reported, not smoothed away."""
    runs = _synthetic(0.6)
    t = runs["throughput_bps"].to_numpy()
    t[3] = t[2] * 0.5  # a non-monotone dip
    runs["throughput_bps"] = t
    fit = fit_profile(runs)
    assert fit.n_incr_violations >= 1
    assert fit.n_conc_violations >= 1


def test_rejects_duplicate_node_counts() -> None:
    runs = pd.concat([_synthetic(0.5), _synthetic(0.5).head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate node counts"):
        fit_profile(runs)


def test_rejects_too_few_points() -> None:
    with pytest.raises(ValueError, match="need 3"):
        fit_profile(_synthetic(0.5, nodes=(4, 8)))


def test_beta_stderr_grows_with_noise() -> None:
    rng = np.random.default_rng(0)
    clean = fit_profile(_synthetic(0.6))
    noisy = fit_profile(_synthetic(0.6, noise=rng.normal(0.0, 0.3, 8)))
    # An (almost) exact fit leaves essentially no slope uncertainty.
    assert clean.beta_stderr < 1e-12
    assert noisy.beta_stderr > 0.0
    assert noisy.r2 < 1.0


# -- the real dataset ---------------------------------------------------------


@pytest.fixture(scope="module")
def scout_fits() -> list[WorkloadFit]:
    return fit_all(vm_type=DEFAULT_VM_TYPE)


def test_real_fits_are_consistent(scout_fits: list[WorkloadFit]) -> None:
    assert len(scout_fits) == 12  # Phase 1: 12 eligible profiles on r4.large
    for fit in scout_fits:
        assert fit.nodes.size >= 3
        assert np.all(np.diff(fit.nodes) > 0)
        assert np.all(fit.throughput_bps > 0)
        assert fit.r_ref == fit.nodes.min()
        # c and beta reproduce the fitted throughput at the reference count.
        assert fit.throughput_fit(fit.r_ref) == pytest.approx(
            np.exp(fit.c) * fit.r_ref ** fit.beta
        )


def test_lr_spark_is_excluded(scout_fits: list[WorkloadFit]) -> None:
    """The Phase 2 exclusion: lr/spark barely responds to node count on r4.large."""
    by_label = {f.label: f for f in scout_fits}
    assert by_label["lr/spark/huge"].beta < 0.0
    assert not by_label["lr/spark/huge"].admissible
    # bigdata squeaks inside (0,1) but is statistically indistinguishable from flat.
    lr_big = by_label["lr/spark/bigdata"]
    assert lr_big.admissible and not lr_big.beta_significant
    admissible = [f.label for f in scout_fits if f.admissible]
    assert "lr/spark/huge" not in admissible
    assert len(admissible) == 11


def test_admissible_fits_build_valuations(scout_fits: list[WorkloadFit]) -> None:
    ok = [f for f in scout_fits if f.admissible]
    for fit in ok:
        val = Valuation.from_fit(fit, 1.0 / len(ok))
        assert val.v(fit.r_ref) == pytest.approx(val.a)
        mid = float(np.median(fit.nodes))
        assert val.v(mid) > 0 and val.v_prime(mid) > 0


def test_tables_are_well_formed(scout_fits: list[WorkloadFit]) -> None:
    diag = diagnostics_table(scout_fits)
    assert len(diag) == len(scout_fits)
    assert diag["admissible"].equals(diag["beta_in_unit_interval"])
    assert diag["n_obs"].min() >= 3

    obs = observed_vs_fitted_table(scout_fits)
    assert len(obs) == sum(f.nodes.size for f in scout_fits)
    # f_observed and f_fitted agree exactly at the reference count.
    at_ref = obs.merge(
        diag[["label", "r_ref"]], on="label"
    ).query("nodes == r_ref")
    assert len(at_ref) == len(scout_fits)
    assert np.allclose(at_ref["f_observed"], 1.0)
    assert np.allclose(at_ref["f_fitted"], 1.0)


def test_fit_shape_matches_valuation_shape(scout_fits: list[WorkloadFit]) -> None:
    """WorkloadFit.f and Valuation.f must be the same function (one is for plotting)."""
    x = np.array([0.0, 0.5, 4.0, 13.0, 48.0, 500.0])
    for fit in scout_fits:
        if not fit.admissible:
            continue
        val = Valuation.from_fit(fit, 0.5)
        assert np.allclose(np.asarray(fit.f(x)), np.asarray(val.f(x)), rtol=1e-12)
