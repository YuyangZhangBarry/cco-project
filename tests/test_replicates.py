"""Phase 7: the replicate bootstrap -- recovery on synthetic repeats, then its edges."""

from __future__ import annotations

import numpy as np
import pytest

from src.replicates import (
    AGGREGATE_CHOICES,
    aggregate,
    bootstrap_beta,
    spread_table,
)
from src.scout_data import fit_observations


def _repeats(beta: float, levels=(2, 4, 6, 8, 10, 12), n_rep: int = 5,
             sigma: float = 0.0, seed: int = 0) -> tuple[np.ndarray, list[np.ndarray]]:
    """``n_rep`` log-normal repeats per level around an exact power law."""
    rng = np.random.default_rng(seed)
    x = np.asarray(levels, dtype=float)
    samples = [
        np.exp(beta * np.log(xi) + sigma * rng.standard_normal(n_rep)) for xi in x
    ]
    return x, samples


def test_aggregate_rules_match_numpy() -> None:
    v = [1.0, 2.0, 10.0]
    assert aggregate(v, "median") == 2.0
    assert aggregate(v, "mean") == pytest.approx(13.0 / 3.0)
    assert aggregate(v, "min") == 1.0
    with pytest.raises(ValueError, match="unknown aggregate rule"):
        aggregate(v, "mode")


def test_aggregate_collapses_a_block_rowwise() -> None:
    block = np.array([[1.0, 2.0, 9.0], [4.0, 5.0, 6.0]])
    assert np.allclose(aggregate(block, "median", axis=1), [2.0, 5.0])
    assert aggregate(block, "median").__class__ is float


@pytest.mark.parametrize("rule", AGGREGATE_CHOICES)
def test_noiseless_repeats_give_zero_spread(rule: str) -> None:
    """With identical repeats there is nothing to resample, so beta cannot move."""
    x, samples = _repeats(0.7, sigma=0.0)
    out = bootstrap_beta(x, samples, n_boot=200, rule=rule)
    assert out["beta_stderr_boot"] == pytest.approx(0.0, abs=1e-12)
    assert out["beta_boot_lo"] == pytest.approx(out["beta_boot_hi"])
    assert out["n_boot"] == 200


def test_bootstrap_brackets_the_point_estimate() -> None:
    x, samples = _repeats(0.6, n_rep=5, sigma=0.15, seed=3)
    tput = np.array([aggregate(s, "median") for s in samples])
    fit = fit_observations(x, tput, vm_type="t", workload="w", framework="f",
                           datasize="d")
    out = bootstrap_beta(x, samples, n_boot=4000, seed=1)
    assert out["beta_boot_lo"] < fit.beta < out["beta_boot_hi"]
    assert 0.0 < out["beta_stderr_boot"] < 0.5


def test_more_noise_means_more_spread() -> None:
    x, quiet = _repeats(0.6, sigma=0.05, seed=7)
    _, loud = _repeats(0.6, sigma=0.40, seed=7)
    a = bootstrap_beta(x, quiet, n_boot=2000, seed=0)["beta_stderr_boot"]
    b = bootstrap_beta(x, loud, n_boot=2000, seed=0)["beta_stderr_boot"]
    assert b > 3.0 * a


def test_single_measurement_per_level_reports_nan_not_zero() -> None:
    """Scout's case: one run per configuration. Claiming 0 would claim certainty."""
    x, samples = _repeats(0.5, n_rep=1)
    out = bootstrap_beta(x, samples, n_boot=100)
    assert np.isnan(out["beta_stderr_boot"])
    assert out["n_boot"] == 0


def test_rejects_malformed_input() -> None:
    x, samples = _repeats(0.5)
    with pytest.raises(ValueError, match="one sample array per level"):
        bootstrap_beta(x, samples[:-1], n_boot=10)
    with pytest.raises(ValueError, match="at least 3 levels"):
        bootstrap_beta(x[:2], samples[:2], n_boot=10)
    with pytest.raises(ValueError, match="at least one measurement"):
        bootstrap_beta(x, [*samples[:-1], np.array([])], n_boot=10)


def test_seed_is_deterministic() -> None:
    x, samples = _repeats(0.6, sigma=0.2, seed=5)
    a = bootstrap_beta(x, samples, n_boot=500, seed=42)
    b = bootstrap_beta(x, samples, n_boot=500, seed=42)
    c = bootstrap_beta(x, samples, n_boot=500, seed=43)
    assert a == b
    assert a["beta_stderr_boot"] != c["beta_stderr_boot"]


def test_spread_table_reports_cv_and_skips_singletons() -> None:
    x, samples = _repeats(0.6, sigma=0.2, seed=2)
    out = spread_table(samples)
    assert out["n_levels_with_reps"] == len(samples)
    assert 0.0 < out["cv_median"] <= out["cv_max"]
    assert spread_table([np.array([1.0])])["n_levels_with_reps"] == 0
    assert np.isnan(spread_table([np.array([1.0])])["cv_median"])
