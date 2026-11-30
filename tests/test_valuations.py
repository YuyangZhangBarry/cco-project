"""Phase 2 step 11: v_i is increasing, concave, and zero at zero."""

from __future__ import annotations

import numpy as np
import pytest

from src.valuations import (
    Valuation,
    check_shape,
    efficiency_loss,
    normalize_weights,
    scale_weights,
    welfare,
)

# Spans the fitted exponents (~0.07 to ~0.86) plus the extremes of (0, 1), and reference
# counts covering the 4-48 node range Scout measures.
BETAS = [0.05, 0.1, 0.25, 0.4238, 0.5, 0.6657, 0.8557, 0.95]
REFS = [4.0, 6.0, 48.0]


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("r_ref", REFS)
def test_shape_on_grid(beta: float, r_ref: float) -> None:
    val = Valuation(a=0.37, beta=beta, r_ref=r_ref, label="t")
    checks = check_shape(val)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}


@pytest.mark.parametrize("beta", BETAS)
def test_closed_form_values(beta: float) -> None:
    val = Valuation(a=2.5, beta=beta, r_ref=8.0)
    x = np.array([0.5, 1.0, 8.0, 100.0])
    assert np.allclose(val.v(x), 2.5 * (x / 8.0) ** beta)
    assert np.allclose(val.v_prime(x), 2.5 * beta * 8.0 ** (-beta) * x ** (beta - 1.0))
    assert val.v(0.0) == 0.0
    assert val.v_prime(0.0) == np.inf


def test_f_normalization() -> None:
    val = Valuation(a=1.0, beta=0.5, r_ref=16.0)
    assert val.f(16.0) == pytest.approx(1.0)
    assert val.f(0.0) == 0.0
    assert val.v(16.0) == pytest.approx(val.a)


def test_v_prime_inverse_is_kkt_map() -> None:
    val = Valuation(a=0.8, beta=0.6, r_ref=12.0)
    lam = np.geomspace(1e-4, 1e4, 50)
    x = np.asarray(val.v_prime_inverse(lam))
    # Phase 3's x_i(lambda) = (a beta / (lambda r**beta)) ** (1/(1-beta)).
    closed = (0.8 * 0.6 / (lam * 12.0 ** 0.6)) ** (1.0 / (1.0 - 0.6))
    assert np.allclose(x, closed, rtol=1e-10)
    assert np.allclose(np.asarray(val.v_prime(x)), lam, rtol=1e-10)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.3, 1.4])
def test_rejects_beta_outside_unit_interval(bad: float) -> None:
    with pytest.raises(ValueError, match="0 < beta < 1"):
        Valuation(a=1.0, beta=bad, r_ref=4.0)


@pytest.mark.parametrize("kwargs", [dict(a=0.0), dict(a=-1.0), dict(r_ref=0.0)])
def test_rejects_bad_parameters(kwargs: dict) -> None:
    base = dict(a=1.0, beta=0.5, r_ref=4.0) | kwargs
    with pytest.raises(ValueError):
        Valuation(**base)


def test_negative_x_rejected() -> None:
    val = Valuation(a=1.0, beta=0.5, r_ref=4.0)
    with pytest.raises(ValueError):
        val.v(-1.0)
    with pytest.raises(ValueError):
        val.v_prime(np.array([1.0, -1.0]))


def test_weight_normalization_and_scaling() -> None:
    a = normalize_weights([3.0, 1.0, 6.0])
    assert a.sum() == pytest.approx(1.0)
    assert np.allclose(a, [0.3, 0.1, 0.6])
    with pytest.raises(ValueError):
        normalize_weights([1.0, 0.0])
    with pytest.raises(ValueError):
        normalize_weights([1.0, -2.0])


def test_welfare_scales_linearly_in_weights() -> None:
    """The invariance that licenses sum a_i = 1 (checked end-to-end in Phase 5)."""
    vals = [Valuation(a=0.4, beta=0.5, r_ref=4.0), Valuation(a=0.6, beta=0.8, r_ref=6.0)]
    x = [3.0, 7.0]
    t = 13.7
    assert welfare(scale_weights(vals, t), x) == pytest.approx(t * welfare(vals, x))
    # L is a ratio of welfares at fixed allocations, so the factor cancels exactly.
    x_ne = [2.0, 8.0]
    assert efficiency_loss(scale_weights(vals, t), x_ne, x) == pytest.approx(
        efficiency_loss(vals, x_ne, x)
    )
    with pytest.raises(ValueError):
        scale_weights(vals, 0.0)


def test_welfare_shape_mismatch() -> None:
    vals = [Valuation(a=0.5, beta=0.5, r_ref=4.0)] * 2
    with pytest.raises(ValueError):
        welfare(vals, [1.0])
