"""Phase 2: valuation functions ``v_i`` built from the Phase 2 power-law fits.

The proposal's valuation family, for user ``i`` with fitted exponent ``beta_i`` and
reference node count ``r_i > 0``:

    f_i(x) = (x / r_i) ** beta_i           f_i(0) = 0,  f_i(r_i) = 1
    v_i(x) = a_i * f_i(x)                  a_i > 0, the experimenter-assigned value of
                                           user i's throughput at r_i nodes
    v_i'(x) = a_i * beta_i * r_i**(-beta_i) * x ** (beta_i - 1)

With ``0 < beta_i < 1`` this is the exact hypothesis class Johari & Tsitsiklis (2004) use:
``v_i`` is continuous, strictly increasing, strictly concave on ``x >= 0``, and
``v_i(0) = 0``. It also has ``v_i'(0+) = +inf``, which is what makes every user's share
strictly positive at both the centralized optimum (Phase 3) and the Nash equilibrium
(Phase 4), so neither solver needs active-set enumeration.

**Scale invariance.** Multiplying every ``a_i`` by a common ``t > 0`` multiplies the
objective of (P) by ``t`` and multiplies each user's payoff and best-response bid by
``t``; both allocations and the efficiency loss ``L`` are unchanged. That licenses the
normalization ``sum_i a_i = 1`` used in the Phase 5 simplex sweeps -- see
:func:`normalize_weights` and :func:`scale_weights`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from src.scout_data import WorkloadFit


@dataclass(frozen=True)
class Valuation:
    """``v(x) = a * (x/r) ** beta`` with ``a > 0``, ``0 < beta < 1``, ``r > 0``."""

    a: float
    beta: float
    r_ref: float
    label: str = ""

    def __post_init__(self) -> None:
        if not (self.a > 0.0 and np.isfinite(self.a)):
            raise ValueError(f"{self.label or 'valuation'}: need a > 0, got a={self.a!r}")
        if not (0.0 < self.beta < 1.0):
            raise ValueError(
                f"{self.label or 'valuation'}: need 0 < beta < 1 for v to be increasing "
                f"and concave, got beta={self.beta!r}"
            )
        if not (self.r_ref > 0.0 and np.isfinite(self.r_ref)):
            raise ValueError(
                f"{self.label or 'valuation'}: need r_ref > 0, got {self.r_ref!r}"
            )

    # -- the three functions ---------------------------------------------------

    def f(self, x: np.ndarray | float) -> np.ndarray | float:
        """Normalized shape ``(x/r)**beta``; ``f(0) = 0`` exactly, ``f(r) = 1``."""
        x = np.asarray(x, dtype=float)
        if np.any(x < 0.0):
            raise ValueError("f is defined on x >= 0")
        # Evaluate as exp(beta * log(x/r)) for conditioning over the wide range of r.
        safe = np.where(x > 0.0, x, 1.0)  # keeps the log finite; that branch is discarded
        out = np.where(x > 0.0, np.exp(self.beta * (np.log(safe) - np.log(self.r_ref))), 0.0)
        return out if out.ndim else float(out)

    def v(self, x: np.ndarray | float) -> np.ndarray | float:
        """Valuation ``v(x) = a f(x)``."""
        return self.a * self.f(x)

    def v_prime(self, x: np.ndarray | float) -> np.ndarray | float:
        """``v'(x) = a beta r**(-beta) x**(beta-1)``; ``+inf`` at ``x = 0``."""
        x = np.asarray(x, dtype=float)
        if np.any(x < 0.0):
            raise ValueError("v_prime is defined on x >= 0")
        safe = np.where(x > 0.0, x, 1.0)
        out = np.where(
            x > 0.0,
            self.a * self.beta
            * np.exp((self.beta - 1.0) * np.log(safe) - self.beta * np.log(self.r_ref)),
            np.inf,
        )
        return out if out.ndim else float(out)

    def v_prime_inverse(self, m: np.ndarray | float) -> np.ndarray | float:
        """The ``x > 0`` with ``v'(x) = m`` for ``m > 0``.

        ``v'`` is a strictly decreasing bijection from ``(0, inf)`` onto ``(0, inf)``, so
        this is well defined. It is exactly the KKT allocation map of Phase 3 with
        ``m = lambda``: ``x(lambda) = (a beta / (lambda r**beta)) ** (1/(1-beta))``.
        """
        m = np.asarray(m, dtype=float)
        if np.any(m <= 0.0):
            raise ValueError("v_prime_inverse is defined on m > 0")
        log_x = (
            np.log(self.a) + np.log(self.beta) - np.log(m) - self.beta * np.log(self.r_ref)
        ) / (1.0 - self.beta)
        out = np.exp(log_x)
        return out if out.ndim else float(out)

    # -- the same two maps in log coordinates ---------------------------------

    def log_v_prime(self, log_x: np.ndarray | float) -> np.ndarray | float:
        """``log v'(x)`` as a function of ``log x``.

        Affine, with slope ``beta - 1 < 0`` -- which is the one-line reason ``v'`` is a
        strictly decreasing bijection of ``(0, inf)`` onto itself. Phases 3 and 4 do all
        their root-finding in these coordinates: every quantity in the model is a power of
        something, so logs are where nothing overflows and the residuals are well scaled.
        """
        log_x = np.asarray(log_x, dtype=float)
        out = (np.log(self.a) + np.log(self.beta) - self.beta * np.log(self.r_ref)
               + (self.beta - 1.0) * log_x)
        return out if out.ndim else float(out)

    def log_v_prime_inverse(self, log_m: np.ndarray | float) -> np.ndarray | float:
        """``log v'^{-1}(m)`` as a function of ``log m`` -- the inverse of :meth:`log_v_prime`.

        Same map as :meth:`v_prime_inverse`, but it cannot overflow: ``v'^{-1}(m)`` itself
        is astronomically large for tiny ``m`` and astronomically small for huge ``m``,
        and both are ordinary finite numbers here.
        """
        log_m = np.asarray(log_m, dtype=float)
        out = (np.log(self.a) + np.log(self.beta) - self.beta * np.log(self.r_ref) - log_m
               ) / (1.0 - self.beta)
        return out if out.ndim else float(out)

    # -- helpers ---------------------------------------------------------------

    def with_weight(self, a: float) -> "Valuation":
        """Same fitted shape, different experimenter-assigned weight."""
        return Valuation(a=float(a), beta=self.beta, r_ref=self.r_ref, label=self.label)

    @classmethod
    def from_fit(cls, fit: WorkloadFit, a: float) -> "Valuation":
        """Build ``v_i`` from a Phase 2 fit. Rejects inadmissible fits loudly."""
        if not fit.admissible:
            raise ValueError(
                f"{fit.label} on {fit.vm_type} is not admissible as a user: "
                f"beta={fit.beta:.4f} is outside (0, 1), so v would not be both "
                f"increasing and concave. Exclude it (see results/fit_diagnostics.csv)."
            )
        return cls(a=float(a), beta=fit.beta, r_ref=fit.r_ref,
                   label=f"{fit.vm_type}:{fit.label}")


# -- collection-level helpers --------------------------------------------------


def from_fits(fits: Sequence[WorkloadFit], a: Sequence[float] | None = None
              ) -> list[Valuation]:
    """Build one valuation per fit; ``a=None`` gives equal weights ``1/n``."""
    if a is None:
        a = np.full(len(fits), 1.0 / len(fits))
    a = np.asarray(a, dtype=float)
    if a.shape != (len(fits),):
        raise ValueError(f"expected {len(fits)} weights, got shape {a.shape}")
    return [Valuation.from_fit(fit, w) for fit, w in zip(fits, a)]


def normalize_weights(a: Sequence[float]) -> np.ndarray:
    """Project positive weights onto the simplex ``sum a_i = 1``.

    Harmless by scale invariance: it fixes the common factor without changing either
    allocation or ``L``.
    """
    a = np.asarray(a, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("weights must be a non-empty 1-D vector")
    if np.any(a <= 0.0) or not np.all(np.isfinite(a)):
        raise ValueError(f"weights must be finite and strictly positive, got {a}")
    return a / a.sum()


def scale_weights(vals: Sequence[Valuation], t: float) -> list[Valuation]:
    """All weights times ``t > 0`` -- used to test scale invariance in Phase 5."""
    if not (t > 0.0 and np.isfinite(t)):
        raise ValueError(f"need t > 0, got {t!r}")
    return [val.with_weight(val.a * t) for val in vals]


def weights(vals: Sequence[Valuation]) -> np.ndarray:
    return np.array([val.a for val in vals], dtype=float)


def welfare(vals: Sequence[Valuation], x: Sequence[float]) -> float:
    """``W(x) = sum_i v_i(x_i)`` -- scores both allocations, since bids are transfers."""
    x = np.asarray(x, dtype=float)
    if x.shape != (len(vals),):
        raise ValueError(f"expected {len(vals)} allocations, got shape {x.shape}")
    return float(sum(val.v(float(xi)) for val, xi in zip(vals, x)))


def efficiency_loss(vals: Sequence[Valuation], x_ne: Sequence[float],
                    x_opt: Sequence[float]) -> float:
    """``L = 1 - W(x_NE) / W(x_OPT)``."""
    w_opt = welfare(vals, x_opt)
    if w_opt <= 0.0:
        raise ValueError(f"W(x_OPT) = {w_opt} is not positive; cannot form a ratio")
    return 1.0 - welfare(vals, x_ne) / w_opt


# -- grid checks ---------------------------------------------------------------


def check_shape(val: Valuation, grid: Iterable[float] | None = None,
                rtol: float = 1e-9) -> dict[str, bool]:
    """Verify ``v(0) = 0`` and that ``v`` is increasing and concave on a grid.

    Concavity is checked two ways: secant slopes of ``v`` must be non-increasing, and
    ``v'`` itself must be decreasing and must match a central finite difference.
    """
    if grid is None:
        grid = np.geomspace(1e-6, 1e4, 400)
    x = np.sort(np.asarray(list(grid), dtype=float))
    if x.size < 3 or np.any(x <= 0):
        raise ValueError("need at least 3 strictly positive grid points")

    v = np.asarray(val.v(x), dtype=float)
    vp = np.asarray(val.v_prime(x), dtype=float)
    slopes = np.diff(v) / np.diff(x)

    # Central difference on a log-spaced grid, compared relatively.
    h = x * 1e-6
    fd = (np.asarray(val.v(x + h)) - np.asarray(val.v(x - h))) / (2.0 * h)

    return {
        "zero_at_zero": float(val.v(0.0)) == 0.0,
        "unit_at_reference": bool(np.isclose(val.v(val.r_ref), val.a, rtol=rtol)),
        "positive": bool(np.all(v > 0.0)),
        "increasing": bool(np.all(np.diff(v) > 0.0)),
        "concave_secants": bool(np.all(np.diff(slopes) < 0.0)),
        "derivative_positive": bool(np.all(vp > 0.0)),
        "derivative_decreasing": bool(np.all(np.diff(vp) < 0.0)),
        "derivative_matches_fd": bool(np.allclose(vp, fd, rtol=1e-5)),
        "derivative_inverse_roundtrip": bool(
            np.allclose(val.v_prime_inverse(vp), x, rtol=1e-8)
        ),
    }
