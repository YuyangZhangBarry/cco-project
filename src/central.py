"""Phase 3: the centralized benchmark (P) -- KKT solver plus a CVXPY cross-check.

The problem, with ``v_i(x) = a_i (x/r_i)**beta_i`` from :mod:`src.valuations`:

    (P)   maximize_x   W(x) = sum_i v_i(x_i)
          subject to   sum_i x_i <= C,   x_i >= 0.

``W`` is concave and the feasible set is a compact convex simplex, so (P) has a maximizer
and the KKT conditions are necessary and sufficient. Because ``0 < beta_i < 1`` gives
``v_i'(0+) = +inf``, no optimal ``x_i`` can be zero (moving an epsilon of capacity to a
zero coordinate raises ``W`` without bound in slope), and ``W`` is strictly increasing so
the capacity constraint binds. Both facts remove any active-set enumeration: the
*only* active constraint is ``sum_i x_i = C``.

Stationarity against the single multiplier ``lambda > 0`` is then

    v_i'(x_i) = a_i beta_i r_i**(-beta_i) x_i**(beta_i - 1) = lambda      for every i,

which inverts in closed form (this is :meth:`Valuation.v_prime_inverse`):

    x_i(lambda) = ( a_i beta_i / (lambda r_i**beta_i) ) ** (1 / (1 - beta_i)).

Each ``x_i(lambda)`` is continuous and strictly decreasing in ``lambda`` with limits
``+inf`` as ``lambda -> 0+`` and ``0`` as ``lambda -> inf``, so ``S(lambda) = sum_i
x_i(lambda)`` is a strictly decreasing bijection onto ``(0, inf)`` and ``S(lambda) = C``
has exactly one root ``lambda* > 0``. :func:`solve_central` brackets that root exactly
(see :func:`lambda_bracket`) and finds it with Brent's method on ``log lambda``, with the
residual itself taken in logs -- every quantity in the problem is a power of something,
so logs are the well-conditioned coordinates.

:func:`solve_central_cvxpy` re-solves (P) as a DCP program (``cp.power`` with exponent in
``(0,1)`` is concave) and :func:`cross_check` asserts the two agree.

Usage:
    python -m src.central                 # demo on the r4.large fits + random instances
    python -m src.central --capacity 40
    python -m src.central --no-write
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from src.valuations import Valuation, welfare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: Brent tolerances on ``t = log lambda``. ``S`` is smooth and strictly monotone here, so
#: the root is found to near machine precision and the capacity residual inherits it.
_BRENT_XTOL = 1e-15
_BRENT_RTOL = 8.881784197001252e-16  # 4 * eps, the smallest value brentq accepts

#: How far :func:`lambda_bracket` is widened in ``log lambda``, so that a root sitting
#: exactly on an endpoint (symmetric instances) still shows a clean sign change. The
#: residual changes by at least ``_BRACKET_PAD / (1 - max beta_i)`` across the padding,
#: which is far above roundoff, and brentq narrows it back down to machine precision.
_BRACKET_PAD = 1e-9

#: Options passed to the conic solver. Two of these matter for the cross-check to mean
#: anything. Figures below are worst cases over the 200-instance sweep that
#: ``python -m src.central`` runs (seed 20261130), so they are reproducible from the repo:
#:
#: * ``approx=False`` on :func:`cvxpy.power` (set at the call site, not here). By default
#:   CVXPY replaces an irrational exponent by a nearby rational -- for our fitted betas
#:   the warning it prints reports an error around ``1e-6`` -- which makes it solve a
#:   *different* problem. With ``approx=True`` the sweep leaves ``2.4e-4 C`` on the
#:   allocation, above :data:`CROSS_CHECK_XTOL`, and tightening the tolerances below does
#:   not improve it at all (still ``2.4e-4 C``), because the error is in the model and not
#:   in the solve. ``approx=False`` canonicalizes to power cones and keeps ``beta_i`` exact.
#: * the tightened tolerances below. With ``approx=False``, Clarabel's defaults give
#:   ``7.6e-5 C`` on the allocation and ``5.8e-9`` on ``W`` -- inside the tolerances, but
#:   with almost no margin; at ``1e-12`` the sweep improves to ``1.3e-5 C`` and ``2.4e-10``.
#:   Some instances then report ``optimal_inaccurate``, which :func:`solve_central_cvxpy`
#:   accepts -- the point of the check is the returned point, which is compared explicitly.
CVXPY_SOLVER = "CLARABEL"
CVXPY_SOLVER_OPTS: dict[str, float | int] = {
    "tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12, "max_iter": 1000,
}

#: Tolerances for :func:`cross_check`. The allocation gate comes from the worst case over
#: the same 200-instance sweep (``1.3e-5 C``), a factor of ~8 of margin. The welfare gate
#: was set the same way (``2.4e-10`` there, ~40x of margin) and then **recalibrated in
#: Phase 6** to ``1e-7`` against the near-linear instances of :mod:`src.headroom`, where
#: Clarabel reaches only ``1.34e-08``; the measurement and the argument are with
#: :data:`CVXPY_SOLVER_CHAIN` below. The KKT solution is exact to ~1e-15; an interior-point
#: method is not, so agreement is asserted at the accuracy one delivers.
#:
#: The allocation is compared **in units of ``C``**, not coordinate-by-coordinate
#: relatively: when the weights are very unequal, ``x_i = (a_i beta_i / ...)**(1/(1-beta_i))``
#: spans tens of orders of magnitude -- the smallest optimal share in that sweep is around
#: ``1e-49 C`` -- and no conic solver resolves a coordinate that small to a small
#: *relative* error. Such a coordinate contributes nothing to ``W`` or to the efficiency
#: loss, so ``|x_cvx - x_kkt| / C`` is the metric with meaning here; the relative spread is
#: still reported as a diagnostic.
CROSS_CHECK_XTOL = 1e-4   # on max_i |x_cvx - x_kkt| / C
CROSS_CHECK_WTOL = 1e-7   # relative, on W (flat at the optimum, hence much tighter)

#: Fallback for the rare instance Clarabel cannot solve *at all*, and the tolerance each
#: solver's answer is judged at: ``(name, options, xtol, wtol)``.
#:
#: Phase 5's sweeps turned such an instance up: on a ``c4.2xlarge`` workload set with
#: weights spanning ``1.8e-5`` to ``0.65``, Clarabel raises ``SolverError`` instead of
#: returning a point (1 of 54 sampled cross-checks in that sweep). SCS solves it.
#:
#: **The fallback is a weaker cross-check, and is labelled as one.** SCS is a first-order
#: method: even at ``eps = 1e-10`` it lands, over 60 of the deliberately harsh instances
#: :func:`random_instance` generates, within ``2.3e-03 C`` on the allocation and
#: ``4.9e-06`` relatively on ``W``, against Clarabel's ``1.3e-05 C`` and ``2.4e-10``. So
#: the SCS tolerances below are ~4x those measured worst cases, two to four orders of
#: magnitude looser than Clarabel's -- enough to rule out a gross error in the KKT
#: derivation, not enough to corroborate it to the precision Clarabel does. That is an
#: honest statement of what the fallback buys, and it is only ever consulted on the
#: instances the primary solver drops; :func:`cross_check` reports which solver answered
#: and at which tolerance on every row.
#:
#: One tightened SCS solve costs ~0.7s against ~10ms for Clarabel, which is affordable
#: only because of how rarely it runs.
#:
#: **Clarabel's ``wtol`` was recalibrated in Phase 6**, from ``1e-8`` to ``1e-7``, on a
#: harder instance class than the one Phase 3 measured. Phase 6's headroom grid
#: (:mod:`src.headroom`) solves (P) at *common, near-linear* exponents, where the optimum
#: is nearly a corner of the simplex: the smallest optimal share is ``1e-30`` of ``C`` at
#: ``beta = 0.99`` and ``1e-191`` at ``0.998``. Over its 291 solved cells Clarabel's worst
#: relative welfare disagreement is ``1.34e-08`` (at ``n = 5``, ``beta = 0.972385``) --
#: above the old gate, so that row failed ``cvxpy_agrees`` while the KKT point's own
#: stationarity residual was ``3.3e-16``. Three things say this is the conic solver's
#: limit and not a defect in the KKT route, which is why the gate moved rather than the
#: result being reported as a disagreement:
#:
#: * every instance over the gate is one Clarabel itself reported as
#:   ``optimal_inaccurate``, and every ``optimal`` solve in the grid lands at ``1.2e-12``
#:   or better;
#: * the disagreement runs in the KKT point's favour wherever it is larger than roundoff
#:   (the most the conic point ever beats it by, over the whole grid, is ``1.2e-14``
#:   relatively -- four orders of magnitude below the gate and the size of a rounding
#:   difference, where a real one would show as a systematic sign);
#: * it is path-sensitive rather than structural -- ``beta = 0.9724`` solves to
#:   ``2.0e-13`` while ``beta = 0.972385`` lands at ``1.34e-08`` at the same ``n``.
#:
#: ``1e-7`` keeps ~7x margin over that worst case, matching the margins the other
#: tolerances in this repo carry, and is five orders of magnitude below anything that
#: could move an efficiency loss in its fourth decimal. The allocation gate needed no
#: change: the same grid's worst is ``1.6e-06 C`` against ``1e-4``.
CVXPY_SOLVER_CHAIN: tuple[tuple[str, dict[str, float | int], float, float], ...] = (
    (CVXPY_SOLVER, CVXPY_SOLVER_OPTS, CROSS_CHECK_XTOL, CROSS_CHECK_WTOL),
    ("SCS", {"eps_abs": 1e-10, "eps_rel": 1e-10, "max_iters": 200_000}, 1e-2, 1e-4),
)


def solver_tolerances(method: str) -> tuple[float, float]:
    """``(xtol, wtol)`` for the solver named in a :attr:`CentralSolution.method` string.

    Falls back to the primary solver's (tightest) pair for an unrecognized name, so a
    solver nobody calibrated is held to the strict standard rather than excused by
    default.
    """
    for name, _opts, xtol, wtol in CVXPY_SOLVER_CHAIN:
        if name in method:
            return xtol, wtol
    return CVXPY_SOLVER_CHAIN[0][2], CVXPY_SOLVER_CHAIN[0][3]


class CrossCheckUnavailable(RuntimeError):
    """No conic solver in :data:`CVXPY_SOLVER_CHAIN` could solve the instance.

    Not a verification failure: the KKT point stands on its own stationarity and capacity
    residuals (~1e-15), and this says only that the *corroboration* could not be obtained
    here. Callers are expected to record it -- :mod:`src.verify` marks the check as
    unavailable on that instance and counts it -- rather than to treat it either as a pass
    or as a disagreement.
    """


@dataclass(frozen=True)
class CentralSolution:
    """The solution of (P): allocation, welfare, and the capacity price ``lambda*``."""

    x: np.ndarray
    welfare: float
    lam: float
    capacity: float
    method: str

    @property
    def n(self) -> int:
        return int(self.x.size)

    @property
    def capacity_residual(self) -> float:
        """``sum_i x_i - C``, relative to ``C``. Should be ~1e-15 for the KKT solver."""
        return float(self.x.sum() - self.capacity) / self.capacity


# -- the KKT solver ------------------------------------------------------------


def _check_instance(vals: Sequence[Valuation], capacity: float) -> None:
    if len(vals) == 0:
        raise ValueError("need at least one user")
    if not (capacity > 0.0 and np.isfinite(capacity)):
        raise ValueError(f"need C > 0, got {capacity!r}")


def log_allocation_at(vals: Sequence[Valuation], log_lam: float) -> np.ndarray:
    """``log x_i(lambda)`` at ``log_lam = log lambda``.

    Kept in logs so that a far-off bracket endpoint cannot overflow: ``x_i`` spans many
    orders of magnitude as ``lambda`` sweeps, but ``log x_i`` is affine in ``log lambda``
    with slope ``-1/(1 - beta_i) < 0``, which is also why ``S`` is strictly decreasing.
    """
    return np.array([float(v.log_v_prime_inverse(log_lam)) for v in vals])


def allocation_at(vals: Sequence[Valuation], lam: float) -> np.ndarray:
    """``x_i(lambda) = (a_i beta_i / (lambda r_i**beta_i)) ** (1/(1-beta_i))``."""
    if not (lam > 0.0 and np.isfinite(lam)):
        raise ValueError(f"need lambda > 0, got {lam!r}")
    return np.exp(log_allocation_at(vals, float(np.log(lam))))


def lambda_bracket(vals: Sequence[Valuation], capacity: float) -> tuple[float, float]:
    """An exact bracket ``[lo, hi]`` containing ``lambda*``, no expansion search needed.

    *Lower end.* At the optimum every ``x_i <= C``, so ``lambda = v_i'(x_i) >= v_i'(C)``
    for every ``i``; hence ``lambda* >= lo := max_i v_i'(C)``. Equivalently
    ``S(lo) >= C``, because the maximizing user alone gets ``x = C`` there.

    *Upper end.* Some user has ``x_i >= C/n``, so ``lambda = v_i'(x_i) <= v_i'(C/n)
    <= hi := max_i v_i'(C/n)``. Equivalently ``S(hi) <= C``, since every coordinate is
    then at most ``C/n``.

    Both ends can be attained: ``n`` identical users with equal weights put ``lambda*``
    exactly at ``hi``, where the residual is zero only up to roundoff. The bracket is
    therefore padded by :data:`_BRACKET_PAD` in ``log lambda`` -- still a valid bracket,
    since widening cannot lose the root, and now with a sign margin that dominates
    floating-point noise.
    """
    n = len(vals)
    lo = max(float(v.v_prime(capacity)) for v in vals)
    hi = max(float(v.v_prime(capacity / n)) for v in vals)
    return lo * np.exp(-_BRACKET_PAD), hi * np.exp(_BRACKET_PAD)


def solve_central(vals: Sequence[Valuation], capacity: float) -> CentralSolution:
    """Solve (P) by the KKT route: one monotone root-find for ``lambda*``."""
    _check_instance(vals, capacity)
    log_c = np.log(capacity)

    if len(vals) == 1:
        x = np.array([float(capacity)])
        return CentralSolution(
            x=x, welfare=welfare(vals, x), lam=float(vals[0].v_prime(capacity)),
            capacity=float(capacity), method="kkt",
        )

    def residual(log_lam: float) -> float:
        """``log S(lambda) - log C``: strictly decreasing, zero exactly at ``lambda*``."""
        return float(logsumexp(log_allocation_at(vals, log_lam)) - log_c)

    lo, hi = lambda_bracket(vals, capacity)
    t_lo, t_hi = np.log(lo), np.log(hi)
    f_lo, f_hi = residual(t_lo), residual(t_hi)
    if f_lo < 0.0 or f_hi > 0.0:  # the bracket is a theorem; a violation is a bug
        raise RuntimeError(
            f"lambda bracket failed: residual({lo:.6g}) = {f_lo:.3e} should be >= 0 and "
            f"residual({hi:.6g}) = {f_hi:.3e} should be <= 0"
        )

    t_star = brentq(residual, t_lo, t_hi, xtol=_BRENT_XTOL, rtol=_BRENT_RTOL)
    x = np.exp(log_allocation_at(vals, t_star))
    return CentralSolution(
        x=x, welfare=welfare(vals, x), lam=float(np.exp(t_star)),
        capacity=float(capacity), method="kkt",
    )


# -- KKT residuals -------------------------------------------------------------


def kkt_residuals(vals: Sequence[Valuation], x: Sequence[float], lam: float,
                  capacity: float) -> dict[str, float]:
    """Residuals of the KKT system of (P) at ``(x, lambda)``, all relative.

    With the capacity constraint binding and every ``x_i > 0``, the system is just
    stationarity plus primal feasibility; complementary slackness holds by construction
    and dual feasibility is ``lambda > 0``.
    """
    x = np.asarray(x, dtype=float)
    if x.shape != (len(vals),):
        raise ValueError(f"expected {len(vals)} allocations, got shape {x.shape}")
    grad = np.array([float(v.v_prime(float(xi))) for v, xi in zip(vals, x)])
    return {
        "stationarity_rel": float(np.max(np.abs(grad - lam)) / lam),
        "capacity_rel": float(abs(x.sum() - capacity) / capacity),
        "min_x": float(x.min()),
        "lambda": float(lam),
    }


# -- the CVXPY cross-check -----------------------------------------------------


def _solve_central_cvxpy_once(vals: Sequence[Valuation], capacity: float, solver: str,
                              opts: dict) -> CentralSolution:
    """One CVXPY solve of (P) with one named solver. Raises if it does not return a point.

    ``v_i(x) = a_i r_i**(-beta_i) * x**beta_i`` is ``cp.power(x, beta_i)`` with
    ``beta_i in (0,1)``, which CVXPY knows to be concave, so the program is DCP without
    any reformulation on our part. ``approx=False`` keeps the fitted exponent exact --
    see :data:`CVXPY_SOLVER_OPTS` for why that and the tightened tolerances are needed.
    """
    import warnings

    import cvxpy as cp  # imported lazily: the KKT path must not depend on a solver

    _check_instance(vals, capacity)
    x = cp.Variable(len(vals), nonneg=True)
    terms = [
        v.a * v.r_ref ** (-v.beta) * cp.power(x[i], v.beta, approx=False)
        for i, v in enumerate(vals)
    ]
    prob = cp.Problem(cp.Maximize(cp.sum(cp.hstack(terms))), [cp.sum(x) <= capacity])
    with warnings.catch_warnings():
        # Asking for 1e-12 provokes "Solution may be inaccurate" on a minority of
        # instances. That is the expected cost of the tighter request and not a problem
        # here: the returned point is compared against the KKT solution explicitly in
        # :func:`cross_check`, and the status is carried through in ``method`` below.
        warnings.filterwarnings("ignore", message=".*Solution may be inaccurate.*")
        prob.solve(solver=solver, **opts)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"CVXPY returned status {prob.status!r}")

    x_hat = np.clip(np.asarray(x.value, dtype=float), 0.0, None)
    # The dual of the capacity constraint is the same lambda the KKT route solves for.
    lam = float(prob.constraints[0].dual_value)
    name = prob.solver_stats.solver_name if prob.solver_stats else solver
    return CentralSolution(
        x=x_hat, welfare=welfare(vals, x_hat), lam=lam, capacity=float(capacity),
        method=f"cvxpy:{name}:{prob.status}",
    )


def solve_central_cvxpy(vals: Sequence[Valuation], capacity: float,
                        solver: str | None = None,
                        solver_opts: dict | None = None) -> CentralSolution:
    """Re-solve (P) with CVXPY as an independent check of :func:`solve_central`.

    With ``solver=None`` the solvers of :data:`CVXPY_SOLVER_CHAIN` are tried in order and
    the first point returned is used; with ``solver`` named, only that one is tried. If
    nothing returns a point, :class:`CrossCheckUnavailable` is raised with every solver's
    complaint attached -- the corroboration is then unavailable for this instance, which
    is a fact to be recorded and not an error to be swallowed.
    """
    _check_instance(vals, capacity)
    chain = (
        CVXPY_SOLVER_CHAIN if solver is None
        else ((solver,
               dict(CVXPY_SOLVER_OPTS) if solver == CVXPY_SOLVER else
               next((o for n, o, _x, _w in CVXPY_SOLVER_CHAIN if n == solver), {}),
               0.0, 0.0),)
    )

    problems: list[str] = []
    for name, defaults, _xtol, _wtol in chain:
        opts = dict(defaults)
        if solver_opts:
            opts.update(solver_opts)
        try:
            return _solve_central_cvxpy_once(vals, capacity, name, opts)
        except Exception as exc:  # SolverError, or a status that is not a solution
            problems.append(f"{name}: {type(exc).__name__}: {exc}")
    raise CrossCheckUnavailable(
        "no conic solver returned a point for this instance (n="
        f"{len(vals)}, C={capacity:g}, a in [{min(v.a for v in vals):.3e}, "
        f"{max(v.a for v in vals):.3e}], beta in [{min(v.beta for v in vals):.4f}, "
        f"{max(v.beta for v in vals):.4f}]); the KKT solution is unaffected. "
        + " | ".join(problems)
    )


def cross_check(vals: Sequence[Valuation], capacity: float, solver: str | None = None,
                xtol: float | None = None, wtol: float | None = None,
                raise_on_fail: bool = True) -> dict[str, float | str | bool]:
    """Solve (P) both ways and compare. Raises on disagreement unless told not to.

    Three comparisons: the allocations in units of ``C``, the welfares relatively, and
    the one-sided check ``W(x_KKT) >= W(x_CVXPY)`` -- the KKT point claims to be optimal,
    so a solver point beating it by more than ``wtol`` would be decisive evidence of a
    bug in the derivation rather than solver noise.

    With ``xtol``/``wtol`` left unset, the tolerances are those of the solver that
    actually produced the point (:func:`solver_tolerances`), and the returned dict names
    both the solver and the pair used. That matters because the fallback solver is
    materially less accurate than the primary one, and holding its answer to the primary's
    tolerance would turn a successful corroboration into a false alarm -- while holding
    the primary's answer to the fallback's would waste four orders of magnitude of
    evidence. Raises :class:`CrossCheckUnavailable` if no solver returns a point.
    """
    kkt = solve_central(vals, capacity)
    cvx = solve_central_cvxpy(vals, capacity, solver=solver)
    default_xtol, default_wtol = solver_tolerances(cvx.method)
    xtol = default_xtol if xtol is None else xtol
    wtol = default_wtol if wtol is None else wtol

    x_abs = float(np.max(np.abs(cvx.x - kkt.x)) / capacity)
    x_rel = float(np.max(np.abs(cvx.x - kkt.x) / kkt.x))
    w_rel = float(abs(cvx.welfare - kkt.welfare) / abs(kkt.welfare))
    w_gap = float((kkt.welfare - cvx.welfare) / abs(kkt.welfare))  # >= -wtol if KKT optimal
    lam_rel = float(abs(cvx.lam - kkt.lam) / kkt.lam)
    agrees = x_abs <= xtol and w_rel <= wtol and w_gap >= -wtol
    out: dict[str, float | str | bool] = {
        "n": len(vals),
        "capacity": float(capacity),
        "x_abs_diff_over_c": x_abs,
        "x_rel_diff": x_rel,
        "welfare_rel_diff": w_rel,
        "welfare_gap_kkt_minus_cvxpy": w_gap,
        "lambda_rel_diff": lam_rel,
        "kkt_capacity_rel": abs(kkt.capacity_residual),
        "kkt_stationarity_rel": kkt_residuals(vals, kkt.x, kkt.lam, capacity)[
            "stationarity_rel"
        ],
        "solver": cvx.method,
        "xtol": float(xtol),
        "wtol": float(wtol),
        "agrees": agrees,
    }
    if raise_on_fail and not agrees:
        raise AssertionError(
            f"KKT and CVXPY disagree on (P): max_i |x_cvx - x_kkt| / C = {x_abs:.3e} "
            f"(tol {xtol:.0e}), relative welfare difference {w_rel:.3e} and signed gap "
            f"{w_gap:.3e} (tol {wtol:.0e}), n={len(vals)}, C={capacity:g}, "
            f"solver={cvx.method}"
        )
    return out


# -- CLI demo ------------------------------------------------------------------


def random_instance(rng: np.random.Generator, n: int) -> tuple[list[Valuation], float]:
    """A random admissible instance: betas in ``(0,1)``, Dirichlet weights, Scout-like ``r_i``.

    Deliberately harsher than anything Phase 5 will run: the weight concentration is low
    enough that the optimal shares span many orders of magnitude, which is what stresses
    the conditioning of both solvers.
    """
    betas = rng.uniform(0.05, 0.95, size=n)
    refs = rng.choice([4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 48.0], size=n)
    a = rng.dirichlet(np.full(n, 0.5))
    a = np.clip(a, 1e-6, None)
    vals = [Valuation(a=float(ai), beta=float(b), r_ref=float(r), label=f"u{i}")
            for i, (ai, b, r) in enumerate(zip(a, betas, refs))]
    return vals, float(rng.uniform(1.0, 500.0))


def _report(vals: Sequence[Valuation], sol: CentralSolution,
            check: dict[str, float | str | bool]) -> list[str]:
    res = kkt_residuals(vals, sol.x, sol.lam, sol.capacity)
    lines = [
        f"Centralized optimum (P) for n = {sol.n} users at C = {sol.capacity:g}",
        f"  lambda* = {sol.lam:.6e}   W(x_OPT) = {sol.welfare:.6f}",
        "",
        f"  {'user':<36} {'a_i':>9} {'beta_i':>8} {'r_i':>6} {'x_OPT_i':>12} "
        f"{'share':>7} {'v_i(x_i)':>10}",
    ]
    for v, xi in zip(vals, sol.x):
        lines.append(
            f"  {v.label:<36} {v.a:9.4f} {v.beta:8.4f} {v.r_ref:6.1f} {xi:12.6f} "
            f"{xi / sol.capacity:7.4f} {float(v.v(xi)):10.6f}"
        )
    lines += [
        "",
        "  KKT residuals (relative):",
        f"    stationarity  max_i |v_i'(x_i) - lambda*| / lambda*  = "
        f"{res['stationarity_rel']:.3e}",
        f"    capacity      |sum_i x_i - C| / C                    = "
        f"{res['capacity_rel']:.3e}",
        f"    min_i x_i = {res['min_x']:.6g} > 0 (interior, as v_i'(0+) = +inf implies)",
        "",
        f"  CVXPY cross-check ({check['solver']}):",
        f"    max_i |x_cvx - x_kkt| / C     = {check['x_abs_diff_over_c']:.3e} "
        f"(tol {CROSS_CHECK_XTOL:.0e})",
        f"    |W_cvx - W_kkt| / W_kkt       = {check['welfare_rel_diff']:.3e} "
        f"(tol {CROSS_CHECK_WTOL:.0e})",
        f"    (W_kkt - W_cvx) / W_kkt       = {check['welfare_gap_kkt_minus_cvxpy']:+.3e} "
        f"(>= 0 up to solver noise: the KKT point is optimal)",
        f"    |lam_cvx - lam_kkt| / lam_kkt = {check['lambda_rel_diff']:.3e}",
        f"    max_i |x_cvx - x_kkt| / x_kkt = {check['x_rel_diff']:.3e} "
        f"(diagnostic only -- see CROSS_CHECK_XTOL)",
    ]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 demo: solve (P) two ways.")
    ap.add_argument("--vm-type", default=None,
                    help="instance type for the demo users (default: Phase 2 default)")
    ap.add_argument("--capacity", type=float, default=None,
                    help="shared capacity C (default: n * median r_i)")
    ap.add_argument("--random-instances", type=int, default=200,
                    help="how many random instances to cross-check (default: 200)")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--solver", default=None, help="CVXPY solver name")
    ap.add_argument("--no-write", action="store_true", help="print report only")
    args = ap.parse_args()

    from src.scout_data import DEFAULT_VM_TYPE, fit_all
    from src.valuations import from_fits

    vm = args.vm_type or DEFAULT_VM_TYPE
    fits = [f for f in fit_all(vm_type=vm) if f.admissible]
    vals = from_fits(fits)  # equal weights a_i = 1/n
    capacity = args.capacity or float(len(vals) * np.median([v.r_ref for v in vals]))

    sol = solve_central(vals, capacity)
    check = cross_check(vals, capacity, solver=args.solver)
    lines = [f"Phase 3 -- centralized optimum, {vm} workloads, equal weights", ""]
    lines += _report(vals, sol, check)

    rng = np.random.default_rng(args.seed)
    keys = ["x_abs_diff_over_c", "x_rel_diff", "welfare_rel_diff", "lambda_rel_diff",
            "kkt_stationarity_rel", "kkt_capacity_rel"]
    worst = {k: 0.0 for k in keys}
    worst_gap = 0.0  # most negative (W_kkt - W_cvx)/W_kkt seen
    smallest_x = np.inf
    for _ in range(args.random_instances):
        n = int(rng.integers(2, 13))
        rvals, rcap = random_instance(rng, n)
        c = cross_check(rvals, rcap, solver=args.solver)
        smallest_x = min(smallest_x, float(solve_central(rvals, rcap).x.min() / rcap))
        for k in keys:
            worst[k] = max(worst[k], float(c[k]))
        worst_gap = min(worst_gap, float(c["welfare_gap_kkt_minus_cvxpy"]))
    lines += [
        "",
        f"Random-instance cross-check: {args.random_instances} instances, "
        f"n in [2, 12], C in [1, 500], seed {args.seed}",
        f"  worst max_i |x_cvx - x_kkt| / C       = "
        f"{worst['x_abs_diff_over_c']:.3e} (tol {CROSS_CHECK_XTOL:.0e})",
        f"  worst |W_cvx - W_kkt| / W_kkt         = {worst['welfare_rel_diff']:.3e} "
        f"(tol {CROSS_CHECK_WTOL:.0e})",
        f"  most negative (W_kkt - W_cvx) / W_kkt = {worst_gap:+.3e} "
        f"(tol -{CROSS_CHECK_WTOL:.0e}: CVXPY never beat the KKT point)",
        f"  worst |lam_cvx - lam_kkt| / lam_kkt   = {worst['lambda_rel_diff']:.3e}",
        f"  worst KKT stationarity residual       = "
        f"{worst['kkt_stationarity_rel']:.3e}",
        f"  worst KKT capacity residual           = {worst['kkt_capacity_rel']:.3e}",
        f"  worst max_i |x_cvx - x_kkt| / x_kkt   = {worst['x_rel_diff']:.3e} "
        f"(diagnostic only)",
        f"    -- driven by the smallest coordinate in the sweep, x_i / C = "
        f"{smallest_x:.2e}: a share that small is invisible to W and to the",
        "       efficiency loss, and no conic solver resolves it to small relative "
        "error. Hence the |.|/C metric above.",
        "  all instances agreed within tolerance (cross_check raises otherwise)",
    ]

    text = "\n".join(lines)
    print(text)
    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / "central_check.txt"
        path.write_text(text + "\n")
        print(f"\nWrote results/{path.name}")


if __name__ == "__main__":
    main()
