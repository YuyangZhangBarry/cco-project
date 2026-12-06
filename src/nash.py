"""Phase 4: the proportional-bidding Nash equilibrium -- characterization and solvers.

The game, as the proposal specifies it. Each user ``i`` picks a bid ``b_i >= 0``; with
``B = sum_j b_j`` the provider splits the capacity in proportion to bids,

    x_i(b) = C b_i / B     when B > 0,      x(0) = 0,

and user ``i`` earns ``u_i(b) = v_i(x_i(b)) - b_i``. Bids are transfers to the provider,
so the *same* welfare ``W(x) = sum_i v_i(x_i)`` scores this allocation and the centralized
one of Phase 3, and the efficiency loss is ``L = 1 - W(x_NE) / W(x_OPT)``.

Everything below assumes the Phase 2 valuation family ``v_i(x) = a_i (x/r_i)**beta_i``
with ``0 < beta_i < 1``, and ``n >= 2`` (see :func:`_check_instance` for why ``n = 1`` has
no equilibrium at all).

Step 15 -- the best response is governed by one scalar price
------------------------------------------------------------

Fix the rivals' total ``B_-i = B - b_i > 0``. Then ``x_i(b_i) = C b_i / (b_i + B_-i)`` is
strictly increasing and strictly concave in ``b_i``, so ``u_i = v_i(x_i(b_i)) - b_i`` is a
strictly concave function of ``b_i`` (increasing concave composed with concave, minus a
linear term) and the first-order condition is *sufficient*. Since ``u_i(0) = 0`` with
``u_i'(0+) = v_i'(0+) C / B_-i = +inf``, the best response is interior and unique.
Differentiating,

    dx_i/db_i = C B_-i / B**2 = (C/B) (1 - x_i/C),

so the FOC ``v_i'(x_i) dx_i/db_i = 1`` reads, with the per-unit price ``p = B/C``,

    g_i(x_i) = p,        g_i(x) := v_i'(x) (1 - x/C).                            (NE)

Two readings of the same equation, both used below:

* **as an equilibrium condition**, with ``p`` the price every user faces: ``x_i = x_i(p)``
  solves ``g_i(x_i) = p`` (:func:`demand`);
* **as a best response** to a given ``B_-i``, substituting ``p = B/C = B_-i / (C - x_i)``
  into (NE): ``G_i(x_i) = B_-i / C`` with ``G_i(x) := v_i'(x) (1 - x/C)**2``
  (:func:`best_response`).

Both are the same one-parameter family ``v_i'(x) (1 - x/C)**k = m``, solved once in
:func:`tilted_demand` for ``k = 1`` and ``k = 2``.

Step 16 -- exactly one equilibrium, for every ``n >= 2``, ``C > 0``, ``a > 0``
-----------------------------------------------------------------------------

1. *No user bids zero.* If ``b_i = 0`` while ``B_-i > 0`` then ``x_i = 0`` and
   ``u_i = 0``; bidding ``eps > 0`` instead gives ``x_i >= C eps / (eps + B_-i)`` and a
   payoff of order ``eps**beta_i - eps > 0`` for small ``eps``, because ``beta_i < 1``.
   The all-zero profile is not an equilibrium either: from ``b = 0`` a user who bids
   ``eps`` takes the whole capacity and earns ``v_i(C) - eps > 0``. So every equilibrium
   has ``b_i > 0`` for all ``i``, hence ``B_-i > 0`` (this needs ``n >= 2``) and every
   user's FOC (NE) holds.

2. *Each user's share is a strictly decreasing function of the price.* For
   ``0 < beta_i < 1``, ``v_i'`` is positive and strictly decreasing on ``(0, C)`` and so
   is ``(1 - x/C)``; a product of two positive strictly decreasing functions is strictly
   decreasing. With ``g_i(0+) = +inf`` (as ``v_i'(0+) = +inf``) and ``g_i(C-) = 0``,
   ``g_i`` is a strictly decreasing bijection from ``(0, C)`` onto ``(0, inf)``. Hence
   ``x_i(p) = g_i^{-1}(p)`` exists, is unique, and is strictly decreasing in ``p``.

3. *Exactly one market-clearing price.* ``S(p) = sum_i x_i(p)`` is continuous and
   strictly decreasing with ``S(0+) = n C > C`` and ``S(+inf) = 0``, so ``S(p) = C`` has
   exactly one root ``p* > 0``.

4. *Clearing is equivalent to equilibrium.* Given ``p*``, set ``b_i = p* x_i(p*)``. Then
   ``B = sum_i b_i = p* C``, so ``B/C = p*`` -- the price is self-consistent -- and
   ``C b_i / B = x_i(p*)``, so the induced shares are the assumed ones and every FOC
   holds. Conversely any equilibrium induces ``p = B/C`` satisfying ``S(p) = C`` by step
   1 and feasibility, and ``p = p*`` by step 3. The map ``p* -> b`` is injective, so the
   equilibrium is unique. (``x_NE`` exhausts the capacity exactly, so the comparison with
   ``x_OPT`` is between two points of the same feasible set.)

Step 17 -- the solver, and step 18 -- two independent checks
------------------------------------------------------------

:func:`solve_nash` is a nested one-dimensional root-find, both levels bracketed by a
theorem rather than by a search:

* inner (:func:`tilted_demand`): Brent for ``g_i(x) = p``, bracket from
  :func:`tilted_bracket`;
* outer (:func:`solve_nash`): Brent on ``log p`` for ``log S(p) = log C``, bracket
  ``[min_i g_i(C/n), max_i g_i(C/n)]`` from :func:`log_price_bracket`.

**The share coordinate.** Shares are carried as the logit ``u_i = log(x_i / (C - x_i))``
rather than as ``x_i``, and the price as ``log p``. Equilibrium shares straddle both ends
of ``(0, C)``: a user with a tiny weight takes a share far below the smallest normal
double (Phase 3 saw ``1e-49 C`` at the optimum, and Phase 5 sweeps the simplex), while the
user it is competing with then holds a share within one ``ulp`` of ``C``. In the logit both
are ordinary numbers -- ``log(x/C) = -log(1 + e**-u)`` and ``log(1 - x/C) = -log(1 + e**u)``
are each computed without cancellation -- and the residual of the inner solve has slope at
most ``-min(1 - beta_i, tilt)`` in ``u`` everywhere, so it is uniformly well conditioned.
It is also the coordinate the game itself is written in: ``b_i / B_-i = x_i / (C - x_i) =
e**u_i``, so a best response in shares converts to a bid by adding ``u_i`` to ``log B_-i``.

Two independent solvers corroborate the result (step 18): round-robin best-response
iteration (:func:`solve_nash_best_response`) and multi-start ``fsolve`` on the ``n``
simultaneous FOCs (:func:`solve_nash_fsolve`). :func:`cross_check_nash` runs all three
from several starting points and asserts they land on the same profile -- the numerical
counterpart of the uniqueness proof above.

Usage:
    python -m src.nash                  # demo on the r4.large fits + random instances
    python -m src.nash --capacity 40
    python -m src.nash --no-write
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import brentq, fsolve
from scipy.special import logsumexp

from src.valuations import Valuation, efficiency_loss, welfare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: Brent tolerances, applied on the share logit ``u`` (inner) and on ``log p`` (outer).
#: Both residuals are smooth and strictly monotone with slopes bounded away from zero, so
#: an absolute tolerance in these coordinates is a *relative* tolerance on the share and
#: the price -- ~1e-15 either way.
_BRENT_XTOL = 1e-15
_BRENT_RTOL = 8.881784197001252e-16  # 4 * eps, the smallest value brentq accepts

#: Both brackets below are tight: their endpoints are *attained* on symmetric instances
#: (identical users with equal weights put ``p*`` at both ends of the price bracket at
#: once, and ``u_i`` at both ends of the inner bracket when ``n = 2``), where the residual
#: is then zero only up to roundoff. Widening a valid bracket cannot lose the root, so both
#: are padded by this much, which buys a sign margin that dominates floating point: across
#: the padding the inner residual moves by at least ``min(1 - beta_i, tilt) *
#: _BRACKET_PAD`` and the outer one by at least ``_BRACKET_PAD * (n-1)/n``, both ~1e-9
#: against a roundoff floor of ~1e-16. Brent then narrows the interval back down to
#: machine precision.
_BRACKET_PAD = 1e-9

#: Settings for the corroborating best-response solver of step 18.
#:
#: The damping deserves a word, because it reflects a property of the game rather than a
#: numerical convenience. *Undamped* round-robin best-response iteration does not always
#: converge here: on asymmetric two-user instances with both exponents near 1 it settles
#: into a growing 2-cycle and diverges, even though the equilibrium exists and is unique
#: (``python -m src.nash`` reports how often over its random sweep). Uniqueness of an
#: equilibrium says nothing about the stability of the dynamics that chase it. Damping the
#: update geometrically -- ``log b_i <- (1 - gamma) log b_i + gamma log BR_i`` -- fixes
#: that without changing what is being computed: ``log`` is injective, so the fixed points
#: of the damped map are *exactly* the fixed points of the best-response map, for every
#: ``gamma > 0``.
#:
#: ``gamma = 1/2`` handles every instance seen so far, the divergent ones included; the
#: backoff below is a safety net, and it is a *plateau* detector rather than a per-round
#: one. A sweep that takes a larger step than its predecessor is normal in the transient
#: phase, and halving ``gamma`` every time that happens wrecks the convergence rate for no
#: reason (measured: an instance that converges in 46 sweeps at a fixed ``gamma = 1/2`` was
#: still crawling after 5000 when ``gamma`` was cut on every uptick). So ``gamma`` is
#: halved only after :data:`_BR_PATIENCE` consecutive sweeps fail to improve on the
#: smallest step seen so far -- which is what genuine instability looks like -- and never
#: once the step is below :data:`_BR_BACKOFF_FLOOR`, where it is already converging and the
#: non-monotonicity is roundoff.
_BR_DAMPING = 0.5           # gamma in the log-space update above; 1.0 = plain iteration
_BR_DAMPING_MIN = 1e-3      # floor for the adaptive backoff
_BR_BACKOFF_FLOOR = 1e-9    # steps below this are converging; do not re-damp on noise
_BR_PATIENCE = 25           # sweeps without progress before gamma is halved
_BR_MAX_ROUNDS = 5000       # round-robin sweeps
_BR_TOL = 1e-13             # on max_i |log b_i - log b_i_prev|, i.e. a relative step

#: Settings for the corroborating ``fsolve`` solver of step 18.
_FSOLVE_XTOL = 1e-14         # on log b; fsolve's default 1.5e-8 is far looser than needed
_FSOLVE_RESIDUAL_TOL = 1e-9  # max_i |FOC_i| accepted regardless of fsolve's own verdict

#: Tolerances for :func:`cross_check_nash`, calibrated from the worst case over the
#: 200-instance sweep that ``python -m src.nash`` runs (seed 20261204; ``n`` in [2, 12],
#: ``C`` in [1, 500], Dirichlet(0.5) weights, 5 random starts per solver per instance):
#: the two alternative solvers landed within ``4.2e-14 C`` of the nested root-find on the
#: allocation and ``1.4e-13`` relatively on the price, over instances whose smallest
#: equilibrium share was ``7.2e-57 C``. The tolerances below leave a factor of ~240 of
#: margin on the allocation and ~700 on the price -- loose enough not to be a tripwire for
#: a harder instance, and still four to five orders of magnitude tighter than anything
#: that could affect ``W`` or ``L``.
#:
#: As in Phase 3, the allocation is compared **in units of ``C``** rather than
#: coordinate-by-coordinate relatively: equilibrium shares span many orders of magnitude
#: under unequal weights, and a coordinate at ``1e-30 C`` is invisible to ``W`` and to
#: ``L``. The relative spread is still reported as a diagnostic.
CROSS_CHECK_XTOL = 1e-11  # on max_i |x_alt - x_ne| / C
CROSS_CHECK_PTOL = 1e-10  # relative, on p*


@dataclass(frozen=True)
class NashSolution:
    """The equilibrium: shares, bids, and the per-unit price ``p* = B/C`` they imply."""

    x: np.ndarray
    b: np.ndarray
    price: float
    welfare: float
    capacity: float
    method: str

    @property
    def n(self) -> int:
        return int(self.x.size)

    @property
    def total_bid(self) -> float:
        """``B = sum_i b_i``, which equals ``p* C`` at equilibrium."""
        return float(self.b.sum())

    @property
    def capacity_residual(self) -> float:
        """``(sum_i x_i - C) / C``. Should be ~1e-15: the proportional rule hands out all
        of ``C`` whenever some bid is positive, and every equilibrium bid is positive."""
        return float(self.x.sum() - self.capacity) / self.capacity


# -- the share logit, and its two log-projections ------------------------------
#
# u = log(x / (C - x)), so x/C = sigmoid(u). Both projections below are evaluated through
# log1p(exp(.)) rather than by subtracting from one, so neither loses precision at its own
# end of the interval; `np.logaddexp(0, z)` is log(1 + e**z) computed stably.


def log_share(u: float) -> float:
    """``log(x/C)`` from the logit ``u``; accurate as ``x -> 0+``."""
    return float(-np.logaddexp(0.0, -float(u)))


def log_gap(u: float) -> float:
    """``log(1 - x/C)`` from the logit ``u``; accurate as ``x -> C-``."""
    return float(-np.logaddexp(0.0, float(u)))


def logit_from_log_share(log_s: float) -> float:
    """``u`` from ``log(x/C)``, for ``x < C``: ``u = log(x/C) - log(1 - x/C)``."""
    log_s = float(log_s)
    if log_s >= 0.0:
        raise ValueError(f"need log(x/C) < 0, got {log_s!r}")
    return log_s - float(np.log(-np.expm1(log_s)))


def logit_from_log_gap(log_g: float) -> float:
    """``u`` from ``log(1 - x/C)``, for ``x > 0``: the mirror of the above."""
    log_g = float(log_g)
    if log_g >= 0.0:
        raise ValueError(f"need log(1 - x/C) < 0, got {log_g!r}")
    return float(np.log(-np.expm1(log_g))) - log_g


def logit_of_share(x: float, capacity: float) -> float:
    """``u`` from a share ``x`` in ``(0, C)``."""
    if not (0.0 < x < capacity):
        raise ValueError(f"need 0 < x < C, got x={x!r}, C={capacity!r}")
    return float(np.log(x) - np.log(capacity - x))


def _check_instance(vals: Sequence[Valuation], capacity: float) -> None:
    if len(vals) < 2:
        raise ValueError(
            f"the bidding game needs n >= 2 users, got {len(vals)}. With n = 1 the share "
            "is C for every b_1 > 0, so the payoff v_1(C) - b_1 has no maximizer on "
            "b_1 > 0 and no equilibrium exists; equivalently S(p) < C for every p > 0."
        )
    if not (capacity > 0.0 and np.isfinite(capacity)):
        raise ValueError(f"need C > 0, got {capacity!r}")


# -- the one-parameter inner solve: v_i'(x) (1 - x/C)**tilt = m ----------------


def log_tilted(val: Valuation, u: float, capacity: float, tilt: float = 1.0) -> float:
    """``log[ v_i'(x) (1 - x/C)**tilt ]`` at the share whose logit is ``u``.

    Strictly decreasing in ``u``, with derivative
    ``(beta_i - 1) sigmoid(-u) - tilt sigmoid(u)``, which lies in
    ``[-max(1 - beta_i, tilt), -min(1 - beta_i, tilt)]``: bounded away from zero at both
    ends of ``(0, C)``, which is what makes the root-find well conditioned everywhere.
    """
    log_c = float(np.log(capacity))
    return float(val.log_v_prime(log_c + log_share(u)) + float(tilt) * log_gap(u))


def g(val: Valuation, x: float, capacity: float) -> float:
    """``g_i(x) = v_i'(x) (1 - x/C)``: the price at which share ``x`` is user ``i``'s
    equilibrium demand. Strictly decreasing from ``+inf`` at ``0+`` to ``0`` at ``C-``."""
    return float(np.exp(log_tilted(val, logit_of_share(x, capacity), capacity, tilt=1.0)))


def tilted_bracket(val: Valuation, log_m: float, capacity: float,
                   tilt: float = 1.0) -> tuple[float, float]:
    """A bracket in the logit ``u`` for the root of ``v_i'(x) (1 - x/C)**tilt = m``.

    Exact, derived rather than searched for, using only that ``v_i'`` is decreasing:

    *Lower end* ``x_lo = min(v_i'^{-1}(2**tilt m), C/2)``. There ``v_i'(x_lo) >=
    2**tilt m`` and ``(1 - x_lo/C)**tilt >= 2**-tilt``, so the product is ``>= m``, and the
    root -- where it equals ``m`` -- is at or above ``x_lo``.

    *Upper end.* Put ``M = v_i'(x_lo) >= 2**tilt m``. The root ``x`` is ``>= x_lo``, so
    ``v_i'(x) <= M`` and ``m = v_i'(x)(1 - x/C)**tilt <= M (1 - x/C)**tilt``, i.e.
    ``1 - x/C >= (m/M)**(1/tilt)``. That bound on the *gap* is at most ``1/2`` (because
    ``m/M <= 2**-tilt``), so it keeps ``x`` strictly below ``C`` while leaving it above
    ``x_lo``. It is intersected with the cruder ``x <= v_i'^{-1}(m)``, which holds because
    ``(1 - x/C)**tilt < 1`` -- and which is vacuous when ``v_i'^{-1}(m) >= C``.

    Each end is converted to a logit through whichever projection is well conditioned
    there -- ``x_lo`` through its share, the upper end through its gap -- and then padded
    outward by :data:`_BRACKET_PAD`. Padding is unconditionally safe in this coordinate:
    every real ``u`` is a share strictly inside ``(0, C)``.
    """
    log_c = float(np.log(capacity))
    log_m = float(log_m)
    tilt = float(tilt)

    log_s_lo = min(float(val.log_v_prime_inverse(log_m + tilt * np.log(2.0))) - log_c,
                   -np.log(2.0))
    lo = logit_from_log_share(log_s_lo)

    log_cap_m = float(val.log_v_prime(log_c + log_s_lo))          # log M, M = v_i'(x_lo)
    hi = logit_from_log_gap((log_m - log_cap_m) / tilt)           # the gap bound
    log_s_hi = float(val.log_v_prime_inverse(log_m)) - log_c      # the v_i'^{-1}(m) bound
    if log_s_hi < 0.0:                                            # else it is vacuous
        hi = min(hi, logit_from_log_share(log_s_hi))

    return lo - _BRACKET_PAD, hi + _BRACKET_PAD


def logit_tilted_demand(val: Valuation, log_m: float, capacity: float,
                        tilt: float = 1.0) -> float:
    """The logit of the unique ``x`` in ``(0, C)`` with ``v_i'(x) (1 - x/C)**tilt = m``."""
    log_m = float(log_m)
    if not np.isfinite(log_m):
        raise ValueError(f"need a finite log m, got {log_m!r}")

    def residual(u: float) -> float:
        return log_tilted(val, u, capacity, tilt) - log_m

    lo, hi = tilted_bracket(val, log_m, capacity, tilt)
    f_lo, f_hi = residual(lo), residual(hi)
    if f_lo < 0.0 or f_hi > 0.0:  # the bracket is a theorem; a violation is a bug
        raise RuntimeError(
            f"inner bracket failed for {val.label or 'user'} (tilt={tilt:g}, "
            f"log m={log_m:.6g}, C={capacity:g}): residual(u={lo:.6g}) = {f_lo:.3e} should "
            f"be >= 0 and residual(u={hi:.6g}) = {f_hi:.3e} should be <= 0"
        )
    return float(brentq(residual, lo, hi, xtol=_BRENT_XTOL, rtol=_BRENT_RTOL))


def tilted_demand(val: Valuation, m: float, capacity: float, tilt: float = 1.0) -> float:
    """The ``x`` itself, for callers that do not need the logit."""
    if not (m > 0.0 and np.isfinite(m)):
        raise ValueError(f"need m > 0, got {m!r}")
    u = logit_tilted_demand(val, float(np.log(m)), capacity, tilt)
    return float(capacity * np.exp(log_share(u)))


def logit_demand(val: Valuation, log_p: float, capacity: float) -> float:
    """The logit of ``x_i(p)``, user ``i``'s equilibrium demand at price ``p``."""
    return logit_tilted_demand(val, log_p, capacity, tilt=1.0)


def demand(val: Valuation, p: float, capacity: float) -> float:
    """``x_i(p)``, the unique ``x`` in ``(0, C)`` with ``g_i(x) = p``."""
    return tilted_demand(val, p, capacity, tilt=1.0)


# -- best responses and payoffs ------------------------------------------------


def payoff(val: Valuation, b_i: float, b_others: float, capacity: float) -> float:
    """``u_i = v_i(C b_i / (b_i + B_-i)) - b_i``, with ``u_i = 0`` at ``b_i = 0``."""
    if b_i < 0.0 or b_others < 0.0:
        raise ValueError(f"bids must be non-negative, got {b_i!r}, {b_others!r}")
    if b_i == 0.0:
        return 0.0                      # x_i = 0 and v_i(0) = 0 (or b = 0 throughout)
    x = capacity * b_i / (b_i + b_others)
    return float(val.v(x)) - b_i


def best_response(val: Valuation, b_others: float, capacity: float) -> tuple[float, float]:
    """User ``i``'s unique best response to rivals' total ``B_-i > 0``, as ``(x_i, b_i)``.

    Substituting ``p = B/C`` and ``B = B_-i C / (C - x_i)`` into the FOC (NE) gives
    ``G_i(x_i) = v_i'(x_i) (1 - x_i/C)**2 = B_-i / C``, the ``tilt = 2`` member of the
    family solved by :func:`logit_tilted_demand`. The bid that buys that share is
    ``b_i = B_-i x_i / (C - x_i) = B_-i e**u_i`` -- one addition in the logit coordinate.
    """
    if not (b_others > 0.0 and np.isfinite(b_others)):
        raise ValueError(f"need B_-i > 0 for a best response to exist, got {b_others!r}")
    log_b_o = float(np.log(b_others))
    u = logit_tilted_demand(val, log_b_o - float(np.log(capacity)), capacity, tilt=2.0)
    return float(capacity * np.exp(log_share(u))), float(np.exp(log_b_o + u))


def max_deviation_gain(vals: Sequence[Valuation], b: Sequence[float], capacity: float,
                       n_grid: int = 241, span: float = 1e4) -> dict[str, float]:
    """How much any single user could gain by changing only its own bid.

    Two checks per user, since the FOC is only as good as the concavity argument behind
    it: the exact best response from :func:`best_response`, and a log-spaced grid of
    ``b_i`` over ``span`` decades either side of the incumbent bid. At an equilibrium both
    gains are zero up to roundoff. Reused by the Phase 5 per-instance verification.
    """
    b = np.asarray(b, dtype=float)
    if b.shape != (len(vals),):
        raise ValueError(f"expected {len(vals)} bids, got shape {b.shape}")
    total = float(b.sum())
    worst_br = 0.0
    worst_grid = 0.0
    scale = 0.0
    for i, val in enumerate(vals):
        others = total - float(b[i])
        here = payoff(val, float(b[i]), others, capacity)
        scale = max(scale, abs(here))
        _, b_br = best_response(val, others, capacity)
        worst_br = max(worst_br, payoff(val, b_br, others, capacity) - here)
        grid = np.geomspace(float(b[i]) / span, float(b[i]) * span, n_grid)
        best = max(payoff(val, float(bi), others, capacity) for bi in grid)
        worst_grid = max(worst_grid, best - here)
    return {
        "max_gain_best_response": worst_br,
        "max_gain_grid": worst_grid,
        "max_gain_rel": max(worst_br, worst_grid) / scale if scale > 0.0 else 0.0,
        "payoff_scale": scale,
    }


# -- the equilibrium solver (step 17) ------------------------------------------


def log_price_bracket(vals: Sequence[Valuation], capacity: float) -> tuple[float, float]:
    """A bracket in ``log p`` containing ``log p*``, again exact rather than searched.

    At the equilibrium the shares sum to ``C``, so some user has ``x_i >= C/n`` and some
    user has ``x_j <= C/n``. Since each ``g_i`` is strictly decreasing,

        p* = g_i(x_i) <= g_i(C/n) <= max_k g_k(C/n),
        p* = g_j(x_j) >= g_j(C/n) >= min_k g_k(C/n),

    so ``[min_k g_k(C/n), max_k g_k(C/n)]`` brackets ``p*``. Equivalently, at the lower
    end every ``x_k(p) >= C/n`` so ``S(p) >= C``, and at the upper end every
    ``x_k(p) <= C/n`` so ``S(p) <= C``. Identical users collapse the interval to a point
    (``p* = g(C/n)``, ``x_i = C/n``), hence the padding.

    The equal split ``x = C/n`` has logit ``-log(n - 1)``, which is where the ``n >= 2``
    requirement surfaces once more: at ``n = 1`` it is the unattainable ``u = +inf``.
    """
    u_equal = -float(np.log(len(vals) - 1))
    prices = [log_tilted(val, u_equal, capacity, tilt=1.0) for val in vals]
    return min(prices) - _BRACKET_PAD, max(prices) + _BRACKET_PAD


def solve_nash(vals: Sequence[Valuation], capacity: float) -> NashSolution:
    """Solve for the unique equilibrium: outer root-find on the price, inner on the shares."""
    _check_instance(vals, capacity)

    def residual(log_p: float) -> float:
        """``log(S(p)/C)``: strictly decreasing, zero exactly at ``p*``."""
        return float(logsumexp([log_share(logit_demand(v, log_p, capacity)) for v in vals]))

    t_lo, t_hi = log_price_bracket(vals, capacity)
    f_lo, f_hi = residual(t_lo), residual(t_hi)
    if f_lo < 0.0 or f_hi > 0.0:  # the bracket is a theorem; a violation is a bug
        raise RuntimeError(
            f"price bracket failed: residual(p={np.exp(t_lo):.6g}) = {f_lo:.3e} should be "
            f">= 0 and residual(p={np.exp(t_hi):.6g}) = {f_hi:.3e} should be <= 0 "
            f"(n={len(vals)}, C={capacity:g})"
        )

    t_star = brentq(residual, t_lo, t_hi, xtol=_BRENT_XTOL, rtol=_BRENT_RTOL)
    price = float(np.exp(t_star))
    x = capacity * np.exp([log_share(logit_demand(v, t_star, capacity)) for v in vals])
    return NashSolution(x=x, b=price * x, price=price, welfare=welfare(vals, x),
                        capacity=float(capacity), method="nested-root")


def nash_residuals(vals: Sequence[Valuation], x: Sequence[float], b: Sequence[float],
                   capacity: float) -> dict[str, float]:
    """Residuals of the equilibrium conditions at ``(x, b)``, recomputed from scratch.

    Deliberately independent of how the point was produced: ``B = sum_j b_j`` and the
    shares implied by the proportional rule are formed again from ``b`` alone, and the FOC
    is re-evaluated rather than taken on trust.

    ``foc_rel`` is the relative FOC error ``|v_i'(x_i)(C/B)(1 - x_i/C) - 1|`` computed in
    logs from the bids, using ``1 - x_i/C = B_-i / B`` -- exact, and the only form that
    survives a user holding a share within an ``ulp`` of ``C``. ``foc_rel_direct``
    evaluates the same expression in the original variables as a plain-arithmetic
    cross-check; it is the honest statement of the condition, but it degrades to a
    meaningless ``1.0`` for exactly that user, so the log form is the one that is asserted
    on.
    """
    x = np.asarray(x, dtype=float)
    b = np.asarray(b, dtype=float)
    if x.shape != (len(vals),) or b.shape != (len(vals),):
        raise ValueError(f"expected {len(vals)} shares and bids, got {x.shape}, {b.shape}")
    if np.any(b <= 0.0):
        raise ValueError(f"every equilibrium bid must be positive, got min b_i = {b.min()}")

    log_c = float(np.log(capacity))
    log_b = np.log(b)
    log_total = float(logsumexp(log_b))
    foc_log = np.array([
        val.log_v_prime(log_c + log_b[i] - log_total)          # log v_i'(x_i)
        + log_c - log_total                                    # log (C/B)
        + float(logsumexp(np.delete(log_b, i))) - log_total     # log (B_-i / B)
        for i, val in enumerate(vals)
    ])
    direct = np.array([
        float(val.v_prime(float(xi))) * (capacity / b.sum())
        * (1.0 - float(xi) / capacity) - 1.0
        for val, xi in zip(vals, x)
    ])
    return {
        "foc_rel": float(np.max(np.abs(np.expm1(foc_log)))),
        "foc_rel_direct": float(np.max(np.abs(direct))),
        "capacity_rel": float(abs(x.sum() - capacity) / capacity),
        "share_rule_rel": float(np.max(np.abs(capacity * b / b.sum() - x)) / capacity),
        "price": float(b.sum()) / capacity,
        "min_x": float(x.min()),
        "min_b": float(b.min()),
    }


# -- step 18: two independent solvers, and the cross-check ---------------------


def solve_nash_best_response(vals: Sequence[Valuation], capacity: float,
                             b0: Sequence[float] | None = None,
                             damping: float = _BR_DAMPING,
                             max_rounds: int = _BR_MAX_ROUNDS,
                             tol: float = _BR_TOL,
                             adaptive: bool = True) -> NashSolution:
    """Round-robin best-response iteration -- a solver that uses no equilibrium algebra.

    Each sweep replaces every ``b_i`` in turn by :func:`best_response` to the current
    rivals' total (Gauss-Seidel; simultaneous updates oscillate more, not less), damped
    geometrically as explained at :data:`_BR_DAMPING`. A fixed point of this map is by
    definition a profile at which no user wants to move its own bid, so agreement with
    :func:`solve_nash` tests the characterization (NE) itself and not just the root-find.

    ``damping=1.0`` with ``adaptive=False`` gives the raw dynamics, which is what the
    Phase 4 report uses to *measure* how often they fail to converge rather than repair it.

    The default start is deliberately naive and instance-derived -- each user bids as if it
    were going to receive the equal split ``C/n`` at its own implied price -- but any
    strictly positive start converges to the same profile, which is what
    :func:`cross_check_nash` exercises.
    """
    _check_instance(vals, capacity)
    n = len(vals)
    if not (0.0 < damping <= 1.0):
        raise ValueError(f"need 0 < damping <= 1, got {damping!r}")
    if b0 is None:
        log_b = np.array(default_start(vals, capacity))
    else:
        b_arr = np.asarray(b0, dtype=float)
        if b_arr.shape != (n,) or np.any(b_arr <= 0.0) or not np.all(np.isfinite(b_arr)):
            raise ValueError(f"need {n} finite strictly positive starting bids, got {b0!r}")
        log_b = np.log(b_arr)

    gamma = float(damping)
    step = np.inf
    best_step = np.inf
    stalled = 0
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        prev = log_b.copy()
        for i, val in enumerate(vals):
            # sum_{j != i} b_j, formed in logs so that wide bid spreads do not round away
            others = float(np.exp(logsumexp(np.delete(log_b, i))))
            _, b_br = best_response(val, others, capacity)
            log_b[i] = (1.0 - gamma) * log_b[i] + gamma * np.log(b_br)
        step = float(np.max(np.abs(log_b - prev)))
        if step <= tol:
            break
        if step < best_step:
            best_step, stalled = step, 0
        else:
            stalled += 1
        if adaptive and stalled >= _BR_PATIENCE and step > _BR_BACKOFF_FLOOR:
            gamma = max(gamma * 0.5, _BR_DAMPING_MIN)  # genuine instability: damp harder
            best_step, stalled = np.inf, 0
    else:
        raise RuntimeError(
            f"best-response iteration did not converge in {max_rounds} rounds "
            f"(n={n}, C={capacity:g}, damping={gamma:g}, adaptive={adaptive}); last step "
            f"in log b was {step:.3e} against a tolerance of {tol:.0e}"
        )

    b = np.exp(log_b)
    total = float(b.sum())
    x = capacity * b / total
    return NashSolution(x=x, b=b, price=total / capacity, welfare=welfare(vals, x),
                        capacity=float(capacity), method=f"best-response:{rounds}")


def _foc_system(vals: Sequence[Valuation], capacity: float, t: np.ndarray) -> np.ndarray:
    """The ``n`` simultaneous FOCs in ``t_i = log b_i``, each residual taken in logs.

    ``FOC_i = log v_i'(x_i) + log(C/B) + log(B_-i/B)``, which vanishes exactly when
    ``v_i'(x_i)(C/B)(1 - x_i/C) = 1``. Writing ``1 - x_i/C`` as ``B_-i/B`` and taking both
    through ``logsumexp`` keeps every term finite at every iterate, not only at the
    solution: a user whose bid dominates the others by more than ~37 natural logs has
    ``x_i/C`` rounding to exactly 1, and the ``1 - x_i/C`` form would return ``-inf``.
    """
    log_c = float(np.log(capacity))
    log_total = float(logsumexp(t))
    out = np.empty(len(vals))
    for i, val in enumerate(vals):
        log_others = float(logsumexp(np.delete(t, i)))
        out[i] = (val.log_v_prime(log_c + t[i] - log_total)
                  + log_c - log_total
                  + log_others - log_total)
    return out


def solve_nash_fsolve(vals: Sequence[Valuation], capacity: float,
                      b0: Sequence[float] | None = None,
                      residual_tol: float = _FSOLVE_RESIDUAL_TOL) -> NashSolution:
    """Solve the ``n`` FOCs simultaneously with ``scipy.optimize.fsolve`` on ``log b``.

    A third, structurally different route: no monotonicity, no bracketing, no nesting --
    just Powell's hybrid method on the full system. ``fsolve``'s own convergence flag is
    advisory here; what is enforced is that the returned point satisfies every FOC to
    ``residual_tol``.
    """
    _check_instance(vals, capacity)
    n = len(vals)
    if b0 is None:
        t0 = np.array(default_start(vals, capacity))
    else:
        b_arr = np.asarray(b0, dtype=float)
        if b_arr.shape != (n,) or np.any(b_arr <= 0.0) or not np.all(np.isfinite(b_arr)):
            raise ValueError(f"need {n} finite strictly positive starting bids, got {b0!r}")
        t0 = np.log(b_arr)

    t, info, ier, msg = fsolve(lambda t: _foc_system(vals, capacity, t), t0,
                               full_output=True, xtol=_FSOLVE_XTOL)
    worst = float(np.max(np.abs(_foc_system(vals, capacity, t))))
    if worst > residual_tol:
        raise RuntimeError(
            f"fsolve did not solve the FOC system: worst |FOC_i| = {worst:.3e} > "
            f"{residual_tol:.0e} (ier={ier}, {msg.strip()}, n={n}, C={capacity:g})"
        )
    b = np.exp(t)
    total = float(b.sum())
    x = capacity * b / total
    return NashSolution(x=x, b=b, price=total / capacity, welfare=welfare(vals, x),
                        capacity=float(capacity), method=f"fsolve:ier={ier}")


def default_start(vals: Sequence[Valuation], capacity: float) -> list[float]:
    """``log b_i`` if every user were to receive the equal split ``C/n`` at its own price.

    Instance-derived and cheap, and -- unlike a common scale such as ``C/n`` for every
    user -- it already spans orders of magnitude when the weights do, which is what the
    corroborating solvers need in order to start anywhere near the equilibrium of a badly
    unequal instance.
    """
    u_equal = -float(np.log(len(vals) - 1))
    log_equal_share = float(np.log(capacity) + log_share(u_equal))
    return [log_tilted(v, u_equal, capacity, tilt=1.0) + log_equal_share for v in vals]


def random_starts(vals: Sequence[Valuation], capacity: float, rng: np.random.Generator,
                  n_starts: int, spread: float = 3.0) -> list[np.ndarray]:
    """Starting bid vectors for the corroborating solvers, jittered over ``e**spread``.

    Centred on :func:`default_start` and perturbed multiplicatively and independently per
    user, so that these are genuinely different starting points and not a rescaling of one.
    """
    centre = np.array(default_start(vals, capacity))
    return [np.exp(centre + rng.uniform(-spread, spread, size=len(vals)))
            for _ in range(n_starts)]


def cross_check_nash(vals: Sequence[Valuation], capacity: float, n_starts: int = 5,
                     seed: int = 0, xtol: float = CROSS_CHECK_XTOL,
                     ptol: float = CROSS_CHECK_PTOL, raise_on_fail: bool = True
                     ) -> dict[str, float | int | bool]:
    """Step 18: solve the game three ways from several starts and insist they agree.

    Also the numerical corroboration of the uniqueness proof: every start of every solver
    must land on the *same* profile, not merely on *some* equilibrium.
    """
    rng = np.random.default_rng(seed)
    ref = solve_nash(vals, capacity)
    starts = [None, *random_starts(vals, capacity, rng, n_starts)]

    worst_x = 0.0
    worst_p = 0.0
    worst_x_rel = 0.0
    worst_foc = 0.0
    rounds = 0
    for b0 in starts:
        for alt in (solve_nash_best_response(vals, capacity, b0=b0),
                    solve_nash_fsolve(vals, capacity, b0=b0)):
            worst_x = max(worst_x, float(np.max(np.abs(alt.x - ref.x)) / capacity))
            worst_x_rel = max(worst_x_rel, float(np.max(np.abs(alt.x - ref.x) / ref.x)))
            worst_p = max(worst_p, abs(alt.price - ref.price) / ref.price)
            worst_foc = max(worst_foc,
                            nash_residuals(vals, alt.x, alt.b, capacity)["foc_rel"])
            if alt.method.startswith("best-response"):
                rounds = max(rounds, int(alt.method.split(":")[1]))

    res = nash_residuals(vals, ref.x, ref.b, capacity)
    agrees = worst_x <= xtol and worst_p <= ptol
    out: dict[str, float | int | bool] = {
        "n": len(vals),
        "capacity": float(capacity),
        "starts": len(starts),
        "x_abs_diff_over_c": worst_x,
        "x_rel_diff": worst_x_rel,
        "price_rel_diff": worst_p,
        "alt_foc_rel": worst_foc,
        "nash_foc_rel": res["foc_rel"],
        "nash_capacity_rel": res["capacity_rel"],
        "br_rounds": rounds,
        "agrees": agrees,
    }
    if raise_on_fail and not agrees:
        raise AssertionError(
            f"the three equilibrium solvers disagree: worst max_i |x_alt - x_ne| / C = "
            f"{worst_x:.3e} (tol {xtol:.0e}), worst relative price difference "
            f"{worst_p:.3e} (tol {ptol:.0e}), n={len(vals)}, C={capacity:g}, "
            f"{len(starts)} starts"
        )
    return out


# -- CLI demo ------------------------------------------------------------------


def _report(vals: Sequence[Valuation], ne: NashSolution, check: dict) -> list[str]:
    from src.central import solve_central

    opt = solve_central(vals, ne.capacity)
    res = nash_residuals(vals, ne.x, ne.b, ne.capacity)
    dev = max_deviation_gain(vals, ne.b, ne.capacity)
    loss = efficiency_loss(vals, ne.x, opt.x)
    lines = [
        f"Nash equilibrium for n = {ne.n} users at C = {ne.capacity:g}",
        f"  p*      = {ne.price:.6e}   B = sum_i b_i = {ne.total_bid:.6f}   "
        f"W(x_NE)  = {ne.welfare:.6f}",
        f"  lambda* = {opt.lam:.6e}   (Phase 3)                  "
        f"W(x_OPT) = {opt.welfare:.6f}",
        f"  p* / lambda* = {ne.price / opt.lam:.4f}  -- the equilibrium price is not the "
        f"social marginal value of capacity",
        f"  efficiency loss L = 1 - W(x_NE)/W(x_OPT) = {loss:.6f} "
        f"({100.0 * loss:.3f}%, against the 25% benchmark)",
        "",
        f"  {'user':<36} {'a_i':>9} {'beta_i':>8} {'x_NE_i':>12} {'share':>7} "
        f"{'b_i':>11} {'x_OPT_i':>12} {'share':>7}",
    ]
    for v, xn, bn, xo in zip(vals, ne.x, ne.b, opt.x):
        lines.append(
            f"  {v.label:<36} {v.a:9.4f} {v.beta:8.4f} {xn:12.6f} "
            f"{xn / ne.capacity:7.4f} {bn:11.6f} {xo:12.6f} {xo / ne.capacity:7.4f}"
        )
    lines += [
        "",
        "  Equilibrium residuals:",
        f"    FOC          max_i |v_i'(x_i)(C/B)(1 - x_i/C) - 1|  = {res['foc_rel']:.3e} "
        f"(direct arithmetic: {res['foc_rel_direct']:.3e})",
        f"    capacity     |sum_i x_i - C| / C                    = "
        f"{res['capacity_rel']:.3e}",
        f"    share rule   max_i |C b_i / B - x_i| / C            = "
        f"{res['share_rule_rel']:.3e}",
        f"    min_i x_i = {res['min_x']:.6g} > 0 and min_i b_i = {res['min_b']:.6g} > 0 "
        f"(no user sits out, as v_i'(0+) = +inf implies)",
        "",
        f"  Unilateral deviations (payoff scale {dev['payoff_scale']:.6g}):",
        f"    best gain from the exact best response     = "
        f"{dev['max_gain_best_response']:+.3e}",
        f"    best gain over a +/-4-decade grid of b_i   = {dev['max_gain_grid']:+.3e}",
        "",
        f"  Cross-check against {check['starts']} starts x 2 independent solvers:",
        f"    worst max_i |x_alt - x_ne| / C     = {check['x_abs_diff_over_c']:.3e} "
        f"(tol {CROSS_CHECK_XTOL:.0e})",
        f"    worst |p_alt - p*| / p*            = {check['price_rel_diff']:.3e} "
        f"(tol {CROSS_CHECK_PTOL:.0e})",
        f"    worst FOC residual at those points = {check['alt_foc_rel']:.3e}",
        f"    best-response rounds to converge   = {check['br_rounds']}",
        f"    worst max_i |x_alt - x_ne| / x_ne  = {check['x_rel_diff']:.3e} "
        f"(diagnostic only -- see CROSS_CHECK_XTOL)",
    ]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 4 demo: solve the bidding game.")
    ap.add_argument("--vm-type", default=None,
                    help="instance type for the demo users (default: Phase 2 default)")
    ap.add_argument("--capacity", type=float, default=None,
                    help="shared capacity C (default: n * median r_i)")
    ap.add_argument("--random-instances", type=int, default=200,
                    help="how many random instances to cross-check (default: 200)")
    ap.add_argument("--starts", type=int, default=5,
                    help="random starts per corroborating solver (default: 5)")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--no-write", action="store_true", help="print report only")
    args = ap.parse_args()

    from src.central import random_instance, solve_central
    from src.scout_data import DEFAULT_VM_TYPE, fit_all
    from src.valuations import from_fits

    vm = args.vm_type or DEFAULT_VM_TYPE
    fits = [f for f in fit_all(vm_type=vm) if f.admissible]
    vals = from_fits(fits)  # equal weights a_i = 1/n
    capacity = args.capacity or float(len(vals) * np.median([v.r_ref for v in vals]))

    ne = solve_nash(vals, capacity)
    check = cross_check_nash(vals, capacity, n_starts=args.starts, seed=args.seed)
    lines = [f"Phase 4 -- proportional-bidding equilibrium, {vm} workloads, equal weights",
             ""]
    lines += _report(vals, ne, check)

    rng = np.random.default_rng(args.seed)
    keys = ["x_abs_diff_over_c", "x_rel_diff", "price_rel_diff", "alt_foc_rel",
            "nash_foc_rel", "nash_capacity_rel"]
    worst = {k: 0.0 for k in keys}
    worst_rounds = 0
    worst_dev = -np.inf
    worst_dev_rel = 0.0
    losses: list[float] = []
    smallest_x = np.inf
    undamped_failures: list[int] = []
    for _ in range(args.random_instances):
        n = int(rng.integers(2, 13))
        rvals, rcap = random_instance(rng, n)
        c = cross_check_nash(rvals, rcap, n_starts=args.starts,
                             seed=int(rng.integers(1 << 32)))
        rne = solve_nash(rvals, rcap)
        dev = max_deviation_gain(rvals, rne.b, rcap)
        worst_dev = max(worst_dev, dev["max_gain_grid"], dev["max_gain_best_response"])
        worst_dev_rel = max(worst_dev_rel, dev["max_gain_rel"])
        losses.append(efficiency_loss(rvals, rne.x, solve_central(rvals, rcap).x))
        smallest_x = min(smallest_x, float(rne.x.min() / rcap))
        for k in keys:
            worst[k] = max(worst[k], float(c[k]))
        worst_rounds = max(worst_rounds, int(c["br_rounds"]))
        try:  # the *undamped* dynamics: measured, not relied upon
            solve_nash_best_response(rvals, rcap, damping=1.0, adaptive=False)
        except RuntimeError:
            undamped_failures.append(n)
    loss_arr = np.array(losses)
    lines += [
        "",
        f"Random-instance sweep: {args.random_instances} instances, n in [2, 12], "
        f"C in [1, 500], {args.starts} random starts each, seed {args.seed}",
        f"  worst max_i |x_alt - x_ne| / C        = {worst['x_abs_diff_over_c']:.3e} "
        f"(tol {CROSS_CHECK_XTOL:.0e})",
        f"  worst |p_alt - p*| / p*               = {worst['price_rel_diff']:.3e} "
        f"(tol {CROSS_CHECK_PTOL:.0e})",
        f"  worst FOC residual, nested root-find  = {worst['nash_foc_rel']:.3e}",
        f"  worst FOC residual, other two solvers = {worst['alt_foc_rel']:.3e}",
        f"  worst capacity residual               = {worst['nash_capacity_rel']:.3e}",
        f"  best unilateral deviation gain found  = {worst_dev:+.3e} "
        f"(relative to the payoff scale: {worst_dev_rel:+.3e})",
        f"  worst max_i |x_alt - x_ne| / x_ne     = {worst['x_rel_diff']:.3e} "
        f"(diagnostic only)",
        f"    -- driven by the smallest equilibrium share seen, x_i / C = "
        f"{smallest_x:.2e}; a share that small is invisible to W and to L.",
        "  every start of every solver landed on the same profile "
        "(cross_check_nash raises otherwise)",
        "",
        "  Best-response dynamics:",
        f"    most sweeps needed, damped (gamma = {_BR_DAMPING:g}) = {worst_rounds}",
        f"    instances where the UNDAMPED dynamics diverged  = {len(undamped_failures)} "
        f"/ {args.random_instances}"
        + (f", at n in {sorted(set(undamped_failures))}" if undamped_failures else ""),
        "    That is a property of the dynamics, not of the game: the equilibrium is",
        "    unique and all three solvers found it on every one of these instances.",
        "",
        "  Efficiency loss over the same instances (a preview; Phase 5 does the sweeps):",
        f"    L in [{loss_arr.min():.6f}, {loss_arr.max():.6f}], median "
        f"{np.median(loss_arr):.6f}",
        f"    all {len(loss_arr)} losses lie in [0, 0.25]: "
        f"{bool(np.all((loss_arr >= 0.0) & (loss_arr <= 0.25)))}",
    ]

    text = "\n".join(lines)
    print(text)
    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / "nash_check.txt"
        path.write_text(text + "\n")
        print(f"\nWrote results/{path.name}")


if __name__ == "__main__":
    main()
