"""Phase 7: what replicated measurements say about a fitted exponent.

Phase 2 reports an OLS standard error for every ``beta_i``, computed from the scatter of
the fitted points about the power law. That number conflates two different things:

1. **run-to-run variance** -- the same configuration, measured again, lands elsewhere;
2. **shape error** -- the power law is not quite the right curve.

Scout cannot separate them: it has exactly one run per configuration (Phase 1), so there
is no within-configuration spread to look at, and `docs/phase2_valuation_fitting.md`
records that the fits carry no measurement-noise estimate at all. Both Phase 7 datasets
do have replicates -- C3O five runs per configuration, SPEC MPI2007 three iterations per
benchmark -- so the first component can be measured on its own: resample the repeats
*within* each resource level, re-aggregate, refit, and look at the spread of ``beta``.

The ratio of the two standard errors is the useful output. Well below 1 means the fit
error Phase 2 reported was mostly the power law being approximate, not the measurement
being noisy -- so a better functional form, not more runs, is what would sharpen
``beta_i``. Above 1 means the opposite.

This module is deliberately dataset-agnostic: it takes resource levels and a list of
repeat samples, and knows nothing about nodes, ranks, jobs or benchmarks.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

#: How the repeats at one configuration collapse to the single point the fit sees.
#: ``median`` by default: robust to the straggler runs both datasets contain, and it is
#: what each dataset's own authors report.
AGGREGATE_RULE = "median"
AGGREGATE_CHOICES = ("median", "mean", "min")

#: As ufuncs, so the bootstrap can collapse a whole ``(n_boot, n_repeats)`` block at once.
_AGGREGATORS = {"median": np.median, "mean": np.mean, "min": np.min}

#: Bootstrap resamples for the replicate-based standard error of ``beta_i``. Measured over
#: all 109 C3O ``r4.2xlarge`` profiles (5 repeats each) at seeds 0-4: at 2000 resamples
#: ``beta_stderr_boot`` moves across seeds by a median of 3.3e-04 (p90 1.7e-03, worst
#: 5.8e-03), i.e. 3.2% of its own value at the median and never more than 8.5%. The worst
#: absolute case is a profile whose stderr is 0.378 to begin with, so the digits are
#: stable where they matter. 8000 resamples halve the spread for 4x the time; 500 roughly
#: triple it.
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0


def aggregate(values, rule: str = AGGREGATE_RULE, axis: int | None = None):
    """Collapse repeats by ``rule``; ``axis=1`` collapses a block of bootstrap draws."""
    try:
        fn = _AGGREGATORS[rule]
    except KeyError:
        raise ValueError(
            f"unknown aggregate rule {rule!r}; choose from {AGGREGATE_CHOICES}"
        ) from None
    out = fn(np.asarray(values, dtype=float), axis=axis)
    return float(out) if axis is None else out


def bootstrap_beta(
    levels: Sequence[float],
    samples: Sequence[Sequence[float]],
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    rule: str = AGGREGATE_RULE,
) -> dict[str, float]:
    """Resample the repeats within each resource level and refit ``beta``.

    ``levels[k]`` is a resource level (node count, rank count) and ``samples[k]`` the
    throughputs measured there. Returns the bootstrap standard deviation of ``beta`` and a
    percentile interval, or ``nan`` when no level has more than one repeat -- there is then
    nothing to resample, and reporting a zero would claim certainty that was never
    measured.

    The OLS is the same ``log T = c + beta log x`` as
    :func:`src.scout_data.fit_observations`, applied to all ``n_boot`` draws as one matrix
    product rather than ``n_boot`` least-squares calls.
    """
    x = np.asarray(levels, dtype=float)
    draws = [np.asarray(s, dtype=float) for s in samples]
    if x.ndim != 1 or len(draws) != x.size:
        raise ValueError(f"need one sample array per level, got {len(draws)} for {x.size}")
    if x.size < 3:
        raise ValueError(f"need at least 3 levels to fit a slope, got {x.size}")
    if any(s.size == 0 for s in draws):
        raise ValueError("every level needs at least one measurement")
    if max(s.size for s in draws) < 2:
        return {"beta_stderr_boot": float("nan"), "beta_boot_lo": float("nan"),
                "beta_boot_hi": float("nan"), "n_boot": 0}

    rng = np.random.default_rng(seed)
    design = np.column_stack([np.ones(x.size), np.log(x)])
    pinv = np.linalg.pinv(design)

    resampled = np.empty((n_boot, x.size))
    for k, s in enumerate(draws):
        resampled[:, k] = aggregate(s[rng.integers(0, s.size, (n_boot, s.size))],
                                    rule, axis=1)
    betas = (np.log(resampled) @ pinv.T)[:, 1]
    lo, hi = np.percentile(betas, [2.5, 97.5])
    return {
        "beta_stderr_boot": float(betas.std(ddof=1)),
        "beta_boot_lo": float(lo),
        "beta_boot_hi": float(hi),
        "n_boot": int(n_boot),
    }


def spread_table(samples: Sequence[Sequence[float]]) -> dict[str, float]:
    """Within-configuration spread: the coefficient of variation per level.

    Reported per profile so a reader can see the measurement noise directly, without
    going through the bootstrap. ``nan`` where a level has a single measurement.
    """
    cvs = []
    for s in samples:
        a = np.asarray(s, dtype=float)
        if a.size > 1 and a.mean() != 0.0:
            cvs.append(float(a.std(ddof=1) / abs(a.mean())))
    if not cvs:
        return {"cv_median": float("nan"), "cv_max": float("nan"), "n_levels_with_reps": 0}
    return {
        "cv_median": float(np.median(cvs)),
        "cv_max": float(np.max(cvs)),
        "n_levels_with_reps": len(cvs),
    }
