# Efficiency loss under proportional bidding, from measured cloud workloads

*Convex Optimization project — Yuyang Zhang & Shao Lin Tan.*

This is the written explanation the proposal promises: the model, the two optimization
problems and their derivations, what the experiments found against the 25 % worst-case
benchmark of Johari & Tsitsiklis (2004), why the loss lands where it does, and the caveats
that bound how literally any of it reads as a statement about real clusters.

Everything here is generated from the committed artifacts in `results/` and the per-phase
findings in `docs/`; nothing is quoted from memory. The per-phase documents carry the
tolerances, the calibration behind each one, and the details this summary compresses:
[data](phase1_data_inventory.md) · [fitting](phase2_valuation_fitting.md) ·
[the optimum](phase3_central_optimum.md) · [the equilibrium](phase4_nash_equilibrium.md) ·
[the experiments](phase5_experiments.md) · [headroom and analysis](phase6_headroom_analysis.md).

---

## 1. The question

A cloud provider has `C` units of capacity and `n` users who want it. **Centralized
allocation** asks a planner who knows everybody's valuation to maximize total value.
**Proportional bidding** asks each user for a single number `b_i` and hands out capacity in
proportion to the bids. The second needs no information from anyone and is trivial to
implement; the first is what we would like to achieve. Johari & Tsitsiklis (2004) proved
that the second never loses more than **25 %** of the first's welfare, for any number of
users with increasing concave valuations.

That is a worst case over all such valuations. The question this project asks is what
happens when the valuations are not chosen adversarially but **fitted from measured cloud
workload performance** — specifically from Scout (Hsu, Nair, Menzies & Freeh, 2018), which
ran Hadoop and Spark workloads on EC2 clusters of 4 to 48 nodes and recorded how long each
took.

The answer is not one number. It is three, and quoting any one of them alone misleads.

| | `L = 1 − W(x_NE)/W(x_OPT)` | % of the 25 % bound |
|---|---|---|
| **equal weights**, 11 `r4.large` workloads, `C = 44` | **0.37 %** | 1.5 % |
| **largest found**, any weights / workload subset / capacity / instance type | **17.85 %** | 71.4 % |
| **largest found with every share inside the measured node counts** | **6.88 %** | 27.5 % |

Over **63 849** instances in Phase 5 and a further **304** in Phase 6, there were zero
verification failures and zero losses outside `[0, 0.25]`.

---

## 2. The model

**Users.** Each user is one Scout *workload profile*: an application, a framework and an
input size, held fixed, run on a common EC2 instance type. For workload `i`, `X_i` is the
set of node counts at which Scout has a completed run, and the throughput at `x ∈ X_i` is
`T_i(x) = input_size / elapsed_time`.

**Valuations.** Fit an increasing concave power law by least squares on the log scale,
`log T_i(x) = c_i + β_i log x`, and normalize at a reference count `r_i ∈ X_i`:

```
f_i(x) = (x / r_i)^(β_i)          f_i(0) = 0,  f_i(r_i) = 1
v_i(x) = a_i · f_i(x)             a_i > 0
```

`a_i` is the **experimenter-assigned** value of user `i`'s throughput at `r_i` nodes. It is
not fitted from anything — the data says how a workload *scales*, not what it is worth — and
it is the main free variable of every sweep.

**Admissibility.** A workload is usable as a user only if `0 < β_i < 1`. Everything
downstream rests on it: concavity, increasingness, `v_i'(0+) = +∞`, the KKT argument, and the
uniqueness proof. 95 of 106 profiles across all nine instance types qualify, and 11 of 12 on
the default type `r4.large`.

**Capacity** is always written `C = n · q` with `q` a per-user node count, so that the equal
split hands every user exactly `q` nodes and the capacity is anchored to counts Scout
measured. The baseline is `q = median_i r_i`, which on `r4.large` is 4 nodes and `C = 44`.

**The two problems.**

```
(P)   maximize  W(x) = Σ_i v_i(x_i)      subject to  Σ_i x_i ≤ C,  x_i ≥ 0

game  user i picks b_i ≥ 0;  B = Σ_j b_j;  x_i = C b_i / B;  payoff u_i = v_i(x_i) − b_i
```

Bids are transfers to the provider, so the **same** `W` scores both allocations, and

```
L = 1 − W(x_NE) / W(x_OPT).
```

**Scale invariance.** Multiplying every `a_i` by a common `t > 0` leaves both allocations and
`L` unchanged, which is what licenses normalizing `Σ_i a_i = 1` and sweeping the simplex. It
is checked per instance rather than assumed.

---

## 3. The centralized optimum

`W` is concave and the feasible set is a compact simplex, so (P) has a maximizer and KKT is
necessary and sufficient. Two observations remove all the case analysis:

- `β_i < 1` gives `v_i'(0+) = +∞`, so no optimal `x_i` is zero — moving ε of capacity onto a
  zero coordinate raises `W` without bound in slope;
- `W` is strictly increasing, so the capacity constraint binds.

The only active constraint is therefore `Σ_i x_i = C`, and stationarity against its multiplier
`λ > 0` reads

```
v_i'(x_i) = a_i β_i r_i^(−β_i) x_i^(β_i − 1) = λ      for every i,
```

which inverts in closed form:

```
x_i(λ) = ( a_i β_i / (λ r_i^(β_i)) )^(1/(1 − β_i)).
```

Each `x_i(λ)` is continuous and strictly decreasing with limits `+∞` at `λ → 0+` and `0` at
`λ → ∞`, so `S(λ) = Σ_i x_i(λ)` is a strictly decreasing bijection onto `(0, ∞)` and
`S(λ) = C` has exactly one root `λ*`. `src/central.py` brackets it exactly by
`[max_i v_i'(C), max_i v_i'(C/n)]` and finds it with Brent's method on `log λ`, with the
residual taken as `log S − log C` through `logsumexp`: every quantity in this model is a power
of something, so logs are the well-conditioned coordinates.

**The reading of `λ*` that matters later:** at the optimum every user's *marginal* value is
the same. That is what the equilibrium fails to do.

A CVXPY re-solve corroborates it on a sample of every sweep. Two things from that
cross-check are worth carrying: `cp.power` needs `approx=False` (by default CVXPY
rationalizes the fitted exponent and silently solves a different problem), and allocations
must be compared **in units of `C`**, never coordinate-by-coordinate relatively — optimal
shares span tens of orders of magnitude under unequal weights, and no conic solver resolves a
`1e-49 C` coordinate relatively.

---

## 4. The equilibrium, and why there is exactly one

Fix the rivals' total `B_-i = B − b_i > 0`. Then `x_i(b_i) = C b_i / (b_i + B_-i)` is strictly
increasing and strictly concave in `b_i`, so `u_i = v_i(x_i(b_i)) − b_i` is **strictly
concave** — increasing concave composed with concave, minus a linear term — and the
first-order condition is *sufficient*, not merely necessary. Differentiating,

```
dx_i/db_i = C B_-i / B² = (C/B)(1 − x_i/C),
```

so with the per-unit price `p = B/C` the FOC `v_i'(x_i) · dx_i/db_i = 1` is

```
g_i(x_i) = p,        g_i(x) := v_i'(x) (1 − x/C).                       (NE)
```

**Uniqueness** — the proposal's deliverable, in four steps.

1. **Nobody bids zero.** If `b_i = 0` while `B_-i > 0` then `x_i = 0` and `u_i = 0`, while
   bidding ε gives a payoff of order `ε^(β_i) − ε > 0` for small ε, because `β_i < 1`. The
   all-zero profile is not an equilibrium either: from `b = 0`, a user bidding ε takes all of
   `C` and earns `v_i(C) − ε > 0`. So every equilibrium has `b_i > 0` for all `i`, hence
   `B_-i > 0` — this is where `n ≥ 2` is needed — and (NE) holds for every user.
2. **Each share is a strictly decreasing function of the price.** For `0 < β_i < 1`, `v_i'` is
   positive and strictly decreasing on `(0, C)`, and so is `(1 − x/C)`; their product is
   strictly decreasing, with `g_i(0+) = +∞` and `g_i(C−) = 0`. So `g_i` is a strictly
   decreasing bijection from `(0, C)` onto `(0, ∞)`, and `x_i(p) = g_i^(−1)(p)` is unique and
   strictly decreasing in `p`.
3. **Exactly one market-clearing price.** `S(p) = Σ_i x_i(p)` is continuous and strictly
   decreasing with `S(0+) = nC > C` and `S(∞) = 0`, so `S(p) = C` has exactly one root `p*`.
4. **Clearing is equilibrium.** Given `p*`, set `b_i = p* x_i(p*)`. Then `B = p* C`, so
   `B/C = p*` is self-consistent, `C b_i / B = x_i(p*)` reproduces the assumed shares, and
   every FOC holds. Conversely any equilibrium induces a clearing price, which is `p*` by
   step 3. ∎

`src/nash.py` solves it as a nested one-dimensional root-find, both levels bracketed by a
theorem rather than by an expanding search, and corroborates it with damped best-response
iteration and multi-start `fsolve`. Over 200 random instances every start of every solver
landed on the same profile, within `4.2e-14` of `C`.

Two numerical facts that cost real effort: shares are carried as the **logit**
`log(x/(C−x))`, because equilibrium shares straddle both ends of `(0, C)` at once (the
smallest seen is `7.2e-57 C`, with its competitor then within an ulp of `C`); and **undamped
best-response iteration genuinely diverges** on some `n = 2` instances with both exponents
near 1 — uniqueness of the equilibrium says nothing about stability of the dynamics.

---

## 5. Where the loss comes from

Put the two characterizations side by side:

```
optimum       v_i'(x_i) = λ                      marginal values equalized
equilibrium   v_i'(x_i) = p / (1 − s_i)          s_i = x_i / C
```

At the equilibrium each user's marginal value sits **above** the common price by a markup
`1/(1 − s_i)` that is strictly increasing in its own share. The cause is the proportional
rule: a user already holding a large share moves the total bid noticeably when it bids more,
so part of its extra spending goes into raising the price it pays on the share it already
holds. It therefore **withholds demand**, and the more it holds the more it withholds. The
efficiency loss is exactly the welfare cost of that distortion — nothing else causes it.

Three exact consequences follow from comparing the two FOCs user by user. Since `v_i'` is
strictly decreasing, `x_i^NE > x_i^OPT` iff `p/(1 − s_i^NE) < λ` iff

```
s_i^NE  <  τ := 1 − p/λ.                                        (single crossing)
```

- **`p < λ` always.** If `p ≥ λ` the threshold would be `≤ 0`, so every user would get
  strictly less at the equilibrium than at the optimum, and both allocations could not sum to
  `C`. The equilibrium under-prices capacity relative to its social marginal value.
- **Small users gain, large users lose, and nothing else happens.** The threshold is on the
  *equilibrium* share, and it classified all 11 users correctly on the baseline and all users
  on 400 random instances.
- **The spread of marginal values** is exactly `(1 − s_min)/(1 − s_max)` at the equilibrium,
  against exactly 1 at the optimum.

On the `r4.large` baseline (`λ* = 1.699e-2`, `p* = 1.454e-2`, `τ = 0.1440`) the two steepest
workloads fall from **23.2 % and 20.4 %** of capacity at the optimum to **17.7 % and 16.9 %**
at the equilibrium, and the eight users below the threshold pick up what they lose. At the
loss-maximizing instance the same mechanism is extreme rather than different: the biggest user
falls from **99.8 % to 63.8 %** of capacity. At a symmetric instance it switches off — no
asymmetry, no withholding, `L = 0`.

Over every instance tested, `x_OPT` **majorizes** `x_NE`: the equilibrium is a more equal
division of capacity in the precise sense that every partial sum of sorted shares is smaller.
Two stronger-sounding versions are **false**, and the artifacts record how often: `x_i^NE`
need not lie between `x_i^OPT` and `C/n` (holds on 114 of 400), and `x_i^NE / x_i^OPT` is not
monotone in `x_i^OPT` (97 of 400). Both fail because the map from marginal value back to share
has elasticity `1/(1 − β_i)`, which differs across users.

![Allocations](../results/fig_allocations.png)

---

## 6. Why `β` sets the magnitude

At a **common** exponent and `n = 2` both allocations are closed-form, and they differ in
exactly one place — the exponent. With `Q = (a_1 r_1^(−β)) / (a_2 r_2^(−β))`:

```
optimum       x_1/x_2 = Q^( 1/(1 − β) )
equilibrium   x_1/x_2 = Q^( 1/(2 − β) )
```

The first is KKT stationarity rearranged; the second is (NE) with `1 − x_1/C = x_2/C`. The gap
between the exponents,

```
1/(1 − β) − 1/(2 − β) = 1 / [ (1 − β)(2 − β) ],
```

is `0.58` at `β = 0.1`, `1.33` at `0.5`, `6.07` at `0.856`, and **diverges as `β → 1`**. That
is the whole story of the magnitude: as valuations approach linear, the optimum's asymmetry
explodes while the equilibrium's stays finite, and the welfare cost of the difference is the
loss. Maximizing the resulting expression over `Q` gives the `n = 2` ceiling `L_max(β)`, with
`C` cancelling out.

| `β` | 0.1 | 0.5 | 0.8 | 0.9 | 0.95 | 0.98 | → 1 |
|---|---|---|---|---|---|---|---|
| `L_max(β)` | 0.87 % | 5.72 % | 11.76 % | 14.36 % | 15.74 % | 16.59 % | **17.16 %** |

The limit is exactly `3 − 2√2`, attained at weight ratio `1 + √2`.

**This is a prediction about the measured sweep, and it is checked as one.** A workload pair
with exponents `β_1 < β_2` is not a common-exponent instance, but it is bracketed by the two
common-exponent ceilings. Over all **55** pairs of Phase 5's `n = 2` grid, the measured
per-pair maximum lands inside `[L_max(β_1), L_max(β_2)]` — **0 violations**, and at the
steepest pair `β = (0.8464, 0.8557)` the sweep's `13.073 %` sits inside
`[12.936 %, 13.177 %]`, 99.2 % of its own ceiling.

![Ceiling against beta and n](../results/fig_loss_vs_beta.png)

---

## 7. What the experiments found

**The sweeps.** Ten of them: equal weights; the symmetric sanity case; regular grids over the
`n = 2` and `n = 3` weight simplices; Dirichlet sampling for larger `n`; all nine EC2 instance
types; workload-subset size `n`; capacity; and an extrapolation-constrained search. Each
maximum was sharpened by Nelder–Mead on the simplex interior. **63 849 instances, every one
verified** — feasibility of both allocations, KKT stationarity, the equilibrium FOC and share
rule, the welfare ordering and `0 ≤ L ≤ 0.25` on all of them; CVXPY agreement, a
unilateral-deviation scan and scale invariance on a sample.

**Equal weights give almost nothing.** `L = 0.37 %`. When nobody is worth much more than
anybody else, proportional bidding is nearly efficient — and on this data that is most of the
weight space.

**The largest found is 17.85 %, about 71 % of the bound.** It is an `m4.large` instance at
`n = 12` and `C = 48`, with six of the twelve users driven to the simplex boundary and one of
the remaining six carrying about 2.5× the weight of the others. Phase 5's independent search
found `17.78 %` on the same workload set; Phase 6's structured search improved it by 0.07
points (§8).

**Restricted to allocations inside the measured node counts, 6.88 %.** Both allocations of
both the optimum and the equilibrium are required to put every user inside its own observed
`[min X_i, max X_i]`. That maximum is an `n = 2` instance, and the figure falls away steadily
with `n`, to `0.65 %` at `n = 11`.

![Largest loss per sweep](../results/fig_summary.png)

**Three things the sweeps settled along the way.**

- **`L` is nearly flat in capacity.** Over a 12× range of `C` at the maximum the loss moves by
  `2e-3`. Phase 4 proved `L` is independent of `C` when all `β_i` coincide, and the data says
  the heterogeneous case behaves the same way. **The weight vector is the whole story.**
- **The maxima sit on the simplex boundary.** At `17.78 %`, six of twelve users carry weight
  below `1e-6` — the instance is effectively a smaller one. Every refinement row therefore
  carries `n_effective`, and the honest all-interior figure is `m4.2xlarge` at **16.72 %**.
- **The one statistically weak fit changes nothing.** Phase 2 flagged `lr/spark/bigdata` on
  `r4.large`, whose slope is not distinguishable from zero (`p = 0.47`); running the headline
  sweep with and without it gives `15.82 %` against `15.72 %`.

---

## 8. How much headroom was left

`17.78 %` is 71 % of the benchmark, but on its own that is ambiguous between *measured
workloads get most of the way to the worst case* and *the search got 71 % of the way*. Phase 6
settles it by asking what the valuation family itself admits with `β` free rather than fitted.

**The family's supremum is the full 25 %, approached only in a double limit.** At a common
exponent the loss-maximizing weight vector is always *one big user against `n − 1` equals* —
the Johari–Tsitsiklis worst-case shape, reached here from a family fitted to measured
workloads. In the linear limit that configuration has a closed form,

```
M(n, 1) = m·t / [ (1 + t)(m(1 + t) + 1) ],   t = √(1 + 1/m),   m = n − 1,
```

attained at weight ratio `R* = 1 + t`. It gives `3 − 2√2 = 17.16 %` at `n = 2`, `23.92 %` at
`n = 12`, and rises to `1/4` as `1/4 − Θ(1/n)` — reaching it nowhere. So the benchmark needs
`β → 1` **and** `n → ∞`, and neither is available: Scout's steepest fit anywhere is `0.9724`,
and no instance type offers more than 12 admissible workloads.

**The search was close to exhaustive.** Run on each instance type's *actual* fitted exponent
vector, an independent search — structured subsets of the steepest users, where Phase 5 used
Dirichlet samples — reproduces Phase 5's maximum on the default type to `4.3e-11`
(`0.158215` both ways) and beats it on `m4.large` by `7.1e-04`, which is where the `17.85 %`
comes from.

**So the gap to the bound belongs to the data.** For `m4.large`, where the project's largest
loss lives, the 7.22 points between `17.85 %` and `25 %` split exactly into four pieces:

| piece | points | what it is |
|---|---|---|
| `n` deficit | **1.08** | the bound needs `n → ∞`; this type offers 12 workloads |
| `β` deficit | **2.79** | the bound needs `β → 1`; the steepest fit here is `0.9398` |
| `β`-spread deficit | **3.29** | a real workload set is not twelve copies of its steepest member |
| search deficit | **0.07** | what Phase 5's search left on the table |

The largest piece is the one neither the experiments nor the ceiling could have shown alone:
**the main reason measured workloads fall short of the worst case is that their scaling
exponents are spread, not that they are capped.** The ordering differs by instance type — on
`r4.large` the `β` deficit is `6.32` points and the spread deficit only `1.69`, because that
type's exponents top out much lower — which is why the decomposition is reported per type.

**The extrapolation-free figure gets the same treatment.** Holding every share inside the
measured `[4, 48]` node window, the family's ceiling is `7.19 %` at `r4.large`'s exponent cap
and `8.06 %` with `β` free — so Phase 5's `6.88 %` is within `0.31` points of what the family
can do under that constraint. Two further findings: the constrained ceiling **falls** with
`n` where the free one rises (keeping twelve users inside a 12× window forces the allocation
toward equal, and equal allocations have no loss), and it needs **heterogeneous** exponents —
at the maximum the big user sits at the cap but the small ones sit at an interior `0.54–0.78`,
because a steep exponent also makes the optimum hyper-sensitive to asymmetry and the window
permits very little.

---

## 9. Caveats

These are the proposal's own, plus what the work turned up. They bound how literally the
numbers above read as statements about real clusters.

**1. Extrapolation is where most of the headline lives.** *Zero* of the 40 870
weight-sweep instances were extrapolation-free: the loss-maximizing allocations put users far
outside the 4–48 node range Scout measured — at the maximum, one user receives 99.8 % of
capacity. The `17.85 %` and the `6.88 %` must always be quoted together. The gap between them
is not noise; it is the difference between a power law used inside its data and the same power
law used far outside it.

**2. `a_i` is assigned, not measured.** The data says how a workload scales, not what it is
worth. Every weight vector in every sweep is the experimenter's, and the maximum is a maximum
over that choice. The `0.37 %` row is the honest answer to "what if nobody is specially
valuable"; the `17.85 %` row is the honest answer to "what is the worst the model allows".

**3. The fits impose what the data does not show.** On `r4.large`, **0 of 12** profiles have
raw throughput data that is concave, and only 5 of 12 are monotone. The power law imposes
both properties on noisy single-run measurements. The 10 well-identified `r4.large` users span
`β` 0.42–0.86 with `R²` 0.86–0.99 and log-scale RMSE 0.04–0.16, a median relative throughput
error of 6.4 % — good fits, of a shape chosen partly because the theory needs it.

**4. Scout ran these workloads individually.** Each measurement is one workload alone on a
cluster of a given size. The shared-capacity comparison here is an **offline simulation**
built on those measurements: no interference, no contention, no scheduler. A real shared
cluster would not deliver `T_i(x_i)` to user `i` while user `j` holds `x_j`.

**5. One measurement per configuration.** Scout has no replicates, so there is no
within-configuration spread to report and no way to separate fit error from run-to-run
variance.

**6. The maxima are searches.** Every maximum in this project is the largest loss found among
the tested instances, never a proved worst case — including the Phase 6 ceilings, where the
evidence that the two-group family contains the maximum (`k = 1` winning in every corroborated
cell, Nelder–Mead never improving on it) is strong but is not a proof. The only proved bound
here is the 25 %.

**7. The distribution of `L` over the sweeps is not a "typical" loss.** The median over the
sampled instances is `3.97 %` and the p90 is `10.43 %`, but those are properties of the
Dirichlet concentrations that were sampled, not of cloud computing. They may be read as sweep
coverage and nothing more.

**8. Double precision runs out before linearity does.** Nothing in this repo can solve closer
to linear than `β = 0.998`: at the loss-maximizing weight ratio the smallest optimal share is
`4e-192` of `C` there and exactly zero at `0.999`. The last stretch to the benchmark rests on
a closed form, corroborated against solved instances at `0.998` to `5e-04`.

---

## 10. Which of these conclusions are about proportional bidding, and which are about Scout

Everything above section 9 is a statement about one dataset. Sections 5–8 do not say which
of their findings would survive on other measured data, because nothing in Phases 1–6 could
tell. Phase 7 ran the same pipeline on two further measured datasets to find out —
[C3O](phase7_other_datasets.md) (Spark on EC2, five runs per configuration, 2–12 instances)
and [SPEC MPI2007](phase7_other_datasets.md) (13 MPI applications strong-scaled over 8–800
ranks, exponents reaching `β = 0.999`). The full findings are in
[`docs/phase7_other_datasets.md`](phase7_other_datasets.md) and
[`results/table_datasets.md`](../results/table_datasets.md); this section says only what it
changes about the claims made above.

**The headline triple stays a Scout result.** `0.37 % / 17.85 % / 6.88 %` is what this
project set out to measure, on the dataset the proposal names. Phase 7's numbers are
reported as their own datasets' and are never merged into it.

### What travels

| claim above | Phase 7 verdict |
|---|---|
| §5: the loss is demand withholding, and `p* < λ*` | holds on all three datasets |
| §5/§8: the loss-maximizing weights are one big user against `n−1` equals | **81 of 81** corroborated *common-exponent* cells across three datasets (59 Scout, 5 C3O, 17 SPEC); full-dimensional Nelder-Mead never improves on it. **Not** once the measured window is imposed: `k = 2` wins 2 of Scout's and 5 of C3O's 28 `window` cells, all at high `n` |
| §8: the ceiling rises with `n` toward 25 % | monotone in `n` on both new datasets |
| §6: `β` sets the magnitude | **confirmed quantitatively** — see below |
| §7: `0 ≤ L ≤ 0.25` on every instance | 160 687 further instances, zero violations |

### What is Scout's alone

**The magnitude.** The largest loss found tracks the steepest fit in the data: `17.85 %`
(Scout, cap `0.9398` on the configuration that produces it), `19.63 %` (C3O, `0.9894`),
**`22.01 %`** (SPEC MPI2007, `0.9986`) — 88.0 % of the bound. The per-dataset ceiling at a
*common* exponent equal to each dataset's steepest fit is `22.62 % / 23.42 % / 23.86 %`,
all at `n = 12` — a function of that one number, on two domains.

Section 8's decomposition, re-run per dataset
([`results/table_datasets.md`](../results/table_datasets.md)), says exactly how much of the
`+4.16` point rise from Scout to SPEC is `β`:

| dataset | configuration | `n` | `β` cap | found | gap | `n` def. | `β` def. | spread def. | search def. |
|---|---|---|---|---|---|---|---|---|---|
| `scout` | `m4.large` | 12 | 0.9398 | 17.85 % | 7.22 | 1.08 | **2.79** | 3.29 | 0.07 |
| `c3o` | `r4.2xlarge` | 12 | 0.9894 | 19.63 % | 5.37 | 1.08 | **0.51** | 3.79 | 0.00 |
| `spec_mpi2007` | `Discovery-…-E7-8837` | 11 | 0.9986 | 22.01 % | 3.00 | 1.18 | **0.07** | 1.74 | 0.02 |

**The `β` deficit collapses: `2.79 → 0.51 → 0.07` points.** That is the §8 attribution
confirmed by measurement instead of by synthetic construction — 2.72 of the 4.16 points.

**The exponent spread stays the binding obstacle, everywhere.** It is the largest of the
four deficits on all three datasets (`3.29 / 3.79 / 1.74`) and 71 % of C3O's entire
remaining gap. Give a dataset `β = 0.9986` and 11 users and 1.74 points still go to the
other ten users simply not being as steep as the steepest one. §8's largest term is the
general one.

**And the search deficits are ~0** — `0.07 / 0.00 / 0.02` points. The ambiguity §8 opened
with, *does 71 % mean the workloads get most of the way or only that the search did?*, is
answered the same way on three datasets: the workloads.

**The narrow measurement window.** The `6.88 %` of §7 was held down partly by Scout having
measured only 4–48 nodes. The extrapolation-free *ceilings* order exactly as the windows do:
`4.97 %` over C3O's 2–12 instances, `8.06 %` over Scout's 4–48 nodes, `14.85 %` over SPEC's
8–800 ranks. But the Phase 7 constrained *searches* fell 3.21 and 4.37 points short of their
own ceilings where Scout's fell 0.31 short, so C3O's `1.77 %` and SPEC's `10.48 %` are lower
bounds, not those datasets' answers.

**Two properties of §9's caveat list turned out to be Scout's too.** The fits carrying no
measurement-noise estimate is a property of Scout having one run per configuration; with
replicates, the ratio of the bootstrap to the OLS standard error of `β` is `0.34` on C3O and
`0.068` on SPEC — so the *power law*, not the measurement, is what limits `β`, and §9's fit-
error caveat is about functional form rather than noise. And §7's zero verification failures
is Scout's: C3O and SPEC drive 378 and 816 instances past double precision (an equilibrium
bid underflows to exactly zero) because their exponent spreads carry the share ratio as
`1/(1 − β)` across two orders of magnitude in `1 − β`. Those instances are marked with
`loss = nan` and excluded from every maximum — unknown, not zero.

---

## 11. What to run

```sh
./.venv/bin/python -m src.inventory          # Phase 1: schema + workload selection
./.venv/bin/python -m src.scout_data         # Phase 2: power-law fits + diagnostics
./.venv/bin/python -m src.central            # Phase 3: (P) by KKT, vs CVXPY
./.venv/bin/python -m src.nash               # Phase 4: the equilibrium, three solvers
./.venv/bin/python -m src.verify --selftest  # Phase 5: analytic anchors
./.venv/bin/python -m src.experiments --all  # Phase 5: every sweep        (~8 min)
./.venv/bin/python -m src.headroom --all     # Phase 6: the headroom search (~7 min)
./.venv/bin/python -m src.analysis --all     # Phase 6: the analysis
./.venv/bin/python -m src.figures            # every figure, from the CSVs alone
./.venv/bin/python -m pytest tests           # 697 tests                  (~3 min)
```

`make all` runs the lot in that order. Phase 7 is separate, because each of its datasets
needs its own fetch:

```sh
make data-c3o && make data-spec              # the two fetches (the second is ~35 min)
make phase7                                  # the Phase 7 fits
./.venv/bin/python -m src.experiments --all --dataset c3o
./.venv/bin/python -m src.headroom --search fitted_caps --search fitted_vectors \
    --search window --dataset c3o
```

See [`../README.md`](../README.md) for the data fetch and the repository map, and
[`phase7_other_datasets.md`](phase7_other_datasets.md) for the full Phase 7 command list.
