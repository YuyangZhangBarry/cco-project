"""Phase 5 step 24 and Phase 6 step 26: every figure and table, from the CSVs alone.

This module never solves anything. It reads ``results/*.csv`` -- the Phase 2 fit tables,
the Phase 5 sweep tables and the Phase 6 headroom and analysis tables -- and writes
``results/fig_*.png`` plus ``results/table_summary.md`` and ``results/table_headroom.md``.
That separation is deliberate: it is the plan's verification step 5 ("``python -m
src.figures`` regenerates every figure from the CSVs alone"), and it means a figure can
never disagree with the numbers in the write-up, since both come from the same files.

The figures, in the order steps 24 and 26 list them:

1. ``fig_fits``           -- fitted ``f_i`` against observed throughput, per workload
2. ``fig_allocations``    -- ``x_OPT`` vs ``x_NE`` for representative instances, against
                             each user's observed node-count range
3. ``fig_loss_n2``        -- the loss across the ``n = 2`` weight simplex (a curve per pair)
4. ``fig_loss_n3``        -- the loss across the ``n = 3`` weight simplex (ternary heatmaps)
5. ``fig_loss_vs_capacity`` -- the loss along the capacity axis
6. ``fig_loss_vs_n``      -- the loss against the number of users
7. ``fig_loss_vs_beta``   -- the family's ceiling against ``beta`` and against ``n``, with
                             the fitted exponents marked (Phase 6, step 26)
8. ``fig_summary``        -- the largest loss per sweep against the 25% reference line

**Design choices, so they are decisions rather than defaults.** Three categorical colors
at most per panel, in a fixed order, taken from a palette validated for colour-vision
deficiency at all-pairs separation; a single-hue light-to-dark ramp for the one
magnitude encoding (the ternary heatmaps); a reserved red for the 0.25 benchmark, which is
a threshold and not a series; every multi-series panel carries a legend, so identity is
never colour-alone; recessive hairline grids; and no panel anywhere has two ``y`` scales.
Every loss panel is drawn on the same ``[0, 0.26]`` axis with the benchmark line on it --
the comparison the project exists to make should not need the reader to check the tick
labels.

Usage:
    python -m src.figures             # all figures + results/table_summary.md
    python -m src.figures --only fits allocations
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # a file-writing backend; no display is involved
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# -- palette -------------------------------------------------------------------
#
# Light surface only: these are static figures rendered into a document, so the one
# surface they will ever sit on is known and committing to it is better than a hedge.

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

#: Categorical slots, assigned in this fixed order and never cycled. Only the first three
#: are used, which is the set that clears the all-pairs colour-vision gates (worst pair
#: CVD dE 9.2, normal-vision dE 24.0 on this surface); a panel that would need a fourth
#: series is drawn as small multiples instead.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")

#: Reserved, not a series: the Johari-Tsitsiklis 25% line. It always ships with its own
#: text label, so the colour alone never carries the meaning.
BENCHMARK_COLOR = "#d03b3b"

#: The unhighlighted members of a family of curves -- present for context, recessive on
#: purpose, and never in a series colour.
CONTEXT = "#c9c8c2"

#: Single-hue sequential ramp (blue, light to dark) for the one magnitude encoding.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "viz_blue",
    ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
     "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"],
)

#: Every loss panel shares this axis, with the benchmark line drawn on it.
BENCHMARK = 0.25
LOSS_YLIM = (0.0, 0.26)

RC = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "text.color": INK, "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "xtick.labelcolor": INK_SECONDARY, "ytick.labelcolor": INK_SECONDARY,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "lines.markersize": 4.0,
    "legend.frameon": False, "legend.fontsize": 8.0, "legend.handlelength": 1.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
}


def _read(name: str, required: bool = True) -> pd.DataFrame | None:
    """Read ``results/<name>.csv``, or its gzipped form if that is what was written.

    :mod:`src.experiments` gzips its large grid sweeps; ``pandas`` decompresses by
    extension, so the only thing that changes here is which of the two names to look for.
    """
    for suffix in (".csv", ".csv.gz"):
        path = RESULTS / f"{name}{suffix}"
        if path.exists():
            return pd.read_csv(path)
    if required:
        raise FileNotFoundError(
            f"results/{name}.csv (or .csv.gz) is missing. Run "
            f"`python -m src.scout_data` (Phase 2), "
            f"`python -m src.experiments --all` (Phase 5), "
            f"`python -m src.headroom --all` and `python -m src.analysis --all` "
            f"(Phase 6) first: this module only reads CSVs, it does not solve anything."
        )
    return None


def _benchmark_line(ax: plt.Axes, label: bool = True, where: float = 0.02) -> None:
    """The 25% reference line, labelled in words so the colour is never load-bearing."""
    ax.axhline(BENCHMARK, color=BENCHMARK_COLOR, linewidth=1.2, linestyle=(0, (5, 3)),
               zorder=1.5)
    if label:
        ax.text(where, BENCHMARK - 0.006, "25% worst-case bound (Johari & Tsitsiklis)",
                transform=ax.get_yaxis_transform(), ha="left", va="top",
                color=BENCHMARK_COLOR, fontsize=7.0)


def _loss_axis(ax: plt.Axes, ylabel: str = "efficiency loss  L = 1 - W(x_NE)/W(x_OPT)"
               ) -> None:
    ax.set_ylim(*LOSS_YLIM)
    ax.set_yticks(np.arange(0.0, 0.26, 0.05))
    ax.set_yticklabels([f"{v:.0%}" for v in np.arange(0.0, 0.26, 0.05)])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def _plain_log_ticks(ax: plt.Axes, axis: str = "both") -> None:
    """Plain numbers on a log axis, and no labels on the minor ticks.

    Matplotlib labels log *minor* ticks whenever a decade is not fully spanned, which on
    these narrow ranges collides with the major labels into an unreadable smear. The minor
    ticks themselves are kept -- they carry the log grid -- only their labels go.
    """
    for which, obj in (("x", ax.xaxis), ("y", ax.yaxis)):
        if axis not in ("both", which):
            continue
        obj.set_minor_formatter(NullFormatter())
        fmt = ScalarFormatter()
        fmt.set_scientific(False)
        obj.set_major_formatter(fmt)


def _legend_under_benchmark(ax: plt.Axes, **kwargs) -> None:
    """Legend in the upper-left, dropped clear of the 25% line's own text label."""
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), **kwargs)


def _save(fig: plt.Figure, name: str) -> Path:
    path = RESULTS / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote results/{path.name} ({path.stat().st_size / 1024:.0f} KB)")
    return path


# -- 1: the fits ---------------------------------------------------------------


def fig_fits(vm_type: str = "r4.large") -> Path:
    """Small multiples: the normalized shape ``f_i`` against the measured throughput.

    One panel per workload, log-log, where the power law is a straight line -- so the
    panel shows the fit *and* its residual structure at once. Two series, shared legend.
    Inadmissible profiles (``beta`` outside ``(0,1)``) are drawn too, marked in the title,
    because excluding them silently is exactly what Phase 2 refused to do.
    """
    obs = _read("fit_observed_vs_fitted")
    diag = _read("fit_diagnostics")
    obs = obs[obs["vm_type"] == vm_type]
    diag = diag[diag["vm_type"] == vm_type].set_index("label")
    labels = sorted(obs["label"].unique())
    if not labels:
        raise ValueError(f"no fitted profiles for vm_type={vm_type!r} in the CSVs")

    ncol = 4
    nrow = int(np.ceil(len(labels) / ncol))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.1 * nrow),
                                 squeeze=False)
        for ax, label in zip(axes.ravel(), labels):
            sub = obs[obs["label"] == label].sort_values("nodes")
            row = diag.loc[label]
            beta, r_ref = float(row["beta"]), float(row["r_ref"])
            grid = np.geomspace(sub["nodes"].min(), sub["nodes"].max(), 100)
            ax.plot(grid, (grid / r_ref) ** beta, color=SERIES[1], zorder=2,
                    label=r"fitted $f_i(x)=(x/r_i)^{\beta_i}$")
            ax.plot(sub["nodes"], sub["f_observed"], "o", color=SERIES[0],
                    markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3,
                    label=r"measured $T_i(x)/T_i(r_i)$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([4, 8, 16, 32])
            ax.set_xticklabels(["4", "8", "16", "32"])
            # Most panels span well under a decade in y, so the automatic log locator
            # offers a single major tick ("1.0") and nothing else to read the scale by.
            ax.set_yticks([1, 2, 3, 4, 6, 8])
            _plain_log_ticks(ax, axis="y")
            ax.xaxis.set_minor_formatter(NullFormatter())
            flag = "" if bool(row["admissible"]) else "  [excluded]"
            ax.set_title(f"{label}\n" + rf"$\beta$ = {beta:.3f},  $R^2$ = "
                         rf"{row['r2']:.3f}{flag}", fontsize=7.5, loc="left")
            ax.grid(which="both", color=GRID, linewidth=0.5)
        for ax in axes.ravel()[len(labels):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            if ax.get_visible():
                ax.set_xlabel("nodes  $x$")
        for ax in axes[:, 0]:
            ax.set_ylabel("normalized throughput")
        handles, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, lab, loc="lower center", ncol=2,
                   bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f"Power-law valuation fits on {vm_type} "
                     f"(Scout multi-node measurements)", y=1.0, fontsize=10,
                     ha="left", x=0.0)
        fig.tight_layout()
        return _save(fig, "fig_fits")


# -- 2: the two allocations ----------------------------------------------------


#: How far outside the observed node-count range the allocation axis of
#: :func:`fig_allocations` extends, as a factor. Beyond this, a share is drawn as an
#: off-scale arrow at the axis edge and counted in the panel title. The maximum-loss
#: instances push a near-zero-weight user's share down to ``1e-53`` nodes; letting the
#: axis follow would compress every readable part of the figure into one pixel, and
#: silently clipping would misreport the allocation -- hence the explicit marker.
ALLOC_AXIS_PAD = 10.0


def fig_allocations() -> Path:
    """``x_OPT`` vs ``x_NE`` per user, against the node-count range each fit came from.

    One panel per representative instance. Shares are drawn in **nodes** on a log axis
    rather than as fractions of ``C``, which lets each user's observed range
    ``[min X_i, max X_i]`` be drawn behind its own row -- so the panel answers both "how
    does the equilibrium redistribute capacity" and "is the answer inside the data" at the
    same time, which is step 19's coverage question made visual.

    Every panel uses the same vertical pitch rather than stretching its users over the
    full panel height, so a two-user panel beside an eleven-user one stays comparable.
    """
    alloc = _read("exp_allocations")
    tags = list(dict.fromkeys(alloc["tag"]))
    rows_max = int(alloc.groupby("tag").size().max())
    # Four columns rather than three: with the common vertical pitch, a seventh panel
    # left alone on a third row is a block of empty space the height of eleven users.
    ncol = min(4, len(tags))
    nrow = int(np.ceil(len(tags) / ncol))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            nrow, ncol, squeeze=False,
            figsize=(4.2 * ncol, (0.30 * rows_max + 1.6) * nrow),
        )
        for ax, tag in zip(axes.ravel(), tags):
            sub = alloc[alloc["tag"] == tag].sort_values("beta").reset_index(drop=True)
            y = np.arange(len(sub))
            lo = float(sub["min_nodes"].min()) / ALLOC_AXIS_PAD
            hi = float(sub["max_nodes"].max()) * ALLOC_AXIS_PAD
            for k, r in sub.iterrows():
                ax.plot([r["min_nodes"], r["max_nodes"]], [k, k], color=CONTEXT,
                        linewidth=6.0, solid_capstyle="butt", zorder=1,
                        label="observed node-count range" if k == 0 else None)
                ax.plot([np.clip(r["x_opt"], lo, hi), np.clip(r["x_ne"], lo, hi)],
                        [k, k], color=AXIS, linewidth=0.9, zorder=2)
            off = 0
            for col, (marker, size, label) in zip(
                ("x_opt", "x_ne"),
                (("o", 4.0, "$x_{OPT}$  (centralized)"),
                 ("D", 3.6, "$x_{NE}$  (proportional bidding)")),
            ):
                k = 0 if col == "x_opt" else 1
                inside = sub[col].between(lo, hi)
                off += int((~inside).sum())
                ax.plot(sub.loc[inside, col], y[inside.to_numpy()], marker,
                        color=SERIES[k], markeredgecolor=SURFACE, markeredgewidth=0.8,
                        markersize=size, zorder=3, label=label)
                # Off-scale: an arrow at the edge, never a point silently moved inward.
                ax.plot(np.full((~inside).sum(), lo), y[(~inside).to_numpy()], "<",
                        color=SERIES[k], markeredgecolor=SURFACE, markeredgewidth=0.8,
                        markersize=5.0, zorder=3,
                        label="below the axis (share near zero)" if k == 0 and off else None)
            ax.set_yticks(y)
            ax.set_yticklabels([f"{r['label']}  ($\\beta$={r['beta']:.2f})"
                                for _, r in sub.iterrows()], fontsize=7.0)
            ax.set_ylim(rows_max - 0.5, -0.6)   # common pitch, rows anchored at the top
            ax.set_xscale("log")
            ax.set_xlim(lo, hi)
            _plain_log_ticks(ax, axis="x")
            ax.set_xlabel("allocation, in nodes")
            ax.grid(axis="y", visible=False)
            loss = float(sub["loss"].iloc[0])
            inside_n = int((sub["inside_opt"] & sub["inside_ne"]).sum())
            ax.set_title(
                f"{tag}\nn = {len(sub)}, C = {sub['capacity'].iloc[0]:g}, "
                f"L = {loss:.2%};  {inside_n}/{len(sub)} users inside their observed "
                f"range" + (f";  {off} share(s) off-scale" if off else ""),
                fontsize=7.5, loc="left")
        for ax in axes.ravel()[len(tags):]:
            ax.set_visible(False)
        handles, lab = [], []
        for ax in axes.ravel():
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in lab:
                    handles.append(h)
                    lab.append(l)
        fig.legend(handles, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle("Centralized optimum against the proportional-bidding equilibrium",
                     y=1.0, fontsize=10, ha="left", x=0.0)
        fig.tight_layout()
        return _save(fig, "fig_allocations")


# -- 3: the n = 2 simplex ------------------------------------------------------


def fig_loss_n2(highlight: int = 3) -> Path:
    """The loss across the ``n = 2`` weight simplex: one curve per workload pair.

    All pairs are drawn, which is the honest picture of the sweep; the ``highlight``
    pairs with the largest maximum are lifted into series colours and directly labelled,
    and the rest stay recessive. Colour follows the pair, not its rank within a redraw.
    """
    df = _read("exp_sweep_n2")
    best = df.groupby("labels")["loss"].max().sort_values(ascending=False)
    top = list(best.index[:highlight])

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        for pair, sub in df.groupby("labels"):
            if pair in top:
                continue
            sub = sub.sort_values("a1")
            ax.plot(sub["a1"], sub["loss"], color=CONTEXT, linewidth=0.8, zorder=2)
        ax.plot([], [], color=CONTEXT, linewidth=0.8,
                label=f"the other {df['labels'].nunique() - len(top)} pairs")
        for k, pair in enumerate(top):
            sub = df[df["labels"] == pair].sort_values("a1")
            ax.plot(sub["a1"], sub["loss"], color=SERIES[k], zorder=3,
                    label=pair.replace(";", "  vs  "))
            j = int(sub["loss"].to_numpy().argmax())
            ax.plot(sub["a1"].iloc[j], sub["loss"].iloc[j], "o", color=SERIES[k],
                    markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=4)
            # Staggered: the top pairs peak within a few tenths of a percent of each
            # other, so a common offset would stack the three labels on one another.
            ax.annotate(f"{sub['loss'].iloc[j]:.1%}",
                        (sub["a1"].iloc[j], sub["loss"].iloc[j]),
                        textcoords="offset points", xytext=(7, 4 + 11 * k),
                        fontsize=7.5, color=SERIES[k])
        _benchmark_line(ax)
        _loss_axis(ax)
        ax.set_xlim(0, 1)
        ax.set_xlabel("weight on the first workload,  $a_1$   (with $a_2 = 1 - a_1$)")
        ax.set_title(f"Efficiency loss across the $n = 2$ weight simplex\n"
                     f"{df['labels'].nunique()} workload pairs on "
                     f"{df['vm_types'].iloc[0]}, {len(df)} instances; largest found "
                     f"{df['loss'].max():.2%}", fontsize=9.5, loc="left")
        _legend_under_benchmark(ax, ncol=1)
        fig.tight_layout()
        return _save(fig, "fig_loss_n2")


# -- 4: the n = 3 simplex ------------------------------------------------------


def fig_loss_n3() -> Path:
    """Ternary heatmaps of the loss over the ``n = 3`` weight simplex.

    The one magnitude encoding in the set, so it gets the single-hue light-to-dark ramp.
    Each panel is the fine lattice on one triple, drawn in barycentric coordinates with
    its own maximum marked; the two panels share one scale so they can be compared, and
    the scale is annotated with where the 25% benchmark would sit.
    """
    df = _read("exp_sweep_n3_fine")
    triples = list(dict.fromkeys(df["labels"]))
    vmax = float(df["loss"].max())

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(triples), figsize=(4.8 * len(triples), 3.4),
                                 squeeze=False)
        fig.subplots_adjust(wspace=0.30, top=0.86, bottom=0.04)
        mesh = None
        for ax, triple in zip(axes.ravel(), triples):
            sub = df[df["labels"] == triple]
            a1, a2, a3 = (sub["a1"].to_numpy(), sub["a2"].to_numpy(),
                          sub["a3"].to_numpy())
            # Barycentric -> cartesian, with a_1 at the left corner, a_2 at the right,
            # a_3 at the apex.
            x = a2 + 0.5 * a3
            y = (np.sqrt(3.0) / 2.0) * a3
            tri = Triangulation(x, y)
            mesh = ax.tripcolor(tri, sub["loss"].to_numpy(), cmap=SEQUENTIAL,
                                vmin=0.0, vmax=vmax, shading="gouraud", zorder=2)
            corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
            ax.plot(corners[:, 0], corners[:, 1], color=AXIS, linewidth=0.8, zorder=3)
            j = int(sub["loss"].to_numpy().argmax())
            ax.plot(x[j], y[j], "o", color=BENCHMARK_COLOR, markeredgecolor=SURFACE,
                    markeredgewidth=0.9, zorder=4)
            # On a boxed background: the maximum sits in the darkest part of the ramp,
            # where unboxed secondary ink is unreadable.
            ax.annotate(f"max {sub['loss'].iloc[j]:.2%}\n"
                        f"a = ({a1[j]:.2f}, {a2[j]:.2f}, {a3[j]:.2f})",
                        (x[j], y[j]), textcoords="offset points", xytext=(8, -2),
                        fontsize=7.0, color=INK_SECONDARY,
                        bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.88,
                                  boxstyle="round,pad=0.25"))
            names = triple.split(";")
            for (cx, cy), name, ha, va, dx in zip(
                [(0, 0), (1, 0), (0.5, np.sqrt(3) / 2)], names,
                ["center", "center", "center"], ["top", "top", "bottom"], [0, 0, 0],
            ):
                ax.annotate(name, (cx, cy), textcoords="offset points",
                            xytext=(dx, -7 if va == "top" else 7), ha=ha, va=va,
                            fontsize=6.5, color=INK_SECONDARY)
            ax.set_axis_off()
            ax.set_aspect("equal")
            # Room for the corner labels, which are long workload names and would
            # otherwise run into the neighbouring panel.
            ax.set_xlim(-0.42, 1.42)
            ax.set_ylim(-0.26, np.sqrt(3) / 2 + 0.18)
            ax.set_title(f"$C$ = {sub['capacity'].iloc[0]:g}, {len(sub)} weight vectors",
                         fontsize=8.0)
        cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), fraction=0.03, pad=0.03)
        cbar.set_label("efficiency loss  $L$")
        cbar.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        cbar.outline.set_visible(False)
        fig.suptitle("Efficiency loss over the $n = 3$ weight simplex\n"
                     f"each corner is all the weight on one workload; "
                     f"the scale tops out at {vmax:.1%}, against the 25% bound",
                     y=1.02, fontsize=9.5, ha="left", x=0.0)
        return _save(fig, "fig_loss_n3")


# -- 5: the capacity axis ------------------------------------------------------


def fig_loss_vs_capacity() -> Path:
    """The loss along the capacity axis, one curve per fixed weight vector.

    Phase 4 proved ``L`` is *exactly* independent of ``C`` when all the exponents
    coincide, so what this figure measures is how much the spread of the fitted exponents
    actually buys -- which is why the curves are nearly flat and why the sweeps push on
    the weights instead.
    """
    df = _read("exp_sweep_capacity")
    cases = list(dict.fromkeys(df["note"]))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        for k, case in enumerate(cases[: len(SERIES)]):
            sub = df[df["note"] == case].sort_values("capacity")
            # The grid is dense enough that a marker per point reads as a dashed line;
            # thinning them, offset per series, keeps the two near-coincident curves apart.
            ax.plot(sub["capacity"], sub["loss"], color=SERIES[k], marker="o",
                    markersize=3.4, markevery=(k, 4), markeredgecolor=SURFACE,
                    markeredgewidth=0.6, zorder=3,
                    label=f"{case}  (spread "
                          f"{sub['loss'].max() - sub['loss'].min():.1e})")
        _benchmark_line(ax)
        _loss_axis(ax)
        ax.set_xscale("log")
        ax.set_xticks([44, 60, 100, 200, 300, 528])
        _plain_log_ticks(ax, axis="x")
        ax.set_xlabel("shared capacity  $C$  (VM-equivalent units;  "
                      "$C = n \\times$ nodes per user)")
        ax.set_title("Efficiency loss against capacity\n"
                     "flat by construction when the exponents coincide; the residual "
                     "tilt is the spread of the fitted $\\beta_i$",
                     fontsize=9.5, loc="left")
        _legend_under_benchmark(ax)
        fig.tight_layout()
        return _save(fig, "fig_loss_vs_capacity")


# -- 6: the number of users ----------------------------------------------------


def fig_loss_vs_n() -> Path:
    """The loss against ``n``: the largest found, the median over sampled weights, and
    the largest found with no extrapolation.

    Three series, which is the cap for all-pairs colour separation, and they answer
    different questions: the maximum is a search result, the median says what a typical
    sampled weight vector does, and the extrapolation-free maximum is the only one of the
    three that stays inside the measured node counts.
    """
    df = _read("exp_sweep_n_users")
    refine = _read("exp_refine", required=False)
    extra = _read("exp_sweep_extrapolation_search", required=False)

    by_n = df.groupby("n")["loss"].agg(["max", "median"]).reset_index()
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        ax.plot(by_n["n"], by_n["max"], color=SERIES[0], marker="o",
                markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3,
                label="largest found (weights sampled)")
        if refine is not None:
            sub = refine[(refine["refined_from"] == "n_users")
                         & (~refine["penalized_extrapolation"].astype(bool))]
            if len(sub):
                sub = sub.sort_values("n")
                ax.plot(sub["n"], sub["loss"], color=SERIES[0], marker="o",
                        markeredgecolor=SURFACE, markeredgewidth=0.8, linestyle="--",
                        zorder=3, label="largest found (weights refined)")
        ax.plot(by_n["n"], by_n["median"], color=SERIES[1], marker="s", markersize=3.4,
                markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3,
                label="median over sampled weight vectors")
        if extra is not None:
            ok = extra[extra["inside_observed_range"].astype(bool)]
            if len(ok):
                g = ok.groupby("n")["loss"].max().reset_index()
                ax.plot(g["n"], g["loss"], color=SERIES[2], marker="^", markersize=4.0,
                        markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3,
                        label="largest found with no extrapolation")
        _benchmark_line(ax)
        _loss_axis(ax)
        ax.set_xticks(sorted(df["n"].unique()))
        ax.set_xlabel("number of users  $n$")
        ax.set_title(f"Efficiency loss against the number of users\n"
                     f"{df['vm_types'].iloc[0]} workload subsets, {len(df)} instances",
                     fontsize=9.5, loc="left")
        _legend_under_benchmark(ax)
        fig.tight_layout()
        return _save(fig, "fig_loss_vs_n")


# -- 7: the ceiling against beta and n (Phase 6) -------------------------------


def fig_loss_vs_beta() -> Path:
    """Phase 6: the ceiling the valuation family admits, against ``beta`` and against ``n``.

    Two panels, because the family's supremum is approached along two limits and they are
    not interchangeable.

    *Left* -- the ``n = 2`` ceiling ``L_max(beta)`` from :mod:`src.analysis`' closed form,
    with the family's ceiling at ``n = 12`` (the largest workload set Scout offers) and at
    ``n = 100`` from :mod:`src.headroom`'s search. Every admissible fitted exponent is a
    rug mark underneath, so the reader can see where Scout's workloads actually sit: the
    rug stops well short of the right-hand edge, which is the whole ``beta`` story.

    *Right* -- the same ceiling against ``n`` at three exponents: the default instance
    type's cap, the steepest cap in the dataset, and the ``beta -> 1`` closed form. The
    third one is the ``1/4 - Theta(1/n)`` curve, and the gap between it and ``0.25`` at
    ``n = 12`` is the ``n`` deficit of the decomposition.

    The point marked on both panels is the largest loss found anywhere in this project.
    """
    curve = _read("exp_analysis")
    headroom = _read("exp_headroom")
    marks = _read("exp_analysis_fitted_betas", required=False)
    gap = _read("exp_analysis_gap", required=False)

    solved = headroom[headroom["source"] == "solved"]
    family = solved[solved["search"] == "family_ceiling"]
    limit = headroom[headroom["source"] == "closed_form"].sort_values("n")
    best = None if gap is None or not len(gap) else gap.sort_values(
        "loss_found", ascending=False).iloc[0]

    with plt.rc_context(RC):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.2))

        # -- left: against beta
        ax.plot(curve["beta"], curve["loss_max"], color=SERIES[0], linewidth=1.8,
                zorder=3, label="$n = 2$ ceiling (closed form)")
        for n, color, dash in ((12, SERIES[1], (0, (6, 2))), (100, SERIES[2], (0, (2, 2)))):
            sub = family[family["n"] == n].sort_values("beta_max")
            if len(sub):
                ax.plot(sub["beta_max"], sub["loss"], color=color, linewidth=1.5,
                        linestyle=dash, marker="o", markersize=2.8,
                        markeredgecolor=SURFACE, markeredgewidth=0.6, zorder=3,
                        label=f"$n = {n}$ ceiling (searched)")
        if marks is not None and len(marks):
            # A rug, not a fourth series: these are locations on the beta axis, and the
            # quantity they carry (which workload) is not a magnitude.
            ax.plot(marks["beta"], np.full(len(marks), 0.006), linestyle="none",
                    marker="|", markersize=7, color=INK_MUTED, zorder=2,
                    label=f"fitted exponents ({len(marks)} workloads)")
            top = marks["beta"].max()
            ax.annotate(f"steepest fit  $\\beta = {top:.3f}$",
                        xy=(top, 0.006), xytext=(top - 0.07, 0.045),
                        fontsize=7.0, color=INK_SECONDARY, ha="right",
                        arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8))
        if best is not None:
            ax.plot([best["beta_cap"]], [best["loss_found"]], marker="D", markersize=5,
                    color=INK, markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=4)
            ax.annotate(f"largest found: {best['loss_found']:.2%}\n"
                        f"({best['vm_type']}, $n = {int(best['n'])}$)",
                        xy=(best["beta_cap"], best["loss_found"]),
                        xytext=(0.47, best["loss_found"] + 0.018),
                        fontsize=7.0, color=INK_SECONDARY, ha="left",
                        arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8))
        _benchmark_line(ax)
        _loss_axis(ax)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel(r"power-law exponent  $\beta$  (common to all users)")
        ax.set_title("Ceiling against the exponent\n"
                     "largest loss found over the weight simplex",
                     fontsize=9.5, loc="left")
        _legend_under_benchmark(ax, fontsize=7.0)

        # -- right: against n
        # The default instance type's cap and the steepest cap in the dataset: the two
        # the text argues from, not the two extremes of an alphabetical list.
        fitted_caps = solved[solved["search"] == "fitted_caps"]
        default_cap = fitted_caps[fitted_caps["vm_type"] == "r4.large"]["beta_cap"]
        shown = [float(default_cap.iloc[0]) if len(default_cap) else None,
                 float(fitted_caps["beta_cap"].max()) if len(fitted_caps) else None]
        for cap, color, marker in zip(shown, (SERIES[0], SERIES[1]), ("o", "s")):
            if cap is None:
                continue
            sub = fitted_caps[fitted_caps["beta_cap"] == cap].sort_values("n")
            bx.plot(sub["n"], sub["loss"], color=color, linewidth=1.5, marker=marker,
                    markersize=3.4, markeredgecolor=SURFACE, markeredgewidth=0.8,
                    zorder=3, label=rf"$\beta \leq {cap:.4f}$")
        bx.plot(limit["n"], limit["loss"], color=SERIES[2], linewidth=1.6,
                linestyle=(0, (5, 2)), marker="^", markersize=3.4,
                markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3,
                label=r"$\beta \to 1$ limit (closed form)")
        if best is not None:
            bx.plot([int(best["n"])], [best["loss_found"]], marker="D", markersize=5,
                    linestyle="none", color=INK, markeredgecolor=SURFACE,
                    markeredgewidth=0.8, zorder=4, label="largest found")
        _benchmark_line(bx, label=False)   # the left panel already names the line
        _loss_axis(bx, ylabel="")
        bx.set_xscale("log")
        bx.set_xticks([2, 3, 5, 8, 12, 20, 50, 100])
        _plain_log_ticks(bx, axis="x")
        bx.set_xlabel("number of users  $n$")
        bx.set_title("Ceiling against the number of users\n"
                     "the benchmark needs $n \\to \\infty$ as well as $\\beta \\to 1$",
                     fontsize=9.5, loc="left")
        bx.legend(loc="lower right", fontsize=7.0, framealpha=0.9)

        fig.tight_layout()
        return _save(fig, "fig_loss_vs_beta")


# -- 8: the summary ------------------------------------------------------------


def fig_summary() -> Path:
    """The largest loss per sweep against the 0.25 reference line.

    A single series, so no legend box: the title names it. Values are direct-labelled,
    which is also the relief the palette's contrast check asks for.
    """
    df = _read("exp_summary").sort_values("max_loss")
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.8, 0.26 * len(df) + 1.8))
        y = np.arange(len(df))
        ax.barh(y, df["max_loss"], height=0.62, color=SERIES[0], zorder=3)
        for k, (_, r) in enumerate(df.iterrows()):
            ax.text(float(r["max_loss"]) + 0.004, k,
                    f"{r['max_loss']:.2%}   (n={int(r['argmax_n'])}, "
                    f"{r['instances']} instances)",
                    va="center", fontsize=7.0, color=INK_SECONDARY)
        ax.axvline(BENCHMARK, color=BENCHMARK_COLOR, linewidth=1.2,
                   linestyle=(0, (5, 3)), zorder=2)
        # Anchored at the bottom: the top bar is the longest, and its value label runs
        # right into this text if the annotation sits at the top of the axis.
        ax.text(BENCHMARK - 0.005, -0.3, "25% worst-case bound\n(Johari & Tsitsiklis)",
                ha="right", va="bottom", color=BENCHMARK_COLOR, fontsize=7.0)
        ax.set_yticks(y)
        ax.set_yticklabels(df["sweep"], fontsize=7.5)
        ax.set_xlim(0, 0.30)
        ax.set_xticks(np.arange(0, 0.31, 0.05))
        ax.set_xticklabels([f"{v:.0%}" for v in np.arange(0, 0.31, 0.05)])
        ax.set_xlabel("largest efficiency loss found in the sweep")
        ax.grid(axis="y", visible=False)
        ax.set_title("Largest efficiency loss found per sweep, against the 25% bound\n"
                     "a search over tested instances, not a proved worst case",
                     fontsize=9.5, loc="left")
        fig.tight_layout()
        return _save(fig, "fig_summary")


# -- the summary table ---------------------------------------------------------


def table_summary() -> Path:
    """``results/table_summary.md``: the headline numbers and the per-sweep table.

    Markdown rather than another CSV, because this is the table the write-up quotes; it is
    generated so that it cannot drift from ``exp_summary.csv`` and ``exp_headline.csv``.
    """
    summary = _read("exp_summary")
    head = _read("exp_headline", required=False)
    lines = [
        "# Phase 5 results",
        "",
        "Generated by `python -m src.figures` from `results/exp_*.csv`. Do not edit.",
        "",
    ]
    if head is not None:
        lines += [
            "## Headline",
            "",
            "| | loss | % of the 25% bound | instances considered | extrapolation-free |",
            "|---|---|---|---|---|",
        ]
        for _, r in head.iterrows():
            if not np.isfinite(r["loss"]):
                lines.append(f"| {r['headline']} | none found | | "
                             f"{int(r['instances_considered'])} | |")
                continue
            lines.append(
                f"| {r['headline']} | **{r['loss']:.4f}** = {r['loss_pct']:.2f}% | "
                f"{r['fraction_of_benchmark']:.1%} | "
                f"{int(r['instances_considered'])} | "
                f"{'yes' if bool(r['inside_observed_range']) else 'no'} |"
            )
        lines += [""]
        for _, r in head.iterrows():
            if not np.isfinite(r["loss"]):
                continue
            lines += [
                f"**{r['headline']}** -- {r['what']}.",
                "",
                f"- `n = {int(r['n'])}`, `C = {r['capacity']:g}` "
                f"({r['capacity_per_user']:g} nodes/user), instance type "
                f"`{r['vm_types']}`, sweep `{r['sweep']}`"
                + (f" ({r['note']})" if isinstance(r["note"], str) and r["note"] else ""),
                f"- workloads: `{r['labels']}`",
                f"- exponents: `{r['betas']}`",
                f"- weights: `{r['weights']}`",
                f"- coverage: `{r['coverage_opt']:.2f}` of users inside their observed "
                f"node-count range at `x_OPT`, `{r['coverage_ne']:.2f}` at `x_NE`",
                f"- shares: `x_OPT` spans `{r['share_opt_min']:.3g}` to "
                f"`{r['share_opt_max']:.3g}` of `C`; `x_NE` spans "
                f"`{r['share_ne_min']:.3g}` to `{r['share_ne_max']:.3g}`",
                "",
            ]

    lines += [
        "## Per-sweep maxima",
        "",
        "| sweep | instances | max L | % of bound | median L | argmax n | "
        "coverage at argmax | all within 25% | verification failures |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summary.sort_values("max_loss", ascending=False).iterrows():
        lines.append(
            f"| `{r['sweep']}` | {int(r['instances'])} | **{r['max_loss']:.4f}** | "
            f"{r['max_loss_over_benchmark']:.1%} | {r['median_loss']:.4f} | "
            f"{int(r['argmax_n'])} | {r['argmax_coverage_both']:.2f} | "
            f"{'yes' if bool(r['all_within_benchmark']) else '**NO**'} | "
            f"{int(r['verification_failures'])} |"
        )
    lines += [
        "",
        f"Total instances evaluated: **{int(summary['instances'].sum())}**; "
        f"verification failures: **{int(summary['verification_failures'].sum())}**; "
        f"all losses inside `[0, 0.25]`: "
        f"**{bool(summary['all_within_benchmark'].all())}**.",
        "",
        "Every maximum above is the largest loss among the **tested** instances -- a",
        "search over a finite set of weight vectors, workload subsets, capacities and",
        "instance types, not a proof of a worst case. The 25% is the proved bound.",
        "",
    ]
    path = RESULTS / "table_summary.md"
    path.write_text("\n".join(lines))
    print(f"  wrote results/{path.name} ({path.stat().st_size / 1024:.0f} KB)")
    return path


def table_headroom() -> Path:
    """``results/table_headroom.md``: the Phase 6 headroom and gap tables.

    Separate from ``table_summary.md``, which is the Phase 5 record. Same rule: generated,
    never hand-edited, so the explanation cannot quote a number that no artifact holds.
    """
    headroom = _read("exp_headroom")
    gap = _read("exp_analysis_gap", required=False)
    curve = _read("exp_analysis", required=False)
    solved = headroom[headroom["source"] == "solved"]
    limit = headroom[headroom["source"] == "closed_form"].sort_values("n")

    lines = [
        "# Phase 6 results: headroom and analysis",
        "",
        "Generated by `python -m src.figures` from `results/exp_headroom.csv` and",
        "`results/exp_analysis*.csv`. Do not edit.",
        "",
        "Every maximum here is the **largest loss found** among the tested instances of the",
        "valuation family -- a search, not a proved worst case. The only proved bound is the",
        f"{BENCHMARK:.0%} of Johari & Tsitsiklis (2004).",
        "",
        "## What the family admits",
        "",
        "| search | instances | largest found | % of the bound | at n | at beta |",
        "|---|---|---|---|---|---|",
    ]
    for name, sub in solved.groupby("search", sort=True):
        best = sub.loc[sub["loss"].idxmax()]
        lines.append(
            f"| `{name}` | {len(sub)} | **{best['loss']:.4f}** = {100 * best['loss']:.2f}% "
            f"| {best['loss'] / BENCHMARK:.1%} | {int(best['n'])} | "
            f"{best['beta_min']:.4f}-{best['beta_max']:.4f} |"
        )
    lines += [
        "",
        "## The beta -> 1 ceiling, in closed form",
        "",
        "`M(n, 1) = m t / [(1 + t)(m(1 + t) + 1)]` with `t = sqrt(1 + 1/m)`, `m = n - 1`,",
        "attained at weight ratio `R* = 1 + t`. It rises to `1/4` as `1/4 - Theta(1/n)`.",
        "",
        "| n | R* | M(n, 1) | % of the bound | largest found at beta <= 0.998 |",
        "|---|---|---|---|---|",
    ]
    at_max_beta = solved[solved["search"] == "family_ceiling"]
    beta_top = at_max_beta["beta_max"].max() if len(at_max_beta) else float("nan")
    for _, r in limit.iterrows():
        sub = at_max_beta[(at_max_beta["n"] == r["n"])
                          & (at_max_beta["beta_max"] == beta_top)]
        solved_at = f"{float(sub['loss'].iloc[0]):.4f}" if len(sub) else ""
        lines.append(
            f"| {int(r['n'])} | {r['weight_ratio']:.6f} | **{r['loss']:.4f}** | "
            f"{r['loss'] / BENCHMARK:.1%} | {solved_at} |"
        )

    if gap is not None and len(gap):
        lines += [
            "",
            "## The gap to the bound, decomposed",
            "",
            "Four non-overlapping pieces, in percentage points of loss, summing to",
            f"`{BENCHMARK:.0%} - L_found` by construction (`residual` is that identity's",
            "residual):",
            "",
            "| instance type | n | beta cap | largest found | n deficit | beta deficit | "
            "beta-spread deficit | search deficit | residual |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in gap.sort_values("loss_found", ascending=False).iterrows():
            lines.append(
                f"| `{r['vm_type']}` | {int(r['n'])} | {r['beta_cap']:.4f} | "
                f"**{100 * r['loss_found']:.2f}%** | {100 * r['n_deficit']:.2f} | "
                f"{100 * r['beta_deficit']:.2f} | "
                f"{100 * r['beta_spread_deficit']:.2f} | "
                f"{100 * r['search_deficit']:.2f} | {r['residual']:.1e} |"
            )
    if curve is not None and len(curve):
        lines += [
            "",
            "## The n = 2 ceiling against the exponent",
            "",
            "| beta | exponent gap 1/[(1-b)(2-b)] | L_max(beta) | % of the bound |",
            "|---|---|---|---|",
        ]
        for beta in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
            r = curve.iloc[int((curve["beta"] - beta).abs().idxmin())]
            lines.append(
                f"| {r['beta']:.3f} | {r['exponent_gap']:.2f} | "
                f"**{r['loss_max']:.4f}** | {r['loss_max'] / BENCHMARK:.1%} |"
            )
        lines.append(
            f"| 1 (limit) | infinite | **{curve['linear_limit'].iloc[0]:.4f}** "
            f"| {curve['linear_limit'].iloc[0] / BENCHMARK:.1%} |"
        )
    lines.append("")
    path = RESULTS / "table_headroom.md"
    path.write_text("\n".join(lines))
    print(f"  wrote results/{path.name} ({path.stat().st_size / 1024:.0f} KB)")
    return path


# -- Phase 7: the three datasets side by side ----------------------------------


#: The Phase 7 datasets, as ``(dataset key, artifact prefix, fit-diagnostics stem)``.
#: Scout's prefix is empty -- its artifacts keep the names Phase 5 gave them.
DATASET_ARTIFACTS = (
    ("scout", "", "fit_diagnostics"),
    ("c3o", "c3o_", "c3o_fit_diagnostics"),
    ("spec_mpi2007", "spec_", "spec_fit_diagnostics"),
)


def _n2_ceiling_at(curve: pd.DataFrame, beta: float) -> float:
    """``L_max(beta)`` for ``n = 2``, read off the Phase 6 curve by linear interpolation.

    The closed form lives in :func:`src.analysis.n2_ceiling`, which solves; this module
    may not import anything that solves (a test asserts that structurally), so the
    committed curve ``results/exp_analysis.csv`` is the source.

    Interpolating linearly in ``beta`` on that 67-point grid, measured against the exact
    closed form at 80 values spanning ``0.02`` to ``0.9999``: max absolute error
    ``1.5e-05`` (at ``beta = 0.652``, where the grid is coarsest), median ``5.3e-07``.
    Interpolating in ``log(1 - beta)`` instead is 8x worse overall (``1.2e-04``) despite
    being better near 1, because the committed grid is already dense there. At four
    significant figures of a percentage the error is invisible either way; it is measured
    here so that stays true if the curve's grid is ever thinned.
    """
    c = curve.dropna(subset=["beta", "loss_max"]).sort_values("beta")
    if not len(c) or not (c["beta"].min() <= beta <= c["beta"].max()):
        return float("nan")
    return float(np.interp(beta, c["beta"].to_numpy(), c["loss_max"].to_numpy()))


def table_datasets() -> Path:
    """``results/table_datasets.md``: the headline triple on each measured dataset.

    Phase 7's whole output in one table. It exists because the three rows of the headline
    answer different questions on different data, and quoting one dataset's number next to
    another's without the exponent that produced it is exactly the comparison that
    misleads: Phase 6 showed the loss is driven by ``beta``, by ``n`` and by the *spread*
    of the exponents, so every row here carries all three.

    Scout is the proposal's dataset and its numbers are the project's headline. The other
    two are reported as their own, never merged in. Datasets whose artifacts are absent
    are listed as not run rather than silently omitted.
    """
    curve = _read("exp_analysis", required=False)
    rows, missing = [], []
    for key, prefix, diag_stem in DATASET_ARTIFACTS:
        head = _read(f"{prefix}exp_headline", required=False)
        diag = _read(diag_stem, required=False)
        if head is None or diag is None or not len(head):
            missing.append(key)
            continue
        by = head.set_index("headline")
        if "baseline_equal_weights" not in by.index:
            missing.append(key)
            continue
        base = by.loc["baseline_equal_weights"]
        hw = str(base["vm_types"])
        # The exponents of the set the sweeps actually ran on, taken off the baseline row
        # rather than from the fit table: on C3O the admissible set is 76 profiles and
        # `stratified_subset` capped it to 12, so the fit table would describe a different
        # set from the one every loss below was measured on.
        betas = pd.Series([float(b) for b in str(base["betas"]).split(";")])
        ok = diag[diag["admissible"]]
        on_hw = ok[ok["vm_type"] == hw] if (ok["vm_type"] == hw).any() else ok
        swept = on_hw[on_hw["beta"].round(6).isin(betas.round(6))]
        nodes = swept if len(swept) else on_hw
        gap = _read(f"{prefix}exp_analysis_gap", required=False)
        gap_row = (gap.sort_values("loss_found", ascending=False).iloc[0].to_dict()
                   if gap is not None and len(gap) else None)
        hr = _read(f"{prefix}exp_headroom", required=False)
        ceil_caps = ceil_window = float("nan")
        if hr is not None and len(hr):
            solved = hr[hr["source"] == "solved"] if "source" in hr else hr
            found = {}
            for name in ("fitted_caps", "window", "fitted_vectors"):
                sub = solved[solved["search"] == name]
                found[name] = float(sub["loss"].max()) if len(sub) else float("nan")
            ceil_caps = found["fitted_caps"]
            ceil_window = found["window"]
            ceil_vectors = found["fitted_vectors"]
        else:
            ceil_vectors = float("nan")
        rows.append({
            "dataset": key,
            "hardware": hw,
            "gap": gap_row,
            "ceiling_caps": ceil_caps,
            "ceiling_window": ceil_window,
            "ceiling_vectors": ceil_vectors,
            "users": int(base["n"]),
            "admissible": len(on_hw),
            "beta_median": float(betas.median()),
            "beta_max": float(betas.max()),
            "beta_spread": float(betas.max() - betas.min()),
            "range": f"{int(nodes['min_nodes'].min())}-{int(nodes['max_nodes'].max())}",
            "equal_weights": _headline_loss(by, "baseline_equal_weights"),
            "largest": _headline_loss(by, "largest_overall"),
            "largest_hw": (str(by.loc["largest_overall", "vm_types"])
                           if "largest_overall" in by.index else ""),
            "no_extrapolation": _headline_loss(by, "largest_no_extrapolation"),
            "n2_ceiling_at_beta_max": (_n2_ceiling_at(curve, float(betas.max()))
                                       if curve is not None else float("nan")),
            "unrepresentable": (int(by["unrepresentable_excluded"].max())
                                if "unrepresentable_excluded" in by.columns else 0),
            "instances": int(by["instances_considered"].max()),
        })
    frame = pd.DataFrame(rows)

    lines = [
        "# The headline triple on each measured dataset",
        "",
        "Generated by `python -m src.figures --only table_datasets` from "
        "`results/*_exp_headline.csv` and `results/*fit_diagnostics.csv`. Never "
        "hand-edited.",
        "",
        "**Scout is the proposal's dataset and its row is the project's headline.** The "
        "other two rows are Phase 7: the same pipeline on other measured data, reported "
        "as their own numbers and never merged into Scout's.",
        "",
        "| dataset | hardware | n swept | beta median | beta max | measured range | "
        "equal weights | largest found | no extrapolation |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        n_swept = (f"{r['users']}" if r["users"] == r["admissible"]
                   else f"{r['users']} of {r['admissible']}")
        lines.append(
            f"| `{r['dataset']}` | `{r['hardware']}` | {n_swept} | "
            f"{r['beta_median']:.3f} | {r['beta_max']:.3f} | "
            f"{r['range']} | {_pct(r['equal_weights'])} | **{_pct(r['largest'])}** | "
            f"{_pct(r['no_extrapolation'])} |"
        )
    lines += [
        "",
        f"The benchmark is **{100 * BENCHMARK:.0f}%** (Johari & Tsitsiklis 2004). "
        "Every maximum is the largest loss among the **tested** instances -- a search, "
        "not a proved worst case.",
        "",
        "`n swept`, `beta` and `measured range` describe the **default** hardware "
        "configuration -- the one the baseline and the weight sweeps run on. Where `n "
        "swept` is smaller than the admissible count, `experiments.stratified_subset` "
        "capped the set so that a cross-dataset comparison is not also a comparison of "
        "`n` (see `MAX_USERS`).",
        "",
        "`largest found` ranges over **every** configuration the sweeps touched, not only "
        "the default one, so it may come from a steeper configuration than the `beta "
        "max` column shows. Where it did:",
        "",
    ] + [
        f"- `{r['dataset']}`: {_pct(r['largest'])} on `{r['largest_hw']}`"
        + ("  (the default configuration)" if r["largest_hw"] == r["hardware"] else "")
        for r in rows
    ] + [
        "",
        "`largest found` is each dataset's **Phase 5** search; the `fitted_vectors` "
        "column of the ceiling table below is the independent re-search of the same "
        "workload sets, and where it is larger it is the better number. For Scout that "
        "is the **17.85%** the project quotes, found at the `m4.large` fitted exponents "
        "(`results/table_headroom.md`), with the `17.78%` here quoted alongside it.",
        "",
    ]
    lines += [
        "",
        "## What each dataset's own ceiling admits",
        "",
        "The same question Phase 6 asked of Scout, asked of each dataset: how much of the "
        "gap to the bound is the *search's* and how much is the *data's*. All three "
        "columns come from `results/*exp_headroom.csv`.",
        "",
        "- **`fitted_vectors`** re-searches each configuration's *actual* fitted exponent "
        "vector over the weight simplex. This is the honest \"largest loss found\" for "
        "that dataset.",
        "- **`fitted_caps`** puts every user at a **common** exponent equal to that "
        "dataset's steepest fit, searched up to `n = 12`. This is the dataset's own "
        "ceiling, and the number the Phase 5 maximum should be read against.",
        "- **`window`** is `fitted_caps` with every share of both allocations held inside "
        "that dataset's measured range, with the exponents free below the cap.",
        "",
        "| dataset | Phase 5 largest | re-searched (`fitted_vectors`) | at the exponent "
        "caps (`fitted_caps`) | % of bound | no extrapolation | its ceiling (`window`) | "
        "slack |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        slack_b = (r["ceiling_window"] - r["no_extrapolation"]
                   if np.isfinite(r["ceiling_window"]) else float("nan"))
        pct = (f"{100 * r['ceiling_caps'] / BENCHMARK:.1f}%"
               if np.isfinite(r["ceiling_caps"]) else "--")
        lines.append(
            f"| `{r['dataset']}` | {_pct(r['largest'])} | "
            f"**{_pct(r['ceiling_vectors'])}** | {_pct(r['ceiling_caps'])} | {pct} | "
            f"{_pct(r['no_extrapolation'])} | {_pct(r['ceiling_window'])} | "
            f"{_pts(slack_b)} |"
        )
    lines += [
        "",
        "## Why the loss lands where it does — the gap to 25%, decomposed",
        "",
        "`src/analysis.py` splits `25% - L_found` into four non-overlapping deficits that "
        "sum to the gap by construction (`residual` is that identity's residual, and it "
        "is zero on every row). Read from `results/*exp_analysis_gap.csv`; the row shown "
        "per dataset is its worst case, i.e. the configuration with the largest loss "
        "found.",
        "",
        "| dataset | configuration | n | beta cap | largest found | gap to 25% | `n` "
        "deficit | `beta` deficit | **spread** deficit | search deficit |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        g = r.get("gap")
        if g is None:
            lines.append(
                f"| `{r['dataset']}` | not run | | | | | | | | |")
            continue
        lines.append(
            f"| `{r['dataset']}` | `{g['vm_type']}` | {int(g['n'])} | "
            f"{g['beta_cap']:.4f} | **{_pct(g['loss_found'])}** | "
            f"{_pts(g['total_gap'])} | {_pts(g['n_deficit'])} | "
            f"{_pts(g['beta_deficit'])} | **{_pts(g['beta_spread_deficit'])}** | "
            f"{_pts(g['search_deficit'])} |"
        )
    lines += [
        "",
        "- **`n` deficit** `= 25% - M(n, 1)`: the bound needs `n -> inf`, and the dataset "
        "supplies only as many admissible workloads as it has.",
        "- **`beta` deficit** `= M(n, 1) - M(n, beta_cap)`: the bound needs `beta -> 1`, "
        "and the steepest fit in the data is below it. **This is the term that collapses "
        "as the data gets steeper** -- it is the Phase 6 claim Phase 7 was built to test.",
        "- **spread deficit** `= M(n, beta_cap) - L_found`: a real workload set is not `n` "
        "copies of its steepest member. On every dataset this is the largest term, and it "
        "is the one neither the experiments nor the ceiling could have shown alone.",
        "- **search deficit** `= L_fitted_vectors - L_phase5`: what the Phase 5 sweep "
        "missed, which the independent re-search then found.",
        "",
        "`fitted_vectors` re-searches the **same** workload set from a different "
        "starting procedure (structured subsets of the steepest users, not a Dirichlet "
        "sample), so its agreement with the Phase 5 column is evidence about the two "
        "searches rather than about shared code. Where the two agree to a few parts in "
        "`1e4` or better, that dataset's search was effectively exhaustive.",
        "",
        "`slack` is the constrained ceiling minus the constrained measurement, in "
        "percentage points. Small slack means the extrapolation-free sweep was close to "
        "exhaustive; large slack means it fell short and its number must be read as a "
        "lower bound on that dataset's own constrained ceiling, not as its answer.",
        "",
        "The ceiling at the exponent caps is **not** a bound on the dataset: it puts every "
        "user at the steepest exponent measured, which no real workload set is. That is "
        "the Phase 6 finding the `beta-spread` term of the gap decomposition names -- a "
        "real workload set is not twelve copies of its steepest member.",
        "",
    ]
    if any(r["unrepresentable"] for r in rows):
        lines += [
            "Instances marked **unrepresentable** were excluded from every maximum: "
            "double precision could not represent them (an equilibrium bid underflows to "
            "exactly zero), so their loss is *unknown*, not zero. Counts: "
            + ", ".join(f"`{r['dataset']}` {r['unrepresentable']}" for r in rows) + ".",
            "",
        ]
    if missing:
        lines += [
            "Not run (no artifacts): " + ", ".join(f"`{m}`" for m in missing)
            + ". Fetch the dataset (`make data-c3o`, `make data-spec`) and run "
            "`python -m src.experiments --all --dataset <name>`.",
            "",
        ]
    path = RESULTS / "table_datasets.md"
    path.write_text("\n".join(lines))
    print(f"  wrote results/{path.name} ({path.stat().st_size / 1024:.0f} KB)")
    return path


def _headline_loss(by: pd.DataFrame, name: str) -> float:
    return float(by.loc[name, "loss"]) if name in by.index else float("nan")


def _pct(value: float) -> str:
    return "not run" if not np.isfinite(value) else f"{100 * value:.2f}%"


def _pts(value: float) -> str:
    return "--" if not np.isfinite(value) else f"{100 * value:+.2f}"


FIGURES = {
    "fits": fig_fits,
    "allocations": fig_allocations,
    "loss_n2": fig_loss_n2,
    "loss_n3": fig_loss_n3,
    "loss_vs_capacity": fig_loss_vs_capacity,
    "loss_vs_n": fig_loss_vs_n,
    "loss_vs_beta": fig_loss_vs_beta,
    "summary": fig_summary,
    "table": table_summary,
    "table_headroom": table_headroom,
    "table_datasets": table_datasets,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES),
                    help="generate only these (default: all)")
    args = ap.parse_args()
    names = args.only or list(FIGURES)
    print(f"Phase 5 -- figures from results/*.csv: {', '.join(names)}")
    for name in names:
        FIGURES[name]()


if __name__ == "__main__":
    main()
