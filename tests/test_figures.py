"""Phase 5 step 24 and Phase 6 step 26: the figures and the generated tables.

What is worth testing about a plotting module is not what it looks like -- that is checked
by opening the files -- but the properties the plan actually asks for:

* **"regenerates every figure from the CSVs alone"** (verification step 5), for the
  Phase 6 figure and table as much as for the Phase 5 ones. Tested by
  copying only ``results/*.csv`` into a scratch directory, pointing the module at it, and
  regenerating everything there. A figure that secretly needed a solver, the Scout
  download, or a non-CSV artefact fails. The module's imports are checked too, so the
  independence is structural and not accidental.
* **The palette is the documented one**, in the documented order, with the benchmark
  colour reserved and distinct from every series slot -- the property the colour-vision
  validation was run against.
* **A missing CSV produces an actionable error**, not a ``KeyError`` three frames deep.
* **The generated table agrees with its sources**, since it is the table the write-up
  quotes.
"""

from __future__ import annotations

import shutil

import pandas as pd
import pytest

from src import figures as F

#: Both spellings: :mod:`src.experiments` gzips its large grid sweeps, and a fixture that
#: copied only the plain ``.csv`` files would "prove" the figures regenerate from CSVs
#: alone while quietly leaving out the ones that carry most of the data.
RESULT_CSVS = sorted((F.ROOT / "results").glob("*.csv")) + sorted(
    (F.ROOT / "results").glob("*.csv.gz"))


@pytest.fixture
def csv_only(tmp_path, monkeypatch):
    """A scratch ``results/`` holding the CSVs and nothing else."""
    if not RESULT_CSVS:
        pytest.skip("no results/*.csv committed yet; run the Phase 2 and 5 CLIs first")
    out = tmp_path / "results"
    out.mkdir()
    for path in RESULT_CSVS:
        shutil.copy(path, out / path.name)
    monkeypatch.setattr(F, "RESULTS", out)
    return out


# -- the "from CSVs alone" property --------------------------------------------


@pytest.mark.parametrize("name", sorted(F.FIGURES))
def test_every_figure_regenerates_from_csvs_alone(csv_only, name: str) -> None:
    before = {p.name for p in csv_only.iterdir()}
    path = F.FIGURES[name]()
    assert path.exists() and path.stat().st_size > 1000
    assert path.parent == csv_only
    # Nothing was read that is not a CSV, and nothing but the one output was written.
    assert {p.name for p in csv_only.iterdir()} - before == {path.name}


def test_figures_does_not_import_the_solvers() -> None:
    """Structural independence: the module has no handle on anything that solves.

    If this ever fails, a figure has started recomputing a number instead of reading it,
    and the figures can then disagree with the CSVs the write-up quotes.
    """
    names = vars(F)
    for forbidden in ("solve_central", "solve_nash", "efficiency_loss", "Valuation",
                      "Instance", "evaluate", "verify_instance", "fit_all"):
        assert forbidden not in names, forbidden
    text = (F.ROOT / "src" / "figures.py").read_text()
    for module in ("src.central", "src.nash", "src.experiments", "src.verify",
                   "src.scout_data", "src.valuations", "src.inventory",
                   "src.headroom", "src.analysis"):
        assert f"import {module}" not in text and f"from {module}" not in text, module


def test_a_missing_csv_is_an_actionable_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(F, "RESULTS", tmp_path)
    with pytest.raises(FileNotFoundError, match="python -m src.experiments --all"):
        F.fig_summary()
    with pytest.raises(FileNotFoundError, match="python -m src.headroom --all"):
        F.fig_loss_vs_beta()


def test_an_optional_csv_may_be_absent(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(F, "RESULTS", tmp_path)
    assert F._read("not_there", required=False) is None


# -- the palette ---------------------------------------------------------------


def test_the_palette_is_the_validated_three_slot_order() -> None:
    """Fixed order, never cycled, and only the slots that clear the all-pairs gates."""
    assert F.SERIES == ("#2a78d6", "#eb6834", "#1baf7a")
    assert len(F.SERIES) == 3


def test_the_benchmark_colour_is_reserved() -> None:
    """The 0.25 line is a threshold, not a series: its colour is not a series colour."""
    assert F.BENCHMARK_COLOR not in F.SERIES
    assert F.CONTEXT not in F.SERIES


def test_the_sequential_ramp_is_single_hue_and_monotone_in_lightness() -> None:
    """Sequential encoding gets one hue, light to dark -- never a rainbow."""
    steps = [F.SEQUENTIAL(v / 12.0) for v in range(13)]
    lum = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b, _ in steps]
    assert all(a > b for a, b in zip(lum, lum[1:])), "ramp must darken monotonically"
    # Blue dominates every step: one hue, not a hue sweep.
    assert all(b > r and b > g for r, g, b, _ in steps)


def test_every_loss_panel_shares_the_benchmark_axis() -> None:
    assert F.LOSS_YLIM == (0.0, 0.26)
    assert F.BENCHMARK == 0.25
    assert F.LOSS_YLIM[1] > F.BENCHMARK, "the benchmark line must be on the axis"


# -- the generated table -------------------------------------------------------


def test_table_summary_agrees_with_its_sources(csv_only) -> None:
    path = F.table_summary()
    text = path.read_text()
    summary = pd.read_csv(csv_only / "exp_summary.csv")
    assert f"Total instances evaluated: **{int(summary['instances'].sum())}**" in text
    for sweep in summary["sweep"]:
        assert f"`{sweep}`" in text
    assert "not a proof of a worst case" in text
    assert "Do not edit" in text

    head_path = csv_only / "exp_headline.csv"
    if head_path.exists():
        head = pd.read_csv(head_path)
        for name in head["headline"]:
            assert name in text


def test_table_summary_flags_a_benchmark_violation_loudly(csv_only) -> None:
    """The one row whose formatting must change if the bound is ever broken."""
    summary = pd.read_csv(csv_only / "exp_summary.csv")
    tampered = summary.copy()
    tampered.loc[tampered.index[0], "all_within_benchmark"] = False
    tampered.to_csv(csv_only / "exp_summary.csv", index=False)
    text = F.table_summary().read_text()
    assert "**NO**" in text


def test_every_committed_sweep_csv_stays_within_the_benchmark() -> None:
    """A guard on the artefacts themselves, independent of any figure.

    One kind of row is exempt from ``verified``, and only one: Phase 6's
    ``source == "closed_form"`` rows, which describe the ``beta -> 1`` limit that double
    precision cannot represent (:func:`src.headroom.linear_limit`). They must be marked
    unverified *and* must be the only unverified rows there are -- so the exemption cannot
    quietly widen to cover a solved instance that failed.

    Everything that was solved carries ``verified``, in Phase 6 as in Phase 5. That
    includes ``exp_analysis_regularity.csv``, which is 400 solved instances and is held to
    exactly the same standard as a sweep.
    """
    checked = 0
    for path in RESULT_CSVS:
        if not path.name.startswith("exp_"):
            continue
        frame = pd.read_csv(path)
        if "loss" not in frame.columns or not len(frame):
            continue
        assert frame["loss"].min() >= -1e-9, path.name
        assert frame["loss"].max() <= F.BENCHMARK + 1e-9, path.name
        if "verified" in frame.columns:
            solved = (frame[frame["source"] == "solved"] if "source" in frame.columns
                      else frame)
            assert bool(solved["verified"].all()), path.name
            if "source" in frame.columns:
                unsolved = frame[frame["source"] != "solved"]
                assert len(unsolved) and not bool(unsolved["verified"].any()), path.name
        checked += 1
    if checked == 0:
        pytest.skip("no Phase 5 CSVs committed yet")
