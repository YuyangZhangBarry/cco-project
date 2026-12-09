"""Phase 7b: the SPEC MPI2007 loader -- the CSV parser, then the real dataset.

The parser gets its own fixture built from an inline CSV rather than from the cache: it has
to survive a fifteen-section file in which benchmark ids appear in six different tables,
and only one of those tables is runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.spec_data import (
    CSV_DIR,
    FINGERPRINT_FIELDS,
    FRAMEWORK,
    MANIFEST,
    PROFILE_KEYS,
    admissible_fits,
    bootstrap_beta,
    diagnostics_table,
    fit_all,
    fit_profile,
    load_runs,
    observed_vs_fitted_table,
    parse_result,
    profile_coverage,
    recommended_series,
    series_table,
)
from src.scout_data import WorkloadFit
from src.valuations import Valuation

RESULT_CSV = '''valid,1

"Full Results Table"

Benchmark,"Base # Ranks","Base Run Time","Base Ratio","Base Selected","Base Status","Peak # Ranks","Peak Run Time","Peak Ratio","Peak Selected","Peak Status",Description
104.milc,64,100.0,8.1,1,S,,,,,,"mref(ref) iteration #1"
104.milc,64,110.0,8.0,0,S,,,,,,"mref(ref) iteration #2"
104.milc,64,900.0,1.0,0,X,,,,,,"mref(ref) iteration #3"
137.lu,64,200.0,9.3,1,S,,,,,,"mref(ref) iteration #1"
137.lu,64,220.0,9.1,0,S,,,,,,"mref(ref) iteration #2"

"Selected Results Table"

Benchmark,"Base # Ranks","Base Run Time","Base Ratio","Base Selected","Base Status","Peak # Ranks","Peak Run Time","Peak Ratio","Peak Selected","Peak Status",Description
104.milc,64,100.0,8.1,1,S,,,,,NR,"SelectedIteration (base #1)"
137.lu,64,200.0,9.3,1,S,,,,,NR,"SelectedIteration (base #1)"

SPECmpiM_base2007,3.24,,3.24
SPECmpiM_peak2007,"Not Run",,,,,,,"Not Run"

"Run number:",102

"System Vendor:",ACME
"System Name:","ACME Cluster (Xeon 3.0 GHz)"
"Test sponsor:",ACME
"Hardware avail:",Mar-2008
"Software avail:",Apr-2008

"Node Description: ACME Compute Node"

HARDWARE

"Number of nodes",8
"Cores enabled",8
Memory,"16 GB"

"BENCHMARK DETAILS"

"Type of System",Homogeneous
"Total Compute Nodes",8
"Total Cores",64
"Base Ranks Run",64
"C Compiler","Intel C Compiler for Linux"
,"Version 10.1, Build 20080312"
"MPI Library","Intel MPI 3.1.038"
"Other MPI Info","OFED 1.3"

"General Notes"

"Required alternate sources:"
"   129.tera_tf: fixbuffer"

"Base Compiler Invocation"
104.milc," mpiicc"," mpiicc"
137.lu," mpiifort"," mpiifort"

"Base Portability Flags"
104.milc," -DSPEC_MPI_LP64"
137.lu," -DSPEC_MPI_LP64"
'''


@pytest.fixture
def parsed(tmp_path) -> dict:
    path = tmp_path / "mpi2007-20080604-00045.csv"
    path.write_text(RESULT_CSV)
    return parse_result(path)


def test_parser_reads_only_the_full_results_table(parsed: dict) -> None:
    assert parsed["valid"] is True
    assert parsed["suite"] == "mref"
    # Two successful iterations of each benchmark. The failed iteration (status X), the
    # selected-results restatement, and the four compiler/flag tables are all excluded --
    # each of those also starts a row with a benchmark id.
    assert sorted(parsed["runs"]) == [
        ("104.milc", 64, 100.0),
        ("104.milc", 64, 110.0),
        ("137.lu", 64, 200.0),
        ("137.lu", 64, 220.0),
    ]


def test_parser_reads_the_metadata_block(parsed: dict) -> None:
    meta = parsed["meta"]
    assert meta["System Vendor"] == "ACME"
    assert meta["System Name"] == "ACME Cluster (Xeon 3.0 GHz)"
    assert meta["Base Ranks Run"] == "64"
    assert meta["Total Cores"] == "64"
    # The continuation row (empty first field) folds into the compiler it belongs to,
    # so a toolchain change cannot hide from the series fingerprint.
    assert meta["C Compiler"] == (
        "Intel C Compiler for Linux Version 10.1, Build 20080312"
    )
    # Every fingerprint field the file actually carries is captured; the ones it omits
    # (this submission lists no C++ or Fortran compiler) fall back to "" in the key.
    present = {"System Vendor", "System Name", "Test sponsor", "Hardware avail",
               "Software avail", "Type of System", "C Compiler", "MPI Library",
               "Other MPI Info"}
    assert present <= set(FINGERPRINT_FIELDS)
    assert present <= set(meta)
    assert not ({"C++ Compiler", "Fortran Compiler", "Base Pointers"} & set(meta))


def test_invalid_results_are_dropped(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(RESULT_CSV.replace("valid,1", "valid,0", 1))
    assert parse_result(path)["valid"] is False


def _synthetic(beta: float, ranks=(16, 32, 64, 128, 256), n_rep: int = 3,
               sigma: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for x in ranks:
        for k in range(n_rep):
            tput = x ** beta * np.exp(sigma * rng.standard_normal())
            rows.append(
                {
                    "dataset": "spec_mpi2007",
                    "vm_type": "ACME-Cluster#1",
                    "workload": "104.milc",
                    "framework": FRAMEWORK,
                    "datasize": "mref",
                    "nodes": x,
                    "runtime_s": 1.0 / tput,
                    "result_id": f"r{x}",
                    "throughput_per_s": tput,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("beta", [0.3, 0.741, 0.94, 0.999])
def test_recovers_exact_power_law(beta: float) -> None:
    fit = fit_profile(_synthetic(beta))
    assert fit.beta == pytest.approx(beta, rel=1e-10)
    assert fit.dataset == "spec_mpi2007"
    assert fit.r_ref == 16.0
    assert fit.admissible


def test_superlinear_scaling_is_inadmissible() -> None:
    """beta > 1 happens for real here -- more memory per rank at low rank counts."""
    fit = fit_profile(_synthetic(1.3))
    assert not fit.admissible
    with pytest.raises(ValueError, match="not admissible"):
        Valuation.from_fit(fit, 0.5)


def test_bootstrap_uses_the_iterations() -> None:
    out = bootstrap_beta(_synthetic(0.9, sigma=0.1, seed=2), n_boot=500)
    assert out["beta_stderr_boot"] > 0.0
    assert out["beta_boot_lo"] < out["beta_boot_hi"]
    assert np.isnan(bootstrap_beta(_synthetic(0.9, n_rep=1))["beta_stderr_boot"])


# -- the real dataset ---------------------------------------------------------


@pytest.fixture(scope="module")
def spec_runs() -> pd.DataFrame:
    if not MANIFEST.exists() or not any(CSV_DIR.glob("*.csv")):
        pytest.skip("SPEC MPI2007 results not fetched; run `make data-spec`")
    return load_runs()


@pytest.fixture(scope="module")
def spec_fits(spec_runs: pd.DataFrame) -> list[WorkloadFit]:
    return fit_all(spec_runs)


def test_every_profile_is_one_series_one_benchmark(spec_runs: pd.DataFrame) -> None:
    assert set(spec_runs["dataset"]) == {"spec_mpi2007"}
    assert set(spec_runs["framework"]) == {FRAMEWORK}
    assert set(spec_runs["datasize"]) <= {"mref", "lref"}
    assert (spec_runs["runtime_s"] > 0).all()
    # Every timed row sits at its result's declared `Base Ranks Run`.
    assert spec_runs.attrs["rank_mismatches"] == 0

    cov = profile_coverage(spec_runs)
    assert not cov[PROFILE_KEYS].duplicated().any()
    assert (cov["n_node_counts"] >= 1).all()
    assert cov.loc[cov["eligible"], "n_node_counts"].min() >= 3


def test_fits_are_consistent(spec_fits: list[WorkloadFit]) -> None:
    assert len(spec_fits) > 0
    for fit in spec_fits:
        assert fit.nodes.size >= 3
        assert np.all(np.diff(fit.nodes) > 0)
        assert np.all(fit.throughput_bps > 0)
        assert fit.r_ref == fit.nodes.min()
        assert fit.framework == FRAMEWORK
    ok = admissible_fits(spec_fits)
    assert ok, "no admissible SPEC profile: the (0,1) rule excluded everything"
    for fit in ok:
        val = Valuation.from_fit(fit, 1.0 / len(ok))
        assert val.v(fit.r_ref) == pytest.approx(val.a)


def test_exponents_sit_nearer_the_bound_than_scouts(
    spec_fits: list[WorkloadFit],
) -> None:
    """Phase 7b's reason to exist: beta here reaches where Scout's never does.

    Scout's steepest admissible `r4.large` fit is 0.856, and its steepest anywhere is
    0.972 (``results/fit_diagnostics.csv``). Phase 6 put 2.79 of the 7.22 remaining
    points on beta being bounded away from 1.
    """
    betas = np.array([f.beta for f in admissible_fits(spec_fits)])
    assert betas.max() > 0.90
    assert np.median(betas) > 0.50


def test_series_table_ranks_candidates_and_picks_one(
    spec_runs: pd.DataFrame, spec_fits: list[WorkloadFit]
) -> None:
    diag = diagnostics_table(spec_fits, spec_runs, n_boot=100, seed=0)
    series = series_table(spec_runs, diag)
    assert len(series) == diag["vm_type"].nunique()
    assert (series["n_admissible"] <= series["n_profiles"]).all()
    assert (series["max_ranks"] >= series["min_ranks"]).all()
    # Sorted by admissible users, then rank span: the Phase 1 criterion.
    assert series["n_admissible"].is_monotonic_decreasing

    pick = recommended_series(series)
    assert pick is not None
    assert pick["n_admissible"] >= 2
    assert pick["n_rank_counts"] >= 3
    # The recommendation must be fittable on its own.
    assert len(fit_all(spec_runs, series=pick["vm_type"])) == pick["n_profiles"]


def test_tables_are_well_formed(spec_runs: pd.DataFrame,
                                spec_fits: list[WorkloadFit]) -> None:
    diag = diagnostics_table(spec_fits, spec_runs, n_boot=100, seed=0)
    assert len(diag) == len(spec_fits)
    assert diag["admissible"].equals(diag["beta_in_unit_interval"])
    assert set(diag["dataset"]) == {"spec_mpi2007"}
    assert (diag["reps_min"] >= 1).all()

    obs = observed_vs_fitted_table(spec_fits)
    assert len(obs) == sum(f.nodes.size for f in spec_fits)
    at_ref = obs.merge(diag[["vm_type", "label", "r_ref"]],
                       on=["vm_type", "label"]).query("nodes == r_ref")
    assert np.allclose(at_ref["f_observed"], 1.0)
    assert np.allclose(at_ref["f_fitted"], 1.0)
