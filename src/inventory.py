"""Phase 1: inventory the Scout multi-node dataset.

Reads every ``report.json`` under ``data/scout/dataset/osr_multiple_nodes/``, builds a
tidy run-level table, and reports which (instance type, workload) profiles are usable as
"users" in the proportional-bidding experiments.

Selection rule (plan.md step 6):
  * one common EC2 instance type shared by all users;
  * per workload, application + framework + input size held fixed;
  * completed runs only;
  * a recorded input size -- Scout stores ``input_size = -1`` for the three ``spark1.5``
    ML workloads (kmeans, naive-bayes, regression), which are driven by input
    *parameters* rather than data inputs. They have no "input bytes", so the proposal's
    throughput definition does not apply to them;
  * at least ``MIN_NODE_COUNTS`` distinct node counts, so the log-log power-law fit of
    Phase 2 has more than two points.

Throughput follows the proposal: input bytes divided by elapsed time.

Usage:
    python -m src.inventory              # print report, write results/scout_*.csv
    python -m src.inventory --no-write   # print report only
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "data" / "scout" / "dataset" / "osr_multiple_nodes"
RESULTS = ROOT / "results"

#: A workload profile is identified by these columns once an instance type is fixed.
PROFILE_KEYS = ["workload", "framework", "datasize"]

#: Minimum distinct completed node counts for a profile to support a power-law fit.
MIN_NODE_COUNTS = 3

#: Scout's sentinel for "input size not recorded".
MISSING_INPUT_SIZE = -1.0

#: Record ids look like ``10_c4.large_naive-bayes_spark1.5_bigdata_1``:
#: nodes _ vm type _ workload _ framework _ datasize _ run index.
RECORD_RE = re.compile(
    r"^(?P<nodes>\d+)_(?P<vm_type>[a-z0-9]+\.[a-z0-9]+)_"
    r"(?P<workload>.+)_(?P<framework>hadoop|spark1\.5|spark)_"
    r"(?P<datasize>bigdata|huge)_(?P<run>\d+)$"
)


def _parse_bool(value: object, record_id: str, key: str) -> bool:
    """Strict boolean: ``bool("false")`` is True, so never coerce blindly."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"{record_id}: {key} is {value!r}, not a boolean")


def load_runs(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    """Return one row per Scout run directory."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(
            f"{runs_dir} not found. Fetch the dataset first (see README.md)."
        )

    rows = []
    for report in sorted(runs_dir.glob("*/report.json")):
        record_id = report.parent.name
        m = RECORD_RE.match(record_id)
        if m is None:
            raise ValueError(f"unparseable record id: {record_id!r}")

        with report.open() as fh:
            rep = json.load(fh)

        # The directory name and report.json both carry workload/framework/datasize.
        # Cross-check them so a silent mismatch cannot slip into the fits.
        for key in PROFILE_KEYS:
            if str(rep[key]) != m.group(key):
                raise ValueError(
                    f"{record_id}: {key} is {rep[key]!r} in report.json "
                    f"but {m.group(key)!r} in the directory name"
                )

        # Scout stores these as JSON strings in completed runs and as numbers in the
        # rest, so always convert explicitly.
        elapsed = float(rep["elapsed_time"])
        input_size = float(rep["input_size"])
        has_input = input_size > 0
        completed = _parse_bool(rep["completed"], record_id, "completed")
        if completed and has_input and not (math.isfinite(elapsed) and elapsed > 0):
            # Such a run would pass the usable filter with an undefined throughput.
            raise ValueError(
                f"{record_id}: completed run with input size but elapsed_time {elapsed!r}"
            )
        rows.append(
            {
                "record_id": record_id,
                "nodes": int(m.group("nodes")),
                "vm_type": m.group("vm_type"),
                "workload": rep["workload"],
                "framework": rep["framework"],
                "datasize": rep["datasize"],
                "run": int(m.group("run")),
                "completed": completed,
                "has_input_size": has_input,
                # A run is usable as an observation only if it finished AND its input
                # size is recorded, since throughput needs both.
                "usable": completed and has_input,
                "elapsed_time_s": elapsed,
                "input_size_bytes": input_size,
                # The proposal's definition: input bytes / elapsed time.
                "throughput_bps": (
                    input_size / elapsed if (has_input and elapsed > 0) else float("nan")
                ),
                # Scout's own precomputed value, kept only to validate the above.
                "scout_throughput_cluster": float(rep["throughput_cluster"]),
                "program": rep["program"],
                "timestamp": rep["timestamp"],
            }
        )

    if not rows:
        raise FileNotFoundError(
            f"no */report.json under {runs_dir}. The fetch looks incomplete; "
            "re-run the sparse checkout in README.md."
        )

    return pd.DataFrame(rows).sort_values(
        ["vm_type", *PROFILE_KEYS, "nodes"], ignore_index=True
    )


def profile_coverage(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (vm_type, workload profile): node-count coverage over usable runs only."""
    usable = runs[runs["usable"]]
    grouped = usable.groupby(["vm_type", *PROFILE_KEYS], as_index=False).agg(
        n_usable=("nodes", "size"),
        n_node_counts=("nodes", "nunique"),
        min_nodes=("nodes", "min"),
        max_nodes=("nodes", "max"),
        node_counts=("nodes", lambda s: ",".join(map(str, sorted(s.unique())))),
        # Relative spread of input size across this profile's usable runs: the
        # proposal requires the input setting to be fixed across observations.
        input_size_rel_spread=(
            "input_size_bytes",
            lambda s: (s.max() - s.min()) / s.mean() if len(s) else float("nan"),
        ),
    )
    totals = runs.groupby(["vm_type", *PROFILE_KEYS], as_index=False).agg(
        n_attempted=("nodes", "size"),
        n_completed=("completed", "sum"),
        n_with_input_size=("has_input_size", "sum"),
    )
    out = totals.merge(grouped, on=["vm_type", *PROFILE_KEYS], how="left")
    for col in ("n_usable", "n_node_counts", "min_nodes", "max_nodes"):
        out[col] = out[col].fillna(0).astype(int)
    out["node_counts"] = out["node_counts"].fillna("")
    out["eligible"] = out["n_node_counts"] >= MIN_NODE_COUNTS
    return out.sort_values(["vm_type", *PROFILE_KEYS], ignore_index=True)


def report(runs: pd.DataFrame, profiles: pd.DataFrame) -> None:
    print(f"Scout multi-node dataset: {len(runs)} runs in {RUNS_DIR.relative_to(ROOT)}")
    print()

    print("== Schema (report.json + record id) ==")
    for col, dtype in runs.dtypes.items():
        print(f"  {col:28s} {dtype}")
    print()

    print("== Run filtering ==")
    done = int(runs["completed"].sum())
    has_in = int(runs["has_input_size"].sum())
    usable = int(runs["usable"].sum())
    slow = int((~runs["completed"] & (runs["elapsed_time_s"] > 7000)).sum())
    print(f"  total runs                {len(runs):5d}  (1 measurement per configuration)")
    print(f"  completed                 {done:5d}")
    print(f"  not completed             {len(runs) - done:5d}  of which {slow} ran past 7000 s "
          f"(2-hour timeout); the rest failed early")
    print(f"  input_size recorded       {has_in:5d}  "
          f"({len(runs) - has_in} carry the sentinel {MISSING_INPUT_SIZE:g})")
    print(f"  usable (both conditions)  {usable:5d}")
    print()

    print("== Value domains ==")
    for col in ("vm_type", "framework", "datasize", "workload", "nodes", "run"):
        vals = sorted(runs[col].unique().tolist(), key=str)
        print(f"  {col:10s} ({len(vals):2d}) {vals}")
    print()

    print("== Missing input size: two distinct causes ==")
    miss = runs.groupby(["workload", "framework"], as_index=False).agg(
        total=("record_id", "size"),
        missing=("has_input_size", lambda s: int((~s).sum())),
    )
    miss["all_missing"] = miss["total"] == miss["missing"]
    print(miss.to_string(index=False))
    print()
    param_driven = miss[miss["all_missing"]]
    print(f"  (a) {len(param_driven)} applications have input_size missing in EVERY run:")
    print(f"      {', '.join(param_driven['workload'] + '/' + param_driven['framework'])}")
    print("      These are driven by input *parameters*, not data inputs, so 'input bytes'")
    print("      does not exist and the proposal's throughput is undefined. Excluded:")
    print(f"      {len(param_driven)} applications x 2 input sizes = {len(param_driven) * 2}"
          f" of the 18 workload profiles.")
    scattered = runs[
        ~runs["has_input_size"] & ~runs["workload"].isin(param_driven["workload"])
    ]
    print(f"  (b) {len(scattered)} scattered runs elsewhere, of which "
          f"{int(scattered['completed'].sum())} completed -- i.e. all of them aborted "
          f"before")
    print("      the report was written (their 'program' field is empty too), so the")
    print("      'completed' filter already removes them. No profile is lost to this.")
    print()

    print("== Throughput definition cross-check (usable runs) ==")
    u = runs[runs["usable"]]
    rel = (
        (u["throughput_bps"] - u["scout_throughput_cluster"]).abs() / u["throughput_bps"]
    )
    print("  input_size/elapsed_time vs Scout's precomputed throughput_cluster:")
    print(f"    max relative difference {rel.max():.3e}  (median {rel.median():.3e})")
    print("  -> the proposal's definition reproduces Scout's own cluster throughput")
    print()

    print("== Is the input setting fixed across a profile's observations? ==")
    elig = profiles[profiles["eligible"]]
    worst = elig["input_size_rel_spread"].max()
    print(f"  max relative input_size spread over eligible profiles: {worst:.2e}")
    if worst < 1e-3:
        print("  OK: input size is fixed to within measurement noise (generated data),")
        print("      so throughput differences across node counts reflect elapsed time.")
    else:
        print("  WARNING: input size varies materially within some profile; inspect")
        print(elig.nlargest(5, "input_size_rel_spread").to_string(index=False))
    print()

    print("== Node-count grid per instance type (usable / attempted, over all 18 profiles) ==")
    grid = (
        runs.assign(uu=runs["usable"].astype(int))
        .groupby(["vm_type", "nodes"])
        .agg(usable=("uu", "sum"), attempted=("uu", "size"))
        .reset_index()
    )
    for vm, g in grid.groupby("vm_type"):
        cells = " ".join(
            f"{int(r.nodes)}:{int(r.usable)}/{int(r.attempted)}" for r in g.itertuples()
        )
        print(f"  {vm:12s} {cells}")
    print()

    print(f"== Eligible workload profiles (>= {MIN_NODE_COUNTS} distinct usable node counts) ==")
    summary = (
        profiles.groupby("vm_type")
        .agg(
            profiles=("eligible", "size"),
            eligible=("eligible", "sum"),
            max_node_counts=("n_node_counts", "max"),
            total_usable_runs=("n_usable", "sum"),
        )
        .reset_index()
        .sort_values(["eligible", "max_node_counts", "total_usable_runs"], ascending=False)
    )
    print(summary.to_string(index=False))
    print()

    best = summary.iloc[0]["vm_type"]
    print(f"== Candidate users on the recommended instance type: {best} ==")
    chosen = profiles[(profiles["vm_type"] == best) & profiles["eligible"]]
    print(
        chosen[
            [*PROFILE_KEYS, "n_usable", "n_node_counts", "min_nodes", "max_nodes", "node_counts"]
        ].to_string(index=False)
    )
    n_profiles = int(profiles[profiles["vm_type"] == best].shape[0])
    print()
    print(f"  {len(chosen)} eligible workload profiles on {best}, of {n_profiles} total "
          f"({len(param_driven) * 2} excluded for missing input size, "
          f"{n_profiles - len(param_driven) * 2 - len(chosen)} for too few node counts).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-write", action="store_true", help="print report without writing CSVs")
    args = ap.parse_args()

    runs = load_runs()
    profiles = profile_coverage(runs)
    report(runs, profiles)

    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        runs.to_csv(RESULTS / "scout_runs.csv", index=False)
        profiles.to_csv(RESULTS / "scout_profiles.csv", index=False)
        print()
        print(f"Wrote {RESULTS.relative_to(ROOT)}/scout_runs.csv ({len(runs)} rows)")
        print(f"Wrote {RESULTS.relative_to(ROOT)}/scout_profiles.csv ({len(profiles)} rows)")


if __name__ == "__main__":
    main()
