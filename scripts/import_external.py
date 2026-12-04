"""Copies the P1, P2 and P3 result CSVs into results/external/ in the common schema.

usage: python3 scripts/import_external.py <P1 repo> <P2 repo> <P3 repo>

P1, P2: already in the common schema; only `problem` is normalised to "P1" / "P2".
P3: per-configuration CSVs (seconds, one run each) converted to the common schema.
    Float only; the N = 8192 rows are dropped because they were run on a different
    machine (a Mac) than the rest (Windows), as P3's own README says.
The teams' original files are not modified.
"""
import os
import sys

import pandas as pd

COLUMNS = ["cluster", "problem", "platform", "implementation", "dataset", "size", "threads_or_ranks",
           "run_id", "total_ms", "kernel_ms", "transfer_ms", "throughput", "error", "power_w"]
P2_FILES = ["benchmark_512.csv", "benchmark_1024.csv", "benchmark_2048.csv"]
P3_FILES = {"summa_float.csv": "mpi_summa", "cannon_float.csv": "mpi_cannon", "oned_gemm_float.csv": "mpi_1d",
            "summa_overlap_float.csv": "mpi_summa_overlap", "cannon_overlap_float.csv": "mpi_cannon_overlap"}


def main(p1, p2, p3, out="results/external"):
    os.makedirs(out, exist_ok=True)

    d = pd.read_csv(os.path.join(p1, "results/raw/gemm_results.csv"))
    d["problem"] = "P1"
    d[COLUMNS].to_csv(os.path.join(out, "P1.csv"), index=False)

    d = pd.concat([pd.read_csv(os.path.join(p2, "results/raw", f)) for f in P2_FILES])
    d["problem"] = "P2"
    d[COLUMNS].to_csv(os.path.join(out, "P2.csv"), index=False)

    rows = []
    for f, impl in P3_FILES.items():
        s = pd.read_csv(os.path.join(p3, "results", f))
        s = s[s["Matrix_Size"] < 8192]
        rows.append(pd.DataFrame({
            "cluster": "A", "problem": "P3", "platform": "CPU-Windows_MPI", "implementation": impl,
            "dataset": "p3_inputs", "size": s["Matrix_Size"], "threads_or_ranks": s["Processes"], "run_id": 1,
            "total_ms": s["Execution_Time"] * 1e3, "kernel_ms": s["Computation_Time"] * 1e3,
            "transfer_ms": s["Communication_Time"] * 1e3, "throughput": s["GFLOPS"],
            "error": s["Max_Relative_Error"], "power_w": None}))
    pd.concat(rows)[COLUMNS].to_csv(os.path.join(out, "P3.csv"), index=False)

    for t in ("P1", "P2", "P3"):
        print(f"{out}/{t}.csv: {len(pd.read_csv(os.path.join(out, t + '.csv')))} rows")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
