# Work log — Team 4, P4 (CUDA GEMM and Cluster Integration)

Add an entry for every work session: date, who, what was done, what was measured, problems, next steps.

## 2026-11-04 — repository set up
- Created the repository structure (`src/`, `scripts/`, `results/raw/`, `results/plots/`, `report/`, `LOG.md`).
- Implemented the CPU baseline (`cpu_seq_naive`, cache-blocked `cpu_seq_blocked`, `-O3 -march=native`) with
  FP64 sampled verification.
- Implemented the CUDA kernels: naive (16×16), tiled T = 8/16/32, coarsened 2×2 and 4×4 (T = 16), plus cuBLAS Sgemm.
  Separate cudaEvent timing of H2D, kernel and D2H; full-matrix cross-check against cuBLAS.
- Added the STREAM-style CPU and GPU bandwidth benchmarks, the peak-FLOP estimate, the Nsight Compute profiling script,
  the CSV merge script and the plotting script.
- Tested the CPU code and the plotting pipeline locally (no NVIDIA GPU on the laptop: AMD Ryzen 7 5700U with Radeon graphics).
- **Next:** run `notebooks/P4_colab.ipynb` on a Colab T4, commit `results/`, collect the P1–P3 CSVs.

## 2026-12-01 — input dataset exported
- Added `src/gen_dataset.cpp` and `make dataset`: exports A and B (dataset `uniform_m1_1_seed42`) for N = 64, 128, 256, 512
  to `data/A_N.csv`, `data/B_N.csv`, using the same `init_matrix()` as the benchmarks.

## 2026-12-02 — first GPU run (Google Colab)
- **Platform:** Tesla T4 (40 SMs, cc 7.5, 15 GiB), CUDA 13.0 (nvcc V13.0.88), driver 580.82.07; host Intel Xeon @ 2.00 GHz,
  1 core / 2 threads, AVX-512; g++ 13.3.0; Ubuntu 24.04. Full details in `results/raw/hardware.txt`.
- **Commands run:** `notebooks/P4_colab.ipynb` → `bash scripts/run_all.sh` (build with `-arch=sm_75`, hwinfo, STREAM,
  CPU benchmark N = 64–4096, GPU benchmark N = 64–8192 with 1 warm-up + 10 runs, Nsight Compute at N = 2048, merge, plots).
- **Measured:**
  - STREAM triad: CPU 12.5 GB/s (1 thread) / 13.8 GB/s (2 threads); GPU 231 GB/s (copy 214 GB/s, theoretical 320 GB/s).
  - Peak FP32: CPU 128 GFLOP/s, GPU 8,141 GFLOP/s.
  - Best throughput: cuBLAS 7,068 GFLOP/s and coarsened 4×4 3,484 GFLOP/s (both N = 2048); CPU baseline 21.5 GFLOP/s (N = 256).
  - Tile width: T = 32 fastest; achieved occupancy ≈ 100% for every tile width; cuBLAS 48% occupancy, compute-bound.
  - GPU beats the sequential CPU with transfers included from N ≈ 73 (custom kernel) / N ≈ 77 (cuBLAS).
  - All implementations verified: max relative error 3.1e-6 (tolerance 1e-4).
- **Problems / fixes:**
  - Rows were written with the default cluster label `C1` instead of `A`.
  - Throughput of every kernel drops at N = 8192 (cuBLAS 7,068 → 2,806 GFLOP/s); likely T4 power/clock limit, clocks not logged.
  - Colab host noise: CPU baseline varied by 16% at N = 2048.
  - `power_w` is empty (built without `NVML=1`).

## 2026-12-02 — report completed
- Hardware table, baseline and kernel results, Figs. 1–10 and the Nsight Compute analysis filled in from `results/`;
  Fig. 10 regenerated with CPU–GPU–library labels.

## 2026-12-03 — results committed to the repository
- Placed the Colab output (`results/raw/`, `results/plots/`, `results/merged/`, `results/summary.md`) in `results/`.
- **Open items:**
  - Collect the P1, P2, P3 CSVs into `results/external/`, re-run `merge_results.py` and `plot_results.py`, and update
    Section 10 of the report with the CPU-parallel, MPI and CPU-library lines.
  - Agree the cluster label (`A`) with Teams 1–3.
  - Double-precision run for one size (cluster common input).
