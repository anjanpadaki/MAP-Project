# Dataset: `uniform_m1_1_seed42`

The input matrices used by every P4 GEMM benchmark, exported to CSV.

| file | contents |
|---|---|
| `A_<N>.csv` | matrix A, N x N, values uniform in [-1, 1], `std::mt19937` seed 42 |
| `B_<N>.csv` | matrix B, N x N, values uniform in [-1, 1], `std::mt19937` seed 43 |

Sizes: N = 64, 128, 256, 512. One matrix row per line, comma-separated, printed with `%.9g`
so each value parses back to the exact FP32 number. The benchmarks compute C = A x B.

The files are produced by `init_matrix()` in `src/common.h`, the same function the CPU and GPU
benchmarks call, so they hold exactly the values the benchmarks use. Larger sizes (up to 8192)
are generated in memory at run time and are not stored here. To regenerate the files, or to export other
sizes or seeds:

```
make dataset                                   # writes data/A_*.csv, data/B_*.csv
bin/gen_dataset --sizes 1024 --seed 42 --dir data
```

Loading in Python: `A = numpy.loadtxt("data/A_64.csv", delimiter=",", dtype=numpy.float32)`.
