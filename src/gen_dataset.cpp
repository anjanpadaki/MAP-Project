// gen_dataset.cpp - exports the benchmark input matrices to disk (P4).
//
// The benchmarks generate A and B in memory with init_matrix() (common.h), so
// this tool reuses exactly that function: the files hold the same values every
// implementation sees for dataset "uniform_m1_1_seed<S>".
//
//   A = init_matrix(seed), B = init_matrix(seed + 1), N x N, row-major, FP32.
//
// Output (per size N):
//   <dir>/A_<N>.csv, <dir>/B_<N>.csv  one matrix row per line, %.9g (exact FP32 round trip)
//
// usage: gen_dataset [--sizes 64,128,256,512] [--seed 42] [--dir data]
#include "common.h"

static void write_csv(const std::string& path, const float* p, int n) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) { std::perror(path.c_str()); std::exit(1); }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
            std::fprintf(f, j ? ",%.9g" : "%.9g", p[(size_t)i * n + j]);
        std::fputc('\n', f);
    }
    std::fclose(f);
}

int main(int argc, char** argv) {
    std::vector<int> sizes = {64, 128, 256, 512};
    unsigned seed = 42;
    std::string dir = "data";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--sizes") sizes = parse_int_list(argv[i + 1]);
        else if (a == "--seed") seed = (unsigned)std::atoi(argv[i + 1]);
        else if (a == "--dir") dir = argv[i + 1];
        else { std::printf("usage: %s [--sizes ...] [--seed S] [--dir DIR]\n", argv[0]); return 1; }
    }
    for (int n : sizes) {
        std::vector<float> A((size_t)n * n), B((size_t)n * n);
        init_matrix(A.data(), A.size(), seed);
        init_matrix(B.data(), B.size(), seed + 1);
        write_csv(dir + "/A_" + std::to_string(n) + ".csv", A.data(), n);
        write_csv(dir + "/B_" + std::to_string(n) + ".csv", B.data(), n);
        std::printf("N=%d  A[0]=%.9g  B[0]=%.9g\n", n, A[0], B[0]);
    }
    return 0;
}
