// ============================================================================
// hpcbench fixed harness -- CIS 677 P4, "The Device". HOST-OWNED. DO NOT EDIT:
// every entry is compiled and linked against this file exactly as written.
//
// One binary, two modes:
//
//     ./build/task prepare <raw_input> <workdir>         UNTIMED
//     ./build/task solve   <workdir> <result.bin> <seed> TIMED (solve only)
//
// `prepare` reads the raw corpus (the Project 1 file: u64 n_cells, u64 n_genes,
// then n_cells*n_genes float64 counts), applies log1p, compresses it to CSR,
// tiles it kScale = 16 times (or HPCBENCH_P4_SCALE times, for the crossover
// plot) and calls the entry's `hpcbench::prepare` with the tiled corpus. AFTER
// that, the harness writes two host-owned files of its own into the workdir:
//
//     .hpcbench-dims   three little-endian u64: n_cells (tiled), n_genes, scale
//     .hpcbench-csr    the BASE corpus as CSR (~27 MB), for judging
//
// `solve` reads those two files, generates the initial weights and the batch
// order from the seed, and allocates zeroed host memory for the TRAINED
// parameters. Then it starts a clock, calls the entry's `hpcbench::solve`, and
// stops it. Before the clock starts, every file in the workdir is flushed and
// dropped from the page cache (a cold start, as in Project 3). Reading the
// entry's own representation, creating the CUDA context,
// every host<->device copy and the epoch itself happen inside `solve`.
//
// After the clock stops, the harness computes the full-data reconstruction MSE
// of the parameters the entry wrote (hpcbench::reconstruction_mse, double
// precision, on the base corpus: each base cell appears exactly `scale` times
// in the tiled corpus, so the mean is the same number). That single number is
// the answer written to result.bin and checked against the reference.
//
// The timed region is announced on stdout around the call:
//
//     HPCBENCH_SOLVE_BEGIN
//     HPCBENCH_SOLVE_END
//     HPCBENCH_TIME_MS <milliseconds>
//
// The loss and the scale are printed on stderr.
// ============================================================================
#define HPCBENCH_HARNESS_TU 1

#include "canon.hpp"
#include "task.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

const char* kDimsFile = "/.hpcbench-dims";
const char* kCsrFile = "/.hpcbench-csr";

// Cold start, as in Project 3: every file the entry's prepare wrote (the whole
// workdir, recursively) is flushed and dropped from the node's page cache
// before the clock starts, so reading the representation is real I/O and has
// to be overlapped with compute. Returns the number of bytes dropped.
std::uint64_t drop_from_page_cache(const std::string& dir) {
  std::uint64_t bytes = 0;
  DIR* d = ::opendir(dir.c_str());
  if (!d) return 0;
  while (dirent* e = ::readdir(d)) {
    const std::string name = e->d_name;
    if (name == "." || name == "..") continue;
    const std::string path = dir + "/" + name;
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) continue;
    if (S_ISDIR(st.st_mode)) {
      bytes += drop_from_page_cache(path);
    } else if (S_ISREG(st.st_mode)) {
      const int fd = ::open(path.c_str(), O_RDONLY);
      if (fd < 0) continue;
      ::fdatasync(fd);  // dirty pages cannot be dropped; write them first
      ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(fd);
      bytes += std::uint64_t(st.st_size);
    }
  }
  ::closedir(d);
  return bytes;
}

void write_dims(const std::string& workdir, std::uint64_t n_cells, std::uint64_t n_genes,
                std::uint64_t scale) {
  hpcbench::Writer w(workdir + kDimsFile);
  w.write_value(n_cells);
  w.write_value(n_genes);
  w.write_value(scale);
  w.close();
}

void read_dims(const std::string& workdir, std::uint64_t& n_cells, std::uint64_t& n_genes,
               std::uint64_t& scale) {
  hpcbench::Reader r(workdir + kDimsFile);
  n_cells = r.read_value<std::uint64_t>();
  n_genes = r.read_value<std::uint64_t>();
  scale = r.read_value<std::uint64_t>();
  if (n_cells == 0 || n_genes == 0 || scale == 0 || scale > hpcbench::kMaxScale)
    hpcbench::fatal("workdir dimensions are damaged; re-run prepare");
}

void write_csr(const std::string& workdir, const hpcbench::CsrMatrix& M) {
  hpcbench::Writer w(workdir + kCsrFile);
  const std::uint64_t nnz = M.col.size();
  w.write_value(M.n_rows);
  w.write_value(M.n_cols);
  w.write_value(nnz);
  w.write(M.row_ptr.data(), M.row_ptr.size() * sizeof(std::uint64_t));
  w.write(M.col.data(), nnz * sizeof(std::uint32_t));
  w.write(M.val.data(), nnz * sizeof(double));
  w.close();
}

hpcbench::CsrMatrix read_csr(const std::string& workdir, std::uint64_t n_genes) {
  hpcbench::Reader r(workdir + kCsrFile);
  hpcbench::CsrMatrix M;
  M.n_rows = r.read_value<std::uint64_t>();
  M.n_cols = r.read_value<std::uint64_t>();
  const std::uint64_t nnz = r.read_value<std::uint64_t>();
  if (M.n_rows == 0 || M.n_cols != n_genes || nnz > M.n_rows * n_genes)
    hpcbench::fatal("the host's copy of the corpus in the workdir is damaged; re-run prepare");
  M.row_ptr.resize(M.n_rows + 1);
  M.col.resize(nnz);
  M.val.resize(nnz);
  r.read(M.row_ptr.data(), M.row_ptr.size() * sizeof(std::uint64_t));
  r.read(M.col.data(), nnz * sizeof(std::uint32_t));
  r.read(M.val.data(), nnz * sizeof(double));
  if (M.row_ptr[0] != 0 || M.row_ptr[M.n_rows] != nnz)
    hpcbench::fatal("the host's copy of the corpus in the workdir is damaged; re-run prepare");
  return M;
}

bool all_finite(const std::vector<double>& v) {
  for (double x : v)
    if (!std::isfinite(x)) return false;
  return true;
}

int usage() {
  std::fprintf(stderr,
               "usage: task prepare <raw_input> <workdir>\n"
               "       task solve   <workdir> <result.bin> <seed>\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  const std::string mode = argv[1];

  if (mode == "prepare") {
    if (argc < 4) return usage();
    const std::string workdir = argv[3];
    const std::uint64_t scale = hpcbench::scale_from_env();

    std::uint64_t n0 = 0, n_genes = 0;
    hpcbench::CsrMatrix base;
    {
      std::vector<double> X;
      if (!hpcbench::read_raw_input(argv[2], n0, n_genes, X)) return 1;
      hpcbench::transform_input(X);
      base = hpcbench::dense_to_csr(X.data(), n0, n_genes);
    }
    const hpcbench::CsrMatrix tiled = hpcbench::tile_rows(base, scale);

    hpcbench::Input in{tiled.n_rows, n_genes, tiled.col.size(), tiled.row_ptr.data(),
                       tiled.col.data(), tiled.val.data(), scale, n0};
    hpcbench::Sink sink{workdir};
    hpcbench::prepare(in, sink);

    // The host's own files are written LAST, so nothing the entry's prepare
    // wrote can stand in for them.
    write_dims(workdir, tiled.n_rows, n_genes, scale);
    write_csr(workdir, base);

    std::fprintf(stderr, "prepare: %llu base cells x %llu genes, log1p applied, tiled x%llu = %llu cells\n",
                 (unsigned long long)n0, (unsigned long long)n_genes, (unsigned long long)scale,
                 (unsigned long long)tiled.n_rows);
    return 0;
  }

  if (mode == "solve") {
    if (argc < 5) return usage();
    const std::string workdir = argv[2];
    const std::string result_path = argv[3];
    char* end = nullptr;
    const std::uint64_t seed = std::strtoull(argv[4], &end, 10);
    if (end == argv[4] || *end != '\0') hpcbench::fatal("seed must be a non-negative integer");

    std::uint64_t n_cells = 0, n_genes = 0, scale = 0;
    read_dims(workdir, n_cells, n_genes, scale);
    const std::uint64_t H = hpcbench::kHidden, K = hpcbench::kLatent, D = n_genes;

    // Untimed: the host's copy of the corpus, the problem definition, and
    // zeroed host memory for the answer.
    const hpcbench::CsrMatrix corpus = read_csr(workdir, n_genes);
    if (corpus.n_rows * scale != n_cells)
      hpcbench::fatal("workdir dimensions do not match the host's corpus; re-run prepare");
    const hpcbench::InitialParams init = hpcbench::init_params(seed, n_genes);
    const std::vector<std::uint32_t> order = hpcbench::batch_order(seed, n_cells);
    std::vector<double> W1(D * H, 0.0), b1(H, 0.0), W2(H * K, 0.0), b2(K, 0.0), W3(K * H, 0.0),
        b3(H, 0.0), W4(H * D, 0.0), b4(D, 0.0);

    hpcbench::Work work{workdir};
    hpcbench::Params params{};
    params.seed = seed;
    params.n_cells = n_cells;
    params.n_genes = n_genes;
    params.hidden = H;
    params.latent = K;
    params.batch = hpcbench::kBatch;
    params.scale = scale;
    params.lr = hpcbench::kLearningRate;
    params.beta1 = hpcbench::kBeta1;
    params.beta2 = hpcbench::kBeta2;
    params.eps = hpcbench::kEps;
    params.order = order.data();
    params.W1 = init.W1.data();
    params.b1 = init.b1.data();
    params.W2 = init.W2.data();
    params.b2 = init.b2.data();
    params.W3 = init.W3.data();
    params.b3 = init.b3.data();
    params.W4 = init.W4.data();
    params.b4 = init.b4.data();
    hpcbench::Result out{};
    out.n_genes = n_genes;
    out.hidden = H;
    out.latent = K;
    out.W1 = W1.data();
    out.b1 = b1.data();
    out.W2 = W2.data();
    out.b2 = b2.data();
    out.W3 = W3.data();
    out.b3 = b3.data();
    out.W4 = W4.data();
    out.b4 = b4.data();

    std::fprintf(stderr, "solve: scale x%llu, %llu cells, %llu steps\n", (unsigned long long)scale,
                 (unsigned long long)n_cells,
                 (unsigned long long)((n_cells + hpcbench::kBatch - 1) / hpcbench::kBatch));
    const std::uint64_t dropped = drop_from_page_cache(workdir);
    std::fprintf(stderr, "cold start: dropped %.1f MB of workdir files from the page cache\n",
                 double(dropped) / 1048576.0);
    std::printf("HPCBENCH_SOLVE_BEGIN\n");
    std::fflush(stdout);
    const auto t0 = std::chrono::steady_clock::now();
    hpcbench::solve(work, params, out);
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("HPCBENCH_SOLVE_END\n");
    std::fflush(stdout);
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("HPCBENCH_TIME_MS %.6f\n", ms);
    std::fflush(stdout);

    for (const std::vector<double>* v : {&W1, &b1, &W2, &b2, &W3, &b3, &W4, &b4})
      if (!all_finite(*v)) hpcbench::fatal("the trained parameters contain NaN or Inf");
    const double mse = hpcbench::reconstruction_mse(corpus, W1.data(), b1.data(), W2.data(),
                                                    b2.data(), W3.data(), b3.data(), W4.data(),
                                                    b4.data());
    std::fprintf(stderr, "loss: full-data reconstruction MSE after the epoch = %.12g\n", mse);
    const std::vector<double> answer{mse};
    hpcbench::write_result(result_path.c_str(), answer, {1});
    return 0;
  }

  return usage();
}
