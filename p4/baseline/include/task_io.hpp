// task_io.hpp — HOST-OWNED. Read-only for competitors.  (CIS 677 Project 4)
//
// The pieces of Project 4 that are the host's DEFINITION OF THE PROBLEM rather
// than anyone's optimisation:
//
//   hpcbench::read_raw_input   reading the raw corpus (same file as Projects 1-2)
//   hpcbench::kScale           how many times the corpus is tiled (16)
//   hpcbench::SplitMix64       the one random stream everything is drawn from
//   hpcbench::init_params      the initial weights, from the seed
//   hpcbench::batch_order      the order cells are visited in, from the seed
//   hpcbench::reconstruction_mse   the number that is checked
//
// The model, the optimiser, the initialisation and the loss are exactly
// Project 2's. What changed is the size: the 2,700 Project 1 cells are tiled
// kScale = 16 times, so one epoch is 43,200 cells and 169 Adam steps.
//
// The runners stage this file LAST, after an entry's own sources, so an entry
// that ships a file at this path cannot replace it.
#ifndef HPCBENCH_TASK_IO_HPP
#define HPCBENCH_TASK_IO_HPP

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace hpcbench {

// ---------------------------------------------------------------------------
// The architecture and the optimiser. FIXED: these are the problem.
// ---------------------------------------------------------------------------
constexpr std::uint64_t kHidden = 256;      // width of both hidden layers
constexpr std::uint64_t kLatent = 32;       // width of the bottleneck
constexpr std::uint64_t kBatch = 256;       // cells per optimiser step
constexpr double kLearningRate = 1e-3;      // Adam
constexpr double kBeta1 = 0.9;
constexpr double kBeta2 = 0.999;
constexpr double kEps = 1e-8;

// The scored size: the corpus tiled 16 times (43,200 cells). For the crossover
// plot, set HPCBENCH_P4_SCALE=1..64 when you run `prepare`; the scale is then
// recorded in the workdir and `solve` uses it. Scored runs never set it.
constexpr std::uint64_t kScale = 16;
constexpr std::uint64_t kMaxScale = 256;

inline std::uint64_t scale_from_env() {
  const char* s = std::getenv("HPCBENCH_P4_SCALE");
  if (!s || !*s) return kScale;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (end == s || *end != '\0' || v < 1 || v > kMaxScale) {
    std::fprintf(stderr, "HPCBENCH_P4_SCALE must be an integer from 1 to %llu\n",
                 (unsigned long long)kMaxScale);
    std::exit(2);
  }
  return v;
}

// A bounded open()/read() loop. Do NOT replace this with buffered stdio.
inline bool read_exact_fd(int fd, void* dst, std::size_t n) {
  unsigned char* p = static_cast<unsigned char*>(dst);
  const std::size_t chunk = std::size_t(1) << 20;
  while (n > 0) {
    const std::size_t want = n < chunk ? n : chunk;
    const ssize_t got = ::read(fd, p, want);
    if (got <= 0) return false;
    p += got;
    n -= static_cast<std::size_t>(got);
  }
  return true;
}

/** Reads the raw corpus: two u64 dimensions, then n_cells * n_genes doubles,
 *  row-major. Byte-for-byte the Project 1 input file. */
inline bool read_raw_input(const char* path, std::uint64_t& n_cells, std::uint64_t& n_genes,
                           std::vector<double>& X) {
  const int fd = ::open(path, O_RDONLY);
  if (fd < 0) {
    std::fprintf(stderr, "cannot open %s\n", path);
    return false;
  }
  n_cells = 0;
  n_genes = 0;
  if (!read_exact_fd(fd, &n_cells, 8) || !read_exact_fd(fd, &n_genes, 8)) {
    std::fprintf(stderr, "truncated input\n");
    ::close(fd);
    return false;
  }
  X.assign(n_cells * n_genes, 0.0);
  if (!read_exact_fd(fd, X.data(), X.size() * sizeof(double))) {
    std::fprintf(stderr, "truncated input\n");
    ::close(fd);
    return false;
  }
  ::close(fd);
  return true;
}

/** The input transform: every raw count x becomes log1p(x). */
inline void transform_input(std::vector<double>& X) {
  for (double& x : X) x = std::log1p(x);
}

/** splitmix64, the textbook form. The same generator hpcbench uses everywhere. */
struct SplitMix64 {
  std::uint64_t state;
  explicit SplitMix64(std::uint64_t s) : state(s) {}
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

inline std::uint64_t weight_stream(std::uint64_t seed) { return seed ^ 0x5157A8D1C0DE0002ull; }
inline std::uint64_t order_stream(std::uint64_t seed) { return seed ^ 0x0BDE5EED0677A11Full; }

/** The initial parameters, exactly as in Project 2. Every weight matrix is
 *  row-major [fan_in][fan_out]; Glorot-uniform on [-a, a), a = sqrt(6 / (fan_in
 *  + fan_out)), drawn in the order W1, W2, W3, W4 from one stream. Biases 0. */
struct InitialParams {
  std::vector<double> W1, b1;  // n_genes x 256, 256
  std::vector<double> W2, b2;  // 256 x 32,      32
  std::vector<double> W3, b3;  // 32 x 256,      256
  std::vector<double> W4, b4;  // 256 x n_genes, n_genes
};

inline void fill_glorot(SplitMix64& rng, std::vector<double>& W, std::uint64_t fan_in,
                        std::uint64_t fan_out) {
  const double a = std::sqrt(6.0 / double(fan_in + fan_out));
  W.resize(fan_in * fan_out);
  for (double& w : W) w = (2.0 * rng.uniform() - 1.0) * a;
}

inline InitialParams init_params(std::uint64_t seed, std::uint64_t n_genes) {
  InitialParams P;
  SplitMix64 rng(weight_stream(seed));
  fill_glorot(rng, P.W1, n_genes, kHidden);
  fill_glorot(rng, P.W2, kHidden, kLatent);
  fill_glorot(rng, P.W3, kLatent, kHidden);
  fill_glorot(rng, P.W4, kHidden, n_genes);
  P.b1.assign(kHidden, 0.0);
  P.b2.assign(kLatent, 0.0);
  P.b3.assign(kHidden, 0.0);
  P.b4.assign(n_genes, 0.0);
  return P;
}

/** The order cells are visited in: a Fisher-Yates shuffle of 0..n_cells-1 over
 *  the TILED corpus (43,200 cells at scale 16). Batch b is
 *  order[b*256 .. min((b+1)*256, n_cells) - 1]; 43,200 = 168 * 256 + 192. */
inline std::vector<std::uint32_t> batch_order(std::uint64_t seed, std::uint64_t n_cells) {
  std::vector<std::uint32_t> order(n_cells);
  for (std::uint64_t i = 0; i < n_cells; ++i) order[i] = static_cast<std::uint32_t>(i);
  SplitMix64 rng(order_stream(seed));
  for (std::uint64_t i = n_cells; i-- > 1;) {
    const std::uint64_t j = rng.next() % (i + 1);
    const std::uint32_t t = order[i];
    order[i] = order[j];
    order[j] = t;
  }
  return order;
}

// ---------------------------------------------------------------------------
// The corpus in compressed sparse rows.
// ---------------------------------------------------------------------------
struct CsrMatrix {
  std::uint64_t n_rows = 0, n_cols = 0;
  std::vector<std::uint64_t> row_ptr;  // n_rows + 1
  std::vector<std::uint32_t> col;      // nnz
  std::vector<double> val;             // nnz
};

inline CsrMatrix dense_to_csr(const double* X, std::uint64_t n_rows, std::uint64_t n_cols) {
  CsrMatrix M;
  M.n_rows = n_rows;
  M.n_cols = n_cols;
  M.row_ptr.assign(n_rows + 1, 0);
  for (std::uint64_t i = 0; i < n_rows; ++i) {
    const double* row = X + i * n_cols;
    for (std::uint64_t j = 0; j < n_cols; ++j)
      if (row[j] != 0.0) {
        M.col.push_back(static_cast<std::uint32_t>(j));
        M.val.push_back(row[j]);
      }
    M.row_ptr[i + 1] = M.col.size();
  }
  return M;
}

/** The tiled corpus: row r of the result is row (r mod base.n_rows) of `base`,
 *  so the base cells appear `scale` times, one tile after another. */
inline CsrMatrix tile_rows(const CsrMatrix& base, std::uint64_t scale) {
  CsrMatrix T;
  const std::uint64_t n0 = base.n_rows, nnz0 = base.col.size();
  T.n_rows = n0 * scale;
  T.n_cols = base.n_cols;
  T.row_ptr.resize(T.n_rows + 1);
  T.col.resize(nnz0 * scale);
  T.val.resize(nnz0 * scale);
  for (std::uint64_t t = 0; t < scale; ++t) {
    for (std::uint64_t i = 0; i < n0; ++i) T.row_ptr[t * n0 + i] = t * nnz0 + base.row_ptr[i];
    for (std::uint64_t e = 0; e < nnz0; ++e) {
      T.col[t * nnz0 + e] = base.col[e];
      T.val[t * nnz0 + e] = base.val[e];
    }
  }
  T.row_ptr[T.n_rows] = nnz0 * scale;
  return T;
}

/** Four independent partial sums in a fixed order. */
inline double dot_fixed(const double* a, const double* b, std::uint64_t n) {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  std::uint64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < n; ++i) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

/** THE NUMBER THAT IS CHECKED: the mean squared reconstruction error of the
 *  whole corpus under a set of parameters, in double precision. Identical to
 *  Project 2's. The harness evaluates it on the BASE corpus: every base cell
 *  appears exactly `scale` times in the tiled one, so the mean over the tiled
 *  corpus is the same number, and judging costs the same at every scale. */
inline double reconstruction_mse(const CsrMatrix& X, const double* W1, const double* b1,
                                 const double* W2, const double* b2, const double* W3,
                                 const double* b3, const double* W4, const double* b4) {
  const std::uint64_t N = X.n_rows, D = X.n_cols, H = kHidden, K = kLatent;
  std::vector<double> G(H * H), c(H);
  for (std::uint64_t a = 0; a < H; ++a) {
    c[a] = dot_fixed(W4 + a * D, b4, D);
    for (std::uint64_t b = a; b < H; ++b) G[a * H + b] = G[b * H + a] = dot_fixed(W4 + a * D, W4 + b * D, D);
  }
  const double bb = dot_fixed(b4, b4, D);

  std::vector<double> a1(H), z(K), h3(H), Gh(H), acc;
  double total = 0.0;
  for (std::uint64_t i = 0; i < N; ++i) {
    const std::uint64_t lo = X.row_ptr[i], hi = X.row_ptr[i + 1], nz = hi - lo;
    for (std::uint64_t k = 0; k < H; ++k) a1[k] = b1[k];
    for (std::uint64_t t = lo; t < hi; ++t) {
      const double x = X.val[t];
      const double* w = W1 + std::uint64_t(X.col[t]) * H;
      for (std::uint64_t k = 0; k < H; ++k) a1[k] += x * w[k];
    }
    for (std::uint64_t k = 0; k < H; ++k) a1[k] = a1[k] > 0.0 ? a1[k] : 0.0;
    for (std::uint64_t q = 0; q < K; ++q) z[q] = b2[q];
    for (std::uint64_t k = 0; k < H; ++k) {
      const double h = a1[k];
      if (h == 0.0) continue;
      for (std::uint64_t q = 0; q < K; ++q) z[q] += h * W2[k * K + q];
    }
    for (std::uint64_t k = 0; k < H; ++k) h3[k] = b3[k];
    for (std::uint64_t q = 0; q < K; ++q) {
      const double v = z[q];
      for (std::uint64_t k = 0; k < H; ++k) h3[k] += v * W3[q * H + k];
    }
    for (std::uint64_t k = 0; k < H; ++k) h3[k] = h3[k] > 0.0 ? h3[k] : 0.0;
    for (std::uint64_t a = 0; a < H; ++a) Gh[a] = dot_fixed(G.data() + a * H, h3.data(), H);
    const double xhxh = dot_fixed(h3.data(), Gh.data(), H) + 2.0 * dot_fixed(h3.data(), c.data(), H) + bb;
    acc.assign(nz, 0.0);
    for (std::uint64_t t = 0; t < nz; ++t) acc[t] = b4[X.col[lo + t]];
    for (std::uint64_t k = 0; k < H; ++k) {
      const double h = h3[k];
      if (h == 0.0) continue;
      const double* w = W4 + k * D;
      for (std::uint64_t t = 0; t < nz; ++t) acc[t] += h * w[X.col[lo + t]];
    }
    double xhx = 0.0, xx = 0.0;
    for (std::uint64_t t = 0; t < nz; ++t) {
      const double x = X.val[lo + t];
      xhx += acc[t] * x;
      xx += x * x;
    }
    total += xhxh - 2.0 * xhx + xx;
  }
  return total / (double(N) * double(D));
}

}  // namespace hpcbench

#endif  // HPCBENCH_TASK_IO_HPP
