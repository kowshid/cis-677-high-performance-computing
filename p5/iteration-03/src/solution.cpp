// Project 5 -- iteration-03: iteration-02 without the per-step transpose.
// Built only from techniques in the CIS 677 lectures.
//
// THE ONE CHANGE
//   iteration-02 transposed every batch with cusparseCsr2cscEx2 before the two
//   products with Xb^T: the backward SpMM [gW1 | Q] = Xb^T [dH1 | H3] and the
//   SpMV for gb4. Here nothing is transposed. The batch's CSR arrays (row
//   offsets, gene ids, values) already ARE the CSC form of Xb^T (column offsets,
//   row ids, values), so Xb^T is described as a CSC matrix over the same device
//   memory, and cuSPARSE's SpMM and SpMV take it directly.
//   Lecture sources: L4 slide 61 ("a CSR is the transpose of a CSC, and a CSC is
//   the transpose of a CSR. So you may not actually need to transpose the matrix
//   itself"); L2 slide 41 (libraries: "use them; be ready to say which one you
//   picked and what it bought you"); L4 slide 43 (the transposed operand of the
//   backward pass).
//
// WHY: Nsight Systems on iteration-02 (Dec 7, g006, 3,068 steps): GPU kernel time
//   891 us per step, of which csr2csc is 173 us (531 ms per run, 19%): two
//   radix-sort passes over ~721k (gene, position) pairs 94 us, histogram and sum
//   12 us, two gathers 49 us, the rest 18 us. Training was ~95% GPU-busy, so
//   removing GPU work is what pays.
//
// WHAT IT COSTS INSTEAD (the measurement decides the sign):
//   * With CSC input the product walks the batch cell by cell and adds each
//     non-zero's 64-float row of [dH1 | H3] into gene row g of [gW1 | Q]. Many
//     cells hit the same gene, so the library has to combine those adds (atomic
//     adds or an equivalent), where iteration-02's CSR of Xb^T let one thread own
//     a gene row. cuSPARSE documents that transposed products may give slightly
//     different results from run to run, and its performance notes put the
//     transposed SpMV at about 3x the plain one (iteration-02: 22 us per step).
//   * Bytes: csr2csc reads and writes the batch's ~721k entries several times per
//     step (sort keys and positions, gathered values and row ids); the CSC product
//     reads the batch once, as the forward does, and writes the same D x 64 output.
//   * iteration-02's profile shows one blocking device-to-host copy per step from
//     inside a library call. If it belongs to csr2csc, it goes too.
//
// KNOBS FOR THIS CHANGE (both paths are in this one binary, so the A/B is one
// build in one session):
//   P5_XT       csc (default): Xb^T as CSC over the batch's own arrays;
//               csr2csc: iteration-02's per-step transpose, unchanged
//   P5_XT_ALG   SpMM algorithm for the CSC product: 0 = CUSPARSE_SPMM_ALG_DEFAULT
//               (default), 1 = CUSPARSE_SPMM_CSR_ALG1, 2 = CUSPARSE_SPMM_CSR_ALG2.
//               cuSPARSE runs CSC through its CSR algorithms; a pairing it does
//               not support stops the run with a cuSPARSE error. Ignored with
//               P5_XT=csr2csc (that path keeps iteration-02's default).
//
// CORRECTNESS: the same products of the same operands; only the order of the fp32
//   sums inside the two Xb^T products changes.
// MEMORY: with P5_XT=csc the three transposed-batch device buffers are not
//   allocated (GPU memory only; host RSS unchanged).
//
// EVERYTHING ELSE IS ITERATION-02: the loader, CUDA start-up overlap, pinned
// upload, the plan thread, the per-epoch batch-ordered copy, the fused SpMMs
// (W14 interleaved, AP and DH buffers), Adam, the Gram form, the other knobs and
// the profile names (so the profiles compare line by line).
//
// THE PIPELINE (lecture source in brackets)
//   1. Loader [L7 loader pipeline, large reads front to back; L4 reuse buffers]:
//      P5_READERS threads, P5_CHUNK_MB chunks, P5_SLOTS host buffers, read_at.
//   2. CUDA start-up overlaps the read [L11 step 3]; a setup thread makes the
//      cuBLAS/cuSPARSE handles and buffers while the main thread uploads.
//   3. Upload [L10, L11 pinned, copy once]: every chunk to the same byte offset on
//      the device, so the device copy is already CSR; log1p on the data part.
//   4. Plan (host thread during the read): each step's row offsets, both epochs.
//   5. Per epoch: the corpus copied into batch order, one warp per row [L10].
//   6. Steps (below). 7. Parameters copied back.
//
// ONE STEP (B rows, D genes, H = 32, K = 16, s = 2 / (B D)), all row-major:
//   [A1 | P] = Xb [W1 | W4T]                      SpMM (64 columns)
//   A1 += b1, H1 = relu(A1)                        kernel
//   Z = H1 W2 + b2                                 GEMM, kernel
//   A3 = Z W3 + b3, H3 = relu(A3)                  GEMM, kernel
//   dA3 = s (H3 G + u - P) where A3 > 0            GEMM, kernel (G = W4T^T W4T, u = W4T^T b4)
//   dZ = dA3 W3^T, dH1 = dZ W2^T where A1 > 0      GEMM, GEMM, kernel
//   gW3 = Z^T dA3, gW2 = H1^T dZ, M = H3^T H3      GEMM x 3
//   gb1, gb2, gb3, c = column sums                 GEMV x 4
//   XbT = the batch's arrays read as CSC           nothing runs (P5_XT=csr2csc: csr2csc)
//   [gW1 | Q] = XbT [dH1 | H3]                     SpMM (64 columns, CSC input)
//   gW4T = s (W4T M + b4 c^T) - s Q                GEMM (beta = -s), GER
//   gb4  = s (W4T c + B b4 - XbT 1)                GEMV, AXPY, SpMV (CSC input)
//   Adam on every parameter                        kernel
//   G, u of the new weights                        GEMM, GEMV
// The baseline Trainer's equations; fp32 sums run in other orders.
//
// Knobs, read once from the environment:
//   P5_XT        csc or csr2csc (see above)            default csc
//   P5_XT_ALG    0, 1 or 2 (see above)                 default 0
//   P5_READERS   reader threads                        default 8
//   P5_CHUNK_MB  bytes per read, MiB                   default 32
//   P5_SLOTS     host buffers (RSS ~ SLOTS * CHUNK)    default 16
//   P5_PIN       1 = pin each buffer on first upload   default 1
//   P5_SAMPLE    profile: time phases every n-th step  default 16
//   P5_FREE      1 = free the big device buffers       default 0
//   P5_PROFILE   1 = print "p5: <name> <value>"        default 0
//
// Profile names (ms from the start of solve unless noted):
//   train.xt_csc (1 = CSC path, 0 = csr2csc), train.xt_alg (P5_XT_ALG)
//   solve.ctx_ms, solve.setup_ms, plan.ms (planner thread's own time)
//   load.first_ms, load.done_ms, load.GBps, load.read_ms (sum over readers),
//   load.slot_wait_ms (readers waiting for a buffer), load.up_wait_ms (uploader
//   waiting for a chunk), load.up_busy_ms (uploader copying)
//   solve.ready_ms (plan uploaded, descriptors made, workspace allocated)
//   train.e<k>_ms, train.e<k>_reorder_ms (GPU time per epoch, events)
//   train.<phase>_ms (estimated from sampled steps): spmm_fwd, dense, transpose
//   (empty with P5_XT=csc), grad_w1_w4, adam, gram
//   train.enqueue_ms, train.done_ms, solve.copyout_ms, solve.total_ms,
//   mem.peak_rss_mb, cpu.user_s, cpu.sys_s
#include "task.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

constexpr int H = 32, K = 16;  // hidden and latent widths
constexpr int H2 = 2 * H;      // width of the fused operands [W1 | W4T], [A1 | P], [dH1 | H3]
constexpr int kThreads = 256;  // threads per block, element-wise kernels

// ------------------------------------------------------------------ host utilities
using Clock = std::chrono::steady_clock;
double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
long env_long(const char* name, long def) {
  const char* e = std::getenv(name);
  return (e && *e) ? std::atol(e) : def;
}
bool g_prof = false;
void emit(const char* name, double v) {
  if (g_prof) std::fprintf(stderr, "p5: %s %.10g\n", name, v);
}

void ck(cudaError_t e, int line) {
  if (e != cudaSuccess)
    hpcbench::fatal(std::string("CUDA error, line ") + std::to_string(line) + ": " + cudaGetErrorString(e));
}
void ckb(cublasStatus_t e, int line) {
  if (e != CUBLAS_STATUS_SUCCESS)
    hpcbench::fatal(std::string("cuBLAS error ") + std::to_string(int(e)) + ", line " + std::to_string(line));
}
void cks(cusparseStatus_t e, int line) {
  if (e != CUSPARSE_STATUS_SUCCESS)
    hpcbench::fatal(std::string("cuSPARSE error, line ") + std::to_string(line) + ": " + cusparseGetErrorString(e));
}
#define CK(x) ck((x), __LINE__)
#define CKB(x) ckb((x), __LINE__)
#define CKS(x) cks((x), __LINE__)

template <class T>
class Queue {
 public:
  void push(const T& v) {
    {
      std::lock_guard<std::mutex> l(mu_);
      q_.push_back(v);
    }
    cv_.notify_one();
  }
  T pop() {
    std::unique_lock<std::mutex> l(mu_);
    cv_.wait(l, [&] { return !q_.empty(); });
    T v = q_.front();
    q_.pop_front();
    return v;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<T> q_;
};

// ------------------------------------------------------------------ the loader
struct Chunk {
  int slot;
  u64 off, len;
};

class Loader {
 public:
  void start(const hpcbench::Corpus& c, int readers, int slots, u64 chunk) {
    c_ = &c;
    chunk_ = chunk;
    nchunks_ = (c.bytes + chunk - 1) / chunk;
    buf_.resize(size_t(slots));
    for (int i = 0; i < slots; ++i) {
      buf_[size_t(i)] = static_cast<char*>(std::aligned_alloc(4096, chunk));
      if (!buf_[size_t(i)]) hpcbench::fatal("cannot allocate a host chunk buffer");
      free_.push(i);
    }
    read_ms_.assign(size_t(readers), 0.0);
    wait_ms_.assign(size_t(readers), 0.0);
    for (int r = 0; r < readers; ++r) threads_.emplace_back([this, r] { run(r); });
  }
  Chunk pop() { return full_.pop(); }
  void release(int slot) { free_.push(slot); }
  void join() {
    for (auto& t : threads_) t.join();
    threads_.clear();
  }
  void free_buffers() {
    for (char* b : buf_) std::free(b);
    buf_.clear();
  }
  char* buffer(int slot) const { return buf_[size_t(slot)]; }
  u64 nchunks() const { return nchunks_; }
  u64 chunk() const { return chunk_; }
  int slots() const { return int(buf_.size()); }
  double read_ms() const {
    double s = 0;
    for (double x : read_ms_) s += x;
    return s;
  }
  double wait_ms() const {
    double s = 0;
    for (double x : wait_ms_) s += x;
    return s;
  }

 private:
  void run(int r) {
    for (;;) {
      const Clock::time_point a = Clock::now();
      const int s = free_.pop();
      const Clock::time_point b = Clock::now();
      wait_ms_[size_t(r)] += ms_between(a, b);
      const u64 j = next_.fetch_add(1);
      if (j >= nchunks_) {
        free_.push(s);
        break;
      }
      const u64 off = j * chunk_, len = std::min(chunk_, c_->bytes - off);
      c_->read_at(buf_[size_t(s)], len, off);
      read_ms_[size_t(r)] += ms_between(b, Clock::now());
      full_.push(Chunk{s, off, len});
    }
  }

  const hpcbench::Corpus* c_ = nullptr;
  u64 chunk_ = 0, nchunks_ = 0;
  std::atomic<u64> next_{0};
  std::vector<char*> buf_;
  Queue<int> free_;
  Queue<Chunk> full_;
  std::vector<std::thread> threads_;
  std::vector<double> read_ms_, wait_ms_;
};

// ------------------------------------------------------------------ the plan
// For one epoch: where each row (in batch order) starts in the batch-ordered
// copy, and each step's row offsets counted from the step's first entry.
struct EpochPlan {
  std::vector<u64> gpos;  // N + 1
  std::vector<int> rel;   // steps x (BM + 1)
  std::vector<u64> base;  // steps
  std::vector<int> nnz;   // steps
};

void make_plan(const std::vector<u64>& rp, const u32* ord, u64 N, u64 BM, EpochPlan& P) {
  const u64 steps = (N + BM - 1) / BM;
  P.gpos.resize(N + 1);
  P.gpos[0] = 0;
  for (u64 i = 0; i < N; ++i) P.gpos[i + 1] = P.gpos[i] + (rp[ord[i] + 1] - rp[ord[i]]);
  P.rel.assign(steps * (BM + 1), 0);
  P.base.resize(steps);
  P.nnz.resize(steps);
  for (u64 s = 0; s < steps; ++s) {
    const u64 start = s * BM, B = std::min(BM, N - start), b0 = P.gpos[start];
    for (u64 r = 0; r <= B; ++r) P.rel[s * (BM + 1) + r] = int(P.gpos[start + r] - b0);
    P.base[s] = b0;
    P.nnz[s] = int(P.gpos[start + B] - b0);
  }
}

// ------------------------------------------------------------------ parameters
// One arena each for the parameters, Adam's m and v, and the gradients, all with
// this layout, so a single Adam kernel covers every parameter. W14 holds W1 and
// W4T interleaved: row g is W1 row g (32 floats) then W4T row g (32 floats).
struct Layout {
  u64 W14, b1, W2, b2, W3, b3, b4, total;
};
Layout make_layout(u64 D) {
  auto al = [](u64 x) { return (x + 63) / 64 * 64; };
  Layout L{};
  u64 o = 0;
  L.W14 = o; o = al(o + D * H2);
  L.b1 = o; o = al(o + H);
  L.W2 = o; o = al(o + H * K);
  L.b2 = o; o = al(o + K);
  L.W3 = o; o = al(o + K * H);
  L.b3 = o; o = al(o + H);
  L.b4 = o; o = al(o + D);
  L.total = o;
  return L;
}

struct Dev {
  cudaStream_t st = nullptr, cp = nullptr;  // training stream, upload stream
  cublasHandle_t cb = nullptr;
  cusparseHandle_t sp = nullptr;
  char* file = nullptr;                     // the corpus file, byte for byte
  const u64* indptr = nullptr;
  const u32* idx = nullptr;
  float* val = nullptr;                     // log1p(count), in place
  u32* order = nullptr;                     // both epochs' orders
  u32* bcol = nullptr;                      // the corpus in this epoch's batch order
  float* bval = nullptr;
  std::vector<u64*> gpos;                   // per epoch, from the plan
  std::vector<int*> rel;                    // per epoch, from the plan
  int* xt_ptr = nullptr;                    // P5_XT=csr2csc only: this step's batch
  int* xt_ind = nullptr;                    // transposed (CSR of Xb^T)
  float* xt_val = nullptr;
  float *w = nullptr, *m = nullptr, *v = nullptr, *g = nullptr;  // arenas
  float* AP = nullptr;                      // [A1 | P],   B x 64
  float* DH = nullptr;                      // [dH1 | H3], B x 64
  float *H1 = nullptr, *Z = nullptr, *A3 = nullptr, *HG = nullptr, *dA3 = nullptr, *dZ = nullptr, *T = nullptr;
  float *G = nullptr, *u = nullptr, *M = nullptr, *c = nullptr, *ones = nullptr;
  void* work = nullptr;                     // cuSPARSE workspace
  size_t work_cap = 0;
};

// ------------------------------------------------------------------ kernels
// One thread per element (Lecture 10's form).
unsigned blocks_for(u64 n) { return unsigned((n + kThreads - 1) / kThreads); }

__global__ void k_log1p(float* x, u64 n) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = log1pf(x[i]);
}

__global__ void k_fill(float* x, u64 n, float value) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = value;
}

// One warp per row of the batch order: lane l copies entries l, l + 32, ... of
// the row, so neighbouring threads touch neighbouring addresses.
__global__ void k_reorder(const u32* order, const u64* indptr, const u32* col, const float* val,
                          const u64* gpos, u32* bcol, float* bval, u64 N) {
  const u64 t = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  const u64 i = t / 32, lane = t % 32;
  if (i >= N) return;
  const u32 cell = order[i];
  const u64 a = indptr[cell], len = indptr[cell + 1] - a, d = gpos[i];
  for (u64 e = lane; e < len; e += 32) {
    bcol[d + e] = col[a + e];
    bval[d + e] = val[a + e];
  }
}

// For rows x cols: A[r][k] += b[k] (A has row stride lda); if R is given,
// R[r][k] = relu(A[r][k]) (R has row stride ldr).
__global__ void k_bias_relu(float* A, int lda, const float* b, float* R, int ldr, u64 rows, int cols) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * u64(cols)) return;
  const u64 r = i / u64(cols), k = i % u64(cols);
  const float a = A[r * u64(lda) + k] + b[k];
  A[r * u64(lda) + k] = a;
  if (R) R[r * u64(ldr) + k] = a > 0.f ? a : 0.f;
}

// dA3 = s (HG + u - P) where A3 > 0, else 0. dA3, A3, HG have row stride H;
// P has row stride ldp.
__global__ void k_dA3(float* dA3, const float* A3, const float* HG, const float* u, const float* P, int ldp,
                      float s, u64 rows) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * u64(H)) return;
  const u64 r = i / H, k = i % H;
  dA3[i] = A3[i] > 0.f ? s * (HG[i] + u[k] - P[r * u64(ldp) + k]) : 0.f;
}

// dH1 = T where A1 > 0, else 0. T has row stride H; dH1 and A1 their own.
__global__ void k_mask(float* dH1, int ldd, const float* T, const float* A1, int lda, u64 rows) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * u64(H)) return;
  const u64 r = i / H, k = i % H;
  dH1[r * u64(ldd) + k] = A1[r * u64(lda) + k] > 0.f ? T[i] : 0.f;
}

// Adam on every parameter: the baseline's adam_upd, element for element.
__global__ void k_adam(float* w, float* m, float* v, const float* g, u64 n, float c1, float c2) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gi = g[i];
  const float mi = 0.9f * m[i] + 0.1f * gi, vi = 0.999f * v[i] + 0.001f * gi * gi;
  m[i] = mi;
  v[i] = vi;
  w[i] -= 1e-3f * (mi / c1) / (sqrtf(vi / c2) + 1e-8f);
}

// ------------------------------------------------------------------ cuBLAS, row-major
// C [m x n] = alpha op(A) op(B) + beta C, with A, B, C stored row-major and
// lda, ldb, ldc their stored row lengths (row strides). cuBLAS is column-major,
// and a row-major matrix read column-major is its transpose, so this asks cuBLAS
// for C^T = op(B)^T op(A)^T.
void gemm(cublasHandle_t h, bool ta, bool tb, int m, int n, int k, float alpha, const float* A, int lda,
          const float* B, int ldb, float beta, float* C, int ldc) {
  CKB(cublasSgemm(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &alpha, B, ldb,
                  A, lda, &beta, C, ldc));
}

// y [cols] = column sums of row-major X [rows x cols] with row stride ldx.
void colsum(cublasHandle_t h, int rows, int cols, const float* X, int ldx, const float* ones, float* y) {
  const float one = 1.f, zero = 0.f;
  CKB(cublasSgemv(h, CUBLAS_OP_N, cols, rows, &one, X, ldx, ones, 1, &zero, y, 1));
}

// G = W4T^T W4T and u = W4T^T b4 for the current weights (W4T: right half of W14).
void gram(Dev& d, const Layout& L, int Di) {
  const float one = 1.f, zero = 0.f;
  const float* W4 = d.w + L.W14 + H;
  gemm(d.cb, true, false, H, H, Di, 1.f, W4, H2, W4, H2, 0.f, d.G, H);
  CKB(cublasSgemv(d.cb, CUBLAS_OP_N, H, Di, &one, W4, H2, d.w + L.b4, 1, &zero, d.u, 1));
}

}  // namespace

void hpcbench::solve(const Corpus& c, const Params& p, Result& out) {
  const Clock::time_point t_start = Clock::now();
  g_prof = env_long("P5_PROFILE", 0) != 0;
  const int readers = int(std::max(1L, env_long("P5_READERS", 8)));
  const int slots = int(std::max(2L, env_long("P5_SLOTS", 16)));
  const u64 chunk = u64(std::max(1L, env_long("P5_CHUNK_MB", 32))) << 20;
  const bool pin = env_long("P5_PIN", 1) != 0;
  const u64 sample = u64(std::max(1L, env_long("P5_SAMPLE", 16)));
  const bool free_dev = env_long("P5_FREE", 0) != 0;
  // The one change of this iteration: how the products with Xb^T see the batch.
  const char* xt_env = std::getenv("P5_XT");
  const std::string xt_mode = (xt_env && *xt_env) ? std::string(xt_env) : std::string("csc");
  if (xt_mode != "csc" && xt_mode != "csr2csc") hpcbench::fatal("P5_XT must be csc or csr2csc");
  const bool use_csc = xt_mode == "csc";
  const long xt_alg = env_long("P5_XT_ALG", 0);
  if (xt_alg < 0 || xt_alg > 2) hpcbench::fatal("P5_XT_ALG must be 0, 1 or 2");

  const u64 N = p.n_cells, D = p.n_genes, BM = p.batch, E = p.epochs;
  const u64 steps = (N + BM - 1) / BM;
  const int Bl = int(N - (steps - 1) * BM);  // rows in an epoch's last batch
  const int Di = int(D);
  const Layout L = make_layout(D);

  // 1. The readers start now.
  Loader ld;
  ld.start(c, readers, slots, chunk);

  // 4. The plan, on its own thread while the file streams in.
  std::vector<EpochPlan> plan(E);
  double plan_ms = 0;
  std::thread planner([&] {
    const Clock::time_point a = Clock::now();
    std::vector<u64> rp(N + 1);
    c.read_at(rp.data(), 8 * (N + 1), c.off_indptr);
    for (u64 e = 0; e < E; ++e) make_plan(rp, p.order + e * N, N, BM, plan[e]);
    plan_ms = ms_between(a, Clock::now());
  });

  // 2. CUDA start-up and the device copy of the file; the rest on a setup thread.
  Dev d;
  CK(cudaFree(0));
  const double t_ctx = ms_between(t_start, Clock::now());
  CK(cudaStreamCreate(&d.cp));
  CK(cudaStreamCreate(&d.st));
  CK(cudaMalloc(&d.file, c.bytes));
  d.indptr = reinterpret_cast<const u64*>(d.file + c.off_indptr);
  d.idx = reinterpret_cast<const u32*>(d.file + c.off_indices);
  d.val = reinterpret_cast<float*>(d.file + c.off_data);
  double t_setup = 0;
  std::thread setup([&] {
    CKB(cublasCreate(&d.cb));
    CKB(cublasSetStream(d.cb, d.st));
    CKS(cusparseCreate(&d.sp));
    CKS(cusparseSetStream(d.sp, d.st));
    CK(cudaMalloc(&d.order, E * N * sizeof(u32)));
    CK(cudaMemcpyAsync(d.order, p.order, E * N * sizeof(u32), cudaMemcpyHostToDevice, d.st));
    CK(cudaMalloc(&d.bcol, c.nnz * sizeof(u32)));
    CK(cudaMalloc(&d.bval, c.nnz * sizeof(float)));
    float** arenas[4] = {&d.w, &d.m, &d.v, &d.g};
    for (float** a : arenas) {
      CK(cudaMalloc(a, L.total * sizeof(float)));
      CK(cudaMemsetAsync(*a, 0, L.total * sizeof(float), d.st));
    }
    // W1 and W4T into the two halves of W14 (row pitch 64 floats on the device).
    CK(cudaMemcpy2DAsync(d.w + L.W14, H2 * sizeof(float), p.W1, H * sizeof(float), H * sizeof(float), D,
                         cudaMemcpyHostToDevice, d.st));
    CK(cudaMemcpy2DAsync(d.w + L.W14 + H, H2 * sizeof(float), p.W4T, H * sizeof(float), H * sizeof(float), D,
                         cudaMemcpyHostToDevice, d.st));
    const struct {
      u64 off;
      const float* src;
      u64 n;
    } init[6] = {{L.b1, p.b1, H}, {L.W2, p.W2, H * K}, {L.b2, p.b2, K},
                 {L.W3, p.W3, K * H}, {L.b3, p.b3, H}, {L.b4, p.b4, D}};
    for (const auto& x : init)
      CK(cudaMemcpyAsync(d.w + x.off, x.src, x.n * sizeof(float), cudaMemcpyHostToDevice, d.st));
    CK(cudaMalloc(&d.AP, BM * H2 * sizeof(float)));
    CK(cudaMalloc(&d.DH, BM * H2 * sizeof(float)));
    float** bh[5] = {&d.H1, &d.A3, &d.HG, &d.dA3, &d.T};
    for (float** a : bh) CK(cudaMalloc(a, BM * H * sizeof(float)));
    CK(cudaMalloc(&d.Z, BM * K * sizeof(float)));
    CK(cudaMalloc(&d.dZ, BM * K * sizeof(float)));
    CK(cudaMalloc(&d.G, H * H * sizeof(float)));
    CK(cudaMalloc(&d.u, H * sizeof(float)));
    CK(cudaMalloc(&d.M, H * H * sizeof(float)));
    CK(cudaMalloc(&d.c, H * sizeof(float)));
    CK(cudaMalloc(&d.ones, BM * sizeof(float)));
    k_fill<<<blocks_for(BM), kThreads, 0, d.st>>>(d.ones, BM, 1.f);
    CK(cudaGetLastError());
    gram(d, L, Di);  // G and u of the initial weights
    CK(cudaStreamSynchronize(d.st));
    t_setup = ms_between(t_start, Clock::now());
  });

  // 3. Upload: each chunk to its own byte offset on the device; log1p on the data part.
  std::vector<char> registered(size_t(ld.slots()), 0);
  double up_wait = 0, up_busy = 0, t_first = 0;
  for (u64 k = 0; k < ld.nchunks(); ++k) {
    const Clock::time_point a = Clock::now();
    const Chunk ch = ld.pop();
    const Clock::time_point b = Clock::now();
    up_wait += ms_between(a, b);
    char* src = ld.buffer(ch.slot);
    if (pin && !registered[size_t(ch.slot)]) {
      CK(cudaHostRegister(src, ld.chunk(), cudaHostRegisterDefault));
      registered[size_t(ch.slot)] = 1;
    }
    CK(cudaMemcpyAsync(d.file + ch.off, src, ch.len, cudaMemcpyHostToDevice, d.cp));
    const u64 lo = std::max(ch.off, c.off_data), hi = ch.off + ch.len;
    if (hi > lo) {
      const u64 nf = (hi - lo) / 4;
      k_log1p<<<blocks_for(nf), kThreads, 0, d.cp>>>(reinterpret_cast<float*>(d.file + lo), nf);
    }
    CK(cudaStreamSynchronize(d.cp));
    ld.release(ch.slot);
    up_busy += ms_between(b, Clock::now());
    if (k == 0) t_first = ms_between(t_start, Clock::now());
  }
  CK(cudaGetLastError());
  const double t_loaded = ms_between(t_start, Clock::now());
  ld.join();
  for (size_t i = 0; i < registered.size(); ++i)
    if (registered[i]) CK(cudaHostUnregister(ld.buffer(int(i))));
  ld.free_buffers();
  setup.join();
  planner.join();

  // The plan on the device; buffers for the transposed batch (P5_XT=csr2csc only).
  int max_nnz = 0;
  for (const EpochPlan& P : plan)
    for (int z : P.nnz) max_nnz = std::max(max_nnz, z);
  d.gpos.assign(E, nullptr);
  d.rel.assign(E, nullptr);
  for (u64 e = 0; e < E; ++e) {
    CK(cudaMalloc(&d.gpos[e], (N + 1) * sizeof(u64)));
    CK(cudaMalloc(&d.rel[e], steps * (BM + 1) * sizeof(int)));
    CK(cudaMemcpyAsync(d.gpos[e], plan[e].gpos.data(), (N + 1) * sizeof(u64), cudaMemcpyHostToDevice, d.st));
    CK(cudaMemcpyAsync(d.rel[e], plan[e].rel.data(), steps * (BM + 1) * sizeof(int), cudaMemcpyHostToDevice, d.st));
  }
  if (!use_csc) {
    CK(cudaMalloc(&d.xt_ptr, (D + 1) * sizeof(int)));
    CK(cudaMalloc(&d.xt_ind, size_t(max_nnz) * sizeof(int)));
    CK(cudaMalloc(&d.xt_val, size_t(max_nnz) * sizeof(float)));
  }

  // Views into the fused blocks (row stride H2 = 64).
  float* const W4 = d.w + L.W14 + H;   // W4T, D x 32
  float* const gW4 = d.g + L.W14 + H;  // its gradient (holds Q after the backward SpMM)
  float* const A1 = d.AP;              // B x 32
  float* const P = d.AP + H;           // B x 32
  float* const dH1 = d.DH;             // B x 32
  float* const H3 = d.DH + H;          // B x 32

  // cuSPARSE descriptors: dense ones once, sparse ones per step (as in Project 4).
  auto dn = [](u64 rows, u64 cols, float* ptr) {
    cusparseDnMatDescr_t mat;
    CKS(cusparseCreateDnMat(&mat, i64(rows), i64(cols), i64(cols), ptr, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    return mat;
  };
  cusparseDnMatDescr_t mW14 = dn(D, H2, d.w + L.W14), mG14 = dn(D, H2, d.g + L.W14);
  cusparseDnMatDescr_t mAP[2], mDH[2];
  cusparseDnVecDescr_t vOnes[2], vgb4;
  for (int f = 0; f < 2; ++f) {
    const u64 rows = f == 0 ? BM : u64(Bl);
    mAP[f] = dn(rows, H2, d.AP);
    mDH[f] = dn(rows, H2, d.DH);
    CKS(cusparseCreateDnVec(&vOnes[f], i64(rows), d.ones, CUDA_R_32F));
  }
  CKS(cusparseCreateDnVec(&vgb4, i64(D), d.g + L.b4, CUDA_R_32F));
  // X: the batch as CSR (B x D). XT: Xb^T (D x B). With P5_XT=csc, XT is the same
  // three arrays read as CSC: the batch's row offsets are Xb^T's column offsets
  // and its gene ids are Xb^T's row ids (L4 slide 61). With P5_XT=csr2csc, XT is a
  // CSR over the buffers that csr2csc fills each step (iteration-02).
  std::vector<cusparseSpMatDescr_t> X(E * steps), XT(E * steps);
  for (u64 e = 0; e < E; ++e)
    for (u64 s = 0; s < steps; ++s) {
      const u64 B = std::min(BM, N - s * BM), base = plan[e].base[s];
      const i64 nz = plan[e].nnz[s];
      CKS(cusparseCreateCsr(&X[e * steps + s], i64(B), i64(D), nz, d.rel[e] + s * (BM + 1), d.bcol + base,
                            d.bval + base, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                            CUDA_R_32F));
      if (use_csc)
        CKS(cusparseCreateCsc(&XT[e * steps + s], i64(D), i64(B), nz, d.rel[e] + s * (BM + 1), d.bcol + base,
                              d.bval + base, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                              CUDA_R_32F));
      else
        CKS(cusparseCreateCsr(&XT[e * steps + s], i64(D), i64(B), nz, d.xt_ptr, d.xt_ind, d.xt_val,
                              CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    }

  // One cuSPARSE workspace, sized from each epoch's largest step and its last step.
  const float one = 1.f, zero = 0.f;
  const cusparseOperation_t NT = CUSPARSE_OPERATION_NON_TRANSPOSE;
  const cusparseSpMMAlg_t alg = CUSPARSE_SPMM_ALG_DEFAULT;
  // The backward product's algorithm: P5_XT_ALG on the CSC path, iteration-02's
  // default on the csr2csc path.
  const cusparseSpMMAlg_t alg_bwd = !use_csc     ? alg
                                    : xt_alg == 1 ? CUSPARSE_SPMM_CSR_ALG1
                                    : xt_alg == 2 ? CUSPARSE_SPMM_CSR_ALG2
                                                  : CUSPARSE_SPMM_ALG_DEFAULT;
  auto work_for = [&](u64 e, u64 s) {
    const int B = int(std::min(BM, N - s * BM)), f = (u64(B) == BM) ? 0 : 1;
    const int nz = plan[e].nnz[s];
    const u64 base = plan[e].base[s];
    const float msc = -1.f;
    size_t need = 0, sz = 0;
    CKS(cusparseSpMM_bufferSize(d.sp, NT, NT, &one, X[e * steps + s], mW14, &zero, mAP[f], CUDA_R_32F, alg, &sz));
    need = std::max(need, sz);
    if (!use_csc) {
      CKS(cusparseCsr2cscEx2_bufferSize(d.sp, B, Di, nz, d.bval + base, d.rel[e] + s * (BM + 1),
                                        reinterpret_cast<const int*>(d.bcol + base), d.xt_val, d.xt_ptr,
                                        d.xt_ind, CUDA_R_32F, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
                                        CUSPARSE_CSR2CSC_ALG1, &sz));
      need = std::max(need, sz);
    }
    CKS(cusparseSpMM_bufferSize(d.sp, NT, NT, &one, XT[e * steps + s], mDH[f], &zero, mG14, CUDA_R_32F, alg_bwd,
                                &sz));
    need = std::max(need, sz);
    CKS(cusparseSpMV_bufferSize(d.sp, NT, &msc, XT[e * steps + s], vOnes[f], &one, vgb4, CUDA_R_32F,
                                CUSPARSE_SPMV_ALG_DEFAULT, &sz));
    need = std::max(need, sz);
    return need;
  };
  size_t need = 0;
  for (u64 e = 0; e < E; ++e) {
    u64 smax = 0;
    for (u64 s = 0; s < steps; ++s)
      if (plan[e].nnz[s] > plan[e].nnz[smax]) smax = s;
    need = std::max(need, std::max(work_for(e, smax), work_for(e, steps - 1)));
  }
  d.work_cap = need * 2 + (size_t(16) << 20);
  CK(cudaMalloc(&d.work, d.work_cap));
  CK(cudaStreamSynchronize(d.st));
  const double t_ready = ms_between(t_start, Clock::now());

  // 5-6. Train both epochs; the Adam state and the step count carry across.
  std::vector<cudaEvent_t> ev_ep(E + 1), ev_ro(2 * E);
  cudaEvent_t ev[7];
  for (auto& x : ev_ep) CK(cudaEventCreate(&x));
  for (auto& x : ev_ro) CK(cudaEventCreate(&x));
  for (auto& x : ev) CK(cudaEventCreate(&x));
  double ph[6] = {0, 0, 0, 0, 0, 0};
  u64 step_no = 0, sampled = 0;
  double bt1 = 1.0, bt2 = 1.0;
  const Clock::time_point t_train0 = Clock::now();
  CK(cudaEventRecord(ev_ep[0], d.st));
  for (u64 e = 0; e < E; ++e) {
    // the corpus in this epoch's batch order, one warp per row
    CK(cudaEventRecord(ev_ro[2 * e], d.st));
    k_reorder<<<unsigned((N * 32 + kThreads - 1) / kThreads), kThreads, 0, d.st>>>(
        d.order + e * N, d.indptr, d.idx, d.val, d.gpos[e], d.bcol, d.bval, N);
    CK(cudaGetLastError());
    CK(cudaEventRecord(ev_ro[2 * e + 1], d.st));
    for (u64 s = 0; s < steps; ++s) {
      const int B = int(std::min(BM, N - s * BM)), f = (u64(B) == BM) ? 0 : 1;
      const int nz = plan[e].nnz[s];
      const u64 base = plan[e].base[s];
      const int* rel = d.rel[e] + s * (BM + 1);
      cusparseSpMatDescr_t Xs = X[e * steps + s], XTs = XT[e * steps + s];
      const float sc = 2.0f / float(double(B) * double(D));
      bt1 *= 0.9;
      bt2 *= 0.999;
      const float c1 = float(1.0 - bt1), c2 = float(1.0 - bt2);  // bias corrections, as the baseline
      const float msc = -sc, sB = sc * float(B);
      const u64 nBH = u64(B) * H, nBK = u64(B) * K;
      const bool timed = g_prof && (step_no % sample == 0);

      if (timed) CK(cudaEventRecord(ev[0], d.st));
      // forward: [A1 | P] = Xb [W1 | W4T], one sparse product
      CKS(cusparseSpMM(d.sp, NT, NT, &one, Xs, mW14, &zero, mAP[f], CUDA_R_32F, alg, d.work));
      if (timed) CK(cudaEventRecord(ev[1], d.st));
      // layers 2 and 3, back to dH1, and the small gradients
      k_bias_relu<<<blocks_for(nBH), kThreads, 0, d.st>>>(A1, H2, d.w + L.b1, d.H1, H, u64(B), H);
      gemm(d.cb, false, false, B, K, H, 1.f, d.H1, H, d.w + L.W2, K, 0.f, d.Z, K);
      k_bias_relu<<<blocks_for(nBK), kThreads, 0, d.st>>>(d.Z, K, d.w + L.b2, nullptr, 0, u64(B), K);
      gemm(d.cb, false, false, B, H, K, 1.f, d.Z, K, d.w + L.W3, H, 0.f, d.A3, H);
      k_bias_relu<<<blocks_for(nBH), kThreads, 0, d.st>>>(d.A3, H, d.w + L.b3, H3, H2, u64(B), H);
      gemm(d.cb, false, false, B, H, H, 1.f, H3, H2, d.G, H, 0.f, d.HG, H);
      k_dA3<<<blocks_for(nBH), kThreads, 0, d.st>>>(d.dA3, d.A3, d.HG, d.u, P, H2, sc, u64(B));
      gemm(d.cb, false, true, B, K, H, 1.f, d.dA3, H, d.w + L.W3, H, 0.f, d.dZ, K);
      gemm(d.cb, false, true, B, H, K, 1.f, d.dZ, K, d.w + L.W2, K, 0.f, d.T, H);
      k_mask<<<blocks_for(nBH), kThreads, 0, d.st>>>(dH1, H2, d.T, A1, H2, u64(B));
      gemm(d.cb, true, false, K, H, B, 1.f, d.Z, K, d.dA3, H, 0.f, d.g + L.W3, H);
      gemm(d.cb, true, false, H, K, B, 1.f, d.H1, H, d.dZ, K, 0.f, d.g + L.W2, K);
      gemm(d.cb, true, false, H, H, B, 1.f, H3, H2, H3, H2, 0.f, d.M, H);
      colsum(d.cb, B, H, dH1, H2, d.ones, d.g + L.b1);
      colsum(d.cb, B, K, d.dZ, K, d.ones, d.g + L.b2);
      colsum(d.cb, B, H, d.dA3, H, d.ones, d.g + L.b3);
      colsum(d.cb, B, H, H3, H2, d.ones, d.c);
      CK(cudaGetLastError());
      if (timed) CK(cudaEventRecord(ev[2], d.st));
      // Xb^T for the two products below. P5_XT=csc: nothing to do, XTs reads the
      // batch's own arrays as CSC. P5_XT=csr2csc: transpose the batch (iteration-02).
      if (!use_csc)
        CKS(cusparseCsr2cscEx2(d.sp, B, Di, nz, d.bval + base, rel, reinterpret_cast<const int*>(d.bcol + base),
                               d.xt_val, d.xt_ptr, d.xt_ind, CUDA_R_32F, CUSPARSE_ACTION_NUMERIC,
                               CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, d.work));
      if (timed) CK(cudaEventRecord(ev[3], d.st));
      // gradients of W1, W4T and b4: [gW1 | Q] = Xb^T [dH1 | H3], one sparse product,
      // then gW4T = s (W4T M + b4 c^T) - s Q in place over Q
      CKS(cusparseSpMM(d.sp, NT, NT, &one, XTs, mDH[f], &zero, mG14, CUDA_R_32F, alg_bwd, d.work));
      gemm(d.cb, false, false, Di, H, H, sc, W4, H2, d.M, H, msc, gW4, H2);
      CKB(cublasSger(d.cb, H, Di, &sc, d.c, 1, d.w + L.b4, 1, gW4, H2));
      CKB(cublasSgemv(d.cb, CUBLAS_OP_T, H, Di, &sc, W4, H2, d.c, 1, &zero, d.g + L.b4, 1));
      CKB(cublasSaxpy(d.cb, Di, &sB, d.w + L.b4, 1, d.g + L.b4, 1));
      CKS(cusparseSpMV(d.sp, NT, &msc, XTs, vOnes[f], &one, vgb4, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d.work));
      if (timed) CK(cudaEventRecord(ev[4], d.st));
      // Adam on every parameter
      k_adam<<<blocks_for(L.total), kThreads, 0, d.st>>>(d.w, d.m, d.v, d.g, L.total, c1, c2);
      CK(cudaGetLastError());
      if (timed) CK(cudaEventRecord(ev[5], d.st));
      // G and u of the new weights, for the next step
      gram(d, L, Di);
      if (timed) {
        CK(cudaEventRecord(ev[6], d.st));
        CK(cudaEventSynchronize(ev[6]));
        for (int q = 0; q < 6; ++q) {
          float t = 0.f;
          CK(cudaEventElapsedTime(&t, ev[q], ev[q + 1]));
          ph[q] += t;
        }
        ++sampled;
      }
      ++step_no;
    }
    CK(cudaEventRecord(ev_ep[e + 1], d.st));
  }
  const double enqueue_ms = ms_between(t_train0, Clock::now());
  CK(cudaStreamSynchronize(d.st));
  const double t_trained = ms_between(t_start, Clock::now());

  // 7. Copy the trained parameters out (W1 and W4T from the halves of W14).
  const Clock::time_point t_copy0 = Clock::now();
  CK(cudaMemcpy2D(out.W1, H * sizeof(float), d.w + L.W14, H2 * sizeof(float), H * sizeof(float), D,
                  cudaMemcpyDeviceToHost));
  CK(cudaMemcpy2D(out.W4T, H * sizeof(float), d.w + L.W14 + H, H2 * sizeof(float), H * sizeof(float), D,
                  cudaMemcpyDeviceToHost));
  const struct {
    float* dst;
    u64 off;
    u64 n;
  } outs[6] = {{out.b1, L.b1, H}, {out.W2, L.W2, H * K}, {out.b2, L.b2, K},
               {out.W3, L.W3, K * H}, {out.b3, L.b3, H}, {out.b4, L.b4, D}};
  for (const auto& o : outs) CK(cudaMemcpy(o.dst, d.w + o.off, o.n * sizeof(float), cudaMemcpyDeviceToHost));
  const double copy_ms = ms_between(t_copy0, Clock::now());

  if (g_prof) {
    emit("train.xt_csc", use_csc ? 1.0 : 0.0);
    emit("train.xt_alg", double(xt_alg));
    emit("solve.ctx_ms", t_ctx);
    emit("solve.setup_ms", t_setup);
    emit("plan.ms", plan_ms);
    emit("load.first_ms", t_first);
    emit("load.done_ms", t_loaded);
    emit("load.GBps", double(c.bytes) / 1e9 / (t_loaded / 1e3));
    emit("load.read_ms", ld.read_ms());
    emit("load.slot_wait_ms", ld.wait_ms());
    emit("load.up_wait_ms", up_wait);
    emit("load.up_busy_ms", up_busy);
    emit("load.readers", readers);
    emit("load.chunk_mb", double(chunk >> 20));
    emit("load.slots", slots);
    emit("load.pin", pin ? 1.0 : 0.0);
    emit("solve.ready_ms", t_ready);
    for (u64 e = 0; e < E; ++e) {
      float te = 0.f, tr = 0.f;
      CK(cudaEventElapsedTime(&te, ev_ep[e], ev_ep[e + 1]));
      CK(cudaEventElapsedTime(&tr, ev_ro[2 * e], ev_ro[2 * e + 1]));
      const std::string k = "train.e" + std::to_string(e + 1);
      emit((k + "_ms").c_str(), te);
      emit((k + "_reorder_ms").c_str(), tr);
    }
    emit("train.steps", double(step_no));
    emit("train.enqueue_ms", enqueue_ms);
    emit("train.done_ms", t_trained);
    const char* names[6] = {"train.spmm_fwd_ms", "train.dense_ms", "train.transpose_ms",
                            "train.grad_w1_w4_ms", "train.adam_ms", "train.gram_ms"};
    const double scale = sampled ? double(step_no) / double(sampled) : 0.0;
    for (int q = 0; q < 6; ++q) emit(names[q], ph[q] * scale);
    emit("solve.copyout_ms", copy_ms);
    emit("solve.total_ms", ms_between(t_start, Clock::now()));
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
    emit("mem.peak_rss_mb", double(ru.ru_maxrss) / 1024.0);
    emit("cpu.user_s", double(ru.ru_utime.tv_sec) + 1e-6 * double(ru.ru_utime.tv_usec));
    emit("cpu.sys_s", double(ru.ru_stime.tv_sec) + 1e-6 * double(ru.ru_stime.tv_usec));
  }

  // Host-side descriptors and events. Device memory is released at process exit
  // unless P5_FREE=1 (useful on a shared development GPU).
  for (auto& x : X) cusparseDestroySpMat(x);
  for (auto& x : XT) cusparseDestroySpMat(x);
  cusparseDestroyDnMat(mW14);
  cusparseDestroyDnMat(mG14);
  for (int f = 0; f < 2; ++f) {
    cusparseDestroyDnMat(mAP[f]);
    cusparseDestroyDnMat(mDH[f]);
    cusparseDestroyDnVec(vOnes[f]);
  }
  cusparseDestroyDnVec(vgb4);
  for (auto& x : ev_ep) cudaEventDestroy(x);
  for (auto& x : ev_ro) cudaEventDestroy(x);
  for (auto& x : ev) cudaEventDestroy(x);
  if (free_dev) {
    CK(cudaFree(d.file));
    CK(cudaFree(d.bcol));
    CK(cudaFree(d.bval));
    cusparseDestroy(d.sp);
    cublasDestroy(d.cb);
  }
}
