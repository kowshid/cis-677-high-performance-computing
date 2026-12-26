// Project 5 -- iteration-05: iteration-04 with the batch-ordered copies built during the load.
// Built only from techniques in the CIS 677 lectures.
//
// THE ONE CHANGE
//   Up to iteration-04 each epoch starts with k_reorder: one kernel that copies
//   the whole corpus (gene ids and values, 8.84 GB) into that epoch's batch
//   order, so that each step's batch is one contiguous CSR matrix. It runs on the
//   training clock and nothing else can run beside it: 75.7 ms per epoch, 151 ms
//   per run (Nsight Systems, Dec 9: 6.4% of the training GPU time). Meanwhile,
//   during the ~2.6 s load, the GPU only receives copies and runs log1p.
//   Here every epoch gets its own batch-ordered copy, filled while the file
//   streams in. After each chunk lands, the uploader finds the cells whose gene
//   ids (or values) are now all on the device and copies them into their place
//   in every epoch's copy (k_scatter: one warp per cell, k_reorder's access
//   pattern, read once and written once per epoch). When the last chunk lands
//   only its own cells are left, and both epochs start without a reorder.
//   Lecture sources: L13 "Project 5 rewards optimizations that Project 4 did not
//   need" ("convert once, while loading: log1p and layout cost time in epoch 1
//   and save it in epoch 2"; "overlap the loading stages"); L10 (singlet: "the
//   loader decodes straight into the arrays the analysis uses ... design the
//   loader around the final layout (Lecture 7)"); L10 one warp per row.
//
// WHAT IT COSTS (the measurement decides the sign)
//   * GPU memory: one batch-ordered copy per epoch, 8.84 GB each, 17.7 GB for
//     two (~27 GB in all on the 48 GB card). The task does not limit GPU memory.
//   * GPU bytes: each array is read once and written once per epoch (4.4 + 8.8 GB
//     per array, 26.5 GB in all) instead of read and written once per epoch by
//     k_reorder (35.4 GB), and it runs while the GPU is otherwise idle.
//   * Host: the planner also builds, for each epoch, where every cell (in file
//     order) starts in that epoch's copy (N u64 = 12.6 MB per epoch, uploaded
//     once), and keeps its copy of indptr until the load ends (12.6 MB):
//     ~38 MB more peak RSS.
//   * The uploader thread: per chunk two binary searches and at most two kernel
//     launches, enqueued after the chunk's slot goes back to the readers. The
//     load is CPU-bound (iteration-04's sweep), so this has to stay small;
//     load.done_ms shows it. After the last chunk: the cells of the last chunks
//     (load.tail_ms).
//
// KNOB FOR THIS CHANGE (both paths are in this one binary, so the A/B is one
// build in one session):
//   P5_REORDER   load (default): the copies are built during the load;
//                epoch: iteration-04's k_reorder at the start of each epoch into
//                one reused copy, unchanged.
//   With more than kMaxEpochs = 4 epochs, load falls back to epoch.
//
// CORRECTNESS: every gene id and value lands at the position, with the bits, that
//   k_reorder gives it (values after log1p: the scatter of a chunk's cells is
//   enqueued on the upload stream after that chunk's copy and log1p). The
//   training is untouched: the same losses as iteration-04 up to the run-to-run
//   spread of its sums.
//
// EVERYTHING ELSE IS ITERATION-04: the loader and its defaults (8 readers, 4 MiB
// chunks, 128 slots), CUDA start-up overlap, pinned upload, the plan thread,
// Xb^T read as CSC (P5_XT, P5_XT_ALG), the fused SpMMs (W14 interleaved, AP and
// DH buffers), Adam, the Gram form, the other knobs and the profile names (so
// the profiles compare line by line).
//
// THE PIPELINE (lecture source in brackets)
//   1. Loader [L7 loader pipeline, large reads front to back; L4 reuse buffers]:
//      P5_READERS threads, P5_CHUNK_MB chunks, P5_SLOTS host buffers, read_at.
//   2. CUDA start-up overlaps the read [L11 step 3]; a setup thread makes the
//      cuBLAS/cuSPARSE handles and buffers while the main thread uploads.
//   3. Upload [L10, L11 pinned, copy once]: every chunk to the same byte offset on
//      the device, so the device copy is already CSR; log1p on the data part.
//   4. Plan (host thread during the read): each step's row offsets, both epochs.
//   5. While the file streams in (P5_REORDER=load): each chunk's complete cells
//      copied into every epoch's batch order, one warp per cell [L13, L10].
//      P5_REORDER=epoch: per epoch, the corpus copied into batch order [L10].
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
//   P5_REORDER   load or epoch (see above)             default load
//   P5_READERS   reader threads                        default 8
//   P5_CHUNK_MB  bytes per read, MiB                   default 4  (iteration-03: 32)
//   P5_SLOTS     host buffers (RSS ~ SLOTS * CHUNK)    default 128 (iteration-03: 16)
//   P5_PIN       1 = pin each buffer on first upload   default 1
//   P5_SAMPLE    profile: time phases every n-th step  default 16
//   P5_FREE      1 = free the big device buffers       default 0
//   P5_PROFILE   1 = print "p5: <name> <value>"        default 0
//
// Profile names (ms from the start of solve unless noted):
//   train.xt_csc (1 = CSC path, 0 = csr2csc), train.xt_alg (P5_XT_ALG)
//   load.reorder (1 = load, 0 = epoch), load.scatters (scatter launches),
//   load.tail_ms (after the last chunk: the last cells copied, ms),
//   mem.gpu_used_mb (whole GPU, every process, when training starts)
//   solve.ctx_ms, solve.setup_ms, plan.ms (planner thread's own time)
//   load.first_ms, load.done_ms, load.GBps, load.read_ms (sum over readers),
//   load.slot_wait_ms (readers waiting for a buffer), load.up_wait_ms (uploader
//   waiting for a chunk), load.up_busy_ms (uploader copying)
//   solve.ready_ms (plan uploaded, descriptors made, workspace allocated)
//   train.e<k>_ms, train.e<k>_reorder_ms (GPU time per epoch, events; the
//   reorder is ~0 with P5_REORDER=load)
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

// P5_REORDER=load bookkeeping, on the uploader thread. Chunks arrive out of
// order; bytes [0, bytes()) of the file are on the device once every chunk that
// covers them has been copied.
class Prefix {
 public:
  Prefix(u64 nchunks, u64 chunk, u64 total) : done_(size_t(nchunks), 0), chunk_(chunk), total_(total) {}
  void mark(u64 off) {
    done_[size_t(off / chunk_)] = 1;
    while (next_ < done_.size() && done_[next_]) ++next_;
  }
  u64 bytes() const { return std::min(u64(next_) * chunk_, total_); }

 private:
  std::vector<char> done_;
  size_t next_ = 0;
  u64 chunk_, total_;
};

// How many cells, from cell 0 on, have every 4-byte entry of the array that
// starts at byte `region` inside the first `prefix` bytes of the file (rp: the
// host copy of indptr, N + 1 values, rp[0] = 0).
u64 cells_ready(const std::vector<u64>& rp, u64 region, u64 prefix) {
  if (prefix < region) return 0;
  const u64 have = (prefix - region) / 4;
  return u64(std::upper_bound(rp.begin() + 1, rp.end(), have) - (rp.begin() + 1));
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
  std::vector<u32*> bcol;                   // per epoch: the corpus in that epoch's batch order
  std::vector<float*> bval;                 // (P5_REORDER=epoch: one copy, reused)
  std::vector<u64*> dst;                    // P5_REORDER=load: dst[e][cell], where the cell starts in copy e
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

// P5_REORDER=load: the same copies, built while the file streams in. Cells in
// file order [c0, c1), one warp per cell: lane l copies entries l, l + 32, ... of
// the cell from the device copy of the file (src: gene ids or values) into its
// place in every epoch's copy. Each entry is read once and written once per epoch.
constexpr int kMaxEpochs = 4;
template <class T>
struct ScatterDst {
  const u64* dst[kMaxEpochs];  // dst[e][cell]: where the cell starts in copy e
  T* out[kMaxEpochs];          // copy e (gene ids or values)
  int E;
};

template <class T>
__global__ void k_scatter(const u64* indptr, const T* src, ScatterDst<T> o, u64 c0, u64 c1) {
  const u64 t = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  const u64 cell = c0 + t / 32, lane = t % 32;
  if (cell >= c1) return;
  const u64 a = indptr[cell], len = indptr[cell + 1] - a;
  u64 d[kMaxEpochs] = {0, 0, 0, 0};
#pragma unroll
  for (int e = 0; e < kMaxEpochs; ++e)
    if (e < o.E) d[e] = o.dst[e][cell];
  for (u64 k = lane; k < len; k += 32) {
    const T x = src[a + k];
#pragma unroll
    for (int e = 0; e < kMaxEpochs; ++e)
      if (e < o.E) o.out[e][d[e] + k] = x;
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
  const int slots = int(std::max(2L, env_long("P5_SLOTS", 128)));
  const u64 chunk = u64(std::max(1L, env_long("P5_CHUNK_MB", 4))) << 20;
  const bool pin = env_long("P5_PIN", 1) != 0;
  const u64 sample = u64(std::max(1L, env_long("P5_SAMPLE", 16)));
  const bool free_dev = env_long("P5_FREE", 0) != 0;
  // iteration-03's change: how the products with Xb^T see the batch.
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
  // The one change of this iteration: when the batch-ordered copies are built.
  const char* ro_env = std::getenv("P5_REORDER");
  const std::string ro_mode = (ro_env && *ro_env) ? std::string(ro_env) : std::string("load");
  if (ro_mode != "load" && ro_mode != "epoch") hpcbench::fatal("P5_REORDER must be load or epoch");
  const bool load_mode = ro_mode == "load" && E <= u64(kMaxEpochs);

  // 1. The readers start now.
  Loader ld;
  ld.start(c, readers, slots, chunk);

  // 4. The plan, on its own thread while the file streams in. It keeps indptr
  // (rp) for the uploader, and with P5_REORDER=load it also builds, per epoch,
  // where each cell (in file order) starts in that epoch's copy (hdst).
  std::vector<EpochPlan> plan(E);
  std::vector<u64> rp(N + 1);
  std::vector<std::vector<u64>> hdst(load_mode ? E : 0);
  std::atomic<bool> plan_ready{false}, setup_ready{false};
  double plan_ms = 0;
  std::thread planner([&] {
    const Clock::time_point a = Clock::now();
    c.read_at(rp.data(), 8 * (N + 1), c.off_indptr);
    for (u64 e = 0; e < E; ++e) make_plan(rp, p.order + e * N, N, BM, plan[e]);
    for (u64 e = 0; e < hdst.size(); ++e) {
      hdst[e].resize(N);
      const u32* ord = p.order + e * N;
      for (u64 i = 0; i < N; ++i) hdst[e][ord[i]] = plan[e].gpos[i];
    }
    plan_ms = ms_between(a, Clock::now());
    plan_ready.store(true, std::memory_order_release);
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
    // The batch-ordered copies: one per epoch (load), or one reused (epoch).
    d.bcol.assign(E, nullptr);
    d.bval.assign(E, nullptr);
    for (u64 e = 0; e < E; ++e) {
      if (e == 0 || load_mode) {
        CK(cudaMalloc(&d.bcol[e], c.nnz * sizeof(u32)));
        CK(cudaMalloc(&d.bval[e], c.nnz * sizeof(float)));
      } else {
        d.bcol[e] = d.bcol[0];
        d.bval[e] = d.bval[0];
      }
    }
    d.dst.assign(load_mode ? E : 0, nullptr);
    for (u64*& x : d.dst) CK(cudaMalloc(&x, N * sizeof(u64)));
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
    setup_ready.store(true, std::memory_order_release);
  });

  // 3. Upload: each chunk to its own byte offset on the device; log1p on the data
  // part. P5_REORDER=load: then the cells that are now complete go to their places
  // in every epoch's copy, on the same stream, so after their log1p.
  std::vector<char> registered(size_t(ld.slots()), 0);
  double up_wait = 0, up_busy = 0, t_first = 0;
  Prefix have(ld.nchunks(), ld.chunk(), c.bytes);
  u64 cells_col = 0, cells_val = 0;  // cells already in every copy: gene ids, values
  bool staged = false;               // hdst copied to the device
  int scatters = 0;
  const u64 ptr_end = c.off_indptr + 8 * (N + 1);
  auto scatter_ready = [&] {
    if (!staged) {
      if (!plan_ready.load(std::memory_order_acquire) || !setup_ready.load(std::memory_order_acquire)) return;
      for (u64 e = 0; e < E; ++e)
        CK(cudaMemcpyAsync(d.dst[e], hdst[e].data(), N * sizeof(u64), cudaMemcpyHostToDevice, d.cp));
      staged = true;
    }
    const u64 pre = have.bytes();
    if (pre < ptr_end) return;  // indptr itself is not all on the device yet
    const u64 nc = cells_ready(rp, c.off_indices, pre), nv = cells_ready(rp, c.off_data, pre);
    if (nc > cells_col) {
      ScatterDst<u32> o{};
      o.E = int(E);
      for (u64 e = 0; e < E; ++e) {
        o.dst[e] = d.dst[e];
        o.out[e] = d.bcol[e];
      }
      k_scatter<u32><<<blocks_for((nc - cells_col) * 32), kThreads, 0, d.cp>>>(d.indptr, d.idx, o, cells_col, nc);
      cells_col = nc;
      ++scatters;
    }
    if (nv > cells_val) {
      ScatterDst<float> o{};
      o.E = int(E);
      for (u64 e = 0; e < E; ++e) {
        o.dst[e] = d.dst[e];
        o.out[e] = d.bval[e];
      }
      k_scatter<float><<<blocks_for((nv - cells_val) * 32), kThreads, 0, d.cp>>>(d.indptr, d.val, o, cells_val, nv);
      cells_val = nv;
      ++scatters;
    }
    CK(cudaGetLastError());
  };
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
    if (load_mode) {  // enqueued after the slot is back with the readers
      have.mark(ch.off);
      scatter_ready();
    }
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
  // P5_REORDER=load: the cells of the last chunks; then every copy is complete.
  double tail_ms = 0;
  if (load_mode) {
    const Clock::time_point a = Clock::now();
    scatter_ready();
    CK(cudaStreamSynchronize(d.cp));
    if (cells_col != N || cells_val != N) hpcbench::fatal("load-time reorder: not every cell was copied");
    tail_ms = ms_between(a, Clock::now());
    std::vector<std::vector<u64>>().swap(hdst);
  }
  std::vector<u64>().swap(rp);

  // The plan on the device; buffers for the transposed batch (P5_XT=csr2csc only).
  int max_nnz = 0;
  for (const EpochPlan& P : plan)
    for (int z : P.nnz) max_nnz = std::max(max_nnz, z);
  d.gpos.assign(E, nullptr);
  d.rel.assign(E, nullptr);
  for (u64 e = 0; e < E; ++e) {
    if (!load_mode) {  // k_reorder's row starts (the load-time copies used hdst)
      CK(cudaMalloc(&d.gpos[e], (N + 1) * sizeof(u64)));
      CK(cudaMemcpyAsync(d.gpos[e], plan[e].gpos.data(), (N + 1) * sizeof(u64), cudaMemcpyHostToDevice, d.st));
    }
    CK(cudaMalloc(&d.rel[e], steps * (BM + 1) * sizeof(int)));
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
      CKS(cusparseCreateCsr(&X[e * steps + s], i64(B), i64(D), nz, d.rel[e] + s * (BM + 1), d.bcol[e] + base,
                            d.bval[e] + base, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                            CUDA_R_32F));
      if (use_csc)
        CKS(cusparseCreateCsc(&XT[e * steps + s], i64(D), i64(B), nz, d.rel[e] + s * (BM + 1), d.bcol[e] + base,
                              d.bval[e] + base, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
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
      CKS(cusparseCsr2cscEx2_bufferSize(d.sp, B, Di, nz, d.bval[e] + base, d.rel[e] + s * (BM + 1),
                                        reinterpret_cast<const int*>(d.bcol[e] + base), d.xt_val, d.xt_ptr,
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
  size_t gpu_free = 0, gpu_total = 0;
  CK(cudaMemGetInfo(&gpu_free, &gpu_total));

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
    // P5_REORDER=epoch: the corpus in this epoch's batch order, one warp per row.
    // P5_REORDER=load: copy e was built during the load; nothing runs here.
    CK(cudaEventRecord(ev_ro[2 * e], d.st));
    if (!load_mode) {
      k_reorder<<<unsigned((N * 32 + kThreads - 1) / kThreads), kThreads, 0, d.st>>>(
          d.order + e * N, d.indptr, d.idx, d.val, d.gpos[e], d.bcol[e], d.bval[e], N);
      CK(cudaGetLastError());
    }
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
        CKS(cusparseCsr2cscEx2(d.sp, B, Di, nz, d.bval[e] + base, rel, reinterpret_cast<const int*>(d.bcol[e] + base),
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
    emit("load.reorder", load_mode ? 1.0 : 0.0);
    emit("load.scatters", double(scatters));
    emit("load.tail_ms", tail_ms);
    emit("mem.gpu_used_mb", double(gpu_total - gpu_free) / 1048576.0);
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
    for (u64 e = 0; e < E; ++e)
      if (e == 0 || load_mode) {
        CK(cudaFree(d.bcol[e]));
        CK(cudaFree(d.bval[e]));
      }
    for (u64* x : d.dst) CK(cudaFree(x));
    cusparseDestroy(d.sp);
    cublasDestroy(d.cb);
  }
}
