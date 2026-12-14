// src/solution.cpp -- TIMED.  (CIS 677 Project 4, iteration 6: pinned upload)
//
//     void hpcbench::solve(const Work& w, const Params& p, Result& out);
//
// Iteration 6 = iteration 5 + ONE change: the host buffers that are uploaded are
// pinned (page-locked) first, so the copies run at the PCIe rate instead of
// through the driver's pageable staging (12.3 GB/s pinned
// against 4.7 GB/s pageable, measured). src/prepare.cpp and the X.p4 format are iteration 4's.
//
// How: the buffers are pinned where they already are, with cudaHostRegister,
// after the read has filled them. Allocating new pinned memory with
// cudaHostAlloc was measured at ~0.5 ms per MB (~40 ms for this upload) and could
// only start once the CUDA context exists, which would put the read back on the
// critical path; registering the filled buffers was measured at ~5 ms for 74 MB.
//   * the main thread waits for the context (a new signal from the init thread),
//     then registers the X.p4 blob (80 MB) and the converted weights (28 MB) while
//     the init thread creates the cuBLAS handle and the device buffers;
//   * the uploads are then copies from pinned memory;
//   * the buffers are unregistered after the epoch's kernels are queued, while
//     the GPU is still training, so that work stays off the critical path.
// If registration fails, the upload falls back to pageable copies (as before).
//
// X.p4 (written by src/prepare.cpp), 2 bytes per non-zero plus a block index:
//   * the gene as a 1-byte delta (delta encoding + byte packing)
//     with escape entries for deltas above 255;
//   * the value as a 1-byte code into a 256-entry table (dictionary
//     codes) holding float(value) exactly;
//   * per 32-entry block: where it starts and the running total before it.
//
// Flow, from t = 0:
//     thread "init":   CUDA context -> (signal) -> cuBLAS handle, stream, buffers
//     main + 3 more:   read X.p4 in 4 parallel slices (pread), then each converts
//                      a quarter of the initial weights to fp32; the main thread
//                      checks the block index, then pins both buffers
//     as soon as the device buffers exist: upload X.p4 (one copy, pinned), decode
//     it once on the GPU through shared-memory tiles into CSR (u64 row_ptr, u32
//     col, f32 val), then the epoch and the copy back, unchanged.
//
// One step, B cells (256; the last is 192), s = 2 / (B * n_genes):
//   C4  = b4 - Xb                       fill + scatter from the CSR rows
//   H1  = relu(Xb W1 + b1)              SGEMM + bias/relu
//   Z   = H1 W2 + b2, H3 = relu(Z W3 + b3)
//   C4  = s (H3 W4) + s C4  = dXh       one SGEMM: alpha = beta = s
//   dH3 = dXh W4^T  (W4 before Adam)    dW4 = H3^T dXh, db4 = colsum(dXh)
//   dA3 = dH3 [H3 > 0] ... dA1 = dH1 [H1 > 0], dW1 = Xb^T dA1, db1 = colsum(dA1)
//   Adam over all parameters in one kernel, bias correction as the CPU reference.
//
// Profiling hooks, both free when unused:
//   HPCBENCH_P4_TRACE=1  prints when each phase ends (from both threads), and the
//                        mean batch loss (adds a few synchronisations)
//   NVTX ranges          name each phase, per thread, and each step on an Nsight
//                        Systems timeline
//
// Still left for later iterations: cuSPARSE for layer 1, fused per-step kernels,
// fp16 inputs with fp32 sums, Adam on a second stream.
#include "task.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ---- file format, mirrored in src/prepare.cpp ----
constexpr u64 kMagic = 0x3230305550473450ull;  // "P4GPU002" (with a block index)
constexpr u32 kKindGapCode = 1;                // u16 entry: gap byte | code byte << 8
constexpr u32 kKindColVal = 2;                 // fallback: u16 col[], then f32 val[]
constexpr u32 kEscape = 255;                   // code of an escape entry (gap 255, no value)
constexpr u32 kBlock = 32;                     // entries per decode block (prepare.cpp)
constexpr u32 kTileBlocks = 128;               // decode blocks per thread block = threads per block
constexpr u32 kTile = kTileBlocks * kBlock;    // entries per shared-memory tile (4,096)
struct Header {
  u64 magic;
  u64 n_cells, n_genes, nnz;
  u64 n_entries;    // kind 1: non-zeros + escapes; kind 2: non-zeros
  u32 kind;
  u32 n_codes;
  u64 off_rowptr;   // byte offsets from the start of the file
  u64 off_entries;
  u64 off_vals;     // kind 2 only
  u64 file_bytes;
  u64 n_blocks;       // kind 1: blocks in the index; kind 2: 0
  u64 off_blk_start;  // kind 1: u32 blk_start[n_blocks + 1]
  u64 off_blk_base;   // kind 1: u16 blk_base[n_blocks]
  u64 reserved[3];
};
static_assert(sizeof(Header) == 128, "Header must be 128 bytes");
constexpr u64 kTableBytes = 256 * sizeof(float);

// ---- errors ----
void ck(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess)
    hpcbench::fatal(std::string("solution.cpp:") + std::to_string(line) + ": " + what + ": " +
                    cudaGetErrorString(e));
}
void ck(cublasStatus_t s, const char* what, int line) {
  if (s != CUBLAS_STATUS_SUCCESS)
    hpcbench::fatal(std::string("solution.cpp:") + std::to_string(line) + ": " + what +
                    ": cuBLAS status " + std::to_string(int(s)));
}
#define CK(x) ck((x), #x, __LINE__)

// ---- profiling: phase trace (HPCBENCH_P4_TRACE=1) and NVTX ranges ----
using clk = std::chrono::steady_clock;
struct Trace {
  clk::time_point t0;
  bool on;
  double ms() const { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }
  void mark(const char* what) const {
    if (on) std::fprintf(stderr, "  [p4 %8.2f ms] %s\n", ms(), what);
  }
};
struct Range {  // an NVTX range for the lifetime of the object
  explicit Range(const char* name) { nvtxRangePushA(name); }
  ~Range() { nvtxRangePop(); }
  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
};

// ---- parameter arena: every segment starts on a 64-float (256-byte) boundary ----
struct Layout {
  u64 W1, b1, W2, b2, W3, b3, W4, b4, total;
};
Layout make_layout(u64 Dp, u64 H, u64 K) {
  auto al = [](u64 x) { return (x + 63) & ~u64(63); };
  Layout L{};
  u64 o = 0;
  L.W1 = o; o = al(o + Dp * H);
  L.b1 = o; o = al(o + H);
  L.W2 = o; o = al(o + H * K);
  L.b2 = o; o = al(o + K);
  L.W3 = o; o = al(o + K * H);
  L.b3 = o; o = al(o + H);
  L.W4 = o; o = al(o + H * Dp);
  L.b4 = o; o = al(o + Dp);
  L.total = o;
  return L;
}

struct Net {
  int D, Dp, H, K;          // iteration 1: Dp == D (no padding yet)
  Layout L;
  cublasHandle_t cb;
  cudaStream_t st;
  float *w, *m, *v, *g;     // parameters, Adam moments, gradients: one arena each
  float *Xb, *C4;           // dense batch; b4 - Xb, then dXh          (Bmax x Dp)
  float *H1, *Z, *H3;       // activations, computed in place of A1, A3
  float *dH3, *dZ, *dA1;    // backward (dH3 becomes dA3, dA1 is masked in place)
  float* ones;              // Bmax ones, for column sums
  float* loss;              // per step: sum of squares of dXh (trace only)
  u64* rowptr;              // the corpus, decoded from X.p4 (escapes become zeros)
  u32* col;
  float* val;
  u32* order;
  double* out;              // trained parameters as doubles, laid out like Result
};

// ------------------------------------------------------------------ kernels
__global__ void k_fill(float* __restrict__ x, u64 n, float value) {
  for (u64 i = blockIdx.x * u64(blockDim.x) + threadIdx.x; i < n; i += u64(gridDim.x) * blockDim.x)
    x[i] = value;
}

// C[i][j] = b[j] for B rows of width cols.
__global__ void k_fill_bias(float* __restrict__ C, const float* __restrict__ b, u32 B, u32 cols) {
  const u64 n = u64(B) * cols;
  for (u64 i = blockIdx.x * u64(blockDim.x) + threadIdx.x; i < n; i += u64(gridDim.x) * blockDim.x)
    C[i] = b[i % cols];
}

// One warp per cell of the batch: Xb[i][col] = x and C4[i][col] = b4[col] - x.
__global__ void k_scatter_csr(const u32* __restrict__ order, const u64* __restrict__ rowptr,
                              const u32* __restrict__ col, const float* __restrict__ val,
                              float* __restrict__ Xb, float* __restrict__ C4, u32 B, u32 Dp) {
  const u32 lane = threadIdx.x & 31u;
  const u32 i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (i >= B) return;
  const u32 c = order[i];
  float* xr = Xb + u64(i) * Dp;
  float* cr = C4 + u64(i) * Dp;
  for (u64 e = rowptr[c] + lane; e < rowptr[c + 1]; e += 32) {
    const u32 j = col[e];
    const float x = val[e];
    xr[j] = x;
    cr[j] -= x;
  }
}

// One-time decode of X.p4 (kind 1) into CSR, through a shared-memory tile.
// Thread block g owns decode blocks [g * 128, g * 128 + 128): their entries are
// one contiguous run [E0, E1) of at most 4,096 (the host checks every block has
// at most 32). Loads and stores to global memory are coalesced: thread t touches
// entries E0 + t, E0 + t + 128, ...; only shared memory is accessed per block.
// Escape entries keep their slot as an explicit zero at the column they reach,
// which no real entry of the cell uses (columns strictly increase).
__global__ void __launch_bounds__(kTileBlocks)
k_decode_tiles(const u32* __restrict__ blk_start, const u16* __restrict__ blk_base,
               const u16* __restrict__ ent, const float* __restrict__ table, u64 n_blocks,
               u32* __restrict__ col, float* __restrict__ val) {
  __shared__ float tab[256];
  __shared__ u16 s_ent[kTile];
  __shared__ u32 s_col[kTile];
  __shared__ float s_val[kTile];
  const u32 t = threadIdx.x;
  for (u32 i = t; i < 256; i += kTileBlocks) tab[i] = table[i];

  const u64 b_first = u64(blockIdx.x) * kTileBlocks;
  const u64 b_end = b_first + kTileBlocks < n_blocks ? b_first + kTileBlocks : n_blocks;
  const u32 E0 = blk_start[b_first], E1 = blk_start[b_end];
  const u32 cnt = E1 - E0;  // <= kTile

  // 1. coalesced load of the tile's entries
  for (u32 i = t; i < cnt; i += kTileBlocks) s_ent[i] = ent[E0 + i];
  __syncthreads();

  // 2. each thread decodes its own block from shared memory (running total)
  const u64 b = b_first + t;
  if (b < b_end) {
    u32 pos = blk_base[b];  // gene + 1 of the last entry before this block
    for (u32 i = blk_start[b] - E0, i1 = blk_start[b + 1] - E0; i < i1; ++i) {
      const u32 v = s_ent[i];
      pos += v & 0xFFu;
      const u32 code = v >> 8;
      s_col[i] = pos - 1;
      s_val[i] = code == kEscape ? 0.f : tab[code];
    }
  }
  __syncthreads();

  // 3. coalesced store of the decoded tile
  for (u32 i = t; i < cnt; i += kTileBlocks) {
    col[E0 + i] = s_col[i];
    val[E0 + i] = s_val[i];
  }
}

// Row pointers: the file's u32 entry offsets, widened to the u64 the scatter reads.
__global__ void k_rowptr(const u32* __restrict__ rp32, u64 n, u64* __restrict__ rowptr) {
  for (u64 i = blockIdx.x * u64(blockDim.x) + threadIdx.x; i < n; i += u64(gridDim.x) * blockDim.x)
    rowptr[i] = rp32[i];
}

// One-time decode of the fallback layout (kind 2): explicit columns and values.
__global__ void k_decode_colval(const u32* __restrict__ rp32, const u16* __restrict__ c16,
                                const float* __restrict__ v32, u64 N, u64* __restrict__ rowptr,
                                u32* __restrict__ col, float* __restrict__ val) {
  const u64 c = blockIdx.x * u64(blockDim.x) + threadIdx.x;
  if (c >= N) return;
  const u32 e0 = rp32[c], e1 = rp32[c + 1];
  rowptr[c] = e0;
  if (c == N - 1) rowptr[N] = e1;
  for (u32 e = e0; e < e1; ++e) {
    col[e] = c16[e];
    val[e] = v32[e];
  }
}

// X[r][k] = act(X[r][k] + b[k]), act = relu or identity.
template <bool RELU>
__global__ void k_bias_act(float* __restrict__ X, const float* __restrict__ b, u32 n, u32 width) {
  for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float a = X[i] + b[i % width];
    X[i] = RELU ? (a > 0.f ? a : 0.f) : a;
  }
}

// d = d where the post-relu activation is positive, else 0 (relu' as in the reference).
__global__ void k_relu_mask(float* __restrict__ d, const float* __restrict__ h, u32 n) {
  for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    d[i] = h[i] > 0.f ? d[i] : 0.f;
}

// Adam, written exactly as the CPU reference's loop body, four parameters per thread.
__global__ void k_adam4(float4* __restrict__ w, float4* __restrict__ m, float4* __restrict__ v,
                        const float4* __restrict__ g, u64 n4, float lr, float b1, float b2,
                        float bc1, float bc2, float eps) {
  for (u64 i = blockIdx.x * u64(blockDim.x) + threadIdx.x; i < n4; i += u64(gridDim.x) * blockDim.x) {
    float4 W = w[i], M = m[i], V = v[i];
    const float4 G = g[i];
#define P4_ADAM(c)                                          \
  {                                                         \
    const float mi = b1 * M.c + (1.f - b1) * G.c;           \
    const float vi = b2 * V.c + (1.f - b2) * G.c * G.c;     \
    M.c = mi;                                               \
    V.c = vi;                                               \
    W.c -= lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);       \
  }
    P4_ADAM(x)
    P4_ADAM(y)
    P4_ADAM(z)
    P4_ADAM(w)
#undef P4_ADAM
    w[i] = W;
    m[i] = M;
    v[i] = V;
  }
}

__global__ void k_to_double(const float* __restrict__ src, double* __restrict__ dst, u64 n) {
  for (u64 i = blockIdx.x * u64(blockDim.x) + threadIdx.x; i < n; i += u64(gridDim.x) * blockDim.x)
    dst[i] = double(src[i]);
}

// rows x cols out of a source with leading dimension ld (drops any padding).
__global__ void k_to_double_depad(const float* __restrict__ src, double* __restrict__ dst, u32 rows,
                                  u32 cols, u32 ld) {
  const u64 n = u64(rows) * cols;
  for (u64 i = blockIdx.x * u64(blockDim.x) + threadIdx.x; i < n; i += u64(gridDim.x) * blockDim.x)
    dst[i] = double(src[(i / cols) * ld + i % cols]);
}

// ------------------------------------------------------- host-side helpers
unsigned blocks_for(u64 n) { return unsigned(std::max<u64>(1, std::min<u64>((n + 255) / 256, 2048))); }

// Row-major C[m x n] = alpha op(A) op(B) + beta C, through cuBLAS's column-major
// interface (C^T = op(B)^T op(A)^T). lda/ldb/ldc are row-major leading dimensions.
void gemm(Net& n, bool ta, bool tb, int m, int nc, int k, float alpha, const float* A, int lda,
          const float* B, int ldb, float beta, float* C, int ldc) {
  CK(cublasSgemm(n.cb, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, nc, m, k,
                 &alpha, B, ldb, A, lda, &beta, C, ldc));
}

// y[j] = sum_i A[i][j] for a row-major rows x cols matrix.
void colsum(Net& n, int rows, int cols, const float* A, float* y) {
  const float one = 1.f, zero = 0.f;
  CK(cublasSgemv(n.cb, CUBLAS_OP_N, cols, rows, &one, A, cols, n.ones, 1, &zero, y, 1));
}

void bias_act(Net& n, float* X, const float* b, int rows, int width, bool relu) {
  const u32 cnt = u32(rows) * u32(width);
  if (relu)
    k_bias_act<true><<<blocks_for(cnt), 256, 0, n.st>>>(X, b, cnt, u32(width));
  else
    k_bias_act<false><<<blocks_for(cnt), 256, 0, n.st>>>(X, b, cnt, u32(width));
  CK(cudaGetLastError());
}

void relu_mask(Net& n, float* d, const float* h, int count) {
  k_relu_mask<<<blocks_for(u32(count)), 256, 0, n.st>>>(d, h, u32(count));
  CK(cudaGetLastError());
}

// *slot = sum of squares of X (device-side result, trace only).
void sq_norm(Net& n, const float* X, int count, float* slot) {
  CK(cublasSetPointerMode(n.cb, CUBLAS_POINTER_MODE_DEVICE));
  CK(cublasSdot(n.cb, count, X, 1, X, 1, slot));
  CK(cublasSetPointerMode(n.cb, CUBLAS_POINTER_MODE_HOST));
}

// BEGIN STEP_MATH  (everything after the batch is in Xb and C4 = b4 - Xb; before Adam)
void step_math(Net& n, int B, float s, float* loss_slot) {
  const int H = n.H, K = n.K, Dp = n.Dp;
  const Layout& L = n.L;
  float* w = n.w;
  float* g = n.g;

  // forward
  gemm(n, false, false, B, H, Dp, 1.f, n.Xb, Dp, w + L.W1, H, 0.f, n.H1, H);    // A1 = Xb W1
  bias_act(n, n.H1, w + L.b1, B, H, true);                                       // H1 = relu(A1 + b1)
  gemm(n, false, false, B, K, H, 1.f, n.H1, H, w + L.W2, K, 0.f, n.Z, K);        // Z = H1 W2
  bias_act(n, n.Z, w + L.b2, B, K, false);                                       //   + b2
  gemm(n, false, false, B, H, K, 1.f, n.Z, K, w + L.W3, H, 0.f, n.H3, H);        // A3 = Z W3
  bias_act(n, n.H3, w + L.b3, B, H, true);                                       // H3 = relu(A3 + b3)
  gemm(n, false, false, B, Dp, H, s, n.H3, H, w + L.W4, Dp, s, n.C4, Dp);        // dXh = s(H3 W4 + b4 - Xb)
  if (loss_slot) sq_norm(n, n.C4, B * Dp, loss_slot);

  // layer 4 backward (W4 is still the pre-update value)
  gemm(n, false, true, B, H, Dp, 1.f, n.C4, Dp, w + L.W4, Dp, 0.f, n.dH3, H);   // dH3 = dXh W4^T
  gemm(n, true, false, H, Dp, B, 1.f, n.H3, H, n.C4, Dp, 0.f, g + L.W4, Dp);    // dW4 = H3^T dXh
  colsum(n, B, Dp, n.C4, g + L.b4);                                              // db4

  // layer 3
  relu_mask(n, n.dH3, n.H3, B * H);                                              // dA3
  gemm(n, true, false, K, H, B, 1.f, n.Z, K, n.dH3, H, 0.f, g + L.W3, H);       // dW3 = Z^T dA3
  colsum(n, B, H, n.dH3, g + L.b3);                                              // db3
  gemm(n, false, true, B, K, H, 1.f, n.dH3, H, w + L.W3, H, 0.f, n.dZ, K);      // dZ = dA3 W3^T

  // layer 2
  gemm(n, true, false, H, K, B, 1.f, n.H1, H, n.dZ, K, 0.f, g + L.W2, K);       // dW2 = H1^T dZ
  colsum(n, B, K, n.dZ, g + L.b2);                                               // db2
  gemm(n, false, true, B, H, K, 1.f, n.dZ, K, w + L.W2, K, 0.f, n.dA1, H);      // dH1 = dZ W2^T
  relu_mask(n, n.dA1, n.H1, B * H);                                              // dA1

  // layer 1
  gemm(n, true, false, Dp, H, B, 1.f, n.Xb, Dp, n.dA1, H, 0.f, g + L.W1, H);    // dW1 = Xb^T dA1
  colsum(n, B, H, n.dA1, g + L.b1);                                              // db1
}
// END STEP_MATH

// Initial parameters (double, Result layout) -> fp32 device layout, slice t of T.
void convert_params(const hpcbench::Params& p, const Layout& L, u64 D, u64 Dp, u64 H, u64 K,
                    float* hw, int t, int T) {
  for (u64 r = Dp * t / T, r1 = Dp * (t + 1) / T; r < r1; ++r) {
    float* dst = hw + L.W1 + r * H;
    if (r < D) {
      const double* src = p.W1 + r * H;
      for (u64 k = 0; k < H; ++k) dst[k] = float(src[k]);
    } else {
      std::memset(dst, 0, H * sizeof(float));
    }
  }
  for (u64 k = H * t / T, k1 = H * (t + 1) / T; k < k1; ++k) {
    float* dst = hw + L.W4 + k * Dp;
    const double* src = p.W4 + k * D;
    for (u64 j = 0; j < D; ++j) dst[j] = float(src[j]);
    for (u64 j = D; j < Dp; ++j) dst[j] = 0.f;
  }
  if (t != 0) return;
  auto zero = [&](u64 a, u64 b) {
    for (u64 i = a; i < b; ++i) hw[i] = 0.f;
  };
  auto put = [&](u64 off, const double* src, u64 len, u64 next) {
    for (u64 i = 0; i < len; ++i) hw[off + i] = float(src[i]);
    zero(off + len, next);
  };
  zero(L.W1 + Dp * H, L.b1);
  put(L.b1, p.b1, H, L.W2);
  put(L.W2, p.W2, H * K, L.b2);
  put(L.b2, p.b2, K, L.W3);
  put(L.W3, p.W3, K * H, L.b3);
  put(L.b3, p.b3, H, L.W4);
  zero(L.W4 + H * Dp, L.b4);
  put(L.b4, p.b4, D, L.total);
}

void pread_exact(int fd, void* dst, u64 off, u64 bytes, const std::string& path) {
  char* d = static_cast<char*>(dst);
  while (bytes > 0) {
    const u64 want = std::min<u64>(bytes, u64(4) << 20);
    const ssize_t got = ::pread(fd, d, want, static_cast<off_t>(off));
    if (got <= 0) hpcbench::fatal("truncated " + path + " (re-run prepare)");
    d += got;
    off += u64(got);
    bytes -= u64(got);
  }
}

}  // namespace

void hpcbench::solve(const Work& wk, const Params& p, Result& out) {
  const Trace tr{clk::now(), std::getenv("HPCBENCH_P4_TRACE") != nullptr};
  Range whole("solve");
  const u64 N = p.n_cells, BMAX = p.batch;
  const int D = int(p.n_genes), H = int(p.hidden), K = int(p.latent);
  const int Dp = D;  // no padding yet
  const u64 steps = (N + BMAX - 1) / BMAX;

  Net n{};
  n.D = D;
  n.Dp = Dp;
  n.H = H;
  n.K = K;
  n.L = make_layout(u64(Dp), u64(H), u64(K));
  const Layout& L = n.L;

  // Result layout, in doubles
  const u64 oW1 = 0, ob1 = oW1 + u64(D) * H, oW2 = ob1 + H, ob2 = oW2 + u64(H) * K, oW3 = ob2 + K,
            ob3 = oW3 + u64(K) * H, oW4 = ob3 + H, ob4 = oW4 + u64(H) * D, oEnd = ob4 + D;

  // X.p4: Header, float table[256], then u32 row_ptr[N+1] and the entries. Everything
  // from row_ptr on goes into one host blob, is uploaded with one copy into one
  // device blob of the same layout, and is decoded there into CSR.
  std::promise<Header> hdr_p;  // main -> init: the sizes, once the header is read
  std::shared_future<Header> hdr_f = hdr_p.get_future().share();
  std::promise<void> ctx_p, ready_p;  // init -> main: context exists; device buffers exist
  std::future<void> ctx_f = ctx_p.get_future(), ready_f = ready_p.get_future();
  char* dblob = nullptr;
  float* dtable = nullptr;

  // ---- thread "init": everything that needs only the device ----
  std::thread init([&] {
    {
      Range r("CUDA context");
      CK(cudaFree(nullptr));
    }
    tr.mark("CUDA context ready  (init thread)");
    ctx_p.set_value();
    {
      Range r("cuBLAS + device buffers");
      CK(cublasCreate(&n.cb));
      CK(cudaStreamCreateWithFlags(&n.st, cudaStreamNonBlocking));
      CK(cublasSetStream(n.cb, n.st));
      const u64 P = L.total;
      CK(cudaMalloc(&n.w, P * sizeof(float)));
      CK(cudaMalloc(&n.m, P * sizeof(float)));
      CK(cudaMalloc(&n.v, P * sizeof(float)));
      CK(cudaMalloc(&n.g, P * sizeof(float)));
      CK(cudaMemsetAsync(n.m, 0, P * sizeof(float), n.st));
      CK(cudaMemsetAsync(n.v, 0, P * sizeof(float), n.st));
      CK(cudaMemsetAsync(n.g, 0, P * sizeof(float), n.st));
      const u64 BH = BMAX * u64(H);
      CK(cudaMalloc(&n.Xb, BMAX * u64(Dp) * sizeof(float)));
      CK(cudaMalloc(&n.C4, BMAX * u64(Dp) * sizeof(float)));
      CK(cudaMalloc(&n.H1, BH * sizeof(float)));
      CK(cudaMalloc(&n.Z, BMAX * u64(K) * sizeof(float)));
      CK(cudaMalloc(&n.H3, BH * sizeof(float)));
      CK(cudaMalloc(&n.dH3, BH * sizeof(float)));
      CK(cudaMalloc(&n.dZ, BMAX * u64(K) * sizeof(float)));
      CK(cudaMalloc(&n.dA1, BH * sizeof(float)));
      CK(cudaMalloc(&n.ones, BMAX * sizeof(float)));
      CK(cudaMalloc(&n.loss, steps * sizeof(float)));
      CK(cudaMalloc(&n.order, N * sizeof(u32)));
      CK(cudaMalloc(&n.out, oEnd * sizeof(double)));
      k_fill<<<1, 256, 0, n.st>>>(n.ones, BMAX, 1.f);
      CK(cudaGetLastError());
      const Header hd = hdr_f.get();
      CK(cudaMalloc(&dblob, hd.file_bytes - hd.off_rowptr));
      CK(cudaMalloc(&dtable, kTableBytes));
      CK(cudaMalloc(&n.rowptr, (N + 1) * sizeof(u64)));
      CK(cudaMalloc(&n.col, hd.n_entries * sizeof(u32)));
      CK(cudaMalloc(&n.val, hd.n_entries * sizeof(float)));
    }
    tr.mark("cuBLAS handle and device buffers ready  (init thread)");
    ready_p.set_value();
  });

  // ---- main thread + 3 helpers: read X.p4 in 4 slices, convert the weights ----
  const std::string path = std::string(wk.dir()) + "/X.p4";
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fatal("cannot open " + path + " (re-run prepare)");
  char head[sizeof(Header) + kTableBytes];
  pread_exact(fd, head, 0, sizeof head, path);
  Header h;
  std::memcpy(&h, head, sizeof h);
  if (h.magic != kMagic) fatal(path + " is not an X.p4 file (re-run prepare)");
  if (h.n_cells != N || h.n_genes != u64(D)) fatal("X.p4 does not match this run; re-run prepare");
  if (h.kind != kKindGapCode && h.kind != kKindColVal) fatal("X.p4 has an unknown layout");
  hdr_p.set_value(h);
  const u64 blob_bytes = h.file_bytes - h.off_rowptr;
  std::unique_ptr<char[]> blob(new char[blob_bytes]);  // untouched: the reads fault it in
  std::unique_ptr<float[]> hw(new float[L.total]);      // convert_params writes every float
  constexpr int T = 4;
  auto work = [&](int t) {
    Range r("read slice + convert weights");
    const u64 a = blob_bytes * t / T, b = blob_bytes * (t + 1) / T;
    pread_exact(fd, blob.get() + a, h.off_rowptr + a, b - a, path);
    convert_params(p, L, u64(D), u64(Dp), u64(H), u64(K), hw.get(), t, T);
  };
  {
    Range r("read X.p4 (4 threads)");
    std::vector<std::thread> helpers;
    for (int t = 1; t < T; ++t) helpers.emplace_back(work, t);
    work(0);
    for (std::thread& th : helpers) th.join();
  }
  ::close(fd);
  const u32* hrp = reinterpret_cast<const u32*>(blob.get());
  if (hrp[0] != 0 || hrp[N] != h.n_entries) fatal("X.p4 is damaged; re-run prepare");
  if (h.kind == kKindGapCode) {  // the decode tile holds at most kBlock entries per block
    const u32* bs = reinterpret_cast<const u32*>(blob.get() + (h.off_blk_start - h.off_rowptr));
    if (bs[0] != 0 || bs[h.n_blocks] != h.n_entries) fatal("X.p4 block index is damaged; re-run prepare");
    for (u64 k = 0; k < h.n_blocks; ++k)
      if (bs[k + 1] < bs[k] || bs[k + 1] - bs[k] > kBlock) fatal("X.p4 block index is damaged; re-run prepare");
  }
  tr.mark("X.p4 read (4 threads) and weights converted  (main thread)");

  // ---- pin the two buffers that will be uploaded, once the context exists ----
  ctx_f.wait();
  bool pinned_blob = false, pinned_hw = false;
  {
    Range r("pin host buffers");
    pinned_blob = cudaHostRegister(blob.get(), blob_bytes, cudaHostRegisterDefault) == cudaSuccess;
    pinned_hw = cudaHostRegister(hw.get(), L.total * sizeof(float), cudaHostRegisterDefault) == cudaSuccess;
    if (!pinned_blob || !pinned_hw) (void)cudaGetLastError();  // fall back to pageable copies
  }
  tr.mark(pinned_blob && pinned_hw ? "host buffers pinned (cudaHostRegister)  (main thread)"
                                   : "pinning failed: pageable upload  (main thread)");

  // ---- upload, as soon as the device buffers exist; then decode once ----
  ready_f.wait();
  {
    Range r("upload");
    cudaStream_t cp;
    CK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
    CK(cudaMemcpyAsync(n.w, hw.get(), L.total * sizeof(float), cudaMemcpyHostToDevice, cp));
    CK(cudaMemcpyAsync(n.order, p.order, N * sizeof(u32), cudaMemcpyHostToDevice, cp));
    CK(cudaMemcpyAsync(dtable, head + sizeof(Header), kTableBytes, cudaMemcpyHostToDevice, cp));
    CK(cudaMemcpyAsync(dblob, blob.get(), blob_bytes, cudaMemcpyHostToDevice, cp));
    if (tr.on) CK(cudaStreamSynchronize(cp));
    tr.mark("uploaded X.p4, weights and batch order  (main thread)");
    Range d("decode X.p4");
    const u32* rp32 = reinterpret_cast<const u32*>(dblob);
    const u16* ent = reinterpret_cast<const u16*>(dblob + (h.off_entries - h.off_rowptr));
    const unsigned grid = unsigned((N + 255) / 256);
    if (h.kind == kKindGapCode) {
      const u32* bs = reinterpret_cast<const u32*>(dblob + (h.off_blk_start - h.off_rowptr));
      const u16* bb = reinterpret_cast<const u16*>(dblob + (h.off_blk_base - h.off_rowptr));
      k_rowptr<<<blocks_for(N + 1), 256, 0, cp>>>(rp32, N + 1, n.rowptr);
      CK(cudaGetLastError());
      k_decode_tiles<<<unsigned((h.n_blocks + kTileBlocks - 1) / kTileBlocks), kTileBlocks, 0, cp>>>(
          bs, bb, ent, dtable, h.n_blocks, n.col, n.val);
    } else {
      const float* v32 = reinterpret_cast<const float*>(dblob + (h.off_vals - h.off_rowptr));
      k_decode_colval<<<grid, 256, 0, cp>>>(rp32, ent, v32, N, n.rowptr, n.col, n.val);
    }
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(cp));
  }
  tr.mark("X.p4 decoded on the GPU into CSR  (main thread)");
  init.join();

  // ---- the epoch (unchanged from iterations 1-5) ----
  double b1t = 1.0, b2t = 1.0;
  const float lr = float(p.lr), be1 = float(p.beta1), be2 = float(p.beta2), eps = float(p.eps);
  for (u64 step = 0; step < steps; ++step) {
    Range r("step");
    const u64 start = step * BMAX;
    const int B = int(std::min<u64>(BMAX, N - start));
    const float s = float(2.0 / (double(B) * double(D)));
    k_fill_bias<<<blocks_for(u64(B) * Dp), 256, 0, n.st>>>(n.C4, n.w + L.b4, u32(B), u32(Dp));
    CK(cudaGetLastError());
    CK(cudaMemsetAsync(n.Xb, 0, u64(B) * Dp * sizeof(float), n.st));
    k_scatter_csr<<<unsigned((B + 7) / 8), 256, 0, n.st>>>(n.order + start, n.rowptr, n.col, n.val,
                                                           n.Xb, n.C4, u32(B), u32(Dp));
    CK(cudaGetLastError());
    step_math(n, B, s, tr.on ? n.loss + step : nullptr);
    b1t *= p.beta1;
    b2t *= p.beta2;
    k_adam4<<<blocks_for(L.total / 4), 256, 0, n.st>>>(
        reinterpret_cast<float4*>(n.w), reinterpret_cast<float4*>(n.m), reinterpret_cast<float4*>(n.v),
        reinterpret_cast<const float4*>(n.g), L.total / 4, lr, be1, be2, float(1.0 - b1t),
        float(1.0 - b2t), eps);
    CK(cudaGetLastError());
  }
  {
    // The uploads finished before the epoch started, so the buffers can be
    // unpinned now, on the host, while the GPU is still working through the steps.
    Range r("unpin host buffers");
    if (pinned_blob) CK(cudaHostUnregister(blob.get()));
    if (pinned_hw) CK(cudaHostUnregister(hw.get()));
  }
  if (tr.on) {
    CK(cudaStreamSynchronize(n.st));
    tr.mark("epoch done");
  }

  // ---- trained parameters (unchanged from iterations 1-5): to double on the device, then into `out` ----
  {
    Range r("copy back");
    auto conv = [&](u64 src_off, u64 dst_off, u64 len) {
      k_to_double<<<blocks_for(len), 256, 0, n.st>>>(n.w + src_off, n.out + dst_off, len);
      CK(cudaGetLastError());
    };
    conv(L.W1, oW1, u64(D) * H);
    conv(L.b1, ob1, u64(H));
    conv(L.W2, oW2, u64(H) * K);
    conv(L.b2, ob2, u64(K));
    conv(L.W3, oW3, u64(K) * H);
    conv(L.b3, ob3, u64(H));
    k_to_double_depad<<<blocks_for(u64(H) * D), 256, 0, n.st>>>(n.w + L.W4, n.out + oW4, u32(H),
                                                                u32(D), u32(Dp));
    CK(cudaGetLastError());
    conv(L.b4, ob4, u64(D));
    auto back = [&](double* dst, u64 off, u64 len) {
      CK(cudaMemcpyAsync(dst, n.out + off, len * sizeof(double), cudaMemcpyDeviceToHost, n.st));
    };
    back(out.W1, oW1, u64(D) * H);
    back(out.b1, ob1, u64(H));
    back(out.W2, oW2, u64(H) * K);
    back(out.b2, ob2, u64(K));
    back(out.W3, oW3, u64(K) * H);
    back(out.b3, ob3, u64(H));
    back(out.W4, oW4, u64(H) * D);
    back(out.b4, ob4, u64(D));
    CK(cudaStreamSynchronize(n.st));
  }
  tr.mark("trained parameters copied back");

  if (tr.on) {
    std::vector<float> l(steps);
    CK(cudaMemcpy(l.data(), n.loss, steps * sizeof(float), cudaMemcpyDeviceToHost));
    double sum = 0.0;
    for (u64 i = 0; i < steps; ++i) {
      const int B = int(std::min<u64>(BMAX, N - i * BMAX));
      const double s = double(float(2.0 / (double(B) * double(D))));
      sum += double(l[i]) / (s * s) / (double(B) * double(D));
    }
    std::fprintf(stderr, "epoch: %llu steps on the GPU, mean batch loss %.9f\n",
                 (unsigned long long)steps, sum / double(steps));
  } else {
    std::fprintf(stderr, "epoch: %llu steps on the GPU\n", (unsigned long long)steps);
  }
  // Device memory, the handle and the stream are left to process exit.
}
