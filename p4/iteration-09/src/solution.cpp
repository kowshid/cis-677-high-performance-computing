// src/solution.cpp -- TIMED.  (CIS 677 Project 4, iteration 9: fp16 inputs, fp32 sums)
//
//     void hpcbench::solve(const Work& w, const Params& p, Result& out);
//
// Iteration 9 = iteration 8 + ONE change: the layer-4 forward product H3 W4 runs
// on the tensor cores with fp16 inputs and fp32 sums ("fast
// math means fp16 inputs with fp32 sums"). Nothing
// else changes precision: every gradient, Adam and the weights stay fp32, as the
// problem statement asks.
//
// The two fp16 inputs:
//   * H3h, an fp16 copy of H3 written by the layer-3 bias/relu kernel next to
//     the fp32 H3 (which the backward pass still uses);
//   * W4h, an fp16 copy of W4. Adam keeps the fp32 W4 as the master and, as it
//     updates each float4 of W4, also stores its fp16 rounding; one small kernel
//     makes the first W4h after the upload.
// cublasGemmEx then computes C4 = s (H3h W4h) + s C4 with fp32 C4 and fp32 sums;
// the products of two fp16 numbers are exact in fp32, so only the inputs lose bits.
// The backward pass (dH3 = dXh W4^T, dW4 = H3^T dXh) uses the fp32 W4 and H3.
//
// Tolerance, checked before writing this: a CPU copy of this epoch (fp32 numpy,
// the harness's weights, order and loss formula) moves the final loss by 2.3e-5
// relative with this rounding; the gate is 1e-3. (The same copy without rounding
// reproduces the GPU's fp32 loss to 4e-9.)
//
// No padding (Dp = 13,714, not a multiple of 8): the probe measured fp16 GEMMs
// at 104 ms per epoch unpadded against 163 ms fp32 (52 ms padded). The first
// fp16 GemmEx loads its kernel, which cost 38-50 ms in the probe; it happens in
// step 1 and is visible as the longest "step" range in nsys.
//
// Earlier iterations: 8 = one fused kernel builds the dense batch through shared
// memory; 7 = cuSPARSE for the layer-1 forward on the batch as CSR (a batch-ordered
// copy of the corpus is made once); 5 = coalesced decode.
//
// Profiling knob: HPCBENCH_P4_SPMM_ALG=1 or 2 picks CUSPARSE_SPMM_CSR_ALG1 or
// CSR_ALG2 instead of the default algorithm (to compare them under nsys).
//
// X.p4 (written by src/prepare.cpp), 2 bytes per non-zero plus a block index:
//   * the gene as a 1-byte delta (delta encoding + byte packing)
//     with escape entries for deltas above 255;
//   * the value as a 1-byte code into a 256-entry table (dictionary
//     codes) holding float(value) exactly;
//   * per 32-entry block: where it starts and the running total before it.
// Escape entries become explicit zeros in the CSR; they multiply to nothing.
//
// Flow, from t = 0:
//     thread "init":   CUDA context -> cuBLAS + cuSPARSE handles, stream, buffers
//     main + 3 more:   read X.p4 in 4 parallel slices (pread), convert the
//                      weights; the main thread checks the block index and
//                      computes the batch row offsets
//     as soon as the device buffers exist: upload, decode into CSR, copy the CSR
//     into batch order; meanwhile the host makes the cuSPARSE descriptors; then
//     the epoch and the copy back.
//
// One step, B cells (256; the last is 192), s = 2 / (B * n_genes):
//   Xb, C4 = b4 - Xb                    one kernel per row, through shared memory
//   H1  = relu(Xb W1 + b1)              cuSPARSE SpMM + bias/relu
//   Z   = H1 W2 + b2, H3 = relu(Z W3 + b3), H3h = fp16(H3)
//   C4  = s (H3h W4h) + s C4  = dXh     one GemmEx, fp16 in, fp32 sums: alpha = beta = s
//   dH3 = dXh W4^T  (W4 before Adam)    dW4 = H3^T dXh, db4 = colsum(dXh)
//   dA3 = dH3 [H3 > 0] ... dA1 = dH1 [H1 > 0], dW1 = Xb^T dA1, db1 = colsum(dA1)
//   Adam over all parameters in one kernel, bias correction as the CPU reference;
//   it also writes W4h = fp16(W4) for the next step.
//
// Profiling hooks, both free when unused:
//   HPCBENCH_P4_TRACE=1  prints when each phase ends (from both threads), and the
//                        mean batch loss (adds a few synchronisations)
//   NVTX ranges          name each phase, per thread, and each step on an Nsight
//                        Systems timeline
//
// Still left for later iterations: Adam on a second stream. fp16 in the gradient
// products needs a decision first (see the notes for iteration 9).
#include "task.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cuda_fp16.h>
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
using i64 = std::int64_t;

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
void ck(cusparseStatus_t s, const char* what, int line) {
  if (s != CUSPARSE_STATUS_SUCCESS)
    hpcbench::fatal(std::string("solution.cpp:") + std::to_string(line) + ": " + what + ": " +
                    cusparseGetErrorString(s));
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
  // iteration 7: the layer-1 forward through cuSPARSE
  cusparseHandle_t sp;
  u32* bcol;                // the corpus again, rows in batch order (made once on the device)
  float* bval;
  u32* gofs;                // batch position j starts at bcol/bval + gofs[j]   (N + 1)
  int* brel;                // per step: B + 1 row offsets relative to the step's first entry
  cusparseDnMatDescr_t mW1;             // W1, Dp x H, row-major (points at the live weights)
  cusparseDnMatDescr_t mA1full, mA1last; // H1 as the SpMM output: B = 256 and the last B
  cusparseSpMatDescr_t curX;            // this step's batch as CSR, B x Dp
  cusparseDnMatDescr_t curA1;           // matching output descriptor
  cusparseSpMMAlg_t spalg;
  void* spbuf;
  bool fused;               // iteration 8: k_batch_dense fits in shared memory
  __half* H3h;              // iteration 9: fp16 copy of H3                (Bmax x H)
  __half* W4h;              // iteration 9: fp16 copy of W4, written by Adam (H x Dp)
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

// Iteration 7's batch kernels (kept as the fallback for k_batch_dense):
// one warp per cell of the batch: Xb[i][col] = x and C4[i][col] = b4[col] - x.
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

// The dense batch, one thread block per row i (iteration 8). The row is built in
// shared memory (zero, then the non-zeros), then written once to Xb and C4 with
// neighbouring threads on neighbouring addresses. rel: this step's B + 1 row
// offsets into bcol/bval, which already point at the step's first entry.
constexpr u32 kRowThreads = 1024;
__global__ void __launch_bounds__(kRowThreads)
k_batch_dense(const int* __restrict__ rel, const u32* __restrict__ bcol,
              const float* __restrict__ bval, const float* __restrict__ b4,
              float* __restrict__ Xb, float* __restrict__ C4, u32 Dp) {
  extern __shared__ float row[];
  const u32 i = blockIdx.x, t = threadIdx.x;
  for (u32 j = t; j < Dp; j += kRowThreads) row[j] = 0.f;
  __syncthreads();
  for (int e = rel[i] + int(t), e1 = rel[i + 1]; e < e1; e += int(kRowThreads)) row[bcol[e]] = bval[e];
  __syncthreads();
  float* xr = Xb + u64(i) * Dp;
  float* cr = C4 + u64(i) * Dp;
  for (u32 j = t; j < Dp; j += kRowThreads) {
    const float x = row[j];
    xr[j] = x;
    cr[j] = b4[j] - x;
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

// Once, after the decode: the corpus with its rows in batch order. Batch position j
// (cell order[j]) gets its cell's entries at bcol/bval + gofs[j], so every batch is
// one contiguous CSR matrix. One warp per row: reads and writes are contiguous runs.
__global__ void k_batch_order(const u32* __restrict__ order, const u64* __restrict__ rowptr,
                              const u32* __restrict__ col, const float* __restrict__ val,
                              const u32* __restrict__ gofs, u64 N, u32* __restrict__ bcol,
                              float* __restrict__ bval) {
  const u32 lane = threadIdx.x & 31u;
  const u64 j = blockIdx.x * u64(blockDim.x >> 5) + (threadIdx.x >> 5);
  if (j >= N) return;
  const u32 c = order[j];
  const u64 e0 = rowptr[c], e1 = rowptr[c + 1], dst = gofs[j];
  for (u64 e = e0 + lane; e < e1; e += 32) {
    bcol[dst + (e - e0)] = col[e];
    bval[dst + (e - e0)] = val[e];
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

// Iteration 9: X = relu(X + b) as k_bias_act<true>, plus Xh = fp16(X) for the
// layer-4 forward (round to nearest).
__global__ void k_bias_relu_half(float* __restrict__ X, __half* __restrict__ Xh,
                                 const float* __restrict__ b, u32 n, u32 width) {
  for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float a = X[i] + b[i % width];
    const float r = a > 0.f ? a : 0.f;
    X[i] = r;
    Xh[i] = __float2half_rn(r);
  }
}

// Four fp16 values, stored with one 8-byte write.
struct alignas(8) Half4 {
  __half2 lo, hi;
};

// Iteration 9: the first W4h, from the uploaded fp32 W4 (n4 float4s).
__global__ void k_to_half4(const float4* __restrict__ src, Half4* __restrict__ dst, u64 n4) {
  for (u64 i = blockIdx.x * u64(blockDim.x) + threadIdx.x; i < n4; i += u64(gridDim.x) * blockDim.x) {
    const float4 x = src[i];
    Half4 h;
    h.lo = __floats2half2_rn(x.x, x.y);
    h.hi = __floats2half2_rn(x.z, x.w);
    dst[i] = h;
  }
}

// d = d where the post-relu activation is positive, else 0 (relu' as in the reference).
__global__ void k_relu_mask(float* __restrict__ d, const float* __restrict__ h, u32 n) {
  for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    d[i] = h[i] > 0.f ? d[i] : 0.f;
}

// Adam, written exactly as the CPU reference's loop body, four parameters per thread.
// Iteration 9: for the float4s of W4, [w4_lo, w4_hi), the updated weights are also
// stored in fp16 (W4h) for the next step's layer-4 forward; the fp32 W4 stays the master.
__global__ void k_adam4(float4* __restrict__ w, float4* __restrict__ m, float4* __restrict__ v,
                        const float4* __restrict__ g, u64 n4, float lr, float b1, float b2,
                        float bc1, float bc2, float eps, Half4* __restrict__ w4h, u64 w4_lo,
                        u64 w4_hi) {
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
    if (i >= w4_lo && i < w4_hi) {
      Half4 h;
      h.lo = __floats2half2_rn(W.x, W.y);
      h.hi = __floats2half2_rn(W.z, W.w);
      w4h[i - w4_lo] = h;
    }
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

// Iteration 9: row-major C[m x n] = alpha A B + beta C with A and B in fp16 and C in
// fp32; the sums are fp32 (CUBLAS_COMPUTE_32F), so the tensor cores do the products.
void gemm16(Net& n, int m, int nc, int k, float alpha, const __half* A, int lda, const __half* B,
            int ldb, float beta, float* C, int ldc) {
  CK(cublasGemmEx(n.cb, CUBLAS_OP_N, CUBLAS_OP_N, nc, m, k, &alpha, B, CUDA_R_16F, ldb, A, CUDA_R_16F,
                  lda, &beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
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

void bias_relu_half(Net& n, float* X, __half* Xh, const float* b, int rows, int width) {
  const u32 cnt = u32(rows) * u32(width);
  k_bias_relu_half<<<blocks_for(cnt), 256, 0, n.st>>>(X, Xh, b, cnt, u32(width));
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

// A1 = Xb W1 with this step's batch as CSR (iteration 7): only the non-zeros are
// multiplied. H1 then gets the bias and relu exactly as before.
void layer1_forward(Net& n) {
  const float one = 1.f, zero = 0.f;
  CK(cusparseSpMM(n.sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                  n.curX, n.mW1, &zero, n.curA1, CUDA_R_32F, n.spalg, n.spbuf));
}

// BEGIN STEP_MATH  (everything after the batch is in Xb and C4 = b4 - Xb; before Adam)
void step_math(Net& n, int B, float s, float* loss_slot) {
  const int H = n.H, K = n.K, Dp = n.Dp;
  const Layout& L = n.L;
  float* w = n.w;
  float* g = n.g;

  // forward
  layer1_forward(n);                                                             // A1 = Xb W1 (cuSPARSE)
  bias_act(n, n.H1, w + L.b1, B, H, true);                                       // H1 = relu(A1 + b1)
  gemm(n, false, false, B, K, H, 1.f, n.H1, H, w + L.W2, K, 0.f, n.Z, K);        // Z = H1 W2
  bias_act(n, n.Z, w + L.b2, B, K, false);                                       //   + b2
  gemm(n, false, false, B, H, K, 1.f, n.Z, K, w + L.W3, H, 0.f, n.H3, H);        // A3 = Z W3
  bias_relu_half(n, n.H3, n.H3h, w + L.b3, B, H);                                // H3 = relu(A3 + b3), H3h
  gemm16(n, B, Dp, H, s, n.H3h, H, n.W4h, Dp, s, n.C4, Dp);                      // dXh = s(H3 W4 + b4 - Xb), fp16 in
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
  std::promise<void> ready_p;
  std::future<void> ready_f = ready_p.get_future();
  char* dblob = nullptr;
  float* dtable = nullptr;

  // ---- thread "init": everything that needs only the device ----
  std::thread init([&] {
    {
      Range r("CUDA context");
      CK(cudaFree(nullptr));
    }
    tr.mark("CUDA context ready  (init thread)");
    {
      Range r("cuBLAS + device buffers");
      CK(cublasCreate(&n.cb));
      CK(cudaStreamCreateWithFlags(&n.st, cudaStreamNonBlocking));
      CK(cublasSetStream(n.cb, n.st));
      CK(cusparseCreate(&n.sp));
      CK(cusparseSetStream(n.sp, n.st));
      int optin = 0;  // largest shared memory a block may ask for (64 KB on Turing)
      CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
      n.fused = u64(Dp) * sizeof(float) <= u64(optin);
      if (n.fused)
        CK(cudaFuncSetAttribute(k_batch_dense, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                int(u64(Dp) * sizeof(float))));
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
      CK(cudaMemsetAsync(n.H1, 0, BH * sizeof(float), n.st));  // finite before the first SpMM
      CK(cudaMalloc(&n.Z, BMAX * u64(K) * sizeof(float)));
      CK(cudaMalloc(&n.H3, BH * sizeof(float)));
      CK(cudaMalloc(&n.H3h, BH * sizeof(__half)));
      CK(cudaMalloc(&n.W4h, u64(H) * Dp * sizeof(__half)));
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
      CK(cudaMalloc(&n.bcol, hd.n_entries * sizeof(u32)));
      CK(cudaMalloc(&n.bval, hd.n_entries * sizeof(float)));
      CK(cudaMalloc(&n.gofs, (N + 1) * sizeof(u32)));
      CK(cudaMalloc(&n.brel, steps * (BMAX + 1) * sizeof(int)));
    }
    tr.mark("cuBLAS, cuSPARSE handles and device buffers ready  (init thread)");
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
  // Batch row offsets (iteration 7), from the file's row pointers and the order:
  // gofs[j] = entries of the cells at batch positions 0..j-1; brel = the same,
  // relative to the first entry of each step (cuSPARSE's row offsets per batch).
  std::vector<u32> hgofs(N + 1);
  std::vector<int> hbrel(steps * (BMAX + 1));
  {
    u64 acc = 0;
    for (u64 j = 0; j < N; ++j) {
      const u32 c = p.order[j];
      if (c >= N) fatal("the batch order holds a cell outside the corpus");
      hgofs[j] = u32(acc);
      acc += hrp[c + 1] - hrp[c];
    }
    hgofs[N] = u32(acc);
    if (acc != h.n_entries) fatal("the batch order is not a permutation of the cells");
    for (u64 st = 0; st < steps; ++st) {
      const u64 j0 = st * BMAX, B = std::min<u64>(BMAX, N - j0);
      for (u64 i = 0; i <= BMAX; ++i) hbrel[st * (BMAX + 1) + i] = int(hgofs[j0 + std::min(i, B)] - hgofs[j0]);
    }
  }
  tr.mark("X.p4 read (4 threads) and weights converted  (main thread)");

  // ---- upload, as soon as the device buffers exist; then decode once ----
  std::vector<cusparseSpMatDescr_t> spX(steps);
  ready_f.wait();
  {
    Range r("upload");
    cudaStream_t cp;
    CK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
    CK(cudaMemcpyAsync(n.w, hw.get(), L.total * sizeof(float), cudaMemcpyHostToDevice, cp));
    CK(cudaMemcpyAsync(n.order, p.order, N * sizeof(u32), cudaMemcpyHostToDevice, cp));
    CK(cudaMemcpyAsync(dtable, head + sizeof(Header), kTableBytes, cudaMemcpyHostToDevice, cp));
    CK(cudaMemcpyAsync(dblob, blob.get(), blob_bytes, cudaMemcpyHostToDevice, cp));
    CK(cudaMemcpyAsync(n.gofs, hgofs.data(), (N + 1) * sizeof(u32), cudaMemcpyHostToDevice, cp));
    CK(cudaMemcpyAsync(n.brel, hbrel.data(), hbrel.size() * sizeof(int), cudaMemcpyHostToDevice, cp));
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
    k_batch_order<<<unsigned((N + 7) / 8), 256, 0, cp>>>(n.order, n.rowptr, n.col, n.val, n.gofs, N,
                                                         n.bcol, n.bval);
    CK(cudaGetLastError());

    // While the GPU works: the cuSPARSE descriptors (host-side objects). One CSR
    // matrix per step over its slice of bcol/bval; W1 and H1 as row-major dense.
    Range ds("cuSPARSE descriptors");
    const char* alg = std::getenv("HPCBENCH_P4_SPMM_ALG");
    n.spalg = alg && alg[0] == '1' ? CUSPARSE_SPMM_CSR_ALG1
              : alg && alg[0] == '2' ? CUSPARSE_SPMM_CSR_ALG2
                                     : CUSPARSE_SPMM_ALG_DEFAULT;
    const u64 Blast = N - (steps - 1) * BMAX;
    CK(cusparseCreateDnMat(&n.mW1, Dp, H, H, n.w + L.W1, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CK(cusparseCreateDnMat(&n.mA1full, i64(BMAX), H, H, n.H1, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CK(cusparseCreateDnMat(&n.mA1last, i64(Blast), H, H, n.H1, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    size_t need = 0;
    const float one = 1.f, zero = 0.f;
    for (u64 st = 0; st < steps; ++st) {
      const u64 j0 = st * BMAX, B = std::min<u64>(BMAX, N - j0);
      const u64 base = hgofs[j0], nnz_b = hgofs[j0 + B] - base;
      CK(cusparseCreateCsr(&spX[st], i64(B), Dp, i64(nnz_b), n.brel + st * (BMAX + 1), n.bcol + base,
                           n.bval + base, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                           CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
      if (st == 0 || st + 1 == steps) {  // the buffer depends on the shapes: full and last
        size_t sz = 0;
        CK(cusparseSpMM_bufferSize(n.sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                   CUSPARSE_OPERATION_NON_TRANSPOSE, &one, spX[st], n.mW1, &zero,
                                   B == BMAX ? n.mA1full : n.mA1last, CUDA_R_32F, n.spalg, &sz));
        need = std::max(need, sz);
      }
    }
    if (need > 0) CK(cudaMalloc(&n.spbuf, need));
    CK(cudaStreamSynchronize(cp));
  }
  tr.mark("X.p4 decoded on the GPU into CSR, copied into batch order; descriptors made  (main thread)");
  init.join();

  // ---- the first fp16 W4 (iteration 9); from here on Adam writes it ----
  if ((L.W4 | (u64(H) * Dp)) % 4 != 0) fatal("W4 is not a whole number of float4s");
  const u64 w4_lo = L.W4 / 4, w4_hi = (L.W4 + u64(H) * Dp) / 4;  // float4 range of W4 in the arena
  Half4* w4h = reinterpret_cast<Half4*>(n.W4h);
  k_to_half4<<<blocks_for(w4_hi - w4_lo), 256, 0, n.st>>>(reinterpret_cast<const float4*>(n.w) + w4_lo,
                                                          w4h, w4_hi - w4_lo);
  CK(cudaGetLastError());

  // ---- the epoch (as iteration 8, with the layer-4 forward in fp16) ----
  double b1t = 1.0, b2t = 1.0;
  const float lr = float(p.lr), be1 = float(p.beta1), be2 = float(p.beta2), eps = float(p.eps);
  for (u64 step = 0; step < steps; ++step) {
    Range r("step");
    const u64 start = step * BMAX;
    const int B = int(std::min<u64>(BMAX, N - start));
    const float s = float(2.0 / (double(B) * double(D)));
    if (n.fused) {
      const u64 base = hgofs[start];
      k_batch_dense<<<unsigned(B), kRowThreads, u64(Dp) * sizeof(float), n.st>>>(
          n.brel + step * (BMAX + 1), n.bcol + base, n.bval + base, n.w + L.b4, n.Xb, n.C4, u32(Dp));
    } else {
      k_fill_bias<<<blocks_for(u64(B) * Dp), 256, 0, n.st>>>(n.C4, n.w + L.b4, u32(B), u32(Dp));
      CK(cudaGetLastError());
      CK(cudaMemsetAsync(n.Xb, 0, u64(B) * Dp * sizeof(float), n.st));
      k_scatter_csr<<<unsigned((B + 7) / 8), 256, 0, n.st>>>(n.order + start, n.rowptr, n.col, n.val,
                                                             n.Xb, n.C4, u32(B), u32(Dp));
    }
    CK(cudaGetLastError());
    n.curX = spX[step];
    n.curA1 = B == int(BMAX) ? n.mA1full : n.mA1last;
    step_math(n, B, s, tr.on ? n.loss + step : nullptr);
    b1t *= p.beta1;
    b2t *= p.beta2;
    k_adam4<<<blocks_for(L.total / 4), 256, 0, n.st>>>(
        reinterpret_cast<float4*>(n.w), reinterpret_cast<float4*>(n.m), reinterpret_cast<float4*>(n.v),
        reinterpret_cast<const float4*>(n.g), L.total / 4, lr, be1, be2, float(1.0 - b1t),
        float(1.0 - b2t), eps, w4h, w4_lo, w4_hi);
    CK(cudaGetLastError());
  }
  if (tr.on) {
    CK(cudaStreamSynchronize(n.st));
    tr.mark("epoch done");
  }

  // ---- trained parameters (unchanged from iterations 1-8; the fp32 masters): to double on the device, then into `out` ----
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
  // Device memory, the handles, descriptors and the stream are left to process exit.
}
