// src/solution.cpp -- YOURS, and the ONLY thing timed.
//
//     void hpcbench::solve(const Work& w, const Params& p, Result& out);
//
// THIS IS THE CPU REFERENCE you are scored against: Project 2's epoch, done
// well, on 4 CPU threads. Your job is to move it to the GPU and beat it. You
// may replace all of it; compile it as CUDA with `nvcc -x cu` (see build.sh).
//
// ---------------------------------------------------------------------------
// The whole computation, for one batch of B cells (B = 256, the last is 192):
//
//   forward      A1 = Xb W1 + b1     H1 = relu(A1)             B x 256
//                Z  = H1 W2 + b2                               B x 32
//                A3 = Z  W3 + b3     H3 = relu(A3)             B x 256
//                Xh = H3 W4 + b4                               B x n_genes
//   loss         L  = sum((Xh - Xb)^2) / (B * n_genes)
//   backward     dXh = 2 (Xh - Xb) / (B * n_genes)
//                dW4 = H3^T dXh    db4 = colsum(dXh)   dH3 = dXh W4^T
//                dA3 = dH3 * [A3 > 0]
//                dW3 = Z^T  dA3    db3 = colsum(dA3)   dZ  = dA3 W3^T
//                dW2 = H1^T dZ     db2 = colsum(dZ)    dH1 = dZ  W2^T
//                dA1 = dH1 * [A1 > 0]
//                dW1 = Xb^T dA1    db1 = colsum(dA1)
//   Adam, step t = 1, 2, ... (one per batch), for every parameter w with
//   gradient g (every parameter, every step, including those whose g is 0):
//                m = beta1 m + (1 - beta1) g
//                v = beta2 v + (1 - beta2) g^2
//                w = w - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)
//
// After the last step: copy every trained parameter into `out`.
// ---------------------------------------------------------------------------
//
// What this reference already does (the Project 2 lessons):
//   * fp32 throughout (the loss lands within a few parts per million of fp64)
//   * reads a compact CSR file and keeps the input sparse for layers 1 and 4
//   * Adam state as separate arrays (structure of arrays), allocated once
//   * the 13,714-wide layer 4 forward, residual, dW4, db4 and dH3 in one pass
//     over column tiles that fit in L2, with threads owning their tiles
//   * dW1 = Xb^T dA1 through a per-batch transpose, threads owning genes
//   * OpenMP on the 4 cores the runner gives it
//
// Where its time goes, roughly: the three 256 x 256 x 13,714 products of layer
// 4 (forward, dW4, dH3) and Adam over 7 million parameters, 169 times.
#include "task.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u64 TJ = 256;  // layer-4 column tile: three 256 x 256 fp32 blocks fit in L2

struct Param {
  std::vector<float> w, m, v, g;
  void init(const double* src, u64 n) {
    w.resize(n);
    for (u64 i = 0; i < n; ++i) w[i] = float(src[i]);
    m.assign(n, 0.f);
    v.assign(n, 0.f);
    g.assign(n, 0.f);
  }
  void put(double* dst) const {
    for (u64 i = 0; i < w.size(); ++i) dst[i] = double(w[i]);
  }
};

void adam(Param& P, float lr, float b1, float b2, float bc1, float bc2, float eps) {
  const u64 n = P.w.size();
  float* __restrict w = P.w.data();
  float* __restrict m = P.m.data();
  float* __restrict v = P.v.data();
  const float* __restrict g = P.g.data();
#pragma omp parallel for schedule(static) if (n > 4096)
  for (u64 i = 0; i < n; ++i) {
    const float gi = g[i];
    const float mi = b1 * m[i] + (1.f - b1) * gi;
    const float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    w[i] -= lr * (mi / bc1) / (std::sqrt(vi / bc2) + eps);
  }
}

}  // namespace

void hpcbench::solve(const Work& wk, const Params& p, Result& out) {
  // ---- read the representation written by prepare (on the clock) ----
  Reader r = wk.open("X.csr");
  const u64 N = r.read_value<u64>();
  const u64 D = r.read_value<u64>();
  const u64 nnz = r.read_value<u64>();
  if (N != p.n_cells || D != p.n_genes) fatal("X.csr does not match this run; re-run prepare");
  std::vector<u64> rp(N + 1);
  std::vector<u32> col(nnz);
  std::vector<float> val(nnz);
  r.read(rp.data(), rp.size() * sizeof(u64));
  r.read(col.data(), col.size() * sizeof(u32));
  r.read(val.data(), val.size() * sizeof(float));
  r.close();

  const u64 H = p.hidden, K = p.latent, BMAX = p.batch;
  const u64 NT = (D + TJ - 1) / TJ;
  Param W1, b1, W2, b2, W3, b3, W4, b4;
  W1.init(p.W1, D * H);
  b1.init(p.b1, H);
  W2.init(p.W2, H * K);
  b2.init(p.b2, K);
  W3.init(p.W3, K * H);
  b3.init(p.b3, H);
  W4.init(p.W4, H * D);
  b4.init(p.b4, D);

  // Every buffer allocated once.
  std::vector<float> A1(BMAX * H), H1(BMAX * H), Z(BMAX * K), A3(BMAX * H), H3(BMAX * H);
  std::vector<float> dH3(BMAX * H), dZ(BMAX * K), dH1(BMAX * H);
  const int T = omp_get_max_threads();
  std::vector<float> dH3_part(u64(T) * BMAX * H);
  std::vector<u64> tile_lo(BMAX * (NT + 1));      // per cell: first entry in each column tile
  std::vector<u32> csc_ptr(D + 1), csc_cell(BMAX * 2048);
  std::vector<float> csc_val(BMAX * 2048);
  std::vector<u32> fill(D);

  double loss_sum = 0.0;
  u64 steps = 0;
  double b1t = 1.0, b2t = 1.0;

  for (u64 start = 0; start < N; start += BMAX) {
    const u64 B = std::min(BMAX, N - start);
    const u32* cells = p.order + start;

    // ---- layer 1 forward: A1 = Xb W1 + b1, sparse in Xb ----
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < B; ++i) {
      float* a = &A1[i * H];
      for (u64 k = 0; k < H; ++k) a[k] = b1.w[k];
      const u64 c = cells[i];
      for (u64 e = rp[c]; e < rp[c + 1]; ++e) {
        const float x = val[e];
        const float* w = &W1.w[u64(col[e]) * H];
#pragma omp simd
        for (u64 k = 0; k < H; ++k) a[k] += x * w[k];
      }
      float* h = &H1[i * H];
      for (u64 k = 0; k < H; ++k) h[k] = a[k] > 0.f ? a[k] : 0.f;
    }

    // ---- layers 2 and 3 forward ----
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < B; ++i) {
      float* z = &Z[i * K];
      for (u64 q = 0; q < K; ++q) z[q] = b2.w[q];
      for (u64 k = 0; k < H; ++k) {
        const float h = H1[i * H + k];
        if (h == 0.f) continue;
        for (u64 q = 0; q < K; ++q) z[q] += h * W2.w[k * K + q];
      }
      float* a = &A3[i * H];
      for (u64 k = 0; k < H; ++k) a[k] = b3.w[k];
      for (u64 q = 0; q < K; ++q) {
        const float zq = z[q];
#pragma omp simd
        for (u64 k = 0; k < H; ++k) a[k] += zq * W3.w[q * H + k];
      }
      float* h = &H3[i * H];
      for (u64 k = 0; k < H; ++k) h[k] = a[k] > 0.f ? a[k] : 0.f;
    }

    // Where each cell's non-zeros fall in the layer-4 column tiles.
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < B; ++i) {
      const u64 c = cells[i];
      u64 e = rp[c];
      for (u64 t = 0; t <= NT; ++t) {
        const u64 j0 = std::min(t * TJ, D);
        while (e < rp[c + 1] && col[e] < j0) ++e;
        tile_lo[i * (NT + 1) + t] = e;
      }
    }

    // ---- layer 4: forward, residual, dW4, db4 and dH3, one pass over tiles ----
    const float cscale = float(2.0 / (double(B) * double(D)));
    double loss = 0.0;
#pragma omp parallel reduction(+ : loss)
    {
      float* dh = &dH3_part[u64(omp_get_thread_num()) * BMAX * H];
      std::memset(dh, 0, B * H * sizeof(float));
      std::vector<float> Y(BMAX * TJ);
#pragma omp for schedule(static)
      for (u64 t = 0; t < NT; ++t) {
        const u64 j0 = t * TJ, wdt = std::min(TJ, D - j0);
        // forward: Y = H3 W4[:, tile] + b4[tile]
        for (u64 i = 0; i < B; ++i) {
          float* y = &Y[i * TJ];
          for (u64 j = 0; j < wdt; ++j) y[j] = b4.w[j0 + j];
          for (u64 k = 0; k < H; ++k) {
            const float h = H3[i * H + k];
            if (h == 0.f) continue;
            const float* wr = &W4.w[k * D + j0];
#pragma omp simd
            for (u64 j = 0; j < wdt; ++j) y[j] += h * wr[j];
          }
          // residual Y - Xb (Xb is sparse), the loss, then scale to dXh
          double l = 0.0;
          for (u64 j = 0; j < wdt; ++j) l += double(y[j]) * y[j];
          const u64 c = cells[i];
          for (u64 e = tile_lo[i * (NT + 1) + t]; e < tile_lo[i * (NT + 1) + t + 1]; ++e) {
            const u64 j = col[e] - j0;
            const float x = val[e];
            l += double(y[j] - x) * (y[j] - x) - double(y[j]) * y[j];
            y[j] -= x;
          }
          (void)c;
          loss += l;
          for (u64 j = 0; j < wdt; ++j) y[j] *= cscale;
        }
        // db4 and dW4 for this tile
        for (u64 j = 0; j < wdt; ++j) {
          float s = 0.f;
          for (u64 i = 0; i < B; ++i) s += Y[i * TJ + j];
          b4.g[j0 + j] = s;
        }
        for (u64 k = 0; k < H; ++k) std::memset(&W4.g[k * D + j0], 0, wdt * sizeof(float));
        for (u64 i = 0; i < B; ++i) {
          const float* y = &Y[i * TJ];
          for (u64 k = 0; k < H; ++k) {
            const float h = H3[i * H + k];
            if (h == 0.f) continue;
            float* gw = &W4.g[k * D + j0];
#pragma omp simd
            for (u64 j = 0; j < wdt; ++j) gw[j] += h * y[j];
          }
        }
        // dH3 += dXh[:, tile] W4[:, tile]^T, only where A3 > 0 (elsewhere dA3 = 0)
        for (u64 i = 0; i < B; ++i) {
          const float* y = &Y[i * TJ];
          for (u64 k = 0; k < H; ++k) {
            if (H3[i * H + k] == 0.f) continue;
            const float* wr = &W4.w[k * D + j0];
            float s = 0.f;
#pragma omp simd reduction(+ : s)
            for (u64 j = 0; j < wdt; ++j) s += y[j] * wr[j];
            dh[i * H + k] += s;
          }
        }
      }
    }
    loss_sum += loss / (double(B) * double(D));

    // dA3 = dH3 * [A3 > 0]: H3 == 0 exactly where A3 <= 0.
#pragma omp parallel for schedule(static)
    for (u64 e = 0; e < B * H; ++e) {
      float s = 0.f;
      for (int t = 0; t < T; ++t) s += dH3_part[u64(t) * BMAX * H + e];
      dH3[e] = H3[e] > 0.f ? s : 0.f;
    }

    // ---- layer 3 backward ----
    for (u64 q = 0; q < K; ++q)
      for (u64 k = 0; k < H; ++k) W3.g[q * H + k] = 0.f;
    for (u64 k = 0; k < H; ++k) b3.g[k] = 0.f;
    for (u64 i = 0; i < B; ++i) {
      const float* d = &dH3[i * H];
      for (u64 q = 0; q < K; ++q) {
        const float z = Z[i * K + q];
#pragma omp simd
        for (u64 k = 0; k < H; ++k) W3.g[q * H + k] += z * d[k];
      }
      for (u64 k = 0; k < H; ++k) b3.g[k] += d[k];
    }
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < B; ++i)
      for (u64 q = 0; q < K; ++q) {
        float s = 0.f;
        for (u64 k = 0; k < H; ++k) s += dH3[i * H + k] * W3.w[q * H + k];
        dZ[i * K + q] = s;
      }

    // ---- layer 2 backward ----
    std::fill(W2.g.begin(), W2.g.end(), 0.f);
    std::fill(b2.g.begin(), b2.g.end(), 0.f);
    for (u64 i = 0; i < B; ++i) {
      const float* d = &dZ[i * K];
      for (u64 k = 0; k < H; ++k) {
        const float h = H1[i * H + k];
        if (h == 0.f) continue;
        for (u64 q = 0; q < K; ++q) W2.g[k * K + q] += h * d[q];
      }
      for (u64 q = 0; q < K; ++q) b2.g[q] += d[q];
    }
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < B; ++i)
      for (u64 k = 0; k < H; ++k) {
        float s = 0.f;
        if (H1[i * H + k] > 0.f)  // dA1 = dH1 * [A1 > 0]
          for (u64 q = 0; q < K; ++q) s += dZ[i * K + q] * W2.w[k * K + q];
        dH1[i * H + k] = s;
      }

    // ---- layer 1 backward: dW1 = Xb^T dA1 via a per-batch transpose ----
    std::fill(csc_ptr.begin(), csc_ptr.end(), 0u);
    u64 bnnz = 0;
    for (u64 i = 0; i < B; ++i) {
      const u64 c = cells[i];
      for (u64 e = rp[c]; e < rp[c + 1]; ++e) ++csc_ptr[col[e] + 1];
      bnnz += rp[c + 1] - rp[c];
    }
    for (u64 g = 0; g < D; ++g) csc_ptr[g + 1] += csc_ptr[g];
    if (bnnz > csc_cell.size()) {
      csc_cell.resize(bnnz);
      csc_val.resize(bnnz);
    }
    std::copy(csc_ptr.begin(), csc_ptr.end() - 1, fill.begin());
    for (u64 i = 0; i < B; ++i) {
      const u64 c = cells[i];
      for (u64 e = rp[c]; e < rp[c + 1]; ++e) {
        const u32 pos = fill[col[e]]++;
        csc_cell[pos] = u32(i);
        csc_val[pos] = val[e];
      }
    }
#pragma omp parallel for schedule(static)
    for (u64 g = 0; g < D; ++g) {
      float* gw = &W1.g[g * H];
      for (u64 k = 0; k < H; ++k) gw[k] = 0.f;
      for (u32 e = csc_ptr[g]; e < csc_ptr[g + 1]; ++e) {
        const float x = csc_val[e];
        const float* d = &dH1[u64(csc_cell[e]) * H];
#pragma omp simd
        for (u64 k = 0; k < H; ++k) gw[k] += x * d[k];
      }
    }
    for (u64 k = 0; k < H; ++k) {
      float s = 0.f;
      for (u64 i = 0; i < B; ++i) s += dH1[i * H + k];
      b1.g[k] = s;
    }

    // ---- Adam ----
    ++steps;
    b1t *= p.beta1;
    b2t *= p.beta2;
    const float lr = float(p.lr), be1 = float(p.beta1), be2 = float(p.beta2), eps = float(p.eps);
    const float bc1 = float(1.0 - b1t), bc2 = float(1.0 - b2t);
    for (Param* P : {&W1, &b1, &W2, &b2, &W3, &b3, &W4, &b4}) adam(*P, lr, be1, be2, bc1, bc2, eps);
  }
  std::fprintf(stderr, "epoch: %llu steps on %d threads, mean batch loss %.9f\n",
               (unsigned long long)steps, T, loss_sum / double(steps));

  W1.put(out.W1);
  b1.put(out.b1);
  W2.put(out.W2);
  b2.put(out.b2);
  W3.put(out.W3);
  b3.put(out.b3);
  W4.put(out.W4);
  b4.put(out.b4);
}
