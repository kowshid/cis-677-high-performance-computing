// Project 5 -- iteration-09: iteration-08 + 09c (layer 4 touched once per step), with 09c's bug fixed.
// Built only from techniques in the CIS 677 lectures.
//
// WHAT IS IN IT
//   09c, the one 09a-09d change kept: layer 4's gradient, its Adam step and the
//   next step's G and u in one pass over the gene rows (k_l4f, one warp per gene),
//   with the bug the ab09 session exposed fixed (below). 09a (gradient kernel only)
//   is the smaller version of the same idea; 09b and 09d did not pay.
//
// WHAT THE 09a-09d SESSION SHOWED (Dec 10, g006, job 852164; 6 rounds; medians of
// rounds 1-5; differences paired by round against iteration-08)
//   09a k_gw4 (gradient, one warp per gene): train -14.8 ms, post -14.0 (every
//       round). k_gw4 72 us per step against the four calls' 79: ncu shows 75% of
//       the stalls on a full load/store queue (each lane issues 48 loads per gene,
//       most of them L1 hits, and each is one instruction).
//   09b Adam in the baseline's form: train -1.0 ms (noise). Adam's time is its
//       bytes, not its divisions. Not kept.
//   09c layer 4 touched once: **train -186.5 ms, post -185.4 (every round -180 to
//       -188)**. k_l4f 120 us + k_adam_w1r 78 + k_gu_sum 5.5 = 204 us per step in
//       place of ~263 (gemm, ger, gemv, axpy, Adam, G with its split-K, u).
//       ncu: DRAM 61%, occupancy 75% (80 registers), stalls mostly on L1 data.
//       BUT its atlas-100k loss was +7.97e-4 from the baseline (every other build
//       within 5e-6), so 09c had a bug; its full-Atlas losses stayed inside the
//       gate (worst -9.0e-4), within the usual spread.
//   09d cuSPARSE's deterministic algorithms: train +1043.7 ms, and the six losses
//       still all differ: the run-to-run spread does not come (only) from cuSPARSE.
//       Not kept.
//
// THE BUG IN 09c AND THE FIX
//   After the second __syncwarp each lane added b4[g] * W4T[g][l] to u[l], reading
//   b4[g] from memory after lane 0 had written it. The pointers were __restrict__,
//   so the compiler took b4[g] from the register it loaded before the barrier: in
//   the SASS, lanes 1-31 used the OLD b4[g] (only lane 0 had the new value in that
//   register). u was wrong in 31 of 32 columns every step. The host mock re-read
//   memory, so it could not see this.
//   Fix: every lane makes the same Adam step on b4[g] itself (the same values in
//   the same order give the same bits), so no lane reads b4[g] back; lane 0 stores
//   it. The b4 state (b4[g], m, v) and q[g] are read before the first __syncwarp,
//   before lane 0 writes them. w14 and wb lose __restrict__ (other lanes write them
//   between this lane's reads); the new row is re-read after the second barrier
//   (checked in the SASS). Expected: the 100k loss back near the others (~1e-6),
//   the same speed as 09c.
//
// KNOBS: iteration-08's, plus P5_L4F (1; 0 = iteration-08's calls, Adam, gram())
//   and P5_L4F_BPS (3, blocks of 256 per SM). Profile: train.l4f, train.l4f_blocks.
//   With P5_L4F=1, train.grad_w1_w4_ms holds the backward product and the SpMV,
//   train.adam_ms k_l4f and k_adam_w1r, train.gram_ms k_gu_sum.
//
// LECTURE BASIS: L13 "Touch each weight once: fuse the gradient, Adam and next-step
//   terms into one pass"; L10 "Fix: one warp per row", "Block: stays on one SM; its
//   threads share fast memory"; L7 (each output one owner, sums in a fixed order);
//   L11 working order, step 6 "Fuse passes"; L3.
//
// CORRECTNESS: the same formulas; the dot products, G and u summed in another fixed
//   order than cuBLAS's, so the bits differ by rounding. Adam's expressions are
//   k_adam's. The dry step runs k_l4f and k_adam_w1r on nothing and k_gu_sum, then
//   gram() makes G and u of the unchanged weights.
//
// ======================================================================
// The rest of this header is iteration-08's, unchanged.
//
// Project 5 -- iteration-08: iteration-07 + 08b + 08c, the two 08a-08c changes that paid.
// Built only from techniques in the CIS 677 lectures.
//
// WHAT IS IN IT (each measured alone against iteration-07: ab08 session, Dec 10,
// g006, 6 rounds, medians of rounds 1-5, differences paired by round)
//   08b  b2 inside the Z GEMM (inner size 33: U's ones column follows H1, b2's
//        row follows W2's rows), and the per-step CSC descriptors of Xb^T made
//        only when training can read them (the fallback, xt.why = 5).
//        Training -7.8 ms (every round -4.9 to -10.3); post (solve - load.done)
//        -7.7 ms. Knobs P5_FOLDB2 (1), P5_CSCDESC (0).
//        L4 slide 41 (fuse the bias with the product); L11 working order, step 6
//        "Fuse passes"; L11 "Cores are shared".
//   08c  the value gather as one 1-D pass over each epoch, 4 entries per thread
//        (k_tgather4: 16-byte reads of the positions and writes of the values).
//        Epoch 1's gather 41.0 -> 34.8 ms, epoch 2's (beside epoch 1) 81.7 ->
//        69.2 ms; ready - load.done 43.2 -> 37.3 ms; post -12.4 ms (every round
//        -9.2 to -14.4). Knob P5_TGVEC (1). P5_TGATHER stays late: with the faster
//        gather, both gathers after the load (load) and late are still even (post
//        -11.6 vs -12.4 ms).
//        L10 take-home "Layout: neighbouring threads must read neighbouring
//        memory", "a GPU needs thousands of threads to hide memory waits"; L3.
//   Not in it: 08a (layer 4's gradients and Adam in one pass, one thread per
//   gene): training +1,367 ms, a negative result (see the tracker).
//   Expected (estimate): post about -20 ms against iteration-07 if the two add.
//
// KNOBS: iteration-07's, plus P5_FOLDB2, P5_CSCDESC and P5_TGVEC; each set the
//   other way restores iteration-07's path for its item.
//   Profile: train.foldb2, xt.csc_desc, xt.tgvec (and iteration-07's lines).
//
// CORRECTNESS: 08b adds b2 inside the GEMM's sum instead of after it (the bits
//   differ by rounding); 08c copies the same values into the same entries.
//
// ======================================================================
// The rest of this header is iteration-07's, unchanged.
//
// Project 5 -- iteration-07: iteration-06 with the two 06a-06e changes that paid,
// 06b (the uploader waits without spinning) and 06c (each batch's transpose built
// during the load), and 06c's two measured costs addressed.
// Built only from techniques in the CIS 677 lectures.
//
// WHAT THE 06a-06e SESSION SHOWED (Dec 9 night, g006; 7 settings x 6 rounds, round 0
// warmup, odd rounds reversed, defaults only; medians of rounds 1-5; differences
// paired by round against iteration-06)
//   06a mapped chunks: load -17 ms, solve -22 ms (noise level); the uploader's busy
//       time doubled (1139 -> 2274 ms, pinning each chunk) and the retire thread
//       spent 1634 ms unpinning. No gain: not combined.
//   06b non-spinning upload wait: load -36 ms, solve -49 ms; cpu.user_s 3.2 -> 2.5 s
//       (the spin is gone). Combined.
//   06c transposes built during the load: training -283 ms (2210.9 -> 1928.3,
//       1.147x; nsys: backward SpMM 202.8 -> 124.3 us per step, gb4 SpMV 28.7 ->
//       23.7 us). But load.done +221 ms and ready - load.done 2.4 -> 102.5 ms, so
//       the solve was +48 ms. Causes: (1) the sorts (604 ms of GPU time in the
//       second half of the load, kernels of ~15 ms each) fill the SMs, and the
//       uploader's per-chunk wait covers the chunk's log1p and scatters, which now
//       queue behind them (load.up_busy_ms 1139 -> 1755); (2) the two value gathers
//       after the load, ~50 ms each (k_tgather). Combined, with the two fixes below.
//   06d Adam on 4 parameters per thread: 146.7 -> 154.2 us per step (train +25 ms).
//       Not combined.
//   06e readahead hints: load +35 ms (WILLNEED + SEQUENTIAL), +30 ms (SEQUENTIAL).
//       Not combined.
//
// THE CHANGES IN THIS ITERATION (each with a knob, so the session can measure it alone)
//   1. 06b: the uploader's wait is an event created with cudaEventBlockingSync.
//      L11 "Cores are shared". P5_SPIN: 0 (default), 1 = spin (iteration-06).
//   2. 06c: every batch's CSR of Xb^T built during the load (the description of
//      06c follows below). P5_XT: built (default), csc (iteration-06), csr2csc.
//   3. New, for 06c's load cost: the chunk copies stay on the upload stream, while
//      log1p and the scatters move to a second stream (kp) that waits for each
//      copy's event; the uploader waits only for the copy (the host buffer is free
//      once its bytes are on the device), not for the kernels queued behind the
//      sorts. The copy engine keeps running while the SMs are busy. L10 "The
//      transfer wall": "Overlap: copy batch k+1 while batch k computes (CUDA
//      streams)"; L7 (the loader as a pipeline of stages). P5_UPWAIT: copy
//      (default), all = wait for the copy and log1p on one stream (iteration-06).
//   4. New, for 06c's gathers: epoch 1's gather stays after the load, epoch 2's
//      runs on the (then idle) upload stream while epoch 1 trains, and epoch 2
//      waits for it; each batch gets 256 blocks instead of 64, so about one batch's
//      2.9 MB is being read at a time (it fits the 6 MB L2). P5_TGATHER: late
//      (default), load = both after the load (06c); P5_TG_BLOCKS (256).
//   Expected (estimate): training ~-280 ms vs iteration-06, load ~-40 ms, ready -
//   load.done ~30-50 ms: solve ~-250 ms vs iteration-06.
//   Profile: load.spin, load.upwait (1 = copy), train.xt_built, xt.*, xt.gather_ms
//   (after the load), xt.gather_late_ms (alongside epoch 1), train.tgather_late.
//
// CORRECTNESS: 06b and the stream split change no data and no arithmetic (log1p and
//   the scatters run in the same order on their own stream, each after its chunk's
//   copy); the gathers write the same values. 06c: the two backward products sum in
//   another, fixed order. GPU memory ~42.9 GB (06c measured), with 06c's fallback.
//
// ======================================================================
// iteration-06c's description of change 2 (06c's own header, measured above):
//
// 06c (on top of iteration-06)
//   The backward products read Xb^T. Since iteration-03 they read the batch's own
//   arrays as CSC: no per-step transpose, but the product is then in scatter form
//   (each non-zero adds its row into a gene's output row, many cells share a gene,
//   so the adds are combined across threads): 202.8 us per step for the backward
//   SpMM and 28.7 us for the transposed SpMV (nsys, Dec 9). In gather form, from a
//   CSR of Xb^T (one gene's row of the output computed in one place), iteration-02
//   measured 123.8 us for the same product, but it paid 173 us per step to build
//   that CSR with csr2csc.
//   Here every batch's CSR of Xb^T, both epochs, is built during the load, so
//   training only reads it:
//     * the file stores all gene ids before all values, so the gene ids of every
//       batch are on the device (in the batch-ordered copies) about half-way
//       through the load; from then on the setup thread sorts each batch's entries
//       by gene (cub segmented radix sort, keys = gene ids, values = positions,
//       stable, using the file's dead gene-id region on the device as scratch),
//       and a kernel writes each batch's transpose: row offsets per gene, the
//       cell of each entry, and its position in the batch;
//     * after the last chunk, one gather per epoch replaces the positions by the
//       values (k_tgather);
//     * the backward SpMM and the gb4 SpMV then use the CSR of Xb^T: gather form,
//       each output element summed in one place in a fixed order.
//   L4 slide 61 (a CSR is the transpose of a CSC: either can be built); L13
//   "Project 5 rewards ...": convert once while loading, overlap the loading
//   stages; L10 (singlet): design the loader around the layout the analysis uses
//   (Lecture 7); L7 slide 30 "convert types once".
//   Expected (estimate): about -75 us per step (-230 ms of training), minus the
//   gathers after the load (~30 ms per epoch, measured as xt.gather_ms) and any
//   sorting the second half of the load cannot hide.
//
// WHAT IT COSTS: GPU memory: both epochs' transposes, 2 x (8.8 GB + 0.24 GB of row
//   offsets): ~42 GB of the 48 GB in use. If the GPU has less than that plus
//   1.5 GB free when the setup thread asks, the step falls back to iteration-06's
//   CSC path (xt.why = 4). GPU time during the load for the sorts (xt.sort_ms).
//
// KNOB FOR THIS CHANGE:
//   P5_XT        built (default): the transposes above; csc: iteration-06's path;
//                csr2csc: iteration-02's path.
//   Profile: train.xt_built (1 = used), xt.why (0 built, 1 not asked, 2
//   P5_REORDER=epoch, 3 too many steps, 4 not enough GPU memory, 5 the load ended
//   before every gene id was placed), xt.idx_ms (gene ids all placed), xt.issued_ms
//   (sorts all enqueued), xt.sort_ms (GPU time of the sorts), xt.gather_ms.
//
// CORRECTNESS: the same products of the same numbers; the sums inside the two
//   backward products run in another order (each gene's sum in cell order, the
//   same order every run: run-to-run spread from these two products goes away).
//   The sort is stable, so each gene's entries stay in cell order.
//
// ======================================================================
// The rest of this header is iteration-06's, unchanged.
//
// Project 5 -- iteration-06: iteration-05 with the two changes that paid in the 05a-05d session.
// Built only from techniques in the CIS 677 lectures.
//
// WHAT IS COMBINED (each measured alone against iteration-05 on Dec 9, g006, job
// 850951: 9 settings x 6 rounds, round 0 = warmup, odd rounds reversed, defaults only,
// medians of rounds 1-5, differences paired by round)
//   05a  The set-up between the load and step 1 (plan upload, 6,136 sparse
//        descriptors, workspace) runs on the setup thread during the load, and one
//        dry step per batch shape (a dummy batch through run_step, Adam launched on
//        0 parameters) makes every library call once before the clock reaches step 1.
//        The pinned host buffers stay registered until P5_FREE or process exit.
//        solve.ready_ms - load.done_ms 63.6 -> 2.3 ms, train e1 1194.5 -> 1165.9 ms;
//        paired: train -28.3 ms, solve -77.6 ms. Without the dry steps (P5_WARM=0):
//        train -4.6 ms, solve -75.9 ms (the move alone).
//   05d  The seven small dense-gradient calls (GEMMs gW3, gW2, M; column sums gb1,
//        gb2, gb3, c) as one GEMM R = [H3 | Z | H1 | 1]^T [dA3 | dZ | dH1 | H3]
//        (81 x 112, k = B), written straight into the gradient arena, whose
//        small-parameter block is laid out as R. Paired: train -101.8 ms
//        (-33 us/step), solve -108.5 ms. The same layout with the seven calls
//        (P5_FUSE=0): train +1.9 ms, so the gain is the fusion, not the layout.
//   Not combined: 05b (backward SpMM with beta = 1): train -12.3 ms paired, inside
//   the spread of its own control, and it scales H3 before the backward SpMM while
//   05d's GEMM needs H3 unscaled after k_mask. 05c (b4 as a 33rd column of W4T):
//   train +3.3 ms (row stride 68), +39.9 ms (72): no gain.
//   Lecture sources: 05a L11 working order step 3; L11 "Most of a plain port's time
//   is outside training" ("Start-up and loading are the main target"); L12
//   "Overlapping the read was worth more than any kernel". 05d L11 working order
//   step 6 (fuse passes); L10 (fuse library steps); L7 (several products with a
//   shared operand as one Gram-style product).
//
// EXPECTED: about the sum (train ~-130 ms, solve ~-185 ms vs iteration-05) if the two
//   do not interact: 05a acts before step 1 and on the first call of each routine,
//   05d in every step. The dry steps now also warm up the fused GEMM.
//
// KNOBS FOR THESE CHANGES (all paths in this one binary):
//   P5_WARM      1 (default): dry steps during the load; 0: none
//   P5_FUSE      1 (default): one GEMM; 0: the seven calls on the same layout
//
// CORRECTNESS: the dry step makes the same calls as a real step with Adam launched on
//   0 parameters: it writes only the gradient arena and the step buffers, which every
//   real step rewrites before reading them, and G and u from the unchanged weights.
//   Every needed entry of R is the same dot product over the batch as before (the
//   column sums as dot products with U's ones column); W2 and W3 are read with row
//   stride 112. R's other blocks are gradients of unused arena entries. Losses:
//   iteration-05's up to the run-to-run spread of its sums.
//
// MEMORY: peak RSS 996 MB in 05a vs 960 MB in iteration-05 (the descriptors and the
//   libraries' kernels are now created while the 512 MB of host buffers are in use);
//   GPU 25.0 GB as before.
//
// EVERYTHING ELSE IS ITERATION-05: the load-time reorder (P5_REORDER), the loader
// and its defaults (8 readers, 4 MiB chunks, 128 slots), CUDA start-up overlap,
// pinned upload, the plan thread, Xb^T read as CSC (P5_XT, P5_XT_ALG), the fused
// SpMMs (W14 interleaved, AP and DH buffers), Adam, the Gram form, the other knobs
// and the profile names (so the profiles compare line by line).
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
//   6. On the setup thread, once the plan is ready (still during the load): the
//      plan's row offsets uploaded, the descriptors, the workspace, a dry step
//      per batch shape [L11 step 3, L12] (05a).
//   7. Steps (below). 8. Parameters copied back.
//
// ONE STEP (B rows, D genes, H = 32, K = 16, s = 2 / (B D)), all row-major:
//   [A1 | P] = Xb [W1 | W4T]                      SpMM (64 columns)
//   A1 += b1, H1 = relu(A1)                        kernel
//   Z = H1 W2 + b2                                 GEMM, kernel
//   A3 = Z W3 + b3, H3 = relu(A3)                  GEMM, kernel
//   dA3 = s (H3 G + u - P) where A3 > 0            GEMM, kernel (G = W4T^T W4T, u = W4T^T b4)
//   dZ = dA3 W3^T, dH1 = dZ W2^T where A1 > 0      GEMM, GEMM, kernel
//   R = [H3 | Z | H1 | 1]^T [dA3 | dZ | dH1 | H3]  GEMM: M, gW3, gW2, gb3, gb2,
//                                                  gb1, c as blocks of R (05d)
//   XbT = the batch's arrays read as CSC           nothing runs (P5_XT=csr2csc: csr2csc)
//   [gW1 | Q] = XbT [dH1 | H3]                     SpMM (64 columns, CSC input)
//   gW4T = s (W4T M + b4 c^T) - s Q                GEMM (beta = -s), GER
//   gb4  = s (W4T c + B b4 - XbT 1)                GEMV, AXPY, SpMV (CSC input)
//   Adam on every parameter                        kernel
//   G, u of the new weights                        GEMM, GEMV
// The baseline Trainer's equations; fp32 sums run in other orders.
//
// Knobs, read once from the environment:
//   P5_XT        built, csc or csr2csc                 default built (06c)
//   P5_SPIN      1 = uploader spins while it waits     default 0 (06b)
//   P5_UPWAIT    copy or all (07, see above)           default copy
//   P5_TGATHER   late or load (07, see above)          default late
//   P5_TG_BLOCKS blocks per batch in k_tgather         default 256
//   P5_XT_ALG    0, 1 or 2 (see above)                 default 0
//   P5_REORDER   load or epoch                         default load
//   P5_WARM      1 = dry steps during the load         default 1
//   P5_FUSE      1 = one GEMM for the small gradients  default 1
//   P5_READERS   reader threads                        default 8
//   P5_CHUNK_MB  bytes per read, MiB                   default 4  (iteration-03: 32)
//   P5_SLOTS     host buffers (RSS ~ SLOTS * CHUNK)    default 128 (iteration-03: 16)
//   P5_PIN       1 = pin each buffer on first upload   default 1
//   P5_SAMPLE    profile: time phases every n-th step  default 16
//   P5_FREE      1 = free the big device buffers       default 0
//   P5_PROFILE   1 = print "p5: <name> <value>"        default 0
//
// Profile names (ms from the start of solve unless noted):
//   train.xt_csc (1 = CSC path, 0 = csr2csc), train.xt_alg (P5_XT_ALG),
//   train.fuse (P5_FUSE)
//   load.reorder (1 = load, 0 = epoch), load.scatters (scatter launches),
//   load.tail_ms (after the last chunk: the last cells copied, ms),
//   mem.gpu_used_mb (whole GPU, every process, when training starts)
//   solve.ctx_ms, solve.setup_ms, plan.ms (planner thread's own time)
//   load.first_ms, load.done_ms, load.GBps, load.read_ms (sum over readers),
//   load.slot_wait_ms (readers waiting for a buffer), load.up_wait_ms (uploader
//   waiting for a chunk), load.up_busy_ms (uploader copying)
//   solve.prep_ms (the setup thread's prep done: plan uploaded, descriptors,
//   workspace, dry steps), train.warm (dry steps run)
//   solve.ready_ms (the last cells copied; training can start)
//   train.e<k>_ms, train.e<k>_reorder_ms (GPU time per epoch, events; the
//   reorder is ~0 with P5_REORDER=load)
//   train.<phase>_ms (estimated from sampled steps): spmm_fwd, dense, transpose
//   (empty with P5_XT=csc), grad_w1_w4, adam, gram
//   train.enqueue_ms, train.done_ms, solve.copyout_ms, solve.total_ms,
//   mem.peak_rss_mb, cpu.user_s, cpu.sys_s
#include "task.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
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
// iteration-05d: the step buffer U = [dA3 | dZ | dH1 | H3 | Z | H1 | 1] (row stride
// kU) and the block R = [H3 | Z | H1 | 1]^T [dA3 | dZ | dH1 | H3] (kRr x kR).
constexpr int kU = 168;                                  // 161 columns used; rows 32-byte aligned
constexpr int cdA3 = 0, cdZ = 32, cdH1 = 48, cH3 = 80;   // column offsets in U
constexpr int cZ = 112, cH1 = 128, cOne = 160;
constexpr int kRr = 81, kR = 112;                         // R: rows (Lhs columns), row stride
static_assert(cOne == cH1 + H, "08b: U's ones column must follow H1");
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
// The small parameters sit inside a block laid out as R (kRr x kR, row-major), at
// the places where the fused GEMM writes their gradients:
//   R rows 32..47 x cols 0..31: W3 (K x H);  rows 48..79 x cols 32..47: W2 (H x K);
//   row 80: b3 (cols 0..31), b2 (32..47), b1 (48..79);
//   in the gradient arena also M (rows 0..31 x cols 80..111) and c (row 80, 80..111).
// W2 and W3 therefore have row stride kR. Every other entry of the block is unused.
struct Layout {
  u64 W14, R, b1, W2, b2, W3, b3, M, c, b4, total;
};
Layout make_layout(u64 D) {
  auto al = [](u64 x) { return (x + 63) / 64 * 64; };
  Layout L{};
  u64 o = 0;
  L.W14 = o; o = al(o + D * H2);
  L.R = o; o = al(o + u64(kRr) * kR);
  L.W3 = L.R + 32 * kR + cdA3;
  L.W2 = L.R + 48 * kR + cdZ;
  L.b3 = L.R + 80 * kR + cdA3;
  L.b2 = L.R + 80 * kR + cdZ;
  L.b1 = L.R + 80 * kR + cdH1;
  L.M = L.R + 0 * kR + cH3;
  L.c = L.R + 80 * kR + cH3;
  L.b4 = o; o = al(o + D);
  L.total = o;
  return L;
}

struct Dev {
  cudaStream_t st = nullptr, cp = nullptr;  // training stream, upload stream
  cudaStream_t kp = nullptr;                // 07: the upload's kernels (P5_UPWAIT=copy)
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
  float* U = nullptr;                       // [dA3 | dZ | dH1 | H3 | Z | H1 | 1], B x 161, stride kU
  float* DH = nullptr;                      // [dH1 | H3]: a view into U
  float *H1 = nullptr, *Z = nullptr, *dA3 = nullptr, *dZ = nullptr;  // views into U (stride kU)
  float *A3 = nullptr, *HG = nullptr, *T = nullptr;                    // B x 32 each
  float *G = nullptr, *u = nullptr, *ones = nullptr;
  float *M = nullptr, *c = nullptr;         // views into the gradient arena (M: stride kR)
  float *q = nullptr, *gu_part = nullptr;   // 09c: Xb^T 1 (D); k_l4f's partials of G and u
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
// ------------------------------------------------------------------ 06c: Xb^T per batch
// x[i] = i.
__global__ void k_iota(int* x, u64 n) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = int(i);
}

// One batch per block row (blockIdx.y); its entries, sorted by gene (key) with
// their positions in the group (pos), are walked in gene order. Writes the batch's
// CSR of Xb^T: tptr (D + 1 row offsets, one row per gene), tcol (each entry's row in
// the batch: its cell) and, in tval, each entry's position in the batch as int bits
// (k_tgather puts the value there after the load). Offsets sbeg are relative to the
// group's first entry; rel holds each batch's BM + 1 row offsets. Every output
// element is written by exactly one thread.
__global__ void k_tbuild(const u32* key, const int* pos, const int* sbeg, const int* snnz, const int* rel, int first,
                         int steps, int Bl, int BM, int D, int* tptr, int* tcol, float* tval) {
  const int b = int(blockIdx.y);
  const int n = snnz[b], o = sbeg[b];
  const int B = (first + b == steps - 1) ? Bl : BM;
  const int* r = rel + u64(b) * u64(BM + 1);
  int* tp = tptr + u64(b) * u64(D + 1);
  for (int j = int(blockIdx.x * blockDim.x + threadIdx.x); j < n; j += int(gridDim.x * blockDim.x)) {
    const int g = int(key[o + j]);
    const int gp = j == 0 ? -1 : int(key[o + j - 1]);
    for (int x = gp + 1; x <= g; ++x) tp[x] = j;  // genes gp+1 .. g start here
    if (j == n - 1)
      for (int x = g + 1; x <= D; ++x) tp[x] = n;
    const int p = pos[o + j] - o;  // the entry's position in its batch
    int lo = 0, hi = B;            // its row: the last lo with r[lo] <= p (r[0] = 0 <= p < r[B] = n)
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (r[mid] <= p)
        lo = mid;
      else
        hi = mid;
    }
    tcol[o + j] = lo;
    tval[o + j] = __int_as_float(p);
  }
}

// After the load: each entry of the transposes takes its value from the
// batch-ordered copy (tv holds the position as int bits). One batch per block row.
__global__ void k_tgather(float* tv, const float* bv, const u64* base, const int* nnz) {
  const u64 o = base[blockIdx.y];
  const int n = nnz[blockIdx.y];
  for (int j = int(blockIdx.x * blockDim.x + threadIdx.x); j < n; j += int(gridDim.x * blockDim.x))
    tv[o + u64(j)] = bv[o + u64(__float_as_int(tv[o + u64(j)]))];
}

// 08c: the same gather over a whole epoch (n entries, nb batches) in one 1-D pass.
// Thread t takes entries 4t .. 4t + 3: one aligned float4 read of the positions
// (tv: cudaMalloc'ed, 4t a multiple of 4) and one float4 write of the values. The
// epoch's entries are its batches' entries one batch after another (batch b from
// base[b] on), so the batch of the first entry comes from a binary search, and an
// entry at or past the next batch's start moves on (past empty batches too).
__global__ void k_tgather4(float* tv, const float* bv, const u64* base, int nb, u64 n) {
  const u64 j0 = (u64(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (j0 >= n) return;
  int b = 0, hi = nb;  // the last batch b with base[b] <= j0 (base[0] = 0)
  while (hi - b > 1) {
    const int mid = (b + hi) >> 1;
    if (base[mid] <= j0)
      b = mid;
    else
      hi = mid;
  }
  u64 o = base[b], next = b + 1 < nb ? base[b + 1] : n;  // batch b: entries o .. next - 1
  if (j0 + 4 <= n) {
    const float4 p = *reinterpret_cast<const float4*>(tv + j0);
    float x[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      while (j0 + u64(k) >= next) {  // this entry is in a later batch
        ++b;
        o = next;
        next = b + 1 < nb ? base[b + 1] : n;
      }
      x[k] = bv[o + u64(__float_as_int(x[k]))];
    }
    float4 r;
    r.x = x[0];
    r.y = x[1];
    r.z = x[2];
    r.w = x[3];
    *reinterpret_cast<float4*>(tv + j0) = r;
  } else {  // the epoch's last 1-3 entries
    for (u64 j = j0; j < n; ++j) {
      while (j >= next) {
        ++b;
        o = next;
        next = b + 1 < nb ? base[b + 1] : n;
      }
      tv[j] = bv[o + u64(__float_as_int(tv[j]))];
    }
  }
}

__global__ void k_bias_relu(float* A, int lda, const float* b, float* R, int ldr, u64 rows, int cols) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * u64(cols)) return;
  const u64 r = i / u64(cols), k = i % u64(cols);
  const float a = A[r * u64(lda) + k] + b[k];
  A[r * u64(lda) + k] = a;
  if (R) R[r * u64(ldr) + k] = a > 0.f ? a : 0.f;
}

// dA3 = s (HG + u - P) where A3 > 0, else 0. A3 and HG have row stride H; dA3
// and P their own.
__global__ void k_dA3(float* dA3, int ldo, const float* A3, const float* HG, const float* u, const float* P,
                      int ldp, float s, u64 rows) {
  const u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * u64(H)) return;
  const u64 r = i / H, k = i % H;
  dA3[r * u64(ldo) + k] = A3[i] > 0.f ? s * (HG[i] + u[k] - P[r * u64(ldp) + k]) : 0.f;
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

// 09c: one Adam step on one parameter, with k_adam's expressions.
__device__ __forceinline__ float adam_one(float w, float gi, float& m, float& v, float c1, float c2) {
  const float mi = 0.9f * m + 0.1f * gi, vi = 0.999f * v + 0.001f * gi * gi;
  m = mi;
  v = vi;
  return w - 1e-3f * (mi / c1) / (sqrtf(vi / c2) + 1e-8f);
}

// 09c (08a's kernel): Adam on every parameter but W4T and b4. Thread j < n1 takes
// W1's entry (j / H, j % H), in the left half of W14's row j / H (W14 at o14);
// thread j >= n1 takes entry j - n1 of the block from r0 on (W2, W3, b1, b2, b3,
// and the block's other entries, updated and never read, as in k_adam).
__global__ void k_adam_w1r(float* w, float* m, float* v, const float* g, u64 o14, u64 n1, u64 r0, u64 n, float c1,
                           float c2) {
  const u64 j = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const u64 i = j < n1 ? o14 + (j / H) * H2 + j % H : r0 + (j - n1);
  float mi = m[i], vi = v[i];
  w[i] = adam_one(w[i], g[i], mi, vi, c1, c2);
  m[i] = mi;
  v[i] = vi;
}

// 09c: layer 4 touched once per step. One warp per gene g at a time (grid-stride),
// lane l owns column l of W4T's row g (L10: one warp per row):
//   gW4T[g][l] = (s (sum_k W4T[g][k] M[k][l]) - s Q[g][l]) + s c[l] b4[g]
//   gb4[g]     = s (sum_k W4T[g][k] c[k]) + sB b4[g] - s q[g]            (lane 0)
// each followed by Adam, then the new row's terms of the next step's
//   G[k][l] += W4T[g][k] W4T[g][l],  u[l] += b4[g] W4T[g][l]
// in the lane's registers. Two __syncwarp per gene: after every lane has read the
// old row (before any lane writes it), and after the new row is written (before
// any lane reads it). At the end the block adds its warps' sums in warp
// order and writes one partial (part + blockIdx.x * kGu); k_gu_sum adds the blocks'
// partials. w14, m14, v14, q14: the arenas at W14 (q14: the gradient arena, whose
// W4T half holds Q from the backward product); wb, mb, vb: the arenas at b4; q:
// Xb^T 1; M (row stride kR) and c from the fused GEMM. float4 reads are aligned.
// iteration-09 (the fix of 09c): b4[g]'s Adam step is made by every lane (the same
// values in the same order give the same bits), so no lane reads b4[g] back; w14
// and wb are not __restrict__ (other lanes write them between this lane's reads),
// so the compiler re-reads them after a barrier.
constexpr int kL4fThreads = 256;
constexpr int kL4fWarps = kL4fThreads / 32;
constexpr int kGu = H * H + H;  // a partial: G (H x H, row-major), then u
// __launch_bounds__: at most 85 registers per thread, so 3 blocks (24 warps) fit
// on an SM and the default grid (3 blocks per SM) is one wave.
constexpr int kL4fMinBlocks = 3;
__global__ void __launch_bounds__(kL4fThreads, kL4fMinBlocks)
    k_l4f(float* w14, float* __restrict__ m14, float* __restrict__ v14, const float* __restrict__ q14, float* wb,
          float* __restrict__ mb, float* __restrict__ vb, const float* __restrict__ q,
          const float* __restrict__ M, const float* __restrict__ c, float s, float sB, u64 D, float c1, float c2,
          float* __restrict__ part) {
  __shared__ float red[kGu];
  const int l = int(threadIdx.x % 32), wp = int(threadIdx.x / 32);
  const u64 nw = u64(gridDim.x) * kL4fWarps;
  float ga[H];  // this lane's column of G (ga[k] = G[k][l]) over the warp's genes
#pragma unroll
  for (int k = 0; k < H; ++k) ga[k] = 0.f;
  float ua = 0.f;
  const float cl = c[l];
  for (u64 g = u64(blockIdx.x) * kL4fWarps + u64(wp); g < D; g += nw) {
    const u64 row = g * H2 + H;  // W4T's row g: the right half of W14's row g
    float acc = 0.f, wc = 0.f;
#pragma unroll 4  // two rounds of four float4 groups: no spills within 85 registers
    for (int k = 0; k < H; k += 4) {
      const float4 w = *reinterpret_cast<const float4*>(w14 + row + k);
      const float4 ck = *reinterpret_cast<const float4*>(c + k);
      acc += w.x * M[(k + 0) * kR + l];
      acc += w.y * M[(k + 1) * kR + l];
      acc += w.z * M[(k + 2) * kR + l];
      acc += w.w * M[(k + 3) * kR + l];
      wc += w.x * ck.x;
      wc += w.y * ck.y;
      wc += w.z * ck.z;
      wc += w.w * ck.w;
    }
    const float wl = w14[row + l], b = wb[g], qg = q[g];
    float mbg = mb[g], vbg = vb[g];
    __syncwarp();  // the whole warp has read the old row and b4[g]'s state
    float ml = m14[row + l], vl = v14[row + l];
    const float gi = (s * acc - s * q14[row + l]) + s * cl * b;
    const float wn = adam_one(wl, gi, ml, vl, c1, c2);
    w14[row + l] = wn;
    m14[row + l] = ml;
    v14[row + l] = vl;
    // b4[g]: every lane makes the same step (fix of 09c: no lane reads it back)
    const float gb = s * wc + sB * b - s * qg;
    const float bn = adam_one(b, gb, mbg, vbg, c1, c2);
    if (l == 0) {
      wb[g] = bn;
      mb[g] = mbg;
      vb[g] = vbg;
    }
    __syncwarp();  // the new row is written
#pragma unroll
    for (int k = 0; k < H; k += 4) {
      const float4 w = *reinterpret_cast<const float4*>(w14 + row + k);
      ga[k] += w.x * wn;
      ga[k + 1] += w.y * wn;
      ga[k + 2] += w.z * wn;
      ga[k + 3] += w.w * wn;
    }
    ua += bn * wn;
  }
  for (int p = 0; p < kL4fWarps; ++p) {  // the block's sum, warp by warp in order
    if (wp == p) {
#pragma unroll
      for (int k = 0; k < H; ++k) red[k * H + l] = (p == 0 ? 0.f : red[k * H + l]) + ga[k];
      red[H * H + l] = (p == 0 ? 0.f : red[H * H + l]) + ua;
    }
    __syncthreads();
  }
  for (int i = int(threadIdx.x); i < kGu; i += kL4fThreads) part[u64(blockIdx.x) * kGu + u64(i)] = red[i];
}

// 09c: G and u from k_l4f's nblk partials, each output summed in block order:
// block x owns outputs 32x .. 32x + 31 (kGu / 32 blocks); warp p of it sums the
// partials of blocks p, p + 8, ..., then warp 0 adds the eight sums in order.
constexpr int kGuThreads = 256;
__global__ void k_gu_sum(const float* __restrict__ part, int nblk, float* __restrict__ G, float* __restrict__ u) {
  __shared__ float s8[kGuThreads];
  const int l = int(threadIdx.x % 32), wp = int(threadIdx.x / 32);
  const int i = int(blockIdx.x) * 32 + l;
  float t = 0.f;
  for (int b = wp; b < nblk; b += kGuThreads / 32) t += part[u64(b) * kGu + u64(i)];
  s8[threadIdx.x] = t;
  __syncthreads();
  if (wp == 0) {
    float r = 0.f;
    for (int p = 0; p < kGuThreads / 32; ++p) r += s8[p * 32 + l];
    if (i < H * H)
      G[i] = r;
    else
      u[i - H * H] = r;
  }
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
  const bool warm = env_long("P5_WARM", 1) != 0;
  const bool fuse = env_long("P5_FUSE", 1) != 0;
  const bool spin = env_long("P5_SPIN", 0) != 0;  // 06b
  const bool foldb2 = env_long("P5_FOLDB2", 1) != 0;  // 08b: Z = [H1 | 1] [W2; b2]
  const bool csc_all = env_long("P5_CSCDESC", 0) != 0;  // 08b: 1 = CSC descriptors always (07)
  const char* uw_env = std::getenv("P5_UPWAIT");  // 07: copy (default) or all
  const std::string uw_mode = (uw_env && *uw_env) ? std::string(uw_env) : std::string("copy");
  if (uw_mode != "copy" && uw_mode != "all") hpcbench::fatal("P5_UPWAIT must be copy or all");
  const bool upwait_copy = uw_mode == "copy";
  const char* tg_env = std::getenv("P5_TGATHER");  // 07: late (default) or load
  const std::string tg_mode = (tg_env && *tg_env) ? std::string(tg_env) : std::string("late");
  if (tg_mode != "late" && tg_mode != "load") hpcbench::fatal("P5_TGATHER must be late or load");
  const bool tg_late = tg_mode == "late";
  const unsigned tg_blocks = unsigned(std::max(1L, std::min(65535L, env_long("P5_TG_BLOCKS", 256))));
  const bool tg_vec = env_long("P5_TGVEC", 1) != 0;  // 08c: k_tgather4 (0: k_tgather)
  const bool l4f = env_long("P5_L4F", 1) != 0;       // 09c: layer 4 touched once per step
  const int l4f_bps = int(std::max(1L, std::min(16L, env_long("P5_L4F_BPS", 3))));
  // iteration-03's change: how the products with Xb^T see the batch.
  const char* xt_env = std::getenv("P5_XT");
  const std::string xt_mode = (xt_env && *xt_env) ? std::string(xt_env) : std::string("built");
  if (xt_mode != "built" && xt_mode != "csc" && xt_mode != "csr2csc")
    hpcbench::fatal("P5_XT must be built, csc or csr2csc");
  const bool use_csc = xt_mode != "csr2csc";
  const bool want_built = xt_mode == "built";  // the one change of iteration-06c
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
  CK(cudaStreamCreate(&d.kp));
  CK(cudaStreamCreate(&d.st));
  CK(cudaMalloc(&d.file, c.bytes));
  d.indptr = reinterpret_cast<const u64*>(d.file + c.off_indptr);
  d.idx = reinterpret_cast<const u32*>(d.file + c.off_indices);
  d.val = reinterpret_cast<float*>(d.file + c.off_data);
  // 06c: the transposes' state. xt_built is decided on the setup thread and read
  // by this thread only after setup.join().
  bool xt_built = false;
  int xt_why = 1;
  std::atomic<bool> idx_ready{false}, loop_done{false};
  double t_idx = 0, t_issued = 0;
  cudaEvent_t ev_idx = nullptr, ev_ts0 = nullptr, ev_ts1 = nullptr, ev_g0 = nullptr, ev_g1 = nullptr;
  CK(cudaEventCreateWithFlags(&ev_idx, cudaEventDisableTiming));
  CK(cudaEventCreate(&ev_ts0));
  CK(cudaEventCreate(&ev_ts1));
  CK(cudaEventCreate(&ev_g0));
  CK(cudaEventCreate(&ev_g1));
  std::vector<int*> t_ptr(E, nullptr), t_col(E, nullptr), d_snnz(E, nullptr), d_sbeg(E, nullptr),
      d_send(E, nullptr);
  std::vector<float*> t_val(E, nullptr);
  std::vector<u64*> d_sbase(E, nullptr);
  struct TGroup {
    u64 first, count, gbase, items, maxn;
  };
  std::vector<std::vector<TGroup>> tgroups(E);
  std::vector<std::vector<int>> h_sbeg(E), h_send(E), h_snnz(E);
  char* t_scr = nullptr;      // sort scratch: four arrays of t_cap entries
  bool t_scr_own = false;     // allocated (true) or the file's gene-id region (false)
  u64 t_cap = 0;
  void* t_cub = nullptr;
  size_t t_cub_bytes = 0;
  int* dtp[2] = {nullptr, nullptr};  // the dummy batches' transposes (dry steps)
  int* dtc[2] = {nullptr, nullptr};
  // 05a: everything the steps need that does not depend on the data is built on the
  // setup thread while the file streams in (prep below): the plan's row offsets on
  // the device, the cuSPARSE descriptors, the workspace, and one dry step per batch
  // shape, so the libraries load and choose their kernels before the clock gets to
  // the first real step. Views into the fused blocks (row stride H2 = 64).
  float *W4 = nullptr, *gW4 = nullptr, *A1 = nullptr, *P = nullptr, *dH1 = nullptr, *H3 = nullptr;
  cusparseDnMatDescr_t mW14 = nullptr, mG14 = nullptr, mAP[2] = {nullptr, nullptr}, mDH[2] = {nullptr, nullptr};
  cusparseDnVecDescr_t vOnes[2] = {nullptr, nullptr}, vgb4 = nullptr, vq = nullptr;
  std::vector<cusparseSpMatDescr_t> X(E * steps), XT(E * steps), XTb(E * steps, nullptr);
  const float one = 1.f, zero = 0.f;
  const cusparseOperation_t NT = CUSPARSE_OPERATION_NON_TRANSPOSE;
  const cusparseSpMMAlg_t alg = CUSPARSE_SPMM_ALG_DEFAULT;
  // The backward product's algorithm: P5_XT_ALG on the CSC path, iteration-02's
  // default on the csr2csc path.
  const cusparseSpMMAlg_t alg_bwd = !use_csc     ? alg
                                    : xt_alg == 1 ? CUSPARSE_SPMM_CSR_ALG1
                                    : xt_alg == 2 ? CUSPARSE_SPMM_CSR_ALG2
                                                  : CUSPARSE_SPMM_ALG_DEFAULT;
  cudaEvent_t ev[7] = {};
  double ph[6] = {0, 0, 0, 0, 0, 0};
  u64 sampled = 0;
  double t_prep = 0;
  int warm_steps = 0;
  int l4f_blocks = 0;  // 09c: k_l4f's grid (set by the setup thread)

  // One training step on the batch (Xs, XTs) of B rows (shape f: 0 = full, 1 = the
  // last batch). adam = false is prep's dry step: the same calls, the gradients
  // into the gradient arena (every step rewrites all of it), no parameter update.
  auto run_step = [&](cusparseSpMatDescr_t Xs, cusparseSpMatDescr_t XTs, int B, int f, int nz, const int* rel,
                      const float* bv, const u32* bc, bool timed, bool adam, float c1, float c2) {
    const float sc = 2.0f / float(double(B) * double(D));
    const float msc = -sc, sB = sc * float(B);
    const u64 nBH = u64(B) * H, nBK = u64(B) * K;

    if (timed) CK(cudaEventRecord(ev[0], d.st));
    // forward: [A1 | P] = Xb [W1 | W4T], one sparse product
    CKS(cusparseSpMM(d.sp, NT, NT, &one, Xs, mW14, &zero, mAP[f], CUDA_R_32F, alg, d.work));
    if (timed) CK(cudaEventRecord(ev[1], d.st));
    // layers 2 and 3, back to dH1, and the small gradients
    // (H1, Z, dA3, dZ, dH1, H3: columns of U, stride kU; W2, W3: stride kR)
    k_bias_relu<<<blocks_for(nBH), kThreads, 0, d.st>>>(A1, H2, d.w + L.b1, d.H1, kU, u64(B), H);
    if (foldb2) {
      // 08b: Z = [H1 | 1] [W2; b2]: U's ones column follows H1, and b2's row
      // follows W2's rows (row stride kR), so the bias comes with the product
      gemm(d.cb, false, false, B, K, H + 1, 1.f, d.H1, kU, d.w + L.W2, kR, 0.f, d.Z, kU);
    } else {
      gemm(d.cb, false, false, B, K, H, 1.f, d.H1, kU, d.w + L.W2, kR, 0.f, d.Z, kU);
      k_bias_relu<<<blocks_for(nBK), kThreads, 0, d.st>>>(d.Z, kU, d.w + L.b2, nullptr, 0, u64(B), K);
    }
    gemm(d.cb, false, false, B, H, K, 1.f, d.Z, kU, d.w + L.W3, kR, 0.f, d.A3, H);
    k_bias_relu<<<blocks_for(nBH), kThreads, 0, d.st>>>(d.A3, H, d.w + L.b3, H3, kU, u64(B), H);
    gemm(d.cb, false, false, B, H, H, 1.f, H3, kU, d.G, H, 0.f, d.HG, H);
    k_dA3<<<blocks_for(nBH), kThreads, 0, d.st>>>(d.dA3, kU, d.A3, d.HG, d.u, P, H2, sc, u64(B));
    gemm(d.cb, false, true, B, K, H, 1.f, d.dA3, kU, d.w + L.W3, kR, 0.f, d.dZ, kU);
    gemm(d.cb, false, true, B, H, K, 1.f, d.dZ, kU, d.w + L.W2, kR, 0.f, d.T, H);
    k_mask<<<blocks_for(nBH), kThreads, 0, d.st>>>(dH1, kU, d.T, A1, H2, u64(B));
    if (fuse) {
      // R = [H3 | Z | H1 | 1]^T [dA3 | dZ | dH1 | H3], straight into the gradient
      // arena: gW3, gW2, gb3, gb2, gb1 land on their parameters' places, M and c
      // where the layer-4 calls below read them
      gemm(d.cb, true, false, kRr, kR, B, 1.f, d.U + cH3, kU, d.U, kU, 0.f, d.g + L.R, kR);
    } else {
      // iteration-05's seven calls, into the same places
      gemm(d.cb, true, false, K, H, B, 1.f, d.Z, kU, d.dA3, kU, 0.f, d.g + L.W3, kR);
      gemm(d.cb, true, false, H, K, B, 1.f, d.H1, kU, d.dZ, kU, 0.f, d.g + L.W2, kR);
      gemm(d.cb, true, false, H, H, B, 1.f, H3, kU, H3, kU, 0.f, d.M, kR);
      colsum(d.cb, B, H, dH1, kU, d.ones, d.g + L.b1);
      colsum(d.cb, B, K, d.dZ, kU, d.ones, d.g + L.b2);
      colsum(d.cb, B, H, d.dA3, kU, d.ones, d.g + L.b3);
      colsum(d.cb, B, H, H3, kU, d.ones, d.c);
    }
    CK(cudaGetLastError());
    if (timed) CK(cudaEventRecord(ev[2], d.st));
    // Xb^T for the two products below. P5_XT=csc: nothing to do, XTs reads the
    // batch's own arrays as CSC. P5_XT=csr2csc: transpose the batch (iteration-02).
    if (!use_csc)
      CKS(cusparseCsr2cscEx2(d.sp, B, Di, nz, bv, rel, reinterpret_cast<const int*>(bc), d.xt_val, d.xt_ptr,
                             d.xt_ind, CUDA_R_32F, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
                             CUSPARSE_CSR2CSC_ALG1, d.work));
    if (timed) CK(cudaEventRecord(ev[3], d.st));
    // gradients of W1, W4T and b4: [gW1 | Q] = Xb^T [dH1 | H3], one sparse product,
    // then gW4T = s (W4T M + b4 c^T) - s Q in place over Q
    CKS(cusparseSpMM(d.sp, NT, NT, &one, XTs, mDH[f], &zero, mG14, CUDA_R_32F, alg_bwd, d.work));
    if (l4f) {
      // 09c: only q = Xb^T 1 here; k_l4f below makes layer 4's gradients
      CKS(cusparseSpMV(d.sp, NT, &one, XTs, vOnes[f], &zero, vq, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d.work));
    } else {
      gemm(d.cb, false, false, Di, H, H, sc, W4, H2, d.M, kR, msc, gW4, H2);
      CKB(cublasSger(d.cb, H, Di, &sc, d.c, 1, d.w + L.b4, 1, gW4, H2));
      CKB(cublasSgemv(d.cb, CUBLAS_OP_T, H, Di, &sc, W4, H2, d.c, 1, &zero, d.g + L.b4, 1));
      CKB(cublasSaxpy(d.cb, Di, &sB, d.w + L.b4, 1, d.g + L.b4, 1));
      CKS(cusparseSpMV(d.sp, NT, &msc, XTs, vOnes[f], &one, vgb4, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
                       d.work));
    }
    if (timed) CK(cudaEventRecord(ev[4], d.st));
    if (l4f) {
      // 09c: layer 4's gradients, Adam and the next G, u partials in one pass over
      // the gene rows; Adam on W1 and the small block; then G and u from the
      // partials. The dry step runs them on nothing, then gram() makes G and u of
      // the unchanged weights, as before.
      k_l4f<<<unsigned(l4f_blocks), kL4fThreads, 0, d.st>>>(
          d.w + L.W14, d.m + L.W14, d.v + L.W14, d.g + L.W14, d.w + L.b4, d.m + L.b4, d.v + L.b4, d.q, d.M, d.c,
          sc, sB, adam ? D : u64(0), c1, c2, d.gu_part);
      CK(cudaGetLastError());
      const u64 nrest = adam ? D * H + (L.b4 - L.R) : u64(0);
      k_adam_w1r<<<adam ? blocks_for(nrest) : 1u, kThreads, 0, d.st>>>(d.w, d.m, d.v, d.g, L.W14,
                                                                      adam ? D * H : u64(0), L.R, nrest, c1, c2);
      CK(cudaGetLastError());
      if (timed) CK(cudaEventRecord(ev[5], d.st));
      k_gu_sum<<<unsigned(kGu / 32), kGuThreads, 0, d.st>>>(d.gu_part, l4f_blocks, d.G, d.u);
      CK(cudaGetLastError());
      if (!adam) gram(d, L, Di);
    } else {
      // Adam on every parameter (the dry step launches it with n = 0: no update)
      k_adam<<<adam ? blocks_for(L.total) : 1u, kThreads, 0, d.st>>>(d.w, d.m, d.v, d.g, adam ? L.total : u64(0),
                                                                    c1, c2);
      CK(cudaGetLastError());
      if (timed) CK(cudaEventRecord(ev[5], d.st));
      // G and u of the new weights, for the next step (unchanged weights: same G, u)
      gram(d, L, Di);
    }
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
  };

  // Runs on the setup thread once the plan is ready, while the file still streams in.
  // The dummy batch's arrays stay until P5_FREE or process exit (cudaFree would
  // wait for the whole device, the upload included).
  int *doff = nullptr, *didx = nullptr;
  float* dval = nullptr;
  // 08b: the per-step descriptors of Xb^T for iteration-06's CSC path (or the
  // P5_XT=csr2csc buffers). With the transposes built, training never reads them:
  // they are made only with P5_CSCDESC=1, or by the setup thread's fallback
  // (xt.why = 5). xt_desc counts them.
  int xt_desc = 0;
  auto make_xt = [&](u64 e, u64 s) {
    const u64 B = std::min(BM, N - s * BM), base = plan[e].base[s];
    const i64 nz = plan[e].nnz[s];
    if (use_csc)
      CKS(cusparseCreateCsc(&XT[e * steps + s], i64(D), i64(B), nz, d.rel[e] + s * (BM + 1), d.bcol[e] + base,
                            d.bval[e] + base, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                            CUDA_R_32F));
    else
      CKS(cusparseCreateCsr(&XT[e * steps + s], i64(D), i64(B), nz, d.xt_ptr, d.xt_ind, d.xt_val,
                            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    ++xt_desc;
  };
  // One cuSPARSE workspace, sized from each epoch's largest step and its last
  // step (and, in prep, the dummy batches). 08b: these helpers moved out of prep,
  // so that the fallback can size the CSC path too.
  auto need_for = [&](cusparseSpMatDescr_t Xs, cusparseSpMatDescr_t XTs, int B, int f, int nz, const int* rel,
                      const float* bv, const u32* bc) {
    const float msc = -1.f;
    size_t need = 0, sz = 0;
    CKS(cusparseSpMM_bufferSize(d.sp, NT, NT, &one, Xs, mW14, &zero, mAP[f], CUDA_R_32F, alg, &sz));
    need = std::max(need, sz);
    if (!use_csc) {
      CKS(cusparseCsr2cscEx2_bufferSize(d.sp, B, Di, nz, bv, rel, reinterpret_cast<const int*>(bc), d.xt_val,
                                        d.xt_ptr, d.xt_ind, CUDA_R_32F, CUSPARSE_ACTION_NUMERIC,
                                        CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &sz));
      need = std::max(need, sz);
    }
    CKS(cusparseSpMM_bufferSize(d.sp, NT, NT, &one, XTs, mDH[f], &zero, mG14, CUDA_R_32F, alg_bwd, &sz));
    need = std::max(need, sz);
    CKS(cusparseSpMV_bufferSize(d.sp, NT, &msc, XTs, vOnes[f], &one, vgb4, CUDA_R_32F,
                                CUSPARSE_SPMV_ALG_DEFAULT, &sz));
    need = std::max(need, sz);
    if (l4f) {  // 09c: q = Xb^T 1
      CKS(cusparseSpMV_bufferSize(d.sp, NT, &one, XTs, vOnes[f], &zero, vq, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
                                  &sz));
      need = std::max(need, sz);
    }
    return need;
  };
  auto work_for = [&](u64 e, u64 s) {
    const int B = int(std::min(BM, N - s * BM)), f = (u64(B) == BM) ? 0 : 1;
    const u64 base = plan[e].base[s];
    size_t w = 0;
    if (XT[e * steps + s])  // 08b: not made with the transposes built (P5_CSCDESC=0)
      w = need_for(X[e * steps + s], XT[e * steps + s], B, f, plan[e].nnz[s], d.rel[e] + s * (BM + 1),
                   d.bval[e] + base, d.bcol[e] + base);
    if (xt_built)  // 06c: the CSR of Xb^T
      w = std::max(w, need_for(X[e * steps + s], XTb[e * steps + s], B, f, plan[e].nnz[s],
                               d.rel[e] + s * (BM + 1), d.bval[e] + base, d.bcol[e] + base));
    return w;
  };
  auto work_steps = [&] {
    size_t need = 0;
    for (u64 e = 0; e < E; ++e) {
      u64 smax = 0;
      for (u64 s = 0; s < steps; ++s)
        if (plan[e].nnz[s] > plan[e].nnz[smax]) smax = s;
      need = std::max(need, std::max(work_for(e, smax), work_for(e, steps - 1)));
    }
    return need;
  };
  auto prep = [&] {
    // The plan on the device; buffers for the transposed batch (P5_XT=csr2csc only).
    int max_nnz = int(BM);
    for (const EpochPlan& Pl : plan)
      for (int z : Pl.nnz) max_nnz = std::max(max_nnz, z);
    d.gpos.assign(E, nullptr);
    d.rel.assign(E, nullptr);
    for (u64 e = 0; e < E; ++e) {
      if (!load_mode) {  // k_reorder's row starts (the load-time copies used hdst)
        CK(cudaMalloc(&d.gpos[e], (N + 1) * sizeof(u64)));
        CK(cudaMemcpyAsync(d.gpos[e], plan[e].gpos.data(), (N + 1) * sizeof(u64), cudaMemcpyHostToDevice, d.st));
      }
      CK(cudaMalloc(&d.rel[e], steps * (BM + 1) * sizeof(int)));
      CK(cudaMemcpyAsync(d.rel[e], plan[e].rel.data(), steps * (BM + 1) * sizeof(int), cudaMemcpyHostToDevice,
                         d.st));
    }
    if (!use_csc) {
      CK(cudaMalloc(&d.xt_ptr, (D + 1) * sizeof(int)));
      CK(cudaMalloc(&d.xt_ind, size_t(max_nnz) * sizeof(int)));
      CK(cudaMalloc(&d.xt_val, size_t(max_nnz) * sizeof(float)));
    }
    W4 = d.w + L.W14 + H;   // W4T, D x 32
    gW4 = d.g + L.W14 + H;  // its gradient (holds Q after the backward SpMM)
    A1 = d.AP;              // B x 32
    P = d.AP + H;           // B x 32
    dH1 = d.DH;             // B x 32 (stride kU)
    H3 = d.DH + H;          // B x 32 (stride kU)

    // cuSPARSE descriptors: dense ones once, sparse ones per step (as in Project 4).
    auto dn = [](u64 rows, u64 cols, u64 ld, float* ptr) {
      cusparseDnMatDescr_t mat;
      CKS(cusparseCreateDnMat(&mat, i64(rows), i64(cols), i64(ld), ptr, CUDA_R_32F, CUSPARSE_ORDER_ROW));
      return mat;
    };
    mW14 = dn(D, H2, H2, d.w + L.W14);
    mG14 = dn(D, H2, H2, d.g + L.W14);
    for (int f = 0; f < 2; ++f) {
      const u64 rows = f == 0 ? BM : u64(Bl);
      mAP[f] = dn(rows, H2, H2, d.AP);
      mDH[f] = dn(rows, H2, kU, d.DH);
      CKS(cusparseCreateDnVec(&vOnes[f], i64(rows), d.ones, CUDA_R_32F));
    }
    CKS(cusparseCreateDnVec(&vgb4, i64(D), d.g + L.b4, CUDA_R_32F));
    CKS(cusparseCreateDnVec(&vq, i64(D), d.q, CUDA_R_32F));  // 09c
    // X: the batch as CSR (B x D). XT: Xb^T (D x B). With P5_XT=csc, XT is the same
    // three arrays read as CSC: the batch's row offsets are Xb^T's column offsets
    // and its gene ids are Xb^T's row ids (L4 slide 61). With P5_XT=csr2csc, XT is a
    // CSR over the buffers that csr2csc fills each step (iteration-02). The arrays
    // need not hold data yet: a descriptor only records where they are.
    for (u64 e = 0; e < E; ++e)
      for (u64 s = 0; s < steps; ++s) {
        const u64 B = std::min(BM, N - s * BM), base = plan[e].base[s];
        const i64 nz = plan[e].nnz[s];
        CKS(cusparseCreateCsr(&X[e * steps + s], i64(B), i64(D), nz, d.rel[e] + s * (BM + 1), d.bcol[e] + base,
                              d.bval[e] + base, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                              CUDA_R_32F));
        if (!xt_built || csc_all) make_xt(e, s);  // 08b: only where training may read them
        // 06c: the batch's CSR of Xb^T, built during the load
        if (xt_built)
          CKS(cusparseCreateCsr(&XTb[e * steps + s], i64(D), i64(B), nz, t_ptr[e] + s * (D + 1), t_col[e] + base,
                                t_val[e] + base, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                CUDA_R_32F));
      }

    // The dummy batches for the dry steps: one entry per row (gene r mod D, value 0),
    // so every product runs at its real shape and writes only zeros or gradients.
    std::vector<int> hoff(BM + 1), hidx(BM);
    for (u64 r = 0; r <= BM; ++r) hoff[r] = int(r);
    for (u64 r = 0; r < BM; ++r) hidx[r] = int(r % D);
    cusparseSpMatDescr_t Xd[2] = {nullptr, nullptr}, XTd[2] = {nullptr, nullptr};
    int Bd[2] = {0, 0};
    if (warm) {
      CK(cudaMalloc(&doff, (BM + 1) * sizeof(int)));
      CK(cudaMalloc(&didx, BM * sizeof(int)));
      CK(cudaMalloc(&dval, BM * sizeof(float)));
      CK(cudaMemcpyAsync(doff, hoff.data(), (BM + 1) * sizeof(int), cudaMemcpyHostToDevice, d.st));
      CK(cudaMemcpyAsync(didx, hidx.data(), BM * sizeof(int), cudaMemcpyHostToDevice, d.st));
      CK(cudaMemsetAsync(dval, 0, BM * sizeof(float), d.st));
      for (int f = 0; f < 2; ++f) {
        if (f == 0 && N < BM) continue;         // there is no full batch
        if (f == 1 && u64(Bl) == BM) continue;  // there is no short last batch
        const int B = f == 0 ? int(BM) : Bl;
        Bd[f] = B;
        CKS(cusparseCreateCsr(&Xd[f], B, i64(D), B, doff, didx, dval, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                              CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        if (xt_built) {
          // 06c: the dummy batch's CSR of Xb^T (gene r mod D holds cell r)
          std::vector<int> tp(D + 1, 0), tc(static_cast<size_t>(B));
          for (int r = 0; r < B; ++r) ++tp[u64(r) % D + 1];
          for (u64 g = 0; g < D; ++g) tp[g + 1] += tp[g];
          std::vector<int> at(tp.begin(), tp.end() - 1);
          for (int r = 0; r < B; ++r) tc[size_t(at[u64(r) % D]++)] = r;
          CK(cudaMalloc(&dtp[f], (D + 1) * sizeof(int)));
          CK(cudaMalloc(&dtc[f], size_t(B) * sizeof(int)));
          CK(cudaMemcpy(dtp[f], tp.data(), (D + 1) * sizeof(int), cudaMemcpyHostToDevice));
          CK(cudaMemcpy(dtc[f], tc.data(), size_t(B) * sizeof(int), cudaMemcpyHostToDevice));
          CKS(cusparseCreateCsr(&XTd[f], i64(D), B, B, dtp[f], dtc[f], dval, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        } else if (use_csc)
          CKS(cusparseCreateCsc(&XTd[f], i64(D), B, B, doff, didx, dval, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        else
          CKS(cusparseCreateCsr(&XTd[f], i64(D), B, B, d.xt_ptr, d.xt_ind, d.xt_val, CUSPARSE_INDEX_32I,
                                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
      }
    }

    // One cuSPARSE workspace (need_for, work_for, work_steps: above, 08b).
    size_t need = work_steps();
    for (int f = 0; f < 2; ++f)
      if (Xd[f])
        need = std::max(need, need_for(Xd[f], XTd[f], Bd[f], f, Bd[f], doff, dval,
                                       reinterpret_cast<const u32*>(didx)));
    d.work_cap = need * 2 + (size_t(16) << 20);
    CK(cudaMalloc(&d.work, d.work_cap));

    // The dry steps: the weights, Adam's state and the step count are not touched.
    for (int f = 0; f < 2; ++f) {
      if (!Xd[f]) continue;
      run_step(Xd[f], XTd[f], Bd[f], f, Bd[f], doff, dval, reinterpret_cast<const u32*>(didx), false, false, 1.f,
               1.f);
      CK(cudaStreamSynchronize(d.st));
      CKS(cusparseDestroySpMat(Xd[f]));
      CKS(cusparseDestroySpMat(XTd[f]));
      ++warm_steps;
    }
    CK(cudaStreamSynchronize(d.st));
    t_prep = ms_between(t_start, Clock::now());
  };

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
    } init[4] = {{L.b1, p.b1, H}, {L.b2, p.b2, K}, {L.b3, p.b3, H}, {L.b4, p.b4, D}};
    for (const auto& x : init)
      CK(cudaMemcpyAsync(d.w + x.off, x.src, x.n * sizeof(float), cudaMemcpyHostToDevice, d.st));
    // W2 (H x K) and W3 (K x H) into R's layout, row stride kR
    CK(cudaMemcpy2DAsync(d.w + L.W2, kR * sizeof(float), p.W2, K * sizeof(float), K * sizeof(float), H,
                         cudaMemcpyHostToDevice, d.st));
    CK(cudaMemcpy2DAsync(d.w + L.W3, kR * sizeof(float), p.W3, H * sizeof(float), H * sizeof(float), K,
                         cudaMemcpyHostToDevice, d.st));
    CK(cudaMalloc(&d.AP, BM * H2 * sizeof(float)));
    CK(cudaMalloc(&d.U, BM * kU * sizeof(float)));
    d.dA3 = d.U + cdA3;
    d.dZ = d.U + cdZ;
    d.DH = d.U + cdH1;  // [dH1 | H3]
    d.Z = d.U + cZ;
    d.H1 = d.U + cH1;
    float** bh[3] = {&d.A3, &d.HG, &d.T};
    for (float** a : bh) CK(cudaMalloc(a, BM * H * sizeof(float)));
    CK(cudaMalloc(&d.G, H * H * sizeof(float)));
    CK(cudaMalloc(&d.u, H * sizeof(float)));
    {  // 09c: q, and one wave of k_l4f blocks with their partials of G and u
      int sms = 0;
      CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
      l4f_blocks = std::max(1, sms) * l4f_bps;
      CK(cudaMalloc(&d.q, D * sizeof(float)));
      CK(cudaMalloc(&d.gu_part, size_t(l4f_blocks) * kGu * sizeof(float)));
    }
    d.M = d.g + L.M;
    d.c = d.g + L.c;
    CK(cudaMalloc(&d.ones, BM * sizeof(float)));
    k_fill<<<blocks_for(BM), kThreads, 0, d.st>>>(d.ones, BM, 1.f);
    CK(cudaGetLastError());
    // U's ones column, written once (nothing else writes that column)
    CK(cudaMemcpy2DAsync(d.U + cOne, kU * sizeof(float), d.ones, sizeof(float), sizeof(float), BM,
                         cudaMemcpyDeviceToDevice, d.st));
    gram(d, L, Di);  // G and u of the initial weights
    CK(cudaStreamSynchronize(d.st));
    t_setup = ms_between(t_start, Clock::now());
    setup_ready.store(true, std::memory_order_release);
    // 05a: then the rest of the set-up, as soon as the plan is ready.
    while (!plan_ready.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    // 06c: room for every batch's transpose, both epochs? Then allocate them and
    // plan the sorts (groups of batches that fit the scratch).
    if (!want_built)
      xt_why = 1;
    else if (!load_mode)
      xt_why = 2;
    else if (steps > 65535)
      xt_why = 3;
    else {
      u64 maxb = 1;
      for (const EpochPlan& Pl : plan)
        for (int z : Pl.nnz) maxb = std::max(maxb, u64(z));
      // scratch: the file's gene-id region (dead once every id is placed), if a
      // group of at least one batch fits in a quarter of it; else its own buffer
      char* r0 = d.file + c.off_indices;
      char* r1 = d.file + c.off_indices + 4 * c.nnz;
      char* a0 = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(r0) + 255) / 256 * 256);
      const u64 per = a0 < r1 ? u64(r1 - a0) / 4 / 256 * 256 : 0;  // bytes per array
      t_cap = per / 4;
      t_scr = a0;
      u64 extra = 0;
      if (t_cap < maxb) {
        t_cap = (maxb + 63) / 64 * 64;
        extra = 4 * (t_cap * 4 + 256);
        t_scr_own = true;
      }
      size_t fr = 0, tot = 0;
      CK(cudaMemGetInfo(&fr, &tot));
      const u64 tbytes = E * (c.nnz * 8 + steps * (D + 1) * 4 + steps * 32) + extra;
      if (u64(fr) < tbytes + (u64(3) << 29)) {
        xt_why = 4;
      } else {
        if (t_scr_own) CK(cudaMalloc(&t_scr, size_t(extra)));
        for (u64 e = 0; e < E; ++e) {
          CK(cudaMalloc(&t_ptr[e], steps * (D + 1) * sizeof(int)));
          CK(cudaMalloc(&t_col[e], c.nnz * sizeof(int)));
          CK(cudaMalloc(&t_val[e], c.nnz * sizeof(float)));
          CK(cudaMalloc(&d_snnz[e], steps * sizeof(int)));
          CK(cudaMalloc(&d_sbeg[e], steps * sizeof(int)));
          CK(cudaMalloc(&d_send[e], steps * sizeof(int)));
          CK(cudaMalloc(&d_sbase[e], steps * sizeof(u64)));
          const EpochPlan& Pl = plan[e];
          h_sbeg[e].assign(steps, 0);
          h_send[e].assign(steps, 0);
          h_snnz[e].assign(Pl.nnz.begin(), Pl.nnz.end());
          for (u64 s = 0; s < steps;) {
            TGroup gr{s, 0, Pl.base[s], 0, 0};
            while (s < steps && Pl.base[s] + u64(Pl.nnz[s]) - gr.gbase <= t_cap) {
              h_sbeg[e][s] = int(Pl.base[s] - gr.gbase);
              h_send[e][s] = h_sbeg[e][s] + Pl.nnz[s];
              gr.items = Pl.base[s] + u64(Pl.nnz[s]) - gr.gbase;
              gr.maxn = std::max(gr.maxn, u64(Pl.nnz[s]));
              ++gr.count;
              ++s;
            }
            tgroups[e].push_back(gr);
          }
          CK(cudaMemcpy(d_snnz[e], h_snnz[e].data(), steps * sizeof(int), cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d_sbeg[e], h_sbeg[e].data(), steps * sizeof(int), cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d_send[e], h_send[e].data(), steps * sizeof(int), cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d_sbase[e], Pl.base.data(), steps * sizeof(u64), cudaMemcpyHostToDevice));
        }
        xt_built = true;
        xt_why = 0;
      }
    }
    prep();
    // 06c: once every gene id is in both epochs' copies, sort each batch's entries
    // by gene and write its transpose (on d.st, ahead of the training steps).
    if (xt_built) {
      while (!idx_ready.load(std::memory_order_acquire) && !loop_done.load(std::memory_order_acquire))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      if (!idx_ready.load(std::memory_order_acquire)) {
        xt_built = false;  // the load ended first (tiny corpus): iteration-06's CSC path
        xt_why = 5;
        if (xt_desc == 0) {  // 08b: its descriptors, and room for it in the workspace
          for (u64 e = 0; e < E; ++e)
            for (u64 s = 0; s < steps; ++s) make_xt(e, s);
          const size_t cap = work_steps() * 2 + (size_t(16) << 20);
          if (cap > d.work_cap) {
            CK(cudaFree(d.work));
            d.work_cap = cap;
            CK(cudaMalloc(&d.work, d.work_cap));
          }
        }
      } else {
        t_idx = ms_between(t_start, Clock::now());
        int kbits = 1;
        while ((u64(1) << kbits) < D) ++kbits;
        const u64 per = (t_cap * 4 + 255) / 256 * 256;  // bytes per scratch array
        u32* k0 = reinterpret_cast<u32*>(t_scr);
        u32* k1 = reinterpret_cast<u32*>(t_scr + per);
        int* v0 = reinterpret_cast<int*>(t_scr + 2 * per);
        int* v1 = reinterpret_cast<int*>(t_scr + 3 * per);
        for (u64 e = 0; e < E; ++e)  // cub's temporary storage: the largest any group needs
          for (const TGroup& gr : tgroups[e]) {
            cub::DoubleBuffer<u32> kb(k0, k1);
            cub::DoubleBuffer<int> vb(v0, v1);
            size_t bytes = 0;
            CK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr, bytes, kb, vb, int(gr.items), int(gr.count),
                                                        d_sbeg[e] + gr.first, d_send[e] + gr.first, 0, kbits,
                                                        d.st));
            t_cub_bytes = std::max(t_cub_bytes, bytes);
          }
        CK(cudaMalloc(&t_cub, t_cub_bytes + 256));
        CK(cudaStreamWaitEvent(d.st, ev_idx, 0));
        CK(cudaEventRecord(ev_ts0, d.st));
        for (u64 e = 0; e < E; ++e)
          for (const TGroup& gr : tgroups[e]) {
            CK(cudaMemcpyAsync(k0, d.bcol[e] + gr.gbase, gr.items * sizeof(u32), cudaMemcpyDeviceToDevice, d.st));
            k_iota<<<blocks_for(gr.items), kThreads, 0, d.st>>>(v0, gr.items);
            cub::DoubleBuffer<u32> kb(k0, k1);
            cub::DoubleBuffer<int> vb(v0, v1);
            size_t bytes = t_cub_bytes;
            CK(cub::DeviceSegmentedRadixSort::SortPairs(t_cub, bytes, kb, vb, int(gr.items), int(gr.count),
                                                        d_sbeg[e] + gr.first, d_send[e] + gr.first, 0, kbits,
                                                        d.st));
            for (u64 s = gr.first; s < gr.first + gr.count; ++s)  // empty batches: k_tbuild writes nothing
              if (plan[e].nnz[s] == 0)
                CK(cudaMemsetAsync(t_ptr[e] + s * (D + 1), 0, (D + 1) * sizeof(int), d.st));
            const unsigned gx = unsigned(std::min<u64>(64, std::max<u64>(1, (gr.maxn + kThreads - 1) / kThreads)));
            k_tbuild<<<dim3(gx, unsigned(gr.count)), kThreads, 0, d.st>>>(
                kb.Current(), vb.Current(), d_sbeg[e] + gr.first, d_snnz[e] + gr.first,
                d.rel[e] + gr.first * (BM + 1), int(gr.first), int(steps), Bl, int(BM), Di,
                t_ptr[e] + gr.first * (D + 1), t_col[e] + gr.gbase, t_val[e] + gr.gbase);
            CK(cudaGetLastError());
          }
        CK(cudaEventRecord(ev_ts1, d.st));
        t_issued = ms_between(t_start, Clock::now());
      }
    }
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
  // 07: the stream for log1p and the scatters: kp (each chunk's kernels wait for
  // its copy's event; P5_UPWAIT=copy) or the upload stream itself (iteration-06).
  cudaStream_t ks = upwait_copy ? d.kp : d.cp;
  auto scatter_ready = [&] {
    if (!staged) {
      if (!plan_ready.load(std::memory_order_acquire) || !setup_ready.load(std::memory_order_acquire)) return;
      for (u64 e = 0; e < E; ++e)
        CK(cudaMemcpyAsync(d.dst[e], hdst[e].data(), N * sizeof(u64), cudaMemcpyHostToDevice, ks));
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
      k_scatter<u32><<<blocks_for((nc - cells_col) * 32), kThreads, 0, ks>>>(d.indptr, d.idx, o, cells_col, nc);
      cells_col = nc;
      ++scatters;
      if (cells_col == N && !idx_ready.load(std::memory_order_relaxed)) {
        // 06c: every gene id is in both epochs' copies: the sorts may start
        CK(cudaEventRecord(ev_idx, ks));
        idx_ready.store(true, std::memory_order_release);
      }
    }
    if (nv > cells_val) {
      ScatterDst<float> o{};
      o.E = int(E);
      for (u64 e = 0; e < E; ++e) {
        o.dst[e] = d.dst[e];
        o.out[e] = d.bval[e];
      }
      k_scatter<float><<<blocks_for((nv - cells_val) * 32), kThreads, 0, ks>>>(d.indptr, d.val, o, cells_val, nv);
      cells_val = nv;
      ++scatters;
    }
    CK(cudaGetLastError());
  };
  // 06b: the uploader's waits sleep (P5_SPIN=0) instead of spinning.
  cudaEvent_t ev_up = nullptr;
  CK(cudaEventCreateWithFlags(&ev_up, (spin ? 0u : cudaEventBlockingSync) | cudaEventDisableTiming));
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
    if (upwait_copy) {  // 07: the kernels wait for this copy on their own stream
      CK(cudaEventRecord(ev_up, d.cp));
      CK(cudaStreamWaitEvent(d.kp, ev_up, 0));
    }
    const u64 lo = std::max(ch.off, c.off_data), hi = ch.off + ch.len;
    if (hi > lo) {
      const u64 nf = (hi - lo) / 4;
      k_log1p<<<blocks_for(nf), kThreads, 0, ks>>>(reinterpret_cast<float*>(d.file + lo), nf);
    }
    if (!upwait_copy) CK(cudaEventRecord(ev_up, d.cp));  // iteration-06: copy and log1p
    CK(cudaEventSynchronize(ev_up));                     // the host buffer is free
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
  loop_done.store(true, std::memory_order_release);  // 06c: the setup thread stops waiting
  ld.join();
  // 05a: the pinned buffers stay registered and allocated until P5_FREE or process
  // exit (peak RSS is unchanged: it was reached while they were in use).
  setup.join();  // includes prep(): descriptors, workspace, dry steps
  planner.join();
  // P5_REORDER=load: the cells of the last chunks; then every copy is complete.
  double tail_ms = 0;
  if (load_mode) {
    const Clock::time_point a = Clock::now();
    scatter_ready();
    CK(cudaStreamSynchronize(d.cp));
    CK(cudaStreamSynchronize(ks));
    if (cells_col != N || cells_val != N) hpcbench::fatal("load-time reorder: not every cell was copied");
    tail_ms = ms_between(a, Clock::now());
    std::vector<std::vector<u64>>().swap(hdst);
  }
  std::vector<u64>().swap(rp);
  CK(cudaStreamSynchronize(ks));  // every log1p done (P5_REORDER=epoch has no tail)
  // 06c: every value is in place: the transposes take theirs (after the sorts, on
  // d.st). 07 (P5_TGATHER=late): only epoch 1's here; the later epochs' on the idle
  // upload stream, while epoch 1 trains; each later epoch waits for them.
  cudaEvent_t ev_gl0 = nullptr, ev_gl1 = nullptr;
  CK(cudaEventCreate(&ev_gl0));
  CK(cudaEventCreate(&ev_gl1));
  const bool late = xt_built && tg_late && E > 1;
  // 08c: epoch e's gather on stream sg: k_tgather4 over the epoch's c.nnz entries,
  // or iteration-07's k_tgather (P5_TGVEC=0)
  auto tgather = [&](u64 e, cudaStream_t sg) {
    if (tg_vec)
      k_tgather4<<<unsigned(std::max<u64>(1, (c.nnz + 4 * kThreads - 1) / (4 * kThreads))), kThreads, 0, sg>>>(
          t_val[e], d.bval[e], d_sbase[e], int(steps), c.nnz);
    else
      k_tgather<<<dim3(tg_blocks, unsigned(steps)), kThreads, 0, sg>>>(t_val[e], d.bval[e], d_sbase[e], d_snnz[e]);
    CK(cudaGetLastError());
  };
  if (xt_built) {
    CK(cudaEventRecord(ev_g0, d.st));
    for (u64 e = 0; e < (late ? 1 : E); ++e) tgather(e, d.st);
    CK(cudaEventRecord(ev_g1, d.st));
    if (late) {
      CK(cudaStreamWaitEvent(d.cp, ev_ts1, 0));  // after the sorts
      CK(cudaEventRecord(ev_gl0, d.cp));
      for (u64 e = 1; e < E; ++e) tgather(e, d.cp);
      CK(cudaEventRecord(ev_gl1, d.cp));
    }
  }
  CK(cudaStreamSynchronize(d.st));
  const double t_ready = ms_between(t_start, Clock::now());
  size_t gpu_free = 0, gpu_total = 0;
  CK(cudaMemGetInfo(&gpu_free, &gpu_total));

  // 5-6. Train both epochs; the Adam state and the step count carry across.
  std::vector<cudaEvent_t> ev_ep(E + 1), ev_ro(2 * E);
  for (auto& x : ev_ep) CK(cudaEventCreate(&x));
  for (auto& x : ev_ro) CK(cudaEventCreate(&x));
  for (auto& x : ev) CK(cudaEventCreate(&x));
  u64 step_no = 0;
  double bt1 = 1.0, bt2 = 1.0;
  const Clock::time_point t_train0 = Clock::now();
  CK(cudaEventRecord(ev_ep[0], d.st));
  for (u64 e = 0; e < E; ++e) {
    // P5_REORDER=epoch: the corpus in this epoch's batch order, one warp per row.
    // P5_REORDER=load: copy e was built during the load; nothing runs here.
    if (late && e == 1) CK(cudaStreamWaitEvent(d.st, ev_gl1, 0));  // 07: epoch 2's transposes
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
      bt1 *= 0.9;
      bt2 *= 0.999;
      const float c1 = float(1.0 - bt1), c2 = float(1.0 - bt2);  // bias corrections, as the baseline
      const bool timed = g_prof && (step_no % sample == 0);
      cusparseSpMatDescr_t XTs = xt_built ? XTb[e * steps + s] : XT[e * steps + s];  // 06c
      run_step(X[e * steps + s], XTs, B, f, nz, d.rel[e] + s * (BM + 1), d.bval[e] + base,
               d.bcol[e] + base, timed, true, c1, c2);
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
  } outs[4] = {{out.b1, L.b1, H}, {out.b2, L.b2, K}, {out.b3, L.b3, H}, {out.b4, L.b4, D}};
  for (const auto& o : outs) CK(cudaMemcpy(o.dst, d.w + o.off, o.n * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy2D(out.W2, K * sizeof(float), d.w + L.W2, kR * sizeof(float), K * sizeof(float), H,
                  cudaMemcpyDeviceToHost));
  CK(cudaMemcpy2D(out.W3, H * sizeof(float), d.w + L.W3, kR * sizeof(float), H * sizeof(float), K,
                  cudaMemcpyDeviceToHost));
  const double copy_ms = ms_between(t_copy0, Clock::now());

  if (g_prof) {
    emit("train.xt_csc", use_csc ? 1.0 : 0.0);
    emit("train.xt_alg", double(xt_alg));
    emit("train.fuse", fuse ? 1.0 : 0.0);
    emit("train.xt_built", xt_built ? 1.0 : 0.0);
    emit("xt.why", double(xt_why));
    emit("xt.idx_ms", t_idx);
    emit("xt.issued_ms", t_issued);
    if (xt_built) {
      float ts = 0.f, tg = 0.f;
      CK(cudaEventElapsedTime(&ts, ev_ts0, ev_ts1));
      CK(cudaEventElapsedTime(&tg, ev_g0, ev_g1));
      emit("xt.sort_ms", ts);
      emit("xt.gather_ms", tg);
      if (late) {
        float tl = 0.f;
        CK(cudaEventElapsedTime(&tl, ev_gl0, ev_gl1));
        emit("xt.gather_late_ms", tl);
      }
    }
    emit("train.tgather_late", late ? 1.0 : 0.0);
    emit("xt.tgvec", tg_vec ? 1.0 : 0.0);
    emit("train.l4f", l4f ? 1.0 : 0.0);
    emit("train.l4f_blocks", double(l4f_blocks));
    emit("train.foldb2", foldb2 ? 1.0 : 0.0);
    emit("xt.csc_desc", double(xt_desc));
    emit("load.spin", spin ? 1.0 : 0.0);
    emit("load.upwait", upwait_copy ? 1.0 : 0.0);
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
    emit("solve.prep_ms", t_prep);
    emit("train.warm", double(warm_steps));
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
  for (auto& x : XT)
    if (x) cusparseDestroySpMat(x);  // 08b: some are never made
  cusparseDestroyDnMat(mW14);
  cusparseDestroyDnMat(mG14);
  for (int f = 0; f < 2; ++f) {
    cusparseDestroyDnMat(mAP[f]);
    cusparseDestroyDnMat(mDH[f]);
    cusparseDestroyDnVec(vOnes[f]);
  }
  cusparseDestroyDnVec(vgb4);
  cusparseDestroyDnVec(vq);
  for (auto& x : ev_ep) cudaEventDestroy(x);
  for (auto& x : ev_ro) cudaEventDestroy(x);
  for (auto& x : ev) cudaEventDestroy(x);
  cudaEventDestroy(ev_up);
  cudaEventDestroy(ev_gl0);
  cudaEventDestroy(ev_gl1);
  if (free_dev) {
    for (size_t i = 0; i < registered.size(); ++i)
      if (registered[i]) CK(cudaHostUnregister(ld.buffer(int(i))));
    ld.free_buffers();
    if (doff) CK(cudaFree(doff));
    if (didx) CK(cudaFree(didx));
    if (dval) CK(cudaFree(dval));
    CK(cudaFree(d.file));
    for (u64 e = 0; e < E; ++e)
      if (e == 0 || load_mode) {
        CK(cudaFree(d.bcol[e]));
        CK(cudaFree(d.bval[e]));
      }
    for (u64* x : d.dst) CK(cudaFree(x));
    for (u64 e = 0; e < E; ++e) {
      if (t_ptr[e]) CK(cudaFree(t_ptr[e]));
      if (t_col[e]) CK(cudaFree(t_col[e]));
      if (t_val[e]) CK(cudaFree(t_val[e]));
      if (d_snnz[e]) CK(cudaFree(d_snnz[e]));
      if (d_sbeg[e]) CK(cudaFree(d_sbeg[e]));
      if (d_send[e]) CK(cudaFree(d_send[e]));
      if (d_sbase[e]) CK(cudaFree(d_sbase[e]));
    }
    if (t_scr_own && t_scr) CK(cudaFree(t_scr));
    if (t_cub) CK(cudaFree(t_cub));
    for (int f = 0; f < 2; ++f) {
      if (dtp[f]) CK(cudaFree(dtp[f]));
      if (dtc[f]) CK(cudaFree(dtc[f]));
    }
    cusparseDestroy(d.sp);
    cublasDestroy(d.cb);
  }
}
