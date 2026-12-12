// src/prepare.cpp -- UNTIMED.  (CIS 677 Project 4, iteration 4: a block index for the decode)
//
//     void hpcbench::prepare(const Input& in, Sink& out);
//
// Iteration 4 = iteration 3 + ONE change: X.p4 also carries a small BLOCK INDEX,
// so solve can decode the gene deltas with many threads per cell instead of one.
//
// The encoding itself is iteration 3's, 2 bytes per non-zero:
//   * GENE: a 1-byte DELTA from the previous gene of the same cell (delta
//     encoding + byte packing; the first delta is
//     col + 1). A delta above 255 is split with ESCAPE entries (delta 255,
//     code 255) that advance the gene and carry no value.
//   * VALUE: a 1-byte CODE into a 256-entry table of floats (dictionary
//     codes). The table holds float(value) exactly.
//
// New in iteration 4: each cell's entries are cut into blocks of 32, and for every
// block the file records where it starts (u32 entry index) and the running total
// of deltas before it (u16 base = gene + 1 of the last entry before the block, 0
// at the start of a cell). Decoding a block then needs only its own <= 32 deltas,
// so one GPU thread per block replaces one thread per ~850-entry cell, which
// is slow on a GPU (a warp waits for its longest row). The index
// costs 6 bytes per 32 entries: ~6.9 MB on top of 73 MB at 16x.
//
// Layout (little-endian):
//     Header                       128 bytes, below
//     float table[256]             value of each code; table[255] = 0 (the escape)
//     u32 row_ptr[n_cells + 1]     entry offsets, escapes included
//     u16 entry[n_entries]         low byte delta (1..255), high byte code
//     (0-2 zero bytes, to a 4-byte boundary)
//     u32 blk_start[n_blocks + 1]  first entry of each block; last = n_entries
//     u16 blk_base[n_blocks]       running total of deltas before each block
//
// If a corpus ever has more than 255 distinct values, a fallback layout is
// written instead (kind 2): u32 row_ptr over non-zeros, u16 column, f32 value,
// and no block index.
//
// Each of the 43,200 rows is encoded on its own; nothing exploits the tiling.
// Before returning, the file is decoded again BLOCK BY BLOCK, exactly as the GPU
// will, and compared with the input entry by entry.
#include "task.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

// ---- file format, mirrored in src/solution.cpp ----
constexpr u64 kMagic = 0x3230305550473450ull;  // "P4GPU002" (iteration 4: with a block index)
constexpr u32 kKindGapCode = 1;
constexpr u32 kKindColVal = 2;
constexpr u32 kEscape = 255;
constexpr u32 kBlock = 32;  // entries per decode block
struct Header {
  u64 magic;
  u64 n_cells, n_genes, nnz;
  u64 n_entries;    // kind 1: non-zeros + escapes; kind 2: non-zeros
  u32 kind;
  u32 n_codes;      // kind 1: codes in use (<= 255)
  u64 off_rowptr;   // byte offsets from the start of the file
  u64 off_entries;
  u64 off_vals;     // kind 2 only, else 0
  u64 file_bytes;
  u64 n_blocks;       // kind 1: blocks in the index; kind 2: 0
  u64 off_blk_start;  // kind 1: u32 blk_start[n_blocks + 1]
  u64 off_blk_base;   // kind 1: u16 blk_base[n_blocks]
  u64 reserved[3];
};
static_assert(sizeof(Header) == 128, "Header must be 128 bytes");
constexpr u64 kTableBytes = 256 * sizeof(float);

u64 bits_of(double x) {
  u64 b;
  std::memcpy(&b, &x, sizeof b);
  return b;
}

}  // namespace

void hpcbench::prepare(const Input& in, Sink& out) {
  const u64 N = in.n_cells, D = in.n_genes, nnz = in.nnz;
  if (D > 65535) fatal("prepare: more than 65,535 genes do not fit a u16 column");
  if (nnz >= (u64(1) << 32) - (u64(1) << 28)) fatal("prepare: too many non-zeros for u32 offsets");

  // ---- the value dictionary: exact doubles, at most 255 codes ----
  std::unordered_map<u64, u32> code_of;
  code_of.reserve(1024);
  std::vector<double> dict;
  bool fits = true;
  for (u64 e = 0; e < nnz; ++e) {
    const u64 b = bits_of(in.val[e]);
    if (code_of.find(b) != code_of.end()) continue;
    if (dict.size() == kEscape) {
      fits = false;
      break;
    }
    code_of.emplace(b, u32(dict.size()));
    dict.push_back(in.val[e]);
  }

  Header h{};
  h.magic = kMagic;
  h.n_cells = N;
  h.n_genes = D;
  h.nnz = nnz;
  h.off_rowptr = sizeof(Header) + kTableBytes;
  float table[256];
  for (float& t : table) t = 0.f;

  std::vector<u32> rp(N + 1);
  Writer w = out.create("X.p4");

  if (fits) {
    // ---- kind 1: gap byte + code byte ----
    h.kind = kKindGapCode;
    h.n_codes = u32(dict.size());
    for (u32 c = 0; c < h.n_codes; ++c) table[c] = float(dict[c]);
    std::vector<u16> ent;
    ent.reserve(nnz + nnz / 256 + N);
    u64 escapes = 0;
    u64 last_bits = ~u64(0);
    u32 last_code = 0;
    for (u64 r = 0; r < N; ++r) {
      rp[r] = u32(ent.size());
      i64 prev = -1;
      for (u64 e = in.row_ptr[r]; e < in.row_ptr[r + 1]; ++e) {
        const i64 c = i64(in.col[e]);
        if (c <= prev || c >= i64(D)) fatal("prepare: columns must ascend within a row");
        u64 g = u64(c - prev);
        prev = c;
        while (g > 255) {
          ent.push_back(u16(255u | (kEscape << 8)));
          g -= 255;
          ++escapes;
        }
        const u64 b = bits_of(in.val[e]);
        if (b != last_bits) {
          last_code = code_of.at(b);
          last_bits = b;
        }
        ent.push_back(u16(u32(g) | (last_code << 8)));
      }
    }
    if (ent.size() >= (u64(1) << 32)) fatal("prepare: too many entries for u32 offsets");
    rp[N] = u32(ent.size());

    // ---- the block index: every cell cut into blocks of kBlock entries ----
    std::vector<u32> blk_start;
    std::vector<u16> blk_base;
    blk_start.reserve(ent.size() / kBlock + N + 1);
    blk_base.reserve(ent.size() / kBlock + N);
    for (u64 r = 0; r < N; ++r) {
      u32 pos = 0;  // running total of deltas = gene + 1 of the last entry seen
      for (u32 k = rp[r]; k < rp[r + 1]; ++k) {
        if ((k - rp[r]) % kBlock == 0) {
          blk_start.push_back(k);
          blk_base.push_back(u16(pos));
        }
        pos += ent[k] & 0xFFu;
      }
      if (pos > 65535) fatal("prepare: a running total does not fit u16");
    }
    blk_start.push_back(u32(ent.size()));

    h.n_entries = ent.size();
    h.off_entries = h.off_rowptr + (N + 1) * sizeof(u32);
    h.off_vals = 0;
    const u64 after_entries = h.off_entries + ent.size() * sizeof(u16);
    h.n_blocks = blk_base.size();
    h.off_blk_start = (after_entries + 3) & ~u64(3);
    h.off_blk_base = h.off_blk_start + blk_start.size() * sizeof(u32);
    h.file_bytes = h.off_blk_base + blk_base.size() * sizeof(u16);

    // ---- verify: decode block by block, exactly as the GPU will ----
    std::vector<u32> dcol(ent.size());
    std::vector<float> dval(ent.size());
    for (u64 b = 0; b < h.n_blocks; ++b) {
      u32 pos = blk_base[b];
      for (u32 k = blk_start[b]; k < blk_start[b + 1]; ++k) {
        pos += ent[k] & 0xFFu;
        const u32 code = ent[k] >> 8;
        dcol[k] = pos - 1;
        dval[k] = code == kEscape ? 0.f : table[code];
      }
    }
    for (u64 r = 0; r < N; ++r) {
      u64 e = in.row_ptr[r];
      for (u32 k = rp[r]; k < rp[r + 1]; ++k) {
        if ((ent[k] >> 8) == kEscape) {
          if (dval[k] != 0.f || dcol[k] >= D) fatal("prepare: bad escape in row " + std::to_string(r));
          continue;
        }
        if (e >= in.row_ptr[r + 1] || dcol[k] != in.col[e] || dval[k] != float(in.val[e]))
          fatal("prepare: X.p4 does not decode back to the input (row " + std::to_string(r) + ")");
        ++e;
      }
      if (e != in.row_ptr[r + 1]) fatal("prepare: X.p4 lost entries in row " + std::to_string(r));
    }

    w.write(&h, sizeof h);
    w.write(table, kTableBytes);
    w.write(rp.data(), rp.size() * sizeof(u32));
    w.write(ent.data(), ent.size() * sizeof(u16));
    const char zeros[4] = {};
    w.write(zeros, h.off_blk_start - after_entries);
    w.write(blk_start.data(), blk_start.size() * sizeof(u32));
    w.write(blk_base.data(), blk_base.size() * sizeof(u16));
    w.close();
    std::fprintf(stderr,
                 "prepare: wrote X.p4 (gap+code + block index), %llu cells, %llu non-zeros, "
                 "%u value codes, %llu escapes, %llu blocks of <= %u, %.1f MB\n",
                 (unsigned long long)N, (unsigned long long)nnz, h.n_codes,
                 (unsigned long long)escapes, (unsigned long long)h.n_blocks, kBlock,
                 double(h.file_bytes) / 1e6);
  } else {
    // ---- kind 2 fallback: u16 column + f32 value ----
    h.kind = kKindColVal;
    h.n_codes = 0;
    std::vector<u16> col(nnz);
    std::vector<float> val(nnz);
    for (u64 r = 0; r < N; ++r) rp[r] = u32(in.row_ptr[r]);
    rp[N] = u32(nnz);
    for (u64 e = 0; e < nnz; ++e) {
      col[e] = u16(in.col[e]);
      val[e] = float(in.val[e]);
    }
    h.n_entries = nnz;
    h.off_entries = h.off_rowptr + (N + 1) * sizeof(u32);
    const u64 after_cols = h.off_entries + nnz * sizeof(u16);
    h.off_vals = (after_cols + 15) & ~u64(15);
    h.file_bytes = h.off_vals + nnz * sizeof(float);
    const char zeros[16] = {};
    w.write(&h, sizeof h);
    w.write(table, kTableBytes);
    w.write(rp.data(), rp.size() * sizeof(u32));
    w.write(col.data(), col.size() * sizeof(u16));
    w.write(zeros, h.off_vals - after_cols);
    w.write(val.data(), val.size() * sizeof(float));
    w.close();
    std::fprintf(stderr,
                 "prepare: wrote X.p4 (col+val fallback: more than 255 distinct values), "
                 "%llu cells, %llu non-zeros, %.1f MB\n",
                 (unsigned long long)N, (unsigned long long)nnz, double(h.file_bytes) / 1e6);
  }
}
