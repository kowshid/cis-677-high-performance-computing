// src/prepare.cpp -- UNTIMED.  (CIS 677 Project 4, iteration 3: a compact file)
//
//     void hpcbench::prepare(const Input& in, Sink& out);
//
// Writes one file, X.p4, in 2 bytes per non-zero instead of the baseline's 8,
// using the structure of the data:
//
//   * GENE: genes ascend within a cell, so each is stored as a 1-byte DELTA from
//     the previous one (delta encoding + byte packing;
//     the first delta is col + 1). A delta above 255 is split with ESCAPE
//     entries (delta 255, code 255) that advance the gene and carry no value,
//     the same idea as in the Project 1 entry.
//   * VALUE: every value is a log1p(count) and there are only a few hundred
//     distinct ones (238 in pbmc3k), so a value is a 1-byte CODE into a
//     256-entry table of floats (dictionary codes). The table holds
//     float(value) exactly: solve sees bit-for-bit the fp32 values the CPU
//     reference uses.
//
// Layout (little-endian):
//     Header            128 bytes, below
//     float table[256]  value of each code; table[255] = 0 (the escape)
//     u32 row_ptr[n_cells + 1]   entry offsets, escapes included
//     u16 entry[n_entries]       low byte delta (1..255), high byte code
//
// If a corpus ever has more than 255 distinct values, a fallback layout is
// written instead (kind 2): u32 row_ptr over non-zeros, u16 column, f32 value.
//
// Each of the 43,200 rows is encoded on its own; nothing exploits the tiling.
// Before returning, the file is decoded again and compared with the input,
// entry by entry, so a format bug fails here and not inside a timed run.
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
constexpr u64 kMagic = 0x3130305550473450ull;  // "P4GPU001"
constexpr u32 kKindGapCode = 1;
constexpr u32 kKindColVal = 2;
constexpr u32 kEscape = 255;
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
  u64 reserved[6];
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
    h.n_entries = ent.size();
    h.off_entries = h.off_rowptr + (N + 1) * sizeof(u32);
    h.off_vals = 0;
    h.file_bytes = h.off_entries + ent.size() * sizeof(u16);

    // ---- verify: decode every row and compare with the input ----
    for (u64 r = 0; r < N; ++r) {
      u64 e = in.row_ptr[r];
      i64 pos = -1;
      for (u32 k = rp[r]; k < rp[r + 1]; ++k) {
        pos += i64(ent[k] & 0xFFu);
        const u32 code = ent[k] >> 8;
        if (code == kEscape) continue;
        if (e >= in.row_ptr[r + 1] || pos != i64(in.col[e]) || table[code] != float(in.val[e]))
          fatal("prepare: X.p4 does not decode back to the input (row " + std::to_string(r) + ")");
        ++e;
      }
      if (e != in.row_ptr[r + 1]) fatal("prepare: X.p4 lost entries in row " + std::to_string(r));
    }

    w.write(&h, sizeof h);
    w.write(table, kTableBytes);
    w.write(rp.data(), rp.size() * sizeof(u32));
    w.write(ent.data(), ent.size() * sizeof(u16));
    w.close();
    std::fprintf(stderr,
                 "prepare: wrote X.p4 (gap+code), %llu cells, %llu non-zeros, %u value codes, "
                 "%llu escapes, %.1f MB\n",
                 (unsigned long long)N, (unsigned long long)nnz, h.n_codes,
                 (unsigned long long)escapes, double(h.file_bytes) / 1e6);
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
