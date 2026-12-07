// src/prepare.cpp -- YOURS. UNTIMED.
//
//     void hpcbench::prepare(const Input& in, Sink& out);
//
// `in` is the TILED corpus (43,200 cells at scale 16) after the host's log1p
// transform, already in CSR. `out.create("name")` hands you a Writer into your
// workdir. Whatever you write here is what `solve` has to read, on the clock.
//
// The baseline writes CSR with fp32 values: about 292 MB at scale 16. Choose
// your own format: what is cheapest to read and to move to the device? Treat
// the rows as 43,200 distinct cells; exploiting the fact that the tiles repeat
// is not allowed.
#include "task.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

void hpcbench::prepare(const Input& in, Sink& out) {
  Writer w = out.create("X.csr");
  w.write_value(in.n_cells);
  w.write_value(in.n_genes);
  w.write_value(in.nnz);
  w.write(in.row_ptr, static_cast<std::size_t>(in.n_cells + 1) * sizeof(std::uint64_t));
  w.write(in.col, static_cast<std::size_t>(in.nnz) * sizeof(std::uint32_t));
  std::vector<float> v(in.val, in.val + in.nnz);
  w.write(v.data(), v.size() * sizeof(float));
  w.close();
  std::fprintf(stderr, "prepare: wrote X.csr, %llu cells, %llu nonzeros (%.2f%% dense)\n",
               (unsigned long long)in.n_cells, (unsigned long long)in.nnz,
               100.0 * double(in.nnz) / (double(in.n_cells) * double(in.n_genes)));
}
