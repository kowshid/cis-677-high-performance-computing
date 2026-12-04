// task.hpp -- HOST-OWNED. Read-only for competitors.  (CIS 677 Project 4)
//
// This header is the whole contract between the harness and an entry. An entry
// is two source files, each containing exactly one function and nothing else:
//
//     // src/prepare.cpp    UNTIMED
//     void hpcbench::prepare(const Input& in, Sink& out);
//
//     // src/solution.cpp   TIMED, and only this
//     void hpcbench::solve(const Work& w, const Params& p, Result& out);
//
// src/solution.cpp may be CUDA: compile it with `nvcc -x cu` in build.sh. The
// harness itself is plain C++ and knows nothing about the device.
//
// THE TASK. Project 2's epoch, 16 times larger. Train the dense autoencoder
//
//     n_genes -> 256 -> 32 -> 256 -> n_genes       (13,714 genes)
//
// for exactly ONE epoch over every cell of the tiled corpus (the 2,700 Project 1
// cells, repeated kScale = 16 times: 43,200 cells, 169 steps), then write the
// TRAINED parameters (W1, b1, ..., W4, b4) into `out`. ReLU after the two
// 256-wide layers; the 32-wide latent and the output are linear. Loss: mean
// squared error against the input, averaged over every element of the batch.
// Adam, lr 1e-3, beta1 0.9, beta2 0.999, eps 1e-8, with bias correction, one
// step per batch of 256 cells, in the batch order the host hands you. The exact
// equations are written out in solution.cpp of the baseline.
//
// HOW IT IS CHECKED. After your solve returns (the clock has stopped), the
// harness computes the full-data reconstruction MSE of the parameters you
// wrote, in double precision, with hpcbench::reconstruction_mse in task_io.hpp.
// That one number must agree with the loss the baseline reaches to within the
// competition's relative tolerance (1e-3). You never report a loss yourself.
//
// WHAT IS ON THE CLOCK. Everything inside solve: reading your representation
// from the workdir, creating the CUDA context, copying to and from the device,
// the epoch, and writing the trained parameters back into `Result` in host
// memory. Because `Result` lives in host memory, the clock cannot stop before
// your device work has finished.
//
// WHAT prepare CANNOT SEE. The seed. The initial weights and the batch order do
// not exist while your representation is being built.
//
// Failures here are fatal and say why, on stderr, with the path.
#ifndef HPCBENCH_TASK_HPP
#define HPCBENCH_TASK_HPP

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "task_io.hpp"

#if !defined(__wasm__) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
#define HPCBENCH_HAVE_MMAP 1
#include <sys/mman.h>
#endif

namespace hpcbench {

[[noreturn]] inline void fatal(const std::string& what) {
  std::fprintf(stderr, "hpcbench: %s\n", what.c_str());
  std::fflush(stderr);
  std::exit(1);
}

inline bool write_exact_fd(int fd, const void* src, std::size_t n) {
  const unsigned char* p = static_cast<const unsigned char*>(src);
  const std::size_t chunk = std::size_t(1) << 20;
  while (n > 0) {
    const std::size_t want = n < chunk ? n : chunk;
    const ssize_t put = ::write(fd, p, want);
    if (put <= 0) return false;
    p += put;
    n -= static_cast<std::size_t>(put);
  }
  return true;
}

// ---------------------------------------------------------------------------
// prepare side: untimed
// ---------------------------------------------------------------------------

/** One file being written into the workdir by `prepare`. Untimed. */
class Writer {
 public:
  explicit Writer(std::string path) : path_(std::move(path)) {
    fd_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd_ < 0) fatal("cannot create " + path_);
  }
  Writer(const Writer&) = delete;
  Writer& operator=(const Writer&) = delete;
  Writer(Writer&& other) noexcept : fd_(other.fd_), path_(std::move(other.path_)) {
    other.fd_ = -1;
  }
  ~Writer() { close(); }

  void write(const void* data, std::size_t bytes) {
    if (fd_ < 0) fatal("write after close on " + path_);
    if (bytes && !write_exact_fd(fd_, data, bytes)) fatal("short write to " + path_);
  }
  template <typename T>
  void write_value(const T& value) {
    write(&value, sizeof(T));
  }
  void close() {
    if (fd_ >= 0) {
      if (::close(fd_) != 0) {
        fd_ = -1;
        fatal("failed to close " + path_);
      }
      fd_ = -1;
    }
  }
  const std::string& path() const { return path_; }

 private:
  int fd_ = -1;
  std::string path_;
};

/** The workdir, as `prepare` sees it: a place to create files. Untimed. */
struct Sink {
  std::string dir;
  Writer create(const char* name) const { return Writer(dir + "/" + name); }
  const char* path() const { return dir.c_str(); }
};

/** The TILED corpus, already read, log1p-transformed and compressed for you by
 *  the harness: CSR, n_cells x n_genes, column indices ascending within a row.
 *  Row r is base cell (r mod base_cells); treat the rows as distinct cells.
 *  Untimed, and the seed is deliberately absent. */
struct Input {
  std::uint64_t n_cells;      // 43,200 at scale 16
  std::uint64_t n_genes;      // 13,714
  std::uint64_t nnz;          // about 36.5 million at scale 16
  const std::uint64_t* row_ptr;  // n_cells + 1
  const std::uint32_t* col;      // nnz
  const double* val;             // nnz, log1p(count)
  std::uint64_t scale;        // 16 unless HPCBENCH_P4_SCALE was set
  std::uint64_t base_cells;   // 2,700
};

// ---------------------------------------------------------------------------
// solve side: every call below happens INSIDE the timed region
// ---------------------------------------------------------------------------

/** A bounded streaming read of one file you wrote in prepare. */
class Reader {
 public:
  explicit Reader(std::string path) : path_(std::move(path)) {
    fd_ = ::open(path_.c_str(), O_RDONLY);
    if (fd_ < 0) fatal("cannot open " + path_);
    struct stat st{};
    size_ = ::fstat(fd_, &st) == 0 ? static_cast<std::uint64_t>(st.st_size) : 0;
  }
  Reader(const Reader&) = delete;
  Reader& operator=(const Reader&) = delete;
  Reader(Reader&& other) noexcept : fd_(other.fd_), size_(other.size_), path_(std::move(other.path_)) {
    other.fd_ = -1;
  }
  ~Reader() { close(); }

  void read(void* dst, std::size_t bytes) {
    if (fd_ < 0) fatal("read after close on " + path_);
    if (bytes && !read_exact_fd(fd_, dst, bytes)) fatal("truncated " + path_);
  }
  bool try_read(void* dst, std::size_t bytes) {
    return fd_ >= 0 && (bytes == 0 || read_exact_fd(fd_, dst, bytes));
  }
  template <typename T>
  T read_value() {
    T value{};
    read(&value, sizeof(T));
    return value;
  }
  std::uint64_t size() const { return size_; }
  void close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }

 private:
  int fd_ = -1;
  std::uint64_t size_ = 0;
  std::string path_;
};

/** A whole file addressable as bytes: mmap where the platform has it. */
class Mapped {
 public:
  Mapped() = default;
  explicit Mapped(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) fatal("cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      fatal("cannot size " + path);
    }
    bytes_ = static_cast<std::size_t>(st.st_size);
#ifdef HPCBENCH_HAVE_MMAP
    if (bytes_ > 0) {
      void* p = ::mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
      if (p != MAP_FAILED) {
        mapped_ = p;
        data_ = static_cast<const std::uint8_t*>(p);
        ::close(fd);
        return;
      }
    }
#endif
    owned_.resize(bytes_);
    if (bytes_ && !read_exact_fd(fd, owned_.data(), bytes_)) {
      ::close(fd);
      fatal("truncated " + path);
    }
    ::close(fd);
    data_ = owned_.data();
  }
  Mapped(const Mapped&) = delete;
  Mapped& operator=(const Mapped&) = delete;
  Mapped(Mapped&& o) noexcept
      : data_(nullptr), bytes_(o.bytes_), owned_(std::move(o.owned_)), mapped_(o.mapped_) {
    data_ = o.mapped_ ? static_cast<const std::uint8_t*>(o.mapped_) : owned_.data();
    o.mapped_ = nullptr;
    o.data_ = nullptr;
    o.bytes_ = 0;
  }
  ~Mapped() {
#ifdef HPCBENCH_HAVE_MMAP
    if (mapped_) ::munmap(mapped_, bytes_);
#endif
  }
  const std::uint8_t* data() const { return data_; }
  std::size_t bytes() const { return bytes_; }
  template <typename T>
  const T* as(std::size_t byte_offset = 0) const {
    return reinterpret_cast<const T*>(data_ + byte_offset);
  }

 private:
  const std::uint8_t* data_ = nullptr;
  std::size_t bytes_ = 0;
  std::vector<std::uint8_t> owned_;
  void* mapped_ = nullptr;
};

/** The workdir as `solve` sees it. Everything you call on it is on the clock. */
struct Work {
  std::string dir_path;

  Reader open(const char* name) const { return Reader(dir_path + "/" + name); }
  Mapped map(const char* name) const { return Mapped(dir_path + "/" + name); }
  std::vector<std::uint8_t> read_all(const char* name) const {
    Reader r = open(name);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(r.size()));
    r.read(bytes.data(), bytes.size());
    return bytes;
  }
  const char* dir() const { return dir_path.c_str(); }
};

/** The host's definition of this run, generated from the seed before the clock
 *  starts. Read-only: copy what you need into whatever layout you like, on the
 *  host or the device (the copy is on the clock).
 *
 *  Every weight matrix is row-major [fan_in][fan_out]:
 *      A1 = X  * W1 + b1   (W1: n_genes x 256)     H1 = relu(A1)
 *      Z  = H1 * W2 + b2   (W2: 256 x 32)          latent, linear
 *      A3 = Z  * W3 + b3   (W3: 32 x 256)          H3 = relu(A3)
 *      Xh = H3 * W4 + b4   (W4: 256 x n_genes)     reconstruction, linear
 *
 *  `order` is the batch order over the tiled corpus: step b trains on cells
 *  order[b*batch .. min((b+1)*batch, n_cells) - 1], in that order. */
struct Params {
  std::uint64_t seed;
  std::uint64_t n_cells;  // 43,200 at scale 16
  std::uint64_t n_genes;
  std::uint64_t hidden;   // 256
  std::uint64_t latent;   // 32
  std::uint64_t batch;    // 256
  std::uint64_t scale;    // 16
  double lr, beta1, beta2, eps;
  const std::uint32_t* order;  // n_cells
  const double* W1;
  const double* b1;
  const double* W2;
  const double* b2;
  const double* W3;
  const double* b3;
  const double* W4;
  const double* b4;
};

/** The output: space for the TRAINED parameters in HOST memory, preallocated
 *  and zero-filled by the harness. Write every one of them in the same
 *  row-major [fan_in][fan_out] layout as the initial weights. Copying them back
 *  from the device and converting from fp32 is part of your solve. */
struct Result {
  std::uint64_t n_genes;  // 13,714
  std::uint64_t hidden;   // 256
  std::uint64_t latent;   // 32
  double* W1;  // n_genes x 256
  double* b1;  // 256
  double* W2;  // 256 x 32
  double* b2;  // 32
  double* W3;  // 32 x 256
  double* b3;  // 256
  double* W4;  // 256 x n_genes
  double* b4;  // n_genes
};

// The two functions an entry provides. Nothing else is linked from an entry.
void prepare(const Input& in, Sink& out);
void solve(const Work& w, const Params& p, Result& out);

}  // namespace hpcbench

// An entry file must not define main(): the harness owns the process.
namespace hpcbench {
namespace {
const int hpcbench_error_entry_files_must_not_define_main_the_harness_owns_it = 0;
}
}  // namespace hpcbench
using hpcbench::hpcbench_error_entry_files_must_not_define_main_the_harness_owns_it;
#ifndef HPCBENCH_HARNESS_TU
#define main hpcbench_error_entry_files_must_not_define_main_the_harness_owns_it
#endif

#endif  // HPCBENCH_TASK_HPP
