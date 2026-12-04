#!/bin/sh
# build.sh -- YOURS to edit. Flags, OpenMP, CUDA, cuBLAS: all fair game.
#
# It must produce ONE binary at build/task, linking the host harness with your
# two source files:
#
#     harness.cpp        host-owned: main, argv, the timing boundary
#     src/prepare.cpp    yours, untimed
#     src/solution.cpp   yours, timed
#
# CPU entries (like the shipped reference) are compiled with g++ and OpenMP.
# GPU entries: if src/solution.cpp includes a CUDA header (cuda_runtime.h,
# cublas_v2.h, cusparse.h, cub/..., thrust/...), it is compiled as CUDA with
# `nvcc -x cu` for the GPU in this machine (sm_75 on the RTX 8000 if no GPU is
# visible) and the binary is linked with cuBLAS and cuSPARSE. nvcc is found on
# PATH, in $CUDA_HOME, or in /usr/local/cuda*. On Clipper: `module load cuda`.
#
# Your files must not define main(); the harness owns the process.
set -eu

CXX=${CXX:-g++}
CXXFLAGS=${CXXFLAGS:--O3 -std=c++17 -DNDEBUG}

for f in src/prepare.cpp src/solution.cpp; do
  [ -f "$f" ] || { echo "build.sh: missing $f" >&2; exit 1; }
  if grep -Eq '^[[:space:]]*(int|auto)[[:space:]]+main[[:space:]]*\(' "$f"; then
    echo "build.sh: $f defines main(); the harness owns main." >&2
    exit 1
  fi
done

mkdir -p build
rm -f build/*.o build/task

probe() {
  printf 'int main(){return 0;}\n' > build/.probe.cpp
  # shellcheck disable=SC2086
  $CXX $1 build/.probe.cpp -o build/.probe 2>/dev/null && echo "$1" || true
  rm -f build/.probe.cpp build/.probe
}
EXTRA="$(probe -march=native) $(probe -fopenmp)"

# shellcheck disable=SC2086
$CXX $CXXFLAGS $EXTRA -Iinclude -c harness.cpp -o build/harness.o
# shellcheck disable=SC2086
$CXX $CXXFLAGS $EXTRA -Iinclude -c src/prepare.cpp -o build/prepare.o

if grep -Eq '#[[:space:]]*include[[:space:]]*[<"](cuda|cublas|cusparse|curand|cub/|thrust/)' src/solution.cpp; then
  NVCC=${NVCC:-}
  if [ -z "$NVCC" ]; then
    NVCC=$(command -v nvcc 2>/dev/null || true)
    if [ -z "$NVCC" ] && [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then NVCC="$CUDA_HOME/bin/nvcc"; fi
    if [ -z "$NVCC" ]; then
      for d in /usr/local/cuda /usr/local/cuda-*; do
        [ -x "$d/bin/nvcc" ] && NVCC="$d/bin/nvcc"
      done
    fi
  fi
  [ -n "$NVCC" ] || { echo "build.sh: solution.cpp uses CUDA but nvcc was not found (module load cuda)" >&2; exit 1; }

  if [ -z "${NVCC_ARCH:-}" ]; then
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .' || true)
    case "$CC" in
      [0-9][0-9]|[0-9][0-9][0-9]) NVCC_ARCH="-arch=sm_$CC" ;;
      *) NVCC_ARCH="-arch=sm_75" ;;
    esac
  fi
  NVCCFLAGS=${NVCCFLAGS:--O3 -std=c++17 -DNDEBUG}
  XC=$(echo $EXTRA | tr ' ' ',')
  [ -n "$XC" ] && XC="-Xcompiler $XC"
  # shellcheck disable=SC2086
  "$NVCC" -x cu $NVCCFLAGS $NVCC_ARCH $XC -Iinclude -c src/solution.cpp -o build/solution.o
  # shellcheck disable=SC2086
  "$NVCC" $NVCC_ARCH $XC build/harness.o build/prepare.o build/solution.o \
    -lcublas -lcusparse -o build/task
  echo "built build/task: harness and prepare with $CXX $CXXFLAGS $EXTRA; solution with $NVCC $NVCCFLAGS $NVCC_ARCH"
else
  # shellcheck disable=SC2086
  $CXX $CXXFLAGS $EXTRA -Iinclude -c src/solution.cpp -o build/solution.o
  # shellcheck disable=SC2086
  $CXX $CXXFLAGS $EXTRA build/harness.o build/prepare.o build/solution.o -o build/task
  echo "built build/task with $CXX $CXXFLAGS $EXTRA"
fi
