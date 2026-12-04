#!/bin/sh
# setup.sh -- copy the host-owned files (build.sh, harness.cpp, include/) into
# every iteration folder, so each one builds on its own with ~/p4/bench.sh.
#
#   sh ~/p4/iters/setup.sh [SOURCE]
#
# SOURCE is a folder that holds build.sh, harness.cpp and include/; it defaults to
# ~/p4/baseline (the hpcbench pull of cis677-p4).
set -eu
SRC=${1:-$HOME/p4/baseline}
for f in build.sh harness.cpp include/task.hpp; do
  if [ ! -e "$SRC/$f" ]; then
    echo "setup.sh: $SRC/$f not found; pass a folder that has build.sh, harness.cpp and include/" >&2
    exit 1
  fi
done
HERE=$(cd "$(dirname "$0")" && pwd)
for d in "$HERE"/it*; do
  [ -d "$d/src" ] || continue
  rm -rf "$d/include"
  cp "$SRC/build.sh" "$SRC/harness.cpp" "$d/"
  cp -r "$SRC/include" "$d/include"
  echo "ready: $d"
done
