#!/bin/bash
# Builds the deterministic QVCache: upstream at a pinned commit plus qvcache-det.patch, compiled inside the qvcache-vldb26
# image. Output: $QV_DIR (default ~/third_party/qvcache-det) with the python module in $QV_DIR/python.
set -euo pipefail
COMMIT=39731c6
HERE="$(cd "$(dirname "$0")" && pwd)"
QV_DIR="${QV_DIR:-$HOME/third_party/qvcache-det}"
if [ ! -d "$QV_DIR/.git" ]; then
    git clone https://github.com/qvcache/qvcache-vldb26 "$QV_DIR"
fi
cd "$QV_DIR"
git checkout --quiet "$COMMIT"
git checkout --quiet -- .
git apply "$HERE/qvcache-det.patch"
docker build -t qvcache-vldb26 .
docker run --rm -v "$QV_DIR":/qv -w /qv qvcache-vldb26 ./build.sh
ls "$QV_DIR"/python/qvcache*.so
