#!/bin/bash
# Builds what the real Aker baseline needs under $TP (default ~/third_party): Boost 1.86, FAISS 1.8.0, xxHash 0.8.2 headers,
# YCSB-C, Aker at 6bb326a (filter ef exposed by patch_filter_ef.py), then the Standard, Proximity and init-fraction shims (aker_real/build.sh, build_init.sh).
# Needs cmake, g++, rsync, git, curl and an OpenBLAS (libopenblas-dev); nothing is installed here. Each stage skips when done.
set -euo pipefail
TP="${TP:-$HOME/third_party}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REAL="$HERE/../../simulations/approximate_hits/aker_real"
mkdir -p "$TP"
for tool in cmake g++ rsync git curl; do
    command -v "$tool" > /dev/null || { echo "missing tool: $tool"; exit 1; }
done
if [ ! -f "$TP/boost-install/lib/libboost_log.so" ]; then
    cd "$TP"
    [ -d boost_1_86_0 ] || { curl -sSL https://archives.boost.io/release/1.86.0/source/boost_1_86_0.tar.gz | tar xz; }
    cd boost_1_86_0
    ./bootstrap.sh --prefix="$TP/boost-install" --with-libraries=program_options,log,date_time,thread,system,filesystem,regex,atomic,chrono
    ./b2 -j"$(nproc)" variant=release link=shared install
fi
if [ ! -f "$TP/faiss-install/lib64/libfaiss.so" ] && [ ! -f "$TP/faiss-install/lib/libfaiss.so" ]; then
    cd "$TP"
    [ -d faiss ] || git clone --quiet --branch v1.8.0 --depth 1 https://github.com/facebookresearch/faiss faiss
    cmake -S faiss -B faiss/build -DCMAKE_BUILD_TYPE=Release -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF \
        -DFAISS_OPT_LEVEL=avx2 -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX="$TP/faiss-install"
    cmake --build faiss/build -j"$(nproc)" --target install
fi
if [ ! -d "$TP/aker/.git" ]; then
    git clone --quiet https://github.com/sjoon-oh/aker "$TP/aker"
fi
git -C "$TP/aker" checkout --quiet 6bb326a
if [ ! -f "$TP/aker/extern/xxHash/xxhash.h" ]; then
    mkdir -p "$TP/aker/extern/xxHash"
    for f in xxhash.h xxh3.h; do
        curl -sSL "https://raw.githubusercontent.com/Cyan4973/xxHash/v0.8.2/$f" -o "$TP/aker/extern/xxHash/$f"
    done
fi
[ -d "$TP/aker/extern/YCSB-C" ] || git clone --quiet https://github.com/basicthinker/YCSB-C "$TP/aker/extern/YCSB-C"
python3 "$REAL/patch_filter_ef.py" "$TP/aker"
TP="$TP" sh "$REAL/build.sh"
TP="$TP" sh "$REAL/build_init.sh"
ls "$REAL"/libakershim.so "$REAL"/libakershim_prox.so "$REAL"/libakershim_init.so
touch "$REAL/aker_filter_ef.built"
