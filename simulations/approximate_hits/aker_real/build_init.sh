#!/bin/sh
# Audit build (11-26): Aker's Standard (adaptive) mode with the per-entry threshold's initial value exposed. The authors' code
# sets it to min_distance / 4 (hard-coded, ak_anns_cache.cc); here it is min_distance * AKER_INIT_FRAC (env, default 0.25 =
# the original). Nothing else changes (same adaptive rule, same cap at min_distance). Built from a separate copy of the sources,
# $TP/aker_init (Aker's CMakeLists writes to <source>/build/lib, so a second build in the same tree would overwrite the
# Standard library). Jobs must put $TP/aker_init/build/lib FIRST in LD_LIBRARY_PATH and set AKER_SHIM=libakershim_init.so.
set -e
TP=${TP:-$HOME/third_party}
HERE=$(cd "$(dirname "$0")" && pwd)
rsync -a --exclude build --exclude .git "$TP/aker/" "$TP/aker_init/"
F="$TP/aker_init/src/core/ak_anns_cache.cc"
if ! grep -q AKER_INIT_FRAC "$F"; then
  python3 - "$F" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
old = "        entry->thresh = entry->min_distance / 4.0f;\n"
new = ("        // audit build: initial threshold = min_distance * AKER_INIT_FRAC (default 0.25 = the original / 4)\n"
       "        static const float k_init_frac = [] { const char* e = std::getenv(\"AKER_INIT_FRAC\"); return e ? static_cast<float>(std::atof(e)) : 0.25f; }();\n"
       "        entry->thresh = entry->min_distance * k_init_frac;\n")
assert s.count(old) == 1
open(p, "w").write(s.replace(old, new))
EOF
fi
cmake -S "$TP/aker_init" -B "$TP/aker_init/build" -DCMAKE_BUILD_TYPE=Release \
  -DBOOST_ROOT="$TP/boost-install" -DCMAKE_PREFIX_PATH="$TP/boost-install" \
  -DFAISS_ROOT="$TP/faiss-install" -DAKER_ENABLE_PROXIMITY_MODE=OFF -DAKER_ENABLE_POTLUCK_MODE=OFF
cmake --build "$TP/aker_init/build" -j 8 --target aker
g++ -O2 -std=c++17 -shared -fPIC -DBOOST_LOG_DYN_LINK -I"$TP/aker_init/inc" -I"$TP/boost-install/include" \
  -I"$TP/faiss-install/include" "$HERE/aker_shim.cc" \
  -L"$TP/aker_init/build/lib" -laker -L"$TP/boost-install/lib" -lboost_log -lboost_thread \
  -Wl,-rpath,"$TP/aker_init/build/lib" -Wl,-rpath,"$TP/boost-install/lib" -o "$HERE/libakershim_init.so.tmp"
mv "$HERE/libakershim_init.so.tmp" "$HERE/libakershim_init.so"
echo "built $HERE/libakershim_init.so"
