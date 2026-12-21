#!/bin/sh
# Builds the cache core extension (_cachecore*.so, next to this script) for .venv-core (Python 3.11).
#   sh simulations/approximate_hits/cachecore/build.sh
# PY overrides the interpreter. Exits non-zero if compiling or linking fails.
set -e
cd "$(dirname "$0")"
PY=${PY:-../../../.venv-core/bin/python}
EXT=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
INC=$($PY -m pybind11 --includes)
LINK=""
if [ "$(uname)" = "Darwin" ]; then
    LINK="-undefined dynamic_lookup"      # Python symbols resolve when the module is imported
fi
c++ -O3 -march=native -DNDEBUG -std=c++17 -shared -fPIC -pthread -fopenmp-simd -Wall -Wno-sign-compare $INC $LINK \
    cachecore.cpp -o _cachecore$EXT.tmp
mv -f _cachecore$EXT.tmp _cachecore$EXT      # atomic: running jobs keep the old file
echo "built $(pwd)/_cachecore$EXT"
