#!/bin/bash
# u083-scale-full-1m-3m-laion: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u083-scale-full-1m-3m-laion spacev-on-laion "u024-scale-sync-answers u062-scale-retune-opt2/spacev-on-spacev" "1000000 3000000"
