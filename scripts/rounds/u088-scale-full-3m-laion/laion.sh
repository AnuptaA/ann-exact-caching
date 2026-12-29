#!/bin/bash
# u088-scale-full-3m-laion: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u088-scale-full-3m-laion spacev-on-laion "u024-scale-sync-answers u062-scale-retune-opt2/spacev-on-spacev" "3000000"
