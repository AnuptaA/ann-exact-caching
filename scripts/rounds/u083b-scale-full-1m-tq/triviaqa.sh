#!/bin/bash
# u083b-scale-full-1m-tq: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u083b-scale-full-1m-tq spacev-on-triviaqa "u024-scale-sync-answers u062-scale-retune-opt2/spacev-on-spacev" "1000000"
