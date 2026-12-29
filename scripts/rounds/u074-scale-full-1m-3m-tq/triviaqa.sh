#!/bin/bash
# u074-scale-full-1m-3m-tq: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_WAIT_RETUNE=u062-scale-retune-opt2/spacev-on-spacev
exec bash scripts/rounds/scale_full.sh u074-scale-full-1m-3m-tq spacev-on-triviaqa "u024-scale-sync-answers u062-scale-retune-opt2/spacev-on-spacev" "1000000 3000000"
