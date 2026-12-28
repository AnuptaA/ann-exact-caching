#!/bin/bash
# u054-scale-full-1m-3m-10m: triviaqa2
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u054-scale-full-1m-3m-10m spacev-on-triviaqa2 "u024-scale-sync-answers u038-scale-answers-10m" "1000000 3000000 10000000"
