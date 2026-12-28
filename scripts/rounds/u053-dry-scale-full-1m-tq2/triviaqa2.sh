#!/bin/bash
# u053-dry-scale-full-1m-tq2: triviaqa2
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u053-dry-scale-full-1m-tq2 spacev-on-triviaqa2 "u024-scale-sync-answers u038-scale-answers-10m" "1000000" dry
