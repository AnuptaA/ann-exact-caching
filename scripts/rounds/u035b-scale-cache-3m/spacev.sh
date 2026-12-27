#!/bin/bash
# u035b-scale-cache-3m: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_cache.sh u035b-scale-cache-3m spacev-on-spacev u024-scale-sync-answers "3000000"
