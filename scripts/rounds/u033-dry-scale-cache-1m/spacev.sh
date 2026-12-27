#!/bin/bash
# u033-dry-scale-cache-1m: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_cache.sh u033-dry-scale-cache-1m spacev-on-spacev u024-scale-sync-answers "1000000" dry
