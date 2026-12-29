#!/bin/bash
# u032-dry-scale-cache-1m: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_cache.sh u032-dry-scale-cache-1m spacev-on-laion u024-scale-sync-answers "1000000" dry
