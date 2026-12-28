#!/bin/bash
# u042-scale-cache-30m: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_cache.sh u042-scale-cache-30m spacev-on-spacev u024-scale-sync-answers "30000000"
