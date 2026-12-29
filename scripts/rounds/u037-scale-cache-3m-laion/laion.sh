#!/bin/bash
# u037-scale-cache-3m-laion: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_cache.sh u037-scale-cache-3m-laion spacev-on-laion u024-scale-sync-answers "3000000"
