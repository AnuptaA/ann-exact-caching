#!/bin/bash
# u047-scale-cache-10m-c: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_cache.sh u047-scale-cache-10m-c spacev-on-laion u038-scale-answers-10m "10000000"
