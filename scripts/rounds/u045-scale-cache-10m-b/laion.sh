#!/bin/bash
# u045-scale-cache-10m-b: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_cache.sh u045-scale-cache-10m-b spacev-on-laion u038-scale-answers-10m "10000000"
