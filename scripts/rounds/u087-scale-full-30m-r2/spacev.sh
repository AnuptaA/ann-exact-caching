#!/bin/bash
# u087-scale-full-30m-r2: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u087-scale-full-30m-r2 spacev-on-spacev "" "30000000"
