#!/bin/bash
# u076-scale-full-30m: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u076-scale-full-30m spacev-on-spacev "" "30000000"
