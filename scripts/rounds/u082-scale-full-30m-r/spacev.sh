#!/bin/bash
# u082-scale-full-30m-r: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u082-scale-full-30m-r spacev-on-spacev "" "30000000"
