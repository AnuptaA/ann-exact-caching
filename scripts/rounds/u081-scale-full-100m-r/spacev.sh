#!/bin/bash
# u081-scale-full-100m-r: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u081-scale-full-100m-r spacev-on-spacev "" "100000000"
