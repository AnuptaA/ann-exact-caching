#!/bin/bash
# u072-dry-scale-full-30m-spv: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_full.sh u072-dry-scale-full-30m-spv spacev-on-spacev "" "30000000" dry
