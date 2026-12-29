#!/bin/bash
# u086-scale-full-100m-r2: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_STASH_MODE=--recal-only
exec bash scripts/rounds/scale_full.sh u086-scale-full-100m-r2 spacev-on-spacev "" "100000000"
