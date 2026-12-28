#!/bin/bash
# u053-scale-retune-100m-first: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_retune.sh u053-scale-retune-100m-first spacev-on-spacev "100000000 30000000 1000000 3000000"
