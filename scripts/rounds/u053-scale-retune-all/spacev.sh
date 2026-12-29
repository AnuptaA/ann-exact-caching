#!/bin/bash
# u053-scale-retune-all: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_retune.sh u053-scale-retune-all spacev-on-spacev "1000000 3000000 30000000 100000000"
