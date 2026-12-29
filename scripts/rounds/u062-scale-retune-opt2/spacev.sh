#!/bin/bash
# u062-scale-retune-opt2: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_retune.sh u062-scale-retune-opt2 spacev-on-spacev "100000000 30000000 1000000 3000000" "32 64 100 128 160 200 256 320 400 512"
