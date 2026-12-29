#!/bin/bash
# u087e-scale-baselines-30m: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_baselines.sh u087e-scale-baselines-30m spacev-on-spacev "spacev-aker-0.6-n30000000:0.01 spacev-aker-0.6-n30000000:0.1 spacev-aker-0.99-n30000000:0.01 spacev-aker-0.99-n30000000:0.1"
