#!/bin/bash
# u090-scale-baselines-3m: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_baselines.sh u090-scale-baselines-3m spacev-on-laion "spacev-aker-0.6-n3000000:0.01 spacev-aker-0.6-n3000000:0.1 spacev-aker-0.99-n3000000:0.01 spacev-aker-0.99-n3000000:0.1"
