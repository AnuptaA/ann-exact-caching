#!/bin/bash
# u083b2-scale-baselines-1m: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_baselines.sh u083b2-scale-baselines-1m spacev-on-triviaqa "spacev-aker-0.6-n1000000:0.01 spacev-aker-0.6-n1000000:0.1 spacev-aker-0.99-n1000000:0.01 spacev-aker-0.99-n1000000:0.1"
