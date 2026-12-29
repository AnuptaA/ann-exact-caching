#!/bin/bash
# u086b-scale-baselines-100m: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_baselines.sh u086b-scale-baselines-100m spacev-on-spacev "spacev-aker-0.6-n100000000:0.01 spacev-aker-0.6-n100000000:0.1 spacev-aker-0.99-n100000000:0.01 spacev-aker-0.99-n100000000:0.1"
