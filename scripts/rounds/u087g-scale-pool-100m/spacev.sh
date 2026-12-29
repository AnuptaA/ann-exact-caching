#!/bin/bash
# u087g-scale-pool-100m: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/scale_pool.sh u087g-scale-pool-100m spacev-on-spacev "spacev-aker-0.6-n100000000:0.01" real u087f-scale-pool-dry-100m
