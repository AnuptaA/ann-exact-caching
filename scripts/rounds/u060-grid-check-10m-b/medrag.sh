#!/bin/bash
# u060-grid-check-10m-b: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/grid_check_10m.sh u060-grid-check-10m-b gridcheck-on-medrag
