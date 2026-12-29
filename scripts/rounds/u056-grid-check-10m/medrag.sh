#!/bin/bash
# u056-grid-check-10m: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec bash scripts/rounds/grid_check_10m.sh u056-grid-check-10m gridcheck-on-medrag
