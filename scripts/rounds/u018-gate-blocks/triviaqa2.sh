#!/bin/bash
# u018-gate-blocks: triviaqa2 (spacev)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
bash scripts/rounds/u001-update-gate/gate2.sh spacev spacev-aker-0.6 spacev-on-triviaqa2 u018-gate-blocks "burst gradual"
