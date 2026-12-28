#!/bin/bash
# u018-gate-blocks: medrag (triviaqa)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
bash scripts/rounds/u001-update-gate/gate2.sh triviaqa triviaqa-ip-0.6 triviaqa-medrag u018-gate-blocks "burst gradual"
