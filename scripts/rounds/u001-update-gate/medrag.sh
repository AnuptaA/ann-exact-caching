#!/bin/bash
# u001-update-gate: medrag (triviaqa)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u001-update-gate/gate.sh triviaqa triviaqa-ip-0.6 triviaqa-medrag
