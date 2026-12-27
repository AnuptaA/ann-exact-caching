#!/bin/bash
# t13e-update-gate: medrag (triviaqa)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/t13e-update-gate/gate.sh triviaqa triviaqa-ip-0.6 triviaqa-medrag
