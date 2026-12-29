#!/bin/bash
# u001-update-gate: triviaqa2 (spacev)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u001-update-gate/gate.sh spacev spacev-aker-0.6 spacev-on-triviaqa2
