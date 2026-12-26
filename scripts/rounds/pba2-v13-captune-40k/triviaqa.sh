#!/bin/bash
# pba2-v13-captune-40k: triviaqa (published for triviaqa2, untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
exec "$PY" scripts/rounds/run.py pba2-v13-captune-40k triviaqa
