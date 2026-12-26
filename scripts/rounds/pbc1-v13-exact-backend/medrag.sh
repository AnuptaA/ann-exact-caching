#!/bin/bash
# pbc1-v13-exact-backend: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
PY="${RECAL_PY:-.venv-core/bin/python}"
exec "$PY" scripts/rounds/run.py pbc1-v13-exact-backend medrag
