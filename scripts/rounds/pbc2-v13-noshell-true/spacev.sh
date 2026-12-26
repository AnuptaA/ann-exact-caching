#!/bin/bash
# pbc2-v13-noshell-true: spacev (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
PY="${RECAL_PY:-.venv-core/bin/python}"
exec "$PY" scripts/rounds/run.py pbc2-v13-noshell-true spacev
