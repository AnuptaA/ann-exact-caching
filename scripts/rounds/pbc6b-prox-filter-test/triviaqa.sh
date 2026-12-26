#!/bin/bash
# pbc6b-prox-filter-test: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbc6b-prox-filter-test triviaqa
