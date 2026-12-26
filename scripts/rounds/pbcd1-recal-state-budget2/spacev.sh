#!/bin/bash
# pbcd1-recal-state-budget2: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbcd1-recal-state-budget2 spacev
