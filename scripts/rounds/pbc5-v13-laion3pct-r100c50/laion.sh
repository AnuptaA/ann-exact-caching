#!/bin/bash
# pbc5-v13-laion3pct-r100c50: laion (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbc5-v13-laion3pct-r100c50 laion
