#!/bin/bash
# pba1-v13-captests: laion (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pba1-v13-captests laion
