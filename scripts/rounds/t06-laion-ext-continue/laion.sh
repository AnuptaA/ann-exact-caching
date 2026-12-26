#!/bin/bash
# t06-laion-ext-continue: laion (LAION 3% extended confirm, continued until a setting passes or 13:00 UTC on Dec 27)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t06-laion-ext-continue laion
