#!/bin/bash
# pbcc2-qvcache-retune: laion (LAION 3%, 1%, 0.3%; timed steps run here)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
export RECAL_AKER_TAG=_pbcc2
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbcc2-qvcache-retune laion
