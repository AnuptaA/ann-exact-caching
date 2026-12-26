#!/bin/bash
# pbc9b-qvcache-retune: spacev (all eight cells; timed steps run here)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
export RECAL_AKER_TAG=_pbc9b
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbc9b-qvcache-retune spacev
