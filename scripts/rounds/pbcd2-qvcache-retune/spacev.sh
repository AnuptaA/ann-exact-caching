#!/bin/bash
# pbcd2-qvcache-retune: spacev (all eight cells; timed steps run here)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
export RECAL_AKER_TAG=_pbcc2
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbcd2-qvcache-retune spacev
