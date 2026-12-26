#!/bin/bash
# pbcc2-qvcache-retune: medrag (MedRAG 0.1% and 0.3% retuned; MedRAG 0.03% extended confirm, timed steps here)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
export RECAL_AKER_TAG=_pbcc2
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbcc2-qvcache-retune medrag
