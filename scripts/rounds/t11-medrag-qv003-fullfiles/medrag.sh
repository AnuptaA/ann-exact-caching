#!/bin/bash
# t11-medrag-qv003-fullfiles: medrag (numbers of the full-stream QVCache run files, MedRAG 0.03%, read only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t11-medrag-qv003-fullfiles medrag
