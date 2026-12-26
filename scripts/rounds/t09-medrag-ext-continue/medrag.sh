#!/bin/bash
# t09-medrag-ext-continue: medrag (MedRAG 0.03% extended confirm, continued until a setting passes or the candidates run out)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t09-medrag-ext-continue medrag
