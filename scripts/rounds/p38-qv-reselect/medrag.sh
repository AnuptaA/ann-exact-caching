#!/bin/bash
# p38-qv-reselect: the MedRAG cell at 0.1% (its p04 cell folder), untimed
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_STEPS=untimed
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p38-qv-reselect medrag
