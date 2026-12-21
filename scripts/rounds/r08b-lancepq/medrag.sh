#!/bin/bash
# r08b-lancepq: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py r08b-lancepq medrag
