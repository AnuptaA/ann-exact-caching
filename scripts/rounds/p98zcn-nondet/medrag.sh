#!/bin/bash
# p98zcn-nondet: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export PYTHONHASHSEED=0
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p98zcn-nondet medrag
