#!/bin/bash
# p98zcq-nondet-seq: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export PYTHONHASHSEED=0 CORE_SEQ_BUILD=1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p98zcq-nondet-seq medrag
