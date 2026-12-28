#!/bin/bash
# u064-updates-quiet-1thread: triviaqa (triviaqa)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-triviaqa
export RECAL_UPD_SCHEDULES=burst
export RECAL_UPD_VARIANTS=debt
export RECAL_UPD_SEEDS=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RECAL_UPD_MODES=
export RECAL_PAR=1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u064-updates-quiet-1thread triviaqa
