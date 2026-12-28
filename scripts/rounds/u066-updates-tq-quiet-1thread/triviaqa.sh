#!/bin/bash
# u066-updates-tq-quiet-1thread: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-triviaqa
bash scripts/rounds/tq_update_inputs.sh || exit 1
aws s3 ls "s3://${RECAL_BUCKET}/ops/rounds/u065-dry-updates-tq-burst/triviaqa.DONE" > /dev/null || { echo "dry run u065-dry-updates-tq-burst has not passed"; exit 1; }
export RECAL_UPD_SCHEDULES=burst
export RECAL_UPD_VARIANTS=debt
export RECAL_UPD_SEEDS=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RECAL_UPD_MODES=
export RECAL_PAR=1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u066-updates-tq-quiet-1thread triviaqa
