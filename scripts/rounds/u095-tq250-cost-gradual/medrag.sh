#!/bin/bash
# u095-tq250-cost-gradual: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-medrag
O=s3://${RECAL_BUCKET}
if [ -n "$(aws s3 ls $O/runs/final/u095-tq250-cost-gradual/ | head -1)" ] || [ -e /data/runs/final/u095-tq250-cost-gradual ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
aws s3 ls "$O/ops/rounds/u085-tq250-cost-burst/medrag.DONE" > /dev/null || { echo "u085 (the same code on this machine) has not passed"; exit 1; }
bash scripts/rounds/tq_update_inputs_w250.sh "gradual" || exit 1
export RECAL_UPD_SCHEDULES=gradual
export RECAL_UPD_VARIANTS=debt
export RECAL_UPD_SEEDS=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RECAL_UPD_MODES=
export RECAL_PAR=1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u095-tq250-cost-gradual triviaqa
