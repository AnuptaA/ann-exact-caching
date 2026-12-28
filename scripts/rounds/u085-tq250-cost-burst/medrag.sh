#!/bin/bash
# u085-tq250-cost-burst: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-medrag
O=s3://${RECAL_BUCKET}
if [ -n "$(aws s3 ls $O/runs/final/u085-tq250-cost-burst/ | head -1)" ] || [ -e /data/runs/final/u085-tq250-cost-burst ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
bash scripts/rounds/tq_update_inputs_w250.sh "burst" || exit 1
export RECAL_UPD_SCHEDULES=burst
export RECAL_UPD_VARIANTS=debt
export RECAL_UPD_SEEDS=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RECAL_UPD_MODES=
export RECAL_PAR=1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u085-tq250-cost-burst triviaqa
