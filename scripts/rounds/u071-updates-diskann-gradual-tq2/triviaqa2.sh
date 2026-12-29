#!/bin/bash
# u071-updates-diskann-gradual-tq2: triviaqa2. Same runs as u058-updates-diskann-gradual, self-fetching; exits when u058 has started.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-triviaqa2
O=s3://${RECAL_BUCKET}
if [ -n "$(aws s3 ls $O/runs/final/u058-updates-diskann-gradual/ | head -1)" ] || \
    aws s3 ls $O/ops/rounds/u058-updates-diskann-gradual/triviaqa2.DONE > /dev/null 2>&1 || \
    aws s3 ls $O/ops/rounds/u058-updates-diskann-gradual/triviaqa2.FAILED > /dev/null 2>&1; then
    echo "u058 has started or finished; nothing to do"
    exit 1
fi
if [ -n "$(aws s3 ls $O/runs/final/u071-updates-diskann-gradual-tq2/ | head -1)" ] || [ -e /data/runs/final/u071-updates-diskann-gradual-tq2 ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
aws s3 ls $O/ops/rounds/u055-dry-updates-diskann/triviaqa2.DONE > /dev/null || { echo "dry run u055 has not passed"; exit 1; }
bash scripts/rounds/tq_update_inputs.sh || exit 1
export RECAL_UPD_SCHEDULES=gradual
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u071-updates-diskann-gradual-tq2 triviaqa
