#!/bin/bash
# u084-tq250-gradual: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-triviaqa
O=s3://${RECAL_BUCKET}
if [ -n "$(aws s3 ls $O/runs/final/u084-tq250-gradual/ | head -1)" ] || [ -e /data/runs/final/u084-tq250-gradual ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
bash scripts/rounds/tq_update_inputs_w250.sh "gradual" || exit 1
export RECAL_UPD_SCHEDULES=gradual
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u084-tq250-gradual triviaqa
