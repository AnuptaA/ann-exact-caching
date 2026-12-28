#!/bin/bash
# u079-tq250-burst: triviaqa2
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-triviaqa2
O=s3://${RECAL_BUCKET}
if [ -n "$(aws s3 ls $O/runs/final/u079-tq250-burst/ | head -1)" ] || [ -e /data/runs/final/u079-tq250-burst ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
bash scripts/rounds/tq_update_inputs_w250.sh "burst" || exit 1
export RECAL_UPD_SCHEDULES=burst
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u079-tq250-burst triviaqa
