#!/bin/bash
# u240-pin-updates-6fff2a6-triviaqa3: triviaqa3 (untimed, 4 at once; stored commit 6fff2a6 plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 6fff2a6bff2474575ac07cbb97c4c65d42c6b83d || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_PAR=4
export RECAL_S3_LABEL=triviaqa3
bash scripts/rounds/tq_update_inputs_w250.sh "burst" || exit 1
export RECAL_UPD_SCHEDULES=burst
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u240-pin-updates-6fff2a6-triviaqa3 triviaqa
