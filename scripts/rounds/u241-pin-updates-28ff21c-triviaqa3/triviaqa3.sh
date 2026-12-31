#!/bin/bash
# u241-pin-updates-28ff21c-triviaqa3: triviaqa3 (untimed, 4 at once; stored commit 28ff21c plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 28ff21c5eec6182ffb75ebfb62188c2b3b59e26b || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_PAR=4
export RECAL_S3_LABEL=triviaqa3
bash scripts/rounds/tq_update_inputs_w250.sh "gradual" || exit 1
export RECAL_UPD_SCHEDULES=gradual
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u241-pin-updates-28ff21c-triviaqa3 triviaqa
