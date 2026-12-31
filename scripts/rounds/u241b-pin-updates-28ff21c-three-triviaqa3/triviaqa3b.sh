#!/bin/bash
# u241b-pin-updates-28ff21c-three-triviaqa3: triviaqa3b (untimed, 3 job(s) at once; stored commit 28ff21c plus round files only; memory sampler)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 28ff21c5eec6182ffb75ebfb62188c2b3b59e26b || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_PAR=3
export RECAL_JOB_TIMEOUT=28800
export RECAL_S3_LABEL=triviaqa3
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/tq_update_inputs_w250.sh "gradual" || exit 1
export RECAL_UPD_SCHEDULES=gradual
"$PY" scripts/rounds/memsample.py u241b-pin-updates-28ff21c-three-triviaqa3 20 &
SAMPLER=$!
"$PY" scripts/rounds/run.py u241b-pin-updates-28ff21c-three-triviaqa3 triviaqa
RC=$?
kill $SAMPLER 2>/dev/null
exit $RC
