#!/bin/bash
# u248m-v14-untimed-batchdouble-medrag: medrag (untimed, 2 at once; memory sampler)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_PAR=2
"$PY" scripts/rounds/memsample.py u248m-v14-untimed-batchdouble-medrag 20 &
SAMPLER=$!
"$PY" scripts/rounds/run.py u248m-v14-untimed-batchdouble-medrag medrag
RC=$?
kill $SAMPLER 2>/dev/null
exit $RC
