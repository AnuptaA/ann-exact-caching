#!/bin/bash
# u237b-pin-scaling-9689449-par2-spacev: spacev (untimed, 2 at once; memory sampler; stored commit 9689449 plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 9689449ddb98891b4007edb3b95473fec51526b1 || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-on-spacev
export RECAL_PAR=2
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/memsample.py u237b-pin-scaling-9689449-par2-spacev 20 &
SAMPLER=$!
"$PY" scripts/rounds/run.py u237b-pin-scaling-9689449-par2-spacev spacev
RC=$?
kill $SAMPLER 2>/dev/null
exit $RC
