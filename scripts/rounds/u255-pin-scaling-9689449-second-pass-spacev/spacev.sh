#!/bin/bash
# u255-pin-scaling-9689449-second-pass-spacev: spacev (untimed, one job; stored commit 9689449 plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 9689449ddb98891b4007edb3b95473fec51526b1 || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-on-spacev
export RECAL_PAR=1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/run.py u255-pin-scaling-9689449-second-pass-spacev spacev
RC=$?
exit $RC
