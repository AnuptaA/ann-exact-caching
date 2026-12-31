#!/bin/bash
# u238-pin-scaling-9689449-spacev: spacev (untimed, 4 at once; stored commit 9689449 plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 9689449ddb98891b4007edb3b95473fec51526b1 || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-on-spacev
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u238-pin-scaling-9689449-spacev spacev
