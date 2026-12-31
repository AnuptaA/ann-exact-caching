#!/bin/bash
# u239-pin-scaling-898edb5-spacev: spacev (untimed, 4 at once; stored commit 898edb5 plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 898edb5a12c7315c024e1fd1b168e1943889648c || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-on-laion
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u239-pin-scaling-898edb5-spacev spacev
