#!/bin/bash
# u237-pin-scaling-6b275ca-spacev: spacev (untimed, 4 at once; stored commit 6b275ca plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 6b275ca72abd12a9edfa9c650a23c87a14309f5b || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-on-spacev
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u237-pin-scaling-6b275ca-spacev spacev
