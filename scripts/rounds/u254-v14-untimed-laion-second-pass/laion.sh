#!/bin/bash
# u254-v14-untimed-laion-second-pass: laion (untimed, 4 at once)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_PAR=3
exec "$PY" scripts/rounds/run.py u254-v14-untimed-laion-second-pass laion
