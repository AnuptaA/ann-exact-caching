#!/bin/bash
# u207-v14-untimed-spacev: spacev (untimed, 4 at once)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_PAR=4
"$PY" scripts/rounds/run.py u207-v14-untimed-spacev spacev || exit 1
export RECAL_PAR=3
export RECAL_S3_LABEL=triviaqa-spacev
exec "$PY" scripts/rounds/run.py u207-v14-untimed-spacev triviaqa
