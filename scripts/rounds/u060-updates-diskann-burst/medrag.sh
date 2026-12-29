#!/bin/bash
# u060-updates-diskann-burst: medrag (triviaqa)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-medrag
export RECAL_UPD_SCHEDULES=burst
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u060-updates-diskann-burst triviaqa
