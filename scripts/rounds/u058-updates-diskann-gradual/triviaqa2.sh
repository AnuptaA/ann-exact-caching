#!/bin/bash
# u058-updates-diskann-gradual: triviaqa2 (triviaqa)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-triviaqa2
export RECAL_UPD_SCHEDULES=gradual
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u058-updates-diskann-gradual triviaqa
