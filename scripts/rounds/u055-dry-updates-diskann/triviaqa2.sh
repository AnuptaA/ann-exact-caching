#!/bin/bash
# u055-dry-updates-diskann: triviaqa2 (triviaqa)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-triviaqa2
export RECAL_UPD_MAXQ=45000 RECAL_UPD_SCHEDULES=burst RECAL_UPD_SEEDS=0 RECAL_UPD_VARIANTS=debt,frozen
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u055-dry-updates-diskann triviaqa
