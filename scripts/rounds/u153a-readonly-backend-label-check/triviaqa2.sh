#!/bin/bash
# u153a-readonly-backend-label-check: triviaqa2 (timed, serial)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u153a-readonly-backend-label-check triviaqa2
