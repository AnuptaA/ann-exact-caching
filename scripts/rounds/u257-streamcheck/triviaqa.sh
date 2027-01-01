#!/bin/bash
# u257-streamcheck: triviaqa (read-only stream check; rebuilds in a new temporary folder, uploads one report)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
exec "$PY" scripts/rounds/u257-streamcheck/streamcheck.py triviaqa triviaqa-ip-0.6
