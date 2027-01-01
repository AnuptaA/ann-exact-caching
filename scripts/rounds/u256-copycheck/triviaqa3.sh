#!/bin/bash
# u256-copycheck: triviaqa3 (read-only comparison of the results area with S3; uploads only files S3 lacks)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
exec "$PY" scripts/rounds/u256-copycheck/copycheck.py triviaqa3
