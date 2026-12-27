#!/bin/bash
# u006-dry-eval-tk-ext: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u006-dry-eval-tk-ext triviaqa
