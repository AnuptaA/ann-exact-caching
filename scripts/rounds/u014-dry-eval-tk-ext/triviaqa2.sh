#!/bin/bash
# u014-dry-eval-tk-ext: triviaqa2
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa2
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u014-dry-eval-tk-ext triviaqa
