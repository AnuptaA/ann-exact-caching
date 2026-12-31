#!/bin/bash
# u200b-speedcheck-v14-triviaqa-retry: triviaqa (timed: the machine runs nothing else)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
exec "$PY" scripts/rounds/run.py u200b-speedcheck-v14-triviaqa-retry triviaqa
