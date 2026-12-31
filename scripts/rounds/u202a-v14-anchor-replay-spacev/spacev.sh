#!/bin/bash
# u202a-v14-anchor-replay-spacev: spacev (timed: the machine runs nothing else)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_F01_ALLOW_SHORT=1
exec "$PY" scripts/rounds/run.py u202a-v14-anchor-replay-spacev spacev
