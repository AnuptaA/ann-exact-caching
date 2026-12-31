#!/bin/bash
# u201b-speedcheck-v14-triviaqa2-retry: triviaqa2 (timed: the machine runs nothing else)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
exec "$PY" scripts/rounds/run.py u201b-speedcheck-v14-triviaqa2-retry triviaqa
