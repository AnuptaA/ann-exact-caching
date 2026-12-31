#!/bin/bash
# u228c-v14-replay-ours-triviaqa2-b1: triviaqa2 (timed: the machine runs nothing else)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_OWN_LATENCY=1
export RECAL_S3_LABEL=triviaqa2
exec "$PY" scripts/rounds/run.py u228c-v14-replay-ours-triviaqa2-b1 triviaqa
