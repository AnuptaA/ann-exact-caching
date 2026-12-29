#!/bin/bash
# u110-recal-state-laion-k: laion (TriviaQA K=100 on the laion instance)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_sim.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
RECAL_S3_LABEL=triviaqa-laion exec "$PY" scripts/rounds/run.py u110-recal-state-laion-k triviaqa
