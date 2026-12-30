#!/bin/bash
# u172-throughput-anchor-tq06-medrag: triviaqa 0.6 hosted on medrag (inputs fetch, DiskANN-alone anchor of 10,000 requests, node check, recordings check)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
exec "$PY" scripts/rounds/run.py u172-throughput-anchor-tq06-medrag triviaqa
