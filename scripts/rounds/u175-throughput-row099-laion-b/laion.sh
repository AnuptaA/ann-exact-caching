#!/bin/bash
# u175-throughput-row099-laion-b: SPACEV 0.99 at 1% and 10% hosted on laion (ReCal, Aker, Proximity+, QVCache, node cache, DiskANN alone in one command)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-laion RECAL_OWN_LATENCY=1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
exec "$PY" scripts/rounds/run.py u175-throughput-row099-laion-b spacev
