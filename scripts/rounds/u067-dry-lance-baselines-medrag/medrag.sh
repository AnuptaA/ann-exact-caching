#!/bin/bash
# u067-dry-lance-baselines-medrag: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_CELLS=medrag-ip-100k:0.001 LB_TAG=_dry LB_MAX_QUERIES=30000 LB_FLOOR=0.995 LB_MAX_BATCHES=1 LB_FORCE_TIMED=1
export RECAL_RUNS=/data/runs/dryu067-dry-lance-baselines-medrag RECAL_LOGS=/data/logs/dryu067-dry-lance-baselines-medrag RECAL_S3=s3://${RECAL_BUCKET}/runs/dryu067-dry-lance-baselines-medrag
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u067-dry-lance-baselines-medrag medrag
