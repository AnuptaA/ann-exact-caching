#!/bin/bash
# u029-dry-lance-baselines-spacev: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_CELLS=spacev-aker-0.6:0.1 LB_TAG=_dry LB_MAX_QUERIES=30000 LB_FLOOR=0.995 LB_MAX_BATCHES=1 LB_FORCE_TIMED=1
export RECAL_RUNS=/data/runs/dryu029-dry-lance-baselines-spacev RECAL_LOGS=/data/logs/dryu029-dry-lance-baselines-spacev RECAL_S3=s3://${RECAL_BUCKET}/runs/dryu029-dry-lance-baselines-spacev
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u029-dry-lance-baselines-spacev spacev
