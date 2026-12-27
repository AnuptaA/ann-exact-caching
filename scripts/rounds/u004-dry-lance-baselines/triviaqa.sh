#!/bin/bash
# u004-dry-lance-baselines: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_$([ "${RECAL_S3_LABEL:-}" = triviaqa2 ] && echo triviaqa-ip-0.99:0.01 || echo triviaqa-ip-0.6:0.1)S=$([ "${RECAL_S3_LABEL:-}" = triviaqa2 ] && echo triviaqa-ip-0.99:0.01 || echo triviaqa-ip-0.6:0.1) LB_TAG=_dry LB_MAX_QUERIES=30000 LB_FLOOR=0.995 LB_MAX_BATCHES=1 LB_FORCE_TIMED=1
export RECAL_RUNS=/data/runs/dryu004-dry-lance-baselines RECAL_LOGS=/data/logs/dryu004-dry-lance-baselines RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dryu004-dry-lance-baselines
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u004-dry-lance-baselines triviaqa
