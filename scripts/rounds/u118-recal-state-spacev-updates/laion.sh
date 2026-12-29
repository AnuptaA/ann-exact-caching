#!/bin/bash
# u118-recal-state-spacev-updates: laion (SPACEV Zipf 0.6 exact-backend updates on the laion instance)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
RES=simulations/approximate_hits/results
I=s3://${RECAL_BUCKET}/inputs/final/spacev
aws s3 sync $I/results/online/spacev-aker-0.6 $RES/online/spacev-aker-0.6 --only-show-errors || exit 1
aws s3 sync $I/diskann/results/backends/spacev10m $RES/backends/spacev10m --only-show-errors || exit 1
RECAL_S3_LABEL=spacev-on-laion exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u118-recal-state-spacev-updates spacev
