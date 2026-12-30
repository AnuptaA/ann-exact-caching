#!/bin/bash
# u174-throughput-anchor-row099-laion: SPACEV 0.99 hosted on laion (inputs sync, DiskANN-alone anchor of 10,000 requests, node check, recordings check)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-laion RECAL_OWN_LATENCY=1
need_gb=12
avail_gb=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
total_gb=$(df -BG --output=size /data | tail -1 | tr -dc 0-9)
if [ $((avail_gb - need_gb)) -lt $((total_gb / 20)) ]; then
  echo "not enough free space on /data: ${avail_gb} GB free, ${need_gb} GB needed, 5% of ${total_gb} GB must stay free"; exit 1
fi
SRC="s3://${RECAL_BUCKET}/inputs/final/spacev"
RES=simulations/approximate_hits/results
mkdir -p datasets/aker "$RES/backends" "$RES/latency_probe" "$RES/online"
aws s3 sync "$SRC/datasets/aker" datasets/aker --only-show-errors || exit 1
aws s3 sync "$SRC/diskann/results/backends" "$RES/backends" --only-show-errors || exit 1
aws s3 sync "$SRC/diskann/results/latency_probe" "$RES/latency_probe" --only-show-errors || exit 1
aws s3 sync "$SRC/results/online" "$RES/online" --only-show-errors || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
exec "$PY" scripts/rounds/run.py u174-throughput-anchor-row099-laion spacev
