#!/bin/bash
# u178-throughput-anchor-tq06-medrag: triviaqa 0.6 hosted on medrag (inputs fetch, DiskANN-alone anchor of 10,000 requests, node check, recordings check)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
# the timed runs open the DiskANN index itself; fetch-inputs brings only its PQ files
IDX=simulations/approximate_hits/results/backends/index_study/aker_tqa/index
if [ ! -s "$IDX/ann_disk.index" ]; then
  need_gb=42
  avail_gb=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
  total_gb=$(df -BG --output=size /data | tail -1 | tr -dc 0-9)
  if [ $((avail_gb - need_gb)) -lt $((total_gb / 20)) ]; then
    echo "not enough free space on /data: ${avail_gb} GB free, ${need_gb} GB needed, 5% of ${total_gb} GB must stay free"; exit 1
  fi
  aws s3 cp "s3://${RECAL_BUCKET}/inputs/final/triviaqa/diskann/index_study/aker_tqa/index/ann_disk.index" "$IDX/ann_disk.index" --only-show-errors || exit 1
  aws s3 sync "s3://${RECAL_BUCKET}/inputs/final/triviaqa/diskann/index_study/aker_tqa/index" "$IDX" --exclude "ann_vectors.bin" --exclude "ann_mem.index.data" --only-show-errors || exit 1
fi
# the 5,000-sample folder from S3 holds only its sample file; link the rest of the index into it
"$PY" simulations/approximate_hits/make_tp_index_dirs.py --n 5000 "$IDX" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
exec "$PY" scripts/rounds/run.py u178-throughput-anchor-tq06-medrag triviaqa
