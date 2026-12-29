#!/bin/bash
# u038-scale-answers-10m: laion. DiskANN answers of the 10M point of the scaling study (same protocol as 1M and 3M: 500-deep lists at
# max(L, 500), tuned L per Zipf stream) on the headline 10M index. Untimed. Copies answers and node-cache files to S3.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_ANN_PY:-.venv-ann/bin/python}"
PYC="${RECAL_PY:-.venv-core/bin/python}"
RES=simulations/approximate_hits/results
OUT=/data/runs/final/u038-scale-answers-10m/laion
S3="s3://${RECAL_BUCKET}/runs/final/u038-scale-answers-10m/spacev/results_copy"
mkdir -p "$OUT"
R=s3://${RECAL_BUCKET}/inputs/final/spacev
aws s3 sync $R/datasets/aker datasets/aker --exclude 'SHA256SUMS*' --only-show-errors &&
aws s3 sync $R/diskann/results/backends $RES/backends --only-show-errors &&
aws s3 sync $R/results/online $RES/online --only-show-errors || exit 1
for z in 0.6 0.99; do
    PYTHONPATH=. OMP_NUM_THREADS=16 "$PYC" simulations/approximate_hits/scale_prep.py spacev-aker-$z 10000000 > "$OUT/prep_$z.log" 2>&1 || exit 1
done
t0=$(date +%s)
PYTHONPATH=. "$PY" simulations/approximate_hits/scale_backend.py answers --n 10000000 --index-dir "$RES/backends/spacev10m/diskann" > "$OUT/answers_10000000.log" 2>&1
rc=$?
printf "10000000\tanswers\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
for z in 0.6 0.99; do
    aws s3 sync "$RES/backends/spacev-aker-$z-n10000000" "$S3/backends/spacev-aker-$z-n10000000" --exclude "*" --include "diskann.npz" --include "diskann.json" --include "node_cache.json" --only-show-errors
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u038-scale-answers-10m/laion" --only-show-errors
exit $rc
