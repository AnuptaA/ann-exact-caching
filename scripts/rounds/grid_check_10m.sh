#!/bin/bash
# Recall@10 of the headline 10M index on the headline request sample at lists 64..128, beams 16 and 32.
# Untimed, no cache run. Usage: grid_check_10m.sh <round name> <instance label>
ROUND=$1
LABEL=$2
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_ANN_PY:-.venv-ann/bin/python}"
RES=simulations/approximate_hits/results
OUT=/data/runs/final/$ROUND/$LABEL
S3="s3://${RECAL_BUCKET}/runs/final/$ROUND/$LABEL"
mkdir -p "$OUT"
R=s3://${RECAL_BUCKET}/inputs/final/spacev
aws s3 sync $R/diskann/results/backends/spacev10m $RES/backends/spacev10m --only-show-errors || exit 1
for z in 0.6 0.99; do
    aws s3 sync $R/results/online/spacev-aker-$z $RES/online/spacev-aker-$z --exclude "*" --include q.npy \
        --include top500.npy --include streams.npz --only-show-errors || exit 1
done
PYTHONPATH=. "$PY" simulations/approximate_hits/grid_check.py --index-dir $RES/backends/spacev10m/diskann \
    --preps $RES/online/spacev-aker-0.6 $RES/online/spacev-aker-0.99 --out "$OUT/grid_check.json" > "$OUT/grid_check.log" 2>&1
rc=$?
aws s3 sync "$OUT" "$S3" --only-show-errors
exit $rc
