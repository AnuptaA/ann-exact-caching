#!/bin/bash
# u117-dry-recal-state-spacev-updates: u118 in dry mode on laion; results under /data/runs/dry117
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
RES=simulations/approximate_hits/results
I=s3://${RECAL_BUCKET}/inputs/final/spacev
aws s3 sync $I/results/online/spacev-aker-0.6 $RES/online/spacev-aker-0.6 --only-show-errors || exit 1
aws s3 sync $I/diskann/results/backends/spacev10m $RES/backends/spacev10m --only-show-errors || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry117 RECAL_LOGS=/data/logs/dry117 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry117

OUT=/data/runs/dry117/u117-dry-recal-state-spacev-updates/laion
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u118-recal-state-spacev-updates spacev > "$OUT/u118.log" 2>&1
rc=$?
printf "u118\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry117/u118-recal-state-spacev-updates "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u117-dry-recal-state-spacev-updates/laion" --only-show-errors
exit $rc
