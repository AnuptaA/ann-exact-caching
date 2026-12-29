#!/bin/bash
# u128-dry-recal-state-spacev-split: u129 in dry mode on spacev; results under /data/runs/dry128
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry128 RECAL_LOGS=/data/logs/dry128 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry128

OUT=/data/runs/dry128/u128-dry-recal-state-spacev-split/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u129-recal-state-spacev-split spacev > "$OUT/u129.log" 2>&1
rc=$?
printf "u129\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry128/u129-recal-state-spacev-split "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u128-dry-recal-state-spacev-split/spacev" --only-show-errors
exit $rc
