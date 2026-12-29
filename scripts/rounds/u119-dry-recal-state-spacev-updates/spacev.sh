#!/bin/bash
# u119-dry-recal-state-spacev-updates: u120 in dry mode on spacev; results under /data/runs/dry119
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry119 RECAL_LOGS=/data/logs/dry119 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry119

OUT=/data/runs/dry119/u119-dry-recal-state-spacev-updates/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u120-recal-state-spacev-updates spacev > "$OUT/u120.log" 2>&1
rc=$?
printf "u120\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry119/u120-recal-state-spacev-updates "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u119-dry-recal-state-spacev-updates/spacev" --only-show-errors
exit $rc
