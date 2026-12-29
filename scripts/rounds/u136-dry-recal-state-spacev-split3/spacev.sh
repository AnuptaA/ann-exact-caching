#!/bin/bash
# u136-dry-recal-state-spacev-split3: u137 in dry mode on spacev; results under /data/runs/dry136
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry136 RECAL_LOGS=/data/logs/dry136 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry136

OUT=/data/runs/dry136/u136-dry-recal-state-spacev-split3/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u137-recal-state-spacev-split3 spacev > "$OUT/u137.log" 2>&1
rc=$?
printf "u137\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry136/u137-recal-state-spacev-split3 "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u136-dry-recal-state-spacev-split3/spacev" --only-show-errors
exit $rc
