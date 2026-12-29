#!/bin/bash
# u126-dry-recal-state-spacev-lance: u127 in dry mode on spacev; results under /data/runs/dry126
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry126 RECAL_LOGS=/data/logs/dry126 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry126

OUT=/data/runs/dry126/u126-dry-recal-state-spacev-lance/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u127-recal-state-spacev-lance spacev > "$OUT/u127.log" 2>&1
rc=$?
printf "u127\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry126/u127-recal-state-spacev-lance "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u126-dry-recal-state-spacev-lance/spacev" --only-show-errors
exit $rc
