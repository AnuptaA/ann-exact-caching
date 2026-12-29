#!/bin/bash
# u139-dry-recal-state-spacev-split4: u140 in dry mode on spacev; results under /data/runs/dry139
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry139 RECAL_LOGS=/data/logs/dry139 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry139

OUT=/data/runs/dry139/u139-dry-recal-state-spacev-split4/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u140-recal-state-spacev-split4 spacev > "$OUT/u140.log" 2>&1
rc=$?
printf "u140\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry139/u140-recal-state-spacev-split4 "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u139-dry-recal-state-spacev-split4/spacev" --only-show-errors
exit $rc
