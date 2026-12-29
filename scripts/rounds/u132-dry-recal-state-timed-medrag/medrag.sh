#!/bin/bash
# u132-dry-recal-state-timed-medrag: u133 in dry mode on medrag; results under /data/runs/dry132
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry132 RECAL_LOGS=/data/logs/dry132 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry132

OUT=/data/runs/dry132/u132-dry-recal-state-timed-medrag/medrag
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u133-recal-state-timed-medrag medrag > "$OUT/u133.log" 2>&1
rc=$?
printf "u133\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry132/u133-recal-state-timed-medrag "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u132-dry-recal-state-timed-medrag/medrag" --only-show-errors
exit $rc
