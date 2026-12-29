#!/bin/bash
# u145-dry-recal-state-timed-spacev: u146 in dry mode on spacev; results under /data/runs/dry145
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry145 RECAL_LOGS=/data/logs/dry145 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry145

OUT=/data/runs/dry145/u145-dry-recal-state-timed-spacev/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u146-recal-state-timed-spacev spacev > "$OUT/u146.log" 2>&1
rc=$?
printf "u146\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry145/u146-recal-state-timed-spacev "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u145-dry-recal-state-timed-spacev/spacev" --only-show-errors
exit $rc
