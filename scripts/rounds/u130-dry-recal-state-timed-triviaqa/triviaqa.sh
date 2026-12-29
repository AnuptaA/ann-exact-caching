#!/bin/bash
# u130-dry-recal-state-timed-triviaqa: u131 in dry mode on triviaqa; results under /data/runs/dry130
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry130 RECAL_LOGS=/data/logs/dry130 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry130

OUT=/data/runs/dry130/u130-dry-recal-state-timed-triviaqa/triviaqa
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u131-recal-state-timed-triviaqa triviaqa > "$OUT/u131.log" 2>&1
rc=$?
printf "u131\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry130/u131-recal-state-timed-triviaqa "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u130-dry-recal-state-timed-triviaqa/triviaqa" --only-show-errors
exit $rc
