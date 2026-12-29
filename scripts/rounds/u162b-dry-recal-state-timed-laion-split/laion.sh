#!/bin/bash
# u162b-dry-recal-state-timed-laion-split: u163 in dry mode again on the u162 tree (finished steps are skipped); results under /data/runs/dry162
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry162 RECAL_LOGS=/data/logs/dry162 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry162

OUT=/data/runs/dry162/u162b-dry-recal-state-timed-laion-split/laion
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u163-recal-state-timed-laion-split laion > "$OUT/u163.log" 2>&1
rc=$?
printf "u163\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry162/u163-recal-state-timed-laion-split "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u162b-dry-recal-state-timed-laion-split/laion" --only-show-errors
exit $rc
