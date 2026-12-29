#!/bin/bash
# u121-dry-recal-state-triviaqa-scale: u122 in dry mode on spacev; results under /data/runs/dry121
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/check_recal_files_sim.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry121 RECAL_LOGS=/data/logs/dry121 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry121
export RECAL_SCALE_DISKANN=1 RECAL_SCALE_FULL=1 RECAL_SCALE_SIZES=1000000

OUT=/data/runs/dry121/u121-dry-recal-state-triviaqa-scale/triviaqa
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u122-recal-state-triviaqa-scale spacev > "$OUT/u122.log" 2>&1
rc=$?
printf "u122\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry121/u122-recal-state-triviaqa-scale "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u121-dry-recal-state-triviaqa-scale/triviaqa" --only-show-errors
exit $rc
