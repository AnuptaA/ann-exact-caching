#!/bin/bash
# u112-dry-recal-state-spacev-scale: u113 in dry mode on spacev; results under /data/runs/dry112
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/check_recal_files_sim.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry112 RECAL_LOGS=/data/logs/dry112 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry112
export RECAL_SCALE_DISKANN=1 RECAL_SCALE_FULL=1 RECAL_SCALE_SIZES=30000000

OUT=/data/runs/dry112/u112-dry-recal-state-spacev-scale/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u113-recal-state-spacev-scale spacev > "$OUT/u113.log" 2>&1
rc=$?
printf "u113\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry112/u113-recal-state-spacev-scale "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u112-dry-recal-state-spacev-scale/spacev" --only-show-errors
exit $rc
