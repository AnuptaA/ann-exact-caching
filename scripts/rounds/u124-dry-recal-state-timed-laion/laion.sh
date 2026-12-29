#!/bin/bash
# u124-dry-recal-state-timed-laion: u125 in dry mode on laion; results under /data/runs/dry124
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_BASELINE_ARMS="${RECAL_BASELINE_ARMS:-${RECAL_RUNS:-/data/runs/final}/p06b-replay/laion/timed_arms.json}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry124 RECAL_LOGS=/data/logs/dry124 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry124

OUT=/data/runs/dry124/u124-dry-recal-state-timed-laion/laion
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u125-recal-state-timed-laion laion > "$OUT/u125.log" 2>&1
rc=$?
printf "u125\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry124/u125-recal-state-timed-laion "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u124-dry-recal-state-timed-laion/laion" --only-show-errors
exit $rc
