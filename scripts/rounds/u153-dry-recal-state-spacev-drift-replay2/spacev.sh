#!/bin/bash
# u153-dry-recal-state-spacev-drift-replay2: u154 in dry mode on spacev; results under /data/runs/dry153
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry153 RECAL_LOGS=/data/logs/dry153 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry153

OUT=/data/runs/dry153/u153-dry-recal-state-spacev-drift-replay2/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u154-recal-state-spacev-drift-replay2 spacev > "$OUT/u154.log" 2>&1
rc=$?
printf "u154\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry153/u154-recal-state-spacev-drift-replay2 "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u153-dry-recal-state-spacev-drift-replay2/spacev" --only-show-errors
exit $rc
