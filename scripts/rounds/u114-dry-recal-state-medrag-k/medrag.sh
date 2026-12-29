#!/bin/bash
# u114-dry-recal-state-medrag-k: u115 in dry mode on medrag; results under /data/runs/dry114
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/check_recal_files_sim.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry114 RECAL_LOGS=/data/logs/dry114 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry114

OUT=/data/runs/dry114/u114-dry-recal-state-medrag-k/medrag
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u115-recal-state-medrag-k medrag > "$OUT/u115.log" 2>&1
rc=$?
printf "u115\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry114/u115-recal-state-medrag-k "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u114-dry-recal-state-medrag-k/medrag" --only-show-errors
exit $rc
