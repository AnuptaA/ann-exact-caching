#!/bin/bash
# u143-dry-recal-state-spacev-drift3: u144 in dry mode on spacev; results under /data/runs/dry143
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry143 RECAL_LOGS=/data/logs/dry143 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry143

OUT=/data/runs/dry143/u143-dry-recal-state-spacev-drift3/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u144-recal-state-spacev-drift3 spacev > "$OUT/u144.log" 2>&1
rc=$?
printf "u144\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry143/u144-recal-state-spacev-drift3 "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u143-dry-recal-state-spacev-drift3/spacev" --only-show-errors
exit $rc
