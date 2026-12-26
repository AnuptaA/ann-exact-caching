#!/bin/bash
# pbc7a-dry-aker-budget-rerun: pbc7b-aker-budget-rerun in dry mode on triviaqa; results under /data/runs/drybc7z
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybc7z RECAL_LOGS=/data/logs/drybc7z RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybc7z
export RECAL_CHARGE_LIMIT=100
OUT=/data/runs/drybc7z/pbc7a-dry-aker-budget-rerun/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pbc7b-aker-budget-rerun; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybc7z/pbc7b-aker-budget-rerun "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pbc7a-dry-aker-budget-rerun/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
