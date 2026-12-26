#!/bin/bash
# pbc8a-dry-recal-state-budget: pbc8b-recal-state-budget in dry mode on spacev; results under /data/runs/drybc8z
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybc8z RECAL_LOGS=/data/logs/drybc8z RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybc8z

OUT=/data/runs/drybc8z/pbc8a-dry-recal-state-budget/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pbc8b-recal-state-budget; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybc8z/pbc8b-recal-state-budget "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pbc8a-dry-recal-state-budget/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
