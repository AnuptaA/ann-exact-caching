#!/bin/bash
# p77a-dry-r1000labels: p82-r1000-labels then p83-captune-deep in dry mode on triviaqa (first cell, trimmed label build, short
# streams); results under /data/runs/dry77r. The label build reads the disk lightly (a few hundred requests, no replay).
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry77r RECAL_LOGS=/data/logs/dry77r RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry77r
OUT=/data/runs/dry77r/p77a-dry-r1000labels/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p82-r1000-labels p83-captune-deep; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p77a-dry-r1000labels/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
