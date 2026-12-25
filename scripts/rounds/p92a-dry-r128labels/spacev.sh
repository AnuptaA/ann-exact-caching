#!/bin/bash
# p92a-dry-r128labels: p93-spacev-r128-labels in dry mode on spacev (trimmed label build); results under /data/runs/dry92a
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry92a RECAL_LOGS=/data/logs/dry92a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry92a
OUT=/data/runs/dry92a/p92a-dry-r128labels/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p93-spacev-r128-labels; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p92a-dry-r128labels/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
