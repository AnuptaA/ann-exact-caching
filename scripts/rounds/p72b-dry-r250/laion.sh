#!/bin/bash
# p72b-dry-r250: p73-r250-labels then p74-r250-runs in dry mode on laion (trimmed label build, short streams); results under /data/runs/dry72b
DS=laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry72b RECAL_LOGS=/data/logs/dry72b RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry72b
OUT=/data/runs/dry72b/p72b-dry-r250/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p73-r250-labels p74-r250-runs; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p72b-dry-r250/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
