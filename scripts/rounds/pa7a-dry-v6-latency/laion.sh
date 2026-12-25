#!/bin/bash
# pa7a-dry-v6-latency: pa7-v6-latency in dry mode on laion (first cell, short streams; measures its own base and node points); results under /data/runs/drypa7a
DS=laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drypa7a RECAL_LOGS=/data/logs/drypa7a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drypa7a
OUT=/data/runs/drypa7a/pa7a-dry-v6-latency/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pa7-v6-latency; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pa7a-dry-v6-latency/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
