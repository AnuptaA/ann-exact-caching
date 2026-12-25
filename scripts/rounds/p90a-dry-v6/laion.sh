#!/bin/bash
# p90a-dry-v6: p91 to p97 (the LAION final-v6 reruns) in dry mode on laion (first cell, short streams; p97 measures its own base and node points); results under /data/runs/dry90a
DS=laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry90a RECAL_LOGS=/data/logs/dry90a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry90a
OUT=/data/runs/dry90a/p90a-dry-v6/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pa1-v6-headline pa2-v6-ablations pa3-v6-tsweep pa4-v6-sensitivity pa5-v6-drift pa6-v6-drift-extra pa7-v6-latency; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p90a-dry-v6/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
