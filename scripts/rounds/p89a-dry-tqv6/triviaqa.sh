#!/bin/bash
# p89a-dry-tqv6: p90-ef1-newbudgets-tq then p91-headline-v6 in dry mode on triviaqa (first cell, one job of each kind, short
# streams); results under /data/runs/dry89
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry89 RECAL_LOGS=/data/logs/dry89 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry89
OUT=/data/runs/dry89/p89a-dry-tqv6/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p90-ef1-newbudgets-tq p91-headline-v6; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p89a-dry-tqv6/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
