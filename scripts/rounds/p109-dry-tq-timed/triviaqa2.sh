#!/bin/bash
# p109-dry-tq-timed: p90, p111, p112 and p113 in dry mode on triviaqa2 (first cell, short streams; timed steps run on an idle machine); results under /data/runs/dry109
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry109 RECAL_LOGS=/data/logs/dry109 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry109
OUT=/data/runs/dry109/p109-dry-tq-timed/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p90-ef1-newbudgets-tq p111-latency-v6-tq p112-newbudgets-v6-tq p113-aker-newbudgets-tq; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p109-dry-tq-timed/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
