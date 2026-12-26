#!/bin/bash
# s0b-dry-tq-qv-ext-timed: s1-tq-qv-ext-timed in dry mode on triviaqa (cell file and setting fetch; no timed step); results under /data/runs/drybs0b
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybs0b RECAL_LOGS=/data/logs/drybs0b RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybs0b
export RECAL_PEER_S3=s3://${RECAL_BUCKET}/runs/final
OUT=/data/runs/drybs0b/s0b-dry-tq-qv-ext-timed/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in s1-tq-qv-ext-timed; do
    t0=$(date +%s)
    timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybs0b/s1-tq-qv-ext-timed "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/s0b-dry-tq-qv-ext-timed/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
