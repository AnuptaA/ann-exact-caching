#!/bin/bash
# t02d-dry-tq-qv-best-timed: t04-tq-qv-best-timed in dry mode on triviaqa (cell file and setting fetch; no timed step); results under /data/runs/dryt02d
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dryt02d RECAL_LOGS=/data/logs/dryt02d RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dryt02d

OUT=/data/runs/dryt02d/t02d-dry-tq-qv-best-timed/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in t04-tq-qv-best-timed; do
    t0=$(date +%s)
    timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/dryt02d/t04-tq-qv-best-timed "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/t02d-dry-tq-qv-best-timed/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
