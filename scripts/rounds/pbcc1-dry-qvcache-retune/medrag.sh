#!/bin/bash
# pbcc1-dry-qvcache-retune: pbcc2-qvcache-retune in dry mode on medrag (first cell of its list); results under /data/runs/drybcc1
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybcc1 RECAL_LOGS=/data/logs/drybcc1 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybcc1
export RECAL_AKER_TAG=_pbcc2
OUT=/data/runs/drybcc1/pbcc1-dry-qvcache-retune/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pbcc2-qvcache-retune; do
    t0=$(date +%s)
    timeout 5400 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
    t0=$(date +%s)
    RECAL_CELLS=medrag-ip-100k:0.0003 timeout 5400 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.ext.log" 2>&1
    rc=$?
    printf "%s\text\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybcc1/pbcc2-qvcache-retune "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pbcc1-dry-qvcache-retune/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
