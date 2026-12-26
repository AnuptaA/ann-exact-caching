#!/bin/bash
# t09d-dry-spacev-drift-qv-new: t10-spacev-drift-qv-new in dry mode on spacev (drift QVCache run and anchored replay, short); results under /data/runs/dryt09d
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_AKER_TAG=_pbcc2 RECAL_DRY=1 RECAL_RUNS=/data/runs/dryt09d RECAL_LOGS=/data/logs/dryt09d RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dryt09d

OUT=/data/runs/dryt09d/t09d-dry-spacev-drift-qv-new/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in t10-spacev-drift-qv-new; do
    t0=$(date +%s)
    timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/dryt09d/t10-spacev-drift-qv-new "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/t09d-dry-spacev-drift-qv-new/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
