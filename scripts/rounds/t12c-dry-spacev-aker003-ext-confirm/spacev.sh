#!/bin/bash
# t12c-dry-spacev-aker003-ext-confirm: t12b-spacev-aker003-ext-confirm with at most 2 new confirm runs and a floor of 0.87 (the timed step runs); results under /data/runs/dryt12c
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_AKER_TAG=_t12e RECAL_T12_MAX_NEW=2 RECAL_T12_TARGET=0.87 RECAL_RUNS=/data/runs/dryt12c RECAL_LOGS=/data/logs/dryt12c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dryt12c

OUT=/data/runs/dryt12c/t12c-dry-spacev-aker003-ext-confirm/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in t12b-spacev-aker003-ext-confirm; do
    t0=$(date +%s)
    timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/dryt12c/t12b-spacev-aker003-ext-confirm "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/t12c-dry-spacev-aker003-ext-confirm/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
