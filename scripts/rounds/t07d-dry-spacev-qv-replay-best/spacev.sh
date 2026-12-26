#!/bin/bash
# t07d-dry-spacev-qv-replay-best: t08-spacev-qv-replay-best in dry mode on spacev (anchored replay of ReCal and QVCache, short stream); results under /data/runs/dryt07d
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_AKER_TAG=_pbcc2 RECAL_DRY=1 RECAL_RUNS=/data/runs/dryt07d RECAL_LOGS=/data/logs/dryt07d RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dryt07d

OUT=/data/runs/dryt07d/t07d-dry-spacev-qv-replay-best/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in t08-spacev-qv-replay-best; do
    t0=$(date +%s)
    timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/dryt07d/t08-spacev-qv-replay-best "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/t07d-dry-spacev-qv-replay-best/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
