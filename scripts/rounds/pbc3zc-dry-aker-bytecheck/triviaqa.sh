#!/bin/bash
# pbc3zc-dry-aker-bytecheck: pbc4-aker-bytecheck in dry mode on triviaqa (library check, then one run of each kind); results under /data/runs/drybc4c
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybc4c RECAL_LOGS=/data/logs/drybc4c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybc4c
OUT=/data/runs/drybc4c/pbc3zc-dry-aker-bytecheck/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pbc4-aker-bytecheck; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybc4c/pbc4-aker-bytecheck "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pbc3zc-dry-aker-bytecheck/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
