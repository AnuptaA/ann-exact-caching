#!/bin/bash
# t05d-dry-laion-r100c50: t07-v13-laion3pct-r100c50 in dry mode on laion (first cell of its list); results under /data/runs/drybt05d
DS=laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybt05d RECAL_LOGS=/data/logs/drybt05d RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybt05d
OUT=/data/runs/drybt05d/t05d-dry-laion-r100c50/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in t07-v13-laion3pct-r100c50; do
    t0=$(date +%s)
    timeout 5400 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
    t0=$(date +%s)
    RECAL_CELLS=rc-diffusiondb:0.03 timeout 5400 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.ext.log" 2>&1
    rc=$?
    printf "%s\text\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybt05d/t07-v13-laion3pct-r100c50 "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/t05d-dry-laion-r100c50/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
