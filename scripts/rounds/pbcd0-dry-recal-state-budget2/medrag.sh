#!/bin/bash
# pbcd0-dry-recal-state-budget2: pbcd1-recal-state-budget2 in dry mode on medrag; results under /data/runs/drybcd0
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybcd0 RECAL_LOGS=/data/logs/drybcd0 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybcd0

OUT=/data/runs/drybcd0/pbcd0-dry-recal-state-budget2/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pbcd1-recal-state-budget2; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybcd0/pbcd1-recal-state-budget2 "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pbcd0-dry-recal-state-budget2/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
