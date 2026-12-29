#!/bin/bash
# u101-dry-recal-state-medrag: u098 in dry mode on medrag (medrag); results under /data/runs/dry101
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry101 RECAL_LOGS=/data/logs/dry101 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry101

OUT=/data/runs/dry101/u101-dry-recal-state-medrag/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in u102-recal-state-medrag-t; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
for r in u102-recal-state-medrag-t; do cp -r /data/runs/dry101/$r "$OUT/" 2>/dev/null; done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u101-dry-recal-state-medrag/${RECAL_S3_LABEL:-medrag}" --only-show-errors
exit $status
