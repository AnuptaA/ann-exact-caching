#!/bin/bash
# u102b-dry-recal-state-medrag-drift: u103 in dry mode on medrag (medrag); results under /data/runs/dry102b
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry102b RECAL_LOGS=/data/logs/dry102b RECAL_S3=s3://${RECAL_BUCKET}/runs/dry102b

OUT=/data/runs/dry102b/u102b-dry-recal-state-medrag-drift/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in u103-recal-state-medrag-drift; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
for r in u103-recal-state-medrag-drift; do cp -r /data/runs/dry102b/$r "$OUT/" 2>/dev/null; done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u102b-dry-recal-state-medrag-drift/${RECAL_S3_LABEL:-medrag}" --only-show-errors
exit $status
