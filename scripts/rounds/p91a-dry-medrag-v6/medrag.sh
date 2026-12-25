#!/bin/bash
# p91a-dry-medrag-v6: the untimed MedRAG final-v6 rounds (p92 to p98) in dry mode (first cell, short streams); results under /data/runs/dry91a
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry91a RECAL_LOGS=/data/logs/dry91a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry91a
OUT=/data/runs/dry91a/p91a-dry-medrag-v6/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
rc_all=0
for r in p98za-headline-v6 p98zb-tsweep-v6 p98zc-vark-v6 p98zd-ablations-v6 p98ze-sensitivity-v6 p98zf-drift-v6 p98zg-drift-extra-v6; do
  t0=$(date +%s)
  timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
  [ "$rc" -ne 0 ] && rc_all=$rc
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p91a-dry-medrag-v6/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $rc_all
