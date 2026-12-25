#!/bin/bash
# p9zzm7b-dry-v13-intruder: pb7zc2-v13-indexed in dry mode on the MedRAG instance (first cell, short streams); results under /data/runs/dryintr
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dryintr RECAL_LOGS=/data/logs/dryintr RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dryintr
OUT=/data/runs/dryintr/p9zzm7b-dry-v13-intruder/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
rc_all=0
for r in pb7zc2-v13-indexed; do
  t0=$(date +%s)
  timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
  [ "$rc" -ne 0 ] && rc_all=$rc
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p9zzm7b-dry-v13-intruder/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $rc_all
