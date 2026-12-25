#!/bin/bash
# p9zz0-dry-medrag-v6-timed: p9zza-latency-v6 and p9zzb-replay-v6 in dry mode (first cell and budget, short streams); results under /data/runs/dry9zz0
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry9zz0 RECAL_LOGS=/data/logs/dry9zz0 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry9zz0
OUT=/data/runs/dry9zz0/p9zz0-dry-medrag-v6-timed/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
rc_all=0
for r in p9zza-latency-v6 p9zzb-replay-v6; do
  t0=$(date +%s)
  timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
  [ "$rc" -ne 0 ] && rc_all=$rc
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p9zz0-dry-medrag-v6-timed/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $rc_all
