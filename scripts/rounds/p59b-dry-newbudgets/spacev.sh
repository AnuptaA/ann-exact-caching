#!/bin/bash
# p59b-dry-newbudgets: p60 and p63 again in dry mode on spacev (p63 now measures its own DiskANN-alone base in a dry run); results under /data/runs/dry59b
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry59b RECAL_LOGS=/data/logs/dry59b RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry59b
OUT=/data/runs/dry59b/p59b-dry-newbudgets/$DS
mkdir -p "$OUT"
ROUNDS="p60-ef1-newbudgets p63-latency-newbudgets"
: > "$OUT/phases.tsv"
bad=0
for r in $ROUNDS; do
  t0=$(date +%s)
  timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  [ "$rc" -ne 0 ] && bad=1
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p59b-dry-newbudgets/$DS" --only-show-errors
exit $bad
