#!/bin/bash
# p59c-dry-qvupload: p64 and p66 in dry mode on spacev (one cell); results under /data/runs/dry59c
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry59c RECAL_LOGS=/data/logs/dry59c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry59c
OUT=/data/runs/dry59c/p59c-dry-qvupload/$DS
mkdir -p "$OUT"
ROUNDS="p64-qvcache-newbudgets p66-qvtimed-upload"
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
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p59c-dry-qvupload/$DS" --only-show-errors
exit $bad
