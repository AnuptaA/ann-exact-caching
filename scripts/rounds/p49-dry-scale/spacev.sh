#!/bin/bash
# p49-dry-scale: the scaling rounds p50 and p51 in dry mode on spacev (one cell, one job per kind, short streams); results under /data/runs/dry49
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry49 RECAL_LOGS=/data/logs/dry49 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry49
OUT=/data/runs/dry49/p49-dry-scale/$DS
mkdir -p "$OUT"
ROUNDS="p50-scale-tune p51-scale-tuned"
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
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p49-dry-scale/spacev" --only-show-errors
exit $bad
