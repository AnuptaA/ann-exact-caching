#!/bin/bash
# p77a-dry-labelcheck: p77e-label-check in dry mode on spacev (the 1M prefix); results under /data/runs/dry77a
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry77a RECAL_LOGS=/data/logs/dry77a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry77a
OUT=/data/runs/dry77a/p77a-dry-labelcheck/$DS
mkdir -p "$OUT"
ROUNDS="p77e-label-check"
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
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p77a-dry-labelcheck/spacev" --only-show-errors
exit $bad
