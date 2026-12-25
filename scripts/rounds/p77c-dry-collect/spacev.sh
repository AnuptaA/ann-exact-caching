#!/bin/bash
# p77c-dry-collect: p80b-collect-baselines in dry mode on spacev (the first cell); results under /data/runs/dry77c
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry77c RECAL_LOGS=/data/logs/dry77c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry77c
OUT=/data/runs/dry77c/p77c-dry-collect/$DS
mkdir -p "$OUT"
ROUNDS="p80b-collect-baselines"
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
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p77c-dry-collect/spacev" --only-show-errors
exit $bad
