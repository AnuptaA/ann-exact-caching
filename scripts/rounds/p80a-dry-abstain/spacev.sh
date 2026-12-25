#!/bin/bash
# p80a-dry-abstain: p81-abstain-restart in dry mode on spacev (the 1M prefix, short streams); results under /data/runs/dry80a
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry80a RECAL_LOGS=/data/logs/dry80a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry80a
OUT=/data/runs/dry80a/p80a-dry-abstain/$DS
mkdir -p "$OUT"
ROUNDS="p81-abstain-restart"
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
"$PY" scripts/rounds/p80a-dry-abstain/check_restart.py "/data/runs/dry80a/p81-abstain-restart/$DS" > "$OUT/check.txt" 2>&1
[ $? -ne 0 ] && bad=1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p80a-dry-abstain/spacev" --only-show-errors
exit $bad
