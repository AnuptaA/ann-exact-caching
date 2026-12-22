#!/bin/bash
# p16a2-dry-fixes: the fixed rounds in dry mode on spacev (one cell, one job per kind, short streams); results under /data/runs/dry22
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry22 RECAL_LOGS=/data/logs/dry22 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry22
OUT=/data/runs/dry22/p16a2-dry-fixes/$DS
mkdir -p "$OUT"
ROUNDS="p01e-latency p03-aker p16c-aker-timed p04-qvcache p06b-replay p12-drift p13-lance p17-scale-prep10m p17a-scale-ours p18-scale-aker"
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
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p16a2-dry-fixes/spacev" --only-show-errors
exit $bad
