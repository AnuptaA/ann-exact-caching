#!/bin/bash
# d04-dry: every phase round in dry mode on medrag (one cell, one job per kind, short streams); results under /data/runs/dry4
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry4 RECAL_LOGS=/data/logs/dry4 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry4
OUT=/data/runs/dry4/d04-dry/$DS
mkdir -p "$OUT"
bash scripts/rounds/d04-dry/probe.sh > "$OUT/probe.txt" 2>&1
PYTHONPATH=. "$PY" scripts/rounds/d04-dry/answers_check.py > "$OUT/answers.txt" 2>&1
ROUNDS="f03a-k100prep f03-vark f07-aker f07-qvcache f05-updates f05-drift f01b-replay"
: > "$OUT/phases.tsv"
for r in $ROUNDS; do
  t0=$(date +%s)
  timeout 21600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/d04-dry/$DS" --only-show-errors
exit 0
