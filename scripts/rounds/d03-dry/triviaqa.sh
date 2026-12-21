#!/bin/bash
# d03-dry: every phase round in dry mode on triviaqa (one cell, one job per kind, short streams); results under /data/runs/dry3
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry3 RECAL_LOGS=/data/logs/dry3 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry3
OUT=/data/runs/dry3/d03-dry/$DS
mkdir -p "$OUT"
bash scripts/rounds/d03-dry/probe.sh > "$OUT/probe.txt" 2>&1
PYTHONPATH=. "$PY" scripts/rounds/d03-dry/answers_check.py > "$OUT/answers.txt" 2>&1
ROUNDS="f03a-k100prep f02-headline f03-tsweep f03-vark f04-ablations f06-lance f07-aker f07-qvcache f01-latency f01b-replay f05-updates f05-drift"
: > "$OUT/phases.tsv"
for r in $ROUNDS; do
  t0=$(date +%s)
  timeout 21600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/d03-dry/$DS" --only-show-errors
exit 0
