#!/bin/bash
# d06-dry: every phase round in dry mode on triviaqa (one cell, one job per kind, short streams); results under /data/runs/dry6
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry6 RECAL_LOGS=/data/logs/dry6 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry6
OUT=/data/runs/dry6/d06-dry/$DS
mkdir -p "$OUT"
bash scripts/rounds/d06-dry/probe.sh > "$OUT/probe.txt" 2>&1
PYTHONPATH=. "$PY" scripts/rounds/d06-dry/answers_check.py > "$OUT/answers.txt" 2>&1
ROUNDS="f07-aker f07-qvcache"
: > "$OUT/phases.tsv"
for r in $ROUNDS; do
  t0=$(date +%s)
  timeout 21600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/d06-dry/$DS" --only-show-errors
exit 0
