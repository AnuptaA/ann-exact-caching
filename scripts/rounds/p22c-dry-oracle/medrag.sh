#!/bin/bash
# p22c-dry-oracle: p10c-oracle in dry mode on medrag and on TriviaQA hosted here (one cell, one job, short stream)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry22c RECAL_LOGS=/data/logs/dry22c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry22c
OUT=/data/runs/dry22c/p22c-dry-oracle/medrag
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
bad=0
r=p10c-oracle
for DS in medrag triviaqa; do
  if [ "$DS" = triviaqa ]; then
    export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
  fi
  t0=$(date +%s)
  timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.$DS.log" 2>&1
  rc=$?
  [ "$rc" -ne 0 ] && bad=1
  printf "%s.%s\t%s\t%s\n" "$r" "$DS" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.$DS.check.json" 2>&1
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p22c-dry-oracle/medrag" --only-show-errors
exit $bad
