#!/bin/bash
# p59a-dry-newbudgets: p60 to p65 in dry mode on triviaqa; p64 runs here under the label triviaqa2 so that p65's peer fetch finds it
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry59a RECAL_LOGS=/data/logs/dry59a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry59a
OUT=/data/runs/dry59a/p59a-dry-newbudgets/$DS
mkdir -p "$OUT"
ROUNDS="p60-ef1-newbudgets p61-headline-newbudgets p62-aker-newbudgets p63-latency-newbudgets p64-qvcache-newbudgets p65-tq-qv-timed"
: > "$OUT/phases.tsv"
bad=0
for r in $ROUNDS; do
  t0=$(date +%s)
  label=""
  [ "$r" = p64-qvcache-newbudgets ] && label=triviaqa2
  RECAL_S3_LABEL=$label timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  [ "$rc" -ne 0 ] && bad=1
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p59a-dry-newbudgets/$DS" --only-show-errors
exit $bad
