#!/bin/bash
# p16a-dry-fixes: the fixed rounds in dry mode on triviaqa2 (one cell, one job per kind, short streams); results under /data/runs/dry22
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry22 RECAL_LOGS=/data/logs/dry22 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry22
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
OUT=/data/runs/dry22/p16a-dry-fixes/$DS
mkdir -p "$OUT"
ROUNDS="p03-aker p04-qvcache p08-k100prep p09-vark p07-tsweep p10-ablations p11-updates p12-drift p20-sensitivity"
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
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p16a-dry-fixes/triviaqa2" --only-show-errors
exit $bad
