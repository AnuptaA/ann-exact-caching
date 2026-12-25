#!/bin/bash
# p87a-dry-noise: p88-noise-test in dry mode on spacev (the 1M prefix, short streams); results under /data/runs/dry87a
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry87a RECAL_LOGS=/data/logs/dry87a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry87a
OUT=/data/runs/dry87a/p87a-dry-noise/$DS
mkdir -p "$OUT"
ROUNDS="p88-noise-test"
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
"$PY" scripts/rounds/p87a-dry-noise/check_noise.py "/data/runs/dry87a/p88-noise-test/$DS" > "$OUT/check.txt" 2>&1
[ $? -ne 0 ] && bad=1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p87a-dry-noise/spacev" --only-show-errors
exit $bad
