#!/bin/bash
# p66c-dry-cutoffdiag: p67-cutoff-diag in dry mode on spacev (the 1M prefix, both arms, short streams); results under /data/runs/dry66c
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry66c RECAL_LOGS=/data/logs/dry66c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry66c
OUT=/data/runs/dry66c/p66c-dry-cutoffdiag/$DS
mkdir -p "$OUT"
ROUNDS="p67-cutoff-diag"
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
"$PY" scripts/rounds/p66c-dry-cutoffdiag/check_diag.py "/data/runs/dry66c/p67-cutoff-diag/$DS" > "$OUT/diag.txt" 2>&1
[ $? -ne 0 ] && bad=1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p66c-dry-cutoffdiag/spacev" --only-show-errors
exit $bad
