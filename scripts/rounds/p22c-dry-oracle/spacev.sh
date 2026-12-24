#!/bin/bash
# p22c-dry-oracle: p10c-oracle in dry mode on spacev (one cell, one job, short stream); results under /data/runs/dry22c
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry22c RECAL_LOGS=/data/logs/dry22c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry22c
OUT=/data/runs/dry22c/p22c-dry-oracle/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
bad=0
r=p10c-oracle
t0=$(date +%s)
timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
[ "$rc" -ne 0 ] && bad=1
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p22c-dry-oracle/$DS" --only-show-errors
exit $bad
