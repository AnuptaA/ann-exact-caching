#!/bin/bash
# p40a-dry-decomp: p40b-decomp-jd in dry mode on triviaqa (one cell, one job per kind, short streams); results under /data/runs/dry40a
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry40a RECAL_LOGS=/data/logs/dry40a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry40a
OUT=/data/runs/dry40a/p40a-dry-decomp/$DS
mkdir -p "$OUT"
r=p40b-decomp-jd
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p40a-dry-decomp/$DS" --only-show-errors
exit $rc
