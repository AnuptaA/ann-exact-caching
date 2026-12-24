#!/bin/bash
# p74b-dry-lockout: p75-lockout-seeds in dry mode on triviaqa (one cell, one job per kind, short streams); results under /data/runs/dry74b
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry74b RECAL_LOGS=/data/logs/dry74b RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry74b
OUT=/data/runs/dry74b/p74b-dry-lockout/$DS
mkdir -p "$OUT"
r=p75-lockout-seeds
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p74b-dry-lockout/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $rc
