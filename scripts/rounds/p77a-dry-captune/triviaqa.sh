#!/bin/bash
# p77a-dry-captune: p78-captune in dry mode on triviaqa (first cell, short streams); results under /data/runs/dry77a
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry77a RECAL_LOGS=/data/logs/dry77a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry77a
OUT=/data/runs/dry77a/p77a-dry-captune/$DS
mkdir -p "$OUT"
r=p78-captune
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p77a-dry-captune/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $rc
