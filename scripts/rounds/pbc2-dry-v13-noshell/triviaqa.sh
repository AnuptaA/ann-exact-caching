#!/bin/bash
# pbc2-dry-v13-noshell: pbc2-v13-noshell-true in dry mode on triviaqa (first cell, short streams); results under /data/runs/drybc2
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybc2 RECAL_LOGS=/data/logs/drybc2 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybc2
OUT=/data/runs/drybc2/pbc2-dry-v13-noshell/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pbc2-v13-noshell-true; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pbc2-dry-v13-noshell/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
