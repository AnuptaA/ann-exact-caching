#!/bin/bash
# p89b-dry-tqv6b: p92 to p97 (v6 untimed reruns) in dry mode on triviaqa (first cell, short streams); results under /data/runs/dry90
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry90 RECAL_LOGS=/data/logs/dry90 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry90
OUT=/data/runs/dry90/p89b-dry-tqv6b/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
ln -sfn /data/runs/p03-aker /data/runs/dry90/p03-aker
status=0
for r in p92-tsweep-v6 p93-vark-v6 p94-ablations-v6 p94b-oracle-v6 p95-sensitivity-v6 p96-drift-v6 p97-drift-extra-v6; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p89b-dry-tqv6b/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
