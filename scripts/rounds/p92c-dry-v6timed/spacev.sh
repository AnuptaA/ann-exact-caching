#!/bin/bash
# p92c-dry-v6timed: the timed final-v6 rounds of SPACEV Zipf 0.6 (p97s, p98s) in dry mode; p16c-aker-timed runs first in dry mode for the drift replay's inputs; results under /data/runs/dry92c
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry92c RECAL_LOGS=/data/logs/dry92c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry92c
OUT=/data/runs/dry92c/p92c-dry-v6timed/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p97s-v6-spacev-latency p16c-aker-timed p98s-v6-spacev-drift-replay; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p92c-dry-v6timed/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
