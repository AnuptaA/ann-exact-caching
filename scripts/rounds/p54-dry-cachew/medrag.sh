#!/bin/bash
# p54-dry-cachew: p55-cachew in dry mode on medrag (short replays of the real p01e-latency recording); results under /data/runs/dry54
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry54 RECAL_LOGS=/data/logs/dry54 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry54
OUT=/data/runs/dry54/p54-dry-cachew/$DS
mkdir -p "$OUT" /data/runs/dry54
[ -e /data/runs/dry54/p01e-latency ] || ln -s /data/runs/final/p01e-latency /data/runs/dry54/p01e-latency
: > "$OUT/phases.tsv"
bad=0
r=p55-cachew
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
[ "$rc" -ne 0 ] && bad=1
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p54-dry-cachew/$DS" --only-show-errors
exit $bad
