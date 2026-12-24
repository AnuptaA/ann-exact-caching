#!/bin/bash
# p69-dry-rcost: p70-rcost in dry mode on triviaqa (probe at 1 in 500 requests); results under /data/runs/dry69
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry69 RECAL_LOGS=/data/logs/dry69 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry69
OUT=/data/runs/dry69/p69-dry-rcost/$DS
mkdir -p "$OUT" /data/runs/dry69
[ -e /data/runs/dry69/p01e-latency ] || ln -s /data/runs/final/p01e-latency /data/runs/dry69/p01e-latency
: > "$OUT/phases.tsv"
bad=0
r=p70-rcost
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
[ "$rc" -ne 0 ] && bad=1
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p69-dry-rcost/$DS" --only-show-errors
exit $bad
