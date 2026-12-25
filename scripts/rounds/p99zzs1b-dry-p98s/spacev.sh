#!/bin/bash
# p99zzs1b-dry-p98s: p99zzs2-v6-spacev-drift-replay in dry mode with 2 backend processes (the index opens are serialized and take about 7 min each: the node cache is built at every open); results under /data/runs/dry99zs1b
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry99zs1b RECAL_LOGS=/data/logs/dry99zs1b RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry99zs1b
export RECAL_JOB_TIMEOUT=5400 RECAL_STARTUP_TIMEOUT=1800 RECAL_REPLAY_PROCS=2
OUT=/data/runs/dry99zs1b/p99zzs1b-dry-p98s/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p99zzs2-v6-spacev-drift-replay; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
mkdir -p "$OUT/_logs"
cp -r /data/logs/dry99zs1b/. "$OUT/_logs/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p99zzs1b-dry-p98s/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
