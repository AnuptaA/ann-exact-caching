#!/bin/bash
# p92b-dry-v6arms: the untimed final-v6 rounds of SPACEV Zipf 0.6 (p94 to p96b, p99) in dry mode, one job per kind; results under /data/runs/dry92b
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry92b RECAL_LOGS=/data/logs/dry92b RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry92b
OUT=/data/runs/dry92b/p92b-dry-v6arms/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p94-v6-headline p95-v6-tsweep p95b-v6-vark p95c-v6-ablations p95d-v6-oracle p95e-v6-sensitivity p96-v6-newbudgets p96b-v6-drift-extra p99-v6-scaling; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p92b-dry-v6arms/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
