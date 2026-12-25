#!/bin/bash
# p92d-dry-v6all: the final-v6 rounds of SPACEV Zipf 0.6 in dry mode, one job per kind: the R = 128 labels first, then the untimed arms (p94 to p96b, p99), then the timed rounds (p97s, p98s; p16c-aker-timed runs before p98s for its inputs); results under /data/runs/dry92d
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry92d RECAL_LOGS=/data/logs/dry92d RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry92d
OUT=/data/runs/dry92d/p92d-dry-v6all/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p93-spacev-r128-labels p94-v6-headline p95-v6-tsweep p95b-v6-vark p95c-v6-ablations p95d-v6-oracle p95e-v6-sensitivity p96-v6-newbudgets p96b-v6-drift-extra p99-v6-scaling p97s-v6-spacev-latency p16c-aker-timed p98s-v6-spacev-drift-replay; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p92d-dry-v6all/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
