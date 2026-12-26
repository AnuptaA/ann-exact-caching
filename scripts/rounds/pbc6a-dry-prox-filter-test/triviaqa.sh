#!/bin/bash
# pbc6a-dry-prox-filter-test: pbc6b-prox-filter-test in dry mode on triviaqa (library check, then one run of each kind); results under /data/runs/drybc6z
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybc6z RECAL_LOGS=/data/logs/drybc6z RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybc6z
OUT=/data/runs/drybc6z/pbc6a-dry-prox-filter-test/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pbc6b-prox-filter-test; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybc6z/pbc6b-prox-filter-test "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pbc6a-dry-prox-filter-test/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
