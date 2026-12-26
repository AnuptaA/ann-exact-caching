#!/bin/bash
# pbc9a-dry-qvcache-retune: pbc9b-qvcache-retune in dry mode on triviaqa (first cell of its list); results under /data/runs/drybc9z
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/drybc9z RECAL_LOGS=/data/logs/drybc9z RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/drybc9z
export RECAL_AKER_TAG=_pbc9b
if [ "${RECAL_S3_LABEL:-}" = "triviaqa2" ]; then export RECAL_CELLS=triviaqa-ip-0.99:0.01; fi
OUT=/data/runs/drybc9z/pbc9a-dry-qvcache-retune/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pbc9b-qvcache-retune; do
    t0=$(date +%s)
    timeout 10800 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
cp -r /data/runs/drybc9z/pbc9b-qvcache-retune "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pbc9a-dry-qvcache-retune/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
