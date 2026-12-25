#!/bin/bash
# p84a-dry-r1000ext: p85-r1000-ext-40k then p86-captune-deep-40k in dry mode on triviaqa (extends the dry labels of p82; trimmed
# requests, short streams); results under /data/runs/dry84e. Needs the -dry label folder of p82 (built by p77a-dry-r1000labels).
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry84e RECAL_LOGS=/data/logs/dry84e RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry84e
OUT=/data/runs/dry84e/p84a-dry-r1000ext/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p85-r1000-ext-40k p86-captune-deep-40k; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; break; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p84a-dry-r1000ext/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
