#!/bin/bash
# pb7z-dry-v13-caps: pb8-v13-captests and pb9-v13-captune-40k in dry mode on triviaqa (first cell, short streams, dry R = 250 labels of p72b); results under /data/runs/dryb7z
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dryb7z RECAL_LOGS=/data/logs/dryb7z RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dryb7z
OUT=/data/runs/dryb7z/pb7z-dry-v13-caps/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in pb8-v13-captests pb9-v13-captune-40k; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/pb7z-dry-v13-caps/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
