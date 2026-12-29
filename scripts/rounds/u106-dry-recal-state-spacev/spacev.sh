#!/bin/bash
# u106-dry-recal-state-spacev: u107 in dry mode on spacev; results under /data/runs/dry106
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry106 RECAL_LOGS=/data/logs/dry106 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry106

OUT=/data/runs/dry106/u106-dry-recal-state-spacev/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in u107-recal-state-spacev-tk; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
for r in u107-recal-state-spacev-tk; do cp -r /data/runs/dry106/$r "$OUT/" 2>/dev/null; done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u106-dry-recal-state-spacev/${RECAL_S3_LABEL:-spacev}" --only-show-errors
exit $status
