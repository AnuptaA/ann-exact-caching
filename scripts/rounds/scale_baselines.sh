#!/bin/bash
# Full-rule Aker and Proximity+ baselines of scaling cells (scale_baselines.py).
# Usage: scale_baselines.sh <round> <label> "<cell:budget ...>" ["<s3 sources: round/label ...>"]
# Sources: earlier scaling rounds whose aker_tune files are copied in when the machine does not hold them.
ROUND=$1
LABEL=$2
CELLS=$3
SOURCES=$4
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
RES=simulations/approximate_hits/results
export RECAL_REPO="$PWD" RECAL_PY="$PY" AKER_TUNE_OUT=$RES/baselines/aker_tune_diskann
OUT=/data/runs/final/$ROUND/$LABEL
S3="s3://${RECAL_BUCKET}/runs/final/$ROUND/$LABEL"
if [ -n "$(aws s3 ls "$S3/phases.tsv" 2>/dev/null)" ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
sync_out() {
    aws s3 sync "$OUT" "$S3" --only-show-errors
    aws s3 sync "$RES/baselines" "$S3/aker_tune" --exclude "*" --include "aker_tune*/spacev-aker-*-n*/*.json" \
        --include "aker_tune*/spacev-aker-*-n*/*/*.json" --include "aker_tune*/spacev-aker-*-n*/*/POOL_FRAC" \
        --include "aker_tune*/spacev-aker-*-n*/*/*/*.json" --only-show-errors 2>/dev/null
}
phase() {
    name=$1
    shift
    t0=$(date +%s)
    "$@" > "$OUT/$name.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$name" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    sync_out
    return $rc
}
for S in $SOURCES; do
    phase "fetch_$(echo "$S" | tr / _)" aws s3 sync "s3://${RECAL_BUCKET}/runs/final/$S/aker_tune" "$RES/baselines" \
        --only-show-errors || exit 1
done
for c in $CELLS; do
    cell=${c%%:*}
    b=${c##*:}
    for need in $AKER_TUNE_OUT/$cell/trace_b${b}_pre $AKER_TUNE_OUT/$cell/trace_b$b/POOL_FRAC; do
        [ -e "$need" ] || { echo "missing: $need" > "$OUT/STOP_input.txt"; sync_out; exit 1; }
    done
done
status=0
phase baselines "$PY" scripts/rounds/scale_baselines.py $CELLS || status=$?
sync_out
exit $status
