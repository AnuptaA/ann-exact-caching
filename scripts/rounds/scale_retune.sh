#!/bin/bash
# Search lists of the scaling sizes by the headline rule, answers searched again at the new list (deep lists kept).
# Runs where the disk indexes are. Untimed.
# Usage: scale_retune.sh <round name> <instance label> "<sizes>" "<search list grid>"
ROUND=$1
LABEL=$2
SIZES=$3
GRID=$4
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_ANN_PY:-.venv-ann/bin/python}"
PYC="${RECAL_PY:-.venv-core/bin/python}"
RES=simulations/approximate_hits/results
OUT=/data/runs/final/$ROUND/$LABEL
S3="s3://${RECAL_BUCKET}/runs/final/$ROUND/$LABEL"
mkdir -p "$OUT"
sync_out() {
    aws s3 sync "$OUT" "$S3" --only-show-errors
    aws s3 sync "$RES/backends" "$S3/results_copy/backends" --exclude "*" --include "spacev-aker-*-n*/diskann*.json" \
        --include "spacev-aker-*-n*/diskann.npz" --include "spacev-aker-*-n*/node_cache.json" --only-show-errors
}
status=0
for n in $SIZES; do
    for z in 0.6 0.99; do
        p=$RES/online/spacev-aker-$z-n$n
        if [ ! -e "$p/top500.npy" ]; then
            if [ "$n" -gt 10000000 ]; then
                echo "$n $z: no prep" >> "$OUT/FAILED_PHASES"
                status=1
                continue 2
            fi
            PYTHONPATH=. OMP_NUM_THREADS=16 "$PYC" simulations/approximate_hits/scale_prep.py spacev-aker-$z $n \
                > "$OUT/prep_${z}_$n.log" 2>&1 || { status=1; continue 2; }
        fi
    done
    t0=$(date +%s)
    PYTHONPATH=. "$PY" simulations/approximate_hits/scale_backend.py retune --n $n \
        --grid $GRID --index-dir "$RES/backends/spacev-n$n/diskann" > "$OUT/retune_$n.log" 2>&1
    rc=$?
    printf "%s\tretune\t%s\t%s\n" "$n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    [ $rc -ne 0 ] && status=$rc
    sync_out
done
sync_out
exit $status
