#!/bin/bash
# Full-stream scaling cache runs of SPACEV prefixes with DiskANN labels, untimed.
# Earlier tuning, state and Aker files of these sizes are moved aside (labels changed with the
# retune); prep is kept. ReCal tuning, then 4 cells x 3
# seeds on the full stream; Aker and Proximity+ tuning and final runs on the full
# stream. Earlier Aker tuning folders are moved aside, not deleted.
# Usage: scale_full.sh <round name> <instance label> "<sync rounds>" "<sizes>" [dry]
ROUND=$1
LABEL=$2
SYNC=$3
SIZES=$4
DRY=$5
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
RES=simulations/approximate_hits/results
export RECAL_SCALE_DISKANN=1 RECAL_SCALE_FULL=1 RECAL_SCALE_SIZES="$SIZES" RECAL_S3_LABEL="$LABEL"
if [ "$DRY" = dry ]; then
    export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry_$ROUND RECAL_LOGS=/data/logs/dry_$ROUND
    export RECAL_S3="s3://${RECAL_BUCKET}/runs/dry_$ROUND"
fi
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
        --include "aker_tune*/spacev-aker-*-n*/*/*.json" --only-show-errors 2>/dev/null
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
if [ -n "$RECAL_WAIT_RETUNE" ]; then
    W=s3://${RECAL_BUCKET}/runs/final/$RECAL_WAIT_RETUNE/results_copy/backends
    t_end=$(($(date +%s) + 14400))
    for n in $SIZES; do
        for f in spacev-aker-0.6-n$n/diskann.npz spacev-aker-0.99-n$n/diskann.npz spacev-aker-0.99-n$n/diskann_pool_tuned.json; do
            until aws s3 ls "$W/$f" > /dev/null 2>&1; do
                [ "$(date +%s)" -gt "$t_end" ] && { echo "$n: retune output not found" > "$OUT/STOP_wait.txt"; sync_out; exit 1; }
                sleep 60
            done
        done
    done
    sleep 120
fi
phase fetch_inputs bash -c "
    R=s3://${RECAL_BUCKET}/inputs/final/spacev
    aws s3 sync \$R/datasets/aker datasets/aker --exclude 'SHA256SUMS*' --only-show-errors &&
    aws s3 sync \$R/diskann/results/backends $RES/backends --only-show-errors &&
    aws s3 sync \$R/results/online $RES/online --only-show-errors &&
    for S in $SYNC; do case \$S in */*) P=\$S;; *) P=\$S/spacev;; esac; aws s3 sync s3://${RECAL_BUCKET}/runs/final/\$P/results_copy $RES --only-show-errors || exit 1; done" || exit 1
for n in $SIZES; do
    for z in 0.6 0.99; do
        grep -q '"tuning"' "$RES/backends/spacev-aker-$z-n$n/diskann.json" || { echo "$n $z: list not retuned" > "$OUT/STOP_list.txt"; sync_out; exit 1; }
    done
done
PYTHONPATH=. "$PY" scripts/rounds/stash_scale_files.py "$RES/_stash_before_$ROUND" ${RECAL_STASH_MODE:---all} > "$OUT/stash.log" 2>&1 || exit 1
status=0
for r in scale-cache-prep scale-cache-tune scale-full-runs scale-full-aker; do
    phase "$r" "$PY" scripts/rounds/run.py "$r" spacev || { status=$?; echo "$r failed" >> "$OUT/FAILED_PHASES"; }
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" spacev > "$OUT/$r.check.json" 2>&1
    [ "$r" = scale-cache-prep ] && [ "$status" -ne 0 ] && break
    [ "$r" = scale-cache-tune ] && [ "$status" -ne 0 ] && break
done
sync_out
exit $status
