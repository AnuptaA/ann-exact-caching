#!/bin/bash
# Scaling cache runs of SPACEV prefixes with DiskANN labels, untimed: prep, ReCal tuning, ReCal 4 cells x 3 seeds, Aker and
# Proximity+ tuning. Usage: scale_cache.sh <round name> <instance label> <sync round> "<sizes>" [dry]
ROUND=$1
LABEL=$2
SYNC=$3
SIZES=$4
DRY=$5
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
RES=simulations/approximate_hits/results
export RECAL_SCALE_DISKANN=1 RECAL_SCALE_SIZES="$SIZES" RECAL_S3_LABEL="$LABEL"
if [ "$DRY" = dry ]; then
    export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry_$ROUND RECAL_LOGS=/data/logs/dry_$ROUND
    export RECAL_S3="s3://${RECAL_BUCKET}/runs/dry_$ROUND"
fi
OUT=/data/runs/final/$ROUND/$LABEL
S3="s3://${RECAL_BUCKET}/runs/final/$ROUND/$LABEL"
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
sync_out() {
    aws s3 sync "$OUT" "$S3" --only-show-errors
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
phase fetch_inputs bash -c "
    R=s3://${RECAL_BUCKET}/inputs/final/spacev
    aws s3 sync \$R/datasets/aker datasets/aker --exclude 'SHA256SUMS*' --only-show-errors &&
    aws s3 sync \$R/diskann/results/backends $RES/backends --only-show-errors &&
    aws s3 sync \$R/results/online $RES/online --only-show-errors &&
    aws s3 sync s3://${RECAL_BUCKET}/runs/final/$SYNC/spacev/results_copy $RES --only-show-errors" || exit 1
PYTHONPATH=. "$PY" scripts/rounds/stash_scale_files.py "$RES/_stash_before_$ROUND" > "$OUT/stash.log" 2>&1 || exit 1
status=0
for r in scale-cache-prep scale-cache-tune scale-cache-runs scale-cache-aker; do
    phase "$r" "$PY" scripts/rounds/run.py "$r" spacev || { status=$?; echo "$r failed" >> "$OUT/FAILED_PHASES"; }
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" spacev > "$OUT/$r.check.json" 2>&1
    [ "$r" = scale-cache-prep ] && [ "$status" -ne 0 ] && break
    [ "$r" = scale-cache-tune ] && [ "$status" -ne 0 ] && break
done
sync_out
exit $status
