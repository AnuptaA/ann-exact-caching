#!/bin/bash
# Update gating, A6 rule = mean recall@10 per 5,000-request block (recall_recheck.py, exact top-10 per request at that request).
# Builds the base index and the stream labels that are missing, then re-scores each schedule from the saved answers.
# exit 3 = a block mean below 0.93. Usage: gate2.sh <family> <prep name> <s3 label> <round name> "<schedules>"
FAMILY=$1
PREP_NAME=$2
LABEL=$3
ROUND=$4
SCHEDULES=${5:-"burst gradual"}
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_ANN_PY:-.venv-ann/bin/python}"
RES=simulations/approximate_hits/results
PREP="$RES/online/$PREP_NAME"
WORK=/data/work/updates/$FAMILY
OUT=/data/runs/final/$ROUND/$LABEL
S3="s3://${RECAL_BUCKET}/runs/final/$ROUND/$LABEL"
FB=simulations/approximate_hits/fresh_backend.py
mkdir -p "$OUT" "$WORK"
: > "$OUT/phases.tsv"
sync_out() {
    aws s3 sync "$OUT" "$S3" --only-show-errors
    for sch in burst gradual; do
        aws s3 sync "$RES/backends/$FAMILY-upd-$sch" "$S3/labels-$sch" --exclude "*" --include "labels.json" --only-show-errors 2>/dev/null
    done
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
export PYTHONPATH=.
if [ ! -e "$WORK/static/ann_disk.index" ]; then
    phase build "$PY" $FB build --prep "$PREP" --work "$WORK" --build-gb 90 || exit 1
fi
status=0
for sch in $SCHEDULES; do
    lab="$RES/backends/$FAMILY-upd-$sch"
    if [ ! -e "$lab/answer.npy" ]; then
        phase labels_$sch "$PY" $FB labels --prep "$PREP" --work "$WORK" --out "$lab" --schedule $sch ${RECAL_TUNE_FROM:+--tune-from $RECAL_TUNE_FROM} || { status=$?; break; }
    fi
    phase recheck_$sch "$PY" simulations/approximate_hits/recall_recheck.py --prep "$PREP" --labels "$lab" --schedule $sch --out "$OUT"
    rc=$?
    if [ "$rc" -ne 0 ]; then status=$rc; [ "$rc" -eq 3 ] && echo "STOP: a block mean of recall@10 is below 0.93 ($sch)" > "$OUT/STOP_$sch.txt"; fi
done
sync_out
exit $status
