#!/bin/bash
# Update gating for one dataset: DiskANN selftest, static base index without the inserted vectors, then the stream labels for
# both schedules (search list tuned on the initial database, recall@10 against the exact top-10 of the current database every
# 5,000 requests; exit 3 = a point below 0.93). Usage: gate.sh <family> <prep name> <s3 label>
FAMILY=$1
PREP_NAME=$2
LABEL=$3
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_ANN_PY:-.venv-ann/bin/python}"
RES=simulations/approximate_hits/results
PREP="$RES/online/$PREP_NAME"
WORK=/data/work/updates/$FAMILY
OUT=/data/runs/final/u001-update-gate/$LABEL
S3="s3://${RECAL_BUCKET}/runs/final/u001-update-gate/$LABEL"
FB=simulations/approximate_hits/fresh_backend.py
mkdir -p "$OUT" "$WORK"
: > "$OUT/phases.tsv"
sync_out() {
    aws s3 sync "$OUT" "$S3" --only-show-errors
    for s in burst gradual; do
        aws s3 sync "$RES/backends/$FAMILY-upd-$s" "$S3/labels-$s" --exclude "*" --include "labels.json" --only-show-errors
    done
    aws s3 cp "$WORK/build.json" "$S3/build.json" --only-show-errors 2>/dev/null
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
if [ "$FAMILY" = spacev ]; then
    phase fetch_inputs bash -c "
        R=s3://${RECAL_BUCKET}/inputs/final/spacev
        aws s3 sync \$R/datasets/aker datasets/aker --exclude 'SHA256SUMS*' --only-show-errors &&
        aws s3 sync \$R/diskann/results/backends $RES/backends --only-show-errors &&
        aws s3 sync \$R/results/online $RES/online --only-show-errors &&
        aws s3 sync \$R/lance/backends $RES/backends --only-show-errors" || exit 1
else
    phase fetch_inputs "$PY" scripts/rounds/peer.py fetch-inputs || exit 1
fi
export PYTHONPATH=.
phase selftest "$PY" $FB selftest || exit 1
phase build "$PY" $FB build --prep "$PREP" --work "$WORK" --build-gb 90 || exit 1
status=0
for s in burst gradual; do
    phase labels_$s "$PY" $FB labels --prep "$PREP" --work "$WORK" --out "$RES/backends/$FAMILY-upd-$s" --schedule $s
    rc=$?
    if [ "$rc" -ne 0 ]; then status=$rc; [ "$rc" -eq 3 ] && echo "STOP: recall@10 below 0.93 ($s)" > "$OUT/STOP.txt"; break; fi
done
sync_out
exit $status
