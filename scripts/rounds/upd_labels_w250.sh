#!/bin/bash
# TriviaQA update labels with 250-deep lists (the update runs use R 250 and ball cap 200). Same search list rule and
# schedules as the 120-deep labels; the 20-deep answers must equal the existing ones. Labels go to
# results/backends/triviaqa-upd250-<schedule> and to S3 with SHA256SUMS. Never overwrites existing labels.
# Usage: upd_labels_w250.sh <round name> <instance label>
ROUND=$1
LABEL=$2
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_ANN_PY:-.venv-ann/bin/python}"
RES=simulations/approximate_hits/results
PREP=$RES/online/triviaqa-ip-0.6
WORK=/data/work/updates/triviaqa
OUT=/data/runs/final/$ROUND/$LABEL
S3="s3://${RECAL_BUCKET}/runs/final/$ROUND/$LABEL"
LAB=s3://${RECAL_BUCKET}/runs/final/triviaqa-upd250-labels
FB=simulations/approximate_hits/fresh_backend.py
if [ -e "$OUT" ] || [ -n "$(aws s3 ls $S3/ | head -1)" ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
mkdir -p "$OUT" "$WORK"
: > "$OUT/phases.tsv"
df -h /data | tail -1 > "$OUT/disk.log"
free -g | head -2 >> "$OUT/disk.log"
export PYTHONPATH=.
phase() {
    name=$1
    shift
    t0=$(date +%s)
    "$@" > "$OUT/$name.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$name" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    aws s3 sync "$OUT" "$S3" --only-show-errors
    return $rc
}
if [ ! -e "$WORK/static/ann_disk.index" ]; then
    phase build "$PY" $FB build --prep "$PREP" --work "$WORK" --build-gb 90 || exit 1
fi
status=0
for sch in burst gradual; do
    lab=$RES/backends/triviaqa-upd250-$sch
    [ -e "$lab/answer.npy" ] && continue
    phase labels_$sch "$PY" $FB labels --prep "$PREP" --work "$WORK" --out "$lab" --schedule $sch --tune-from 800 \
        --deep-width 250 || { status=$?; break; }
    "$PY" - "$lab" "$RES/backends/triviaqa-upd-$sch" > "$OUT/answers_equal_$sch.txt" 2>&1 <<'PYEOF'
import sys
import numpy as np
a = np.load(sys.argv[1] + "/answer.npy")
b = np.load(sys.argv[2] + "/answer.npy")
d = np.load(sys.argv[1] + "/deep.npy")
print("answers equal", bool(a.shape == b.shape and (a == b).all()), "deep shape", d.shape)
PYEOF
    (cd "$lab" && sha256sum answer.npy deep.npy ids.npy labels.json > SHA256SUMS)
    aws s3 sync "$lab" "$LAB/$sch" --exclude SHA256SUMS --only-show-errors &&
        aws s3 cp "$lab/SHA256SUMS" "$LAB/$sch/SHA256SUMS" --only-show-errors
done
aws s3 sync "$OUT" "$S3" --only-show-errors
exit $status
