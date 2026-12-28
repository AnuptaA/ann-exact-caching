#!/bin/bash
# Inputs of the TriviaQA update rounds at 250-deep labels. Usage: tq_update_inputs_w250.sh "<schedules>".
# Waits for the labels, then takes the label folders from S3 (checked against SHA256SUMS, never overwritten),
# then a check that the prep, PQ folder and tuned Aker settings are present.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PYC="${RECAL_PY:-.venv-core/bin/python}"
RES=simulations/approximate_hits/results
L=s3://${RECAL_BUCKET}/runs/final/triviaqa-upd250-labels
for s in ${1:-burst gradual}; do
    d=$RES/backends/triviaqa-upd250-$s
    [ -e "$d/answer.npy" ] && continue
    t_end=$(($(date +%s) + 32400))
    until aws s3 ls "$L/$s/SHA256SUMS" > /dev/null 2>&1; do
        [ "$(date +%s)" -gt "$t_end" ] && { echo "labels $s: not in S3 after 9 h"; exit 1; }
        sleep 120
    done
    sleep 60
    tmp=$d.part
    /bin/rm -rf "$tmp"
    mkdir -p "$tmp"
    aws s3 sync $L/$s "$tmp" --only-show-errors || { echo "labels $s: download failed"; exit 1; }
    (cd "$tmp" && sha256sum -c SHA256SUMS > /dev/null) || { echo "labels $s: checksum mismatch"; exit 1; }
    mv "$tmp" "$d" || exit 1
done
T=$RES/baselines/tuned
F=aker_triviaqa-ip-0.6_b0.01_T0.9_k10.json
if [ ! -e "$T/$F" ]; then
    mkdir -p "$T"
    aws s3 cp "s3://${RECAL_BUCKET}/runs/final/t02-copy-baseline-runs/triviaqa/baseline_runs_copy/files/baselines/tuned/$F" \
        "$T/$F" --only-show-errors || { echo "tuned Aker settings missing"; exit 1; }
fi
PQ=$(PYTHONPATH=scripts/rounds:. "$PYC" -c "import common; print(common.pq_dir('triviaqa-ip-0.6'))")
for p in "$RES/online/triviaqa-ip-0.6" "$RES/$PQ"; do
    [ -e "$p" ] || { echo "missing input: $p"; exit 1; }
done
df -h /data | tail -1
