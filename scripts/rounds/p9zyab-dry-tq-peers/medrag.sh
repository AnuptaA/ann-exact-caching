#!/bin/bash
# p9zyab-dry-tq-peers: p92 to p97 (v6 untimed reruns) and p64-qvcache-newbudgets (Zipf 0.99, 3%) in dry mode on the MedRAG instance
# (TriviaQA, first cell, short streams); results under /data/runs/dry102
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
"$PY" scripts/rounds/run.py p08-k100prep "$DS" || exit 1
"$PY" scripts/rounds/baseline_settings.py qv-cell triviaqa-ip-0.6 0.01 10 || exit 1
"$PY" scripts/rounds/peer.py fetch-qv triviaqa-ip-0.6 0.01 --wait-minutes 0 || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry102 RECAL_LOGS=/data/logs/dry102 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry102
RECAL_PEER_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final "$PY" scripts/rounds/peer.py fetch-aker-drift triviaqa-ip-0.6 0.01 shift || exit 1
OUT=/data/runs/dry102/p9zyab-dry-tq-peers/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in p92-tsweep-v6 p93-vark-v6 p94-ablations-v6 p94b-oracle-v6 p95-sensitivity-v6 p96-drift-v6 p97-drift-extra-v6 p64-qvcache-newbudgets; do
    t0=$(date +%s)
    if [ "$r" = p64-qvcache-newbudgets ]; then export RECAL_CELLS=triviaqa-ip-0.99:0.03; fi
    timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p9zyab-dry-tq-peers/triviaqa-medrag" --only-show-errors
exit $status
