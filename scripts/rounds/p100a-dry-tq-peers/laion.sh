#!/bin/bash
# p100a-dry-tq-peers: p64-qvcache-newbudgets in dry mode on laion (TriviaQA Zipf 0.6, 3%), untimed; results under /data/runs/dry100
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-laion RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry100 RECAL_LOGS=/data/logs/dry100 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry100
OUT=/data/runs/dry100/p100a-dry-tq-peers/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
r=p64-qvcache-newbudgets
t0=$(date +%s)
RECAL_CELLS=triviaqa-ip-0.6:0.03 timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
RECAL_CELLS=triviaqa-ip-0.6:0.03 PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p100a-dry-tq-peers/triviaqa-laion" --only-show-errors
exit $rc
