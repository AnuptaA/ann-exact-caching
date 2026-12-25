#!/bin/bash
# p9zl-dry-qv-tq2: p64-qvcache-newbudgets in dry mode on the second TriviaQA instance (Zipf 0.99, 3%), untimed; one hour limit; results under /data/runs/dry109c
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry109c RECAL_LOGS=/data/logs/dry109c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry109c
OUT=/data/runs/dry109c/p9zl-dry-qv-tq2/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
r=p64-qvcache-newbudgets
t0=$(date +%s)
RECAL_CELLS=triviaqa-ip-0.99:0.03 timeout 3600 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
RECAL_CELLS=triviaqa-ip-0.99:0.03 PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p9zl-dry-qv-tq2/triviaqa2" --only-show-errors
exit $rc
