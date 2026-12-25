#!/bin/bash
# p9zgb-dry-tq-aker: p62-aker-newbudgets in dry mode for the Zipf 0.6 cell (p9zg-dry-tq-timed named p9zk, which is not a round);
# results under /data/runs/dry109c
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry109c RECAL_LOGS=/data/logs/dry109c RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry109c
export RECAL_CELLS=triviaqa-ip-0.6:0.03
OUT=/data/runs/dry109c/p9zgb-dry-tq-aker/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
r=p62-aker-newbudgets
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p9zgb-dry-tq-aker/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $rc
