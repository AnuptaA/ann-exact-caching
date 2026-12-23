#!/bin/bash
# p01g-dry-p06c: p06c-tq-replay in dry mode on triviaqa (the only part of the triviaqa rounds not run elsewhere); results under /data/runs/dry22
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry22 RECAL_LOGS=/data/logs/dry22 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry22
OUT=/data/runs/dry22/p01g-dry-p06c/$DS
mkdir -p "$OUT"
mkdir -p /data/runs/dry22/p01e-latency
[ -e /data/runs/dry22/p01e-latency/triviaqa ] || ln -s /data/runs/final/p01e-latency/triviaqa /data/runs/dry22/p01e-latency/triviaqa
: > "$OUT/phases.tsv"
bad=0
for r in p06c-tq-replay; do
  t0=$(date +%s)
  timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  [ "$rc" -ne 0 ] && bad=1
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p01g-dry-p06c/triviaqa" --only-show-errors
exit $bad
