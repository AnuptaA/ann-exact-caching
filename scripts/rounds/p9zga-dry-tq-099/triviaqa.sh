#!/bin/bash
# p9zga-dry-tq-099: p9zh, p9zi, p9zj and p9zk in dry mode for the Zipf 0.99 cell on the timed TriviaQA instance (p9zg-dry-tq-timed
# ran the first, Zipf 0.6, cell); timed steps run on an idle machine; results under /data/runs/dry109b
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry109b RECAL_LOGS=/data/logs/dry109b RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry109b
OUT=/data/runs/dry109b/p9zga-dry-tq-099/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for spec in p9zh-ef1-newbudgets-tq:0.03 p9zi-latency-v6-tq:0.01 p9zj-newbudgets-v6-tq:0.03 p62-aker-newbudgets:0.03; do
    r=${spec%%:*}
    t0=$(date +%s)
    RECAL_CELLS=triviaqa-ip-0.99:${spec##*:} timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    RECAL_CELLS=triviaqa-ip-0.99:${spec##*:} PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p9zga-dry-tq-099/${RECAL_S3_LABEL:-$DS}" --only-show-errors
exit $status
