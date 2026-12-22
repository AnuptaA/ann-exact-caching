#!/bin/bash
# p26a-dry-tq-medrag: the TriviaQA rounds moved to the MedRAG instance, in dry mode (inputs fetch, p04 cells at 10%, p08-p20); results under /data/runs/dry22
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry22 RECAL_LOGS=/data/logs/dry22 RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry22
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
OUT=/data/runs/dry22/p26a-dry-tq-medrag/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
bad=0
{ t0=$(date +%s); timeout 7200 "$PY" scripts/rounds/peer.py fetch-inputs > "$OUT/fetch-inputs.log" 2>&1; rc=$?; [ "$rc" -ne 0 ] && bad=1; printf "fetch-inputs\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"; }
[ "$bad" -ne 0 ] && { aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/p26a-dry-tq-medrag/medrag" --only-show-errors; exit 1; }
for r in p04-qvcache p08-k100prep p09-vark p10-ablations p11-updates p20-sensitivity; do
  t0=$(date +%s)
  [ "$r" = p04-qvcache ] && export RECAL_CELLS=triviaqa-ip-0.6:0.1,triviaqa-ip-0.99:0.1 || unset RECAL_CELLS
  timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  [ "$rc" -ne 0 ] && bad=1
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p26a-dry-tq-medrag/medrag" --only-show-errors
exit $bad
