#!/bin/bash
# p9zyc-tq-v6-ablations-medrag: TriviaQA ablations, oracle without the debt budget and sensitivity on final-v6, hosted on the MedRAG instance, untimed
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
bad=0
for r in p94-ablations-v6 p94b-oracle-v6 p95-sensitivity-v6; do
  "$PY" scripts/rounds/run.py "$r" "$DS" || bad=1
done
exit $bad
