#!/bin/bash
# p27-tq-on-medrag: TriviaQA rounds hosted on the MedRAG instance, untimed steps only; results in S3 under triviaqa-medrag
# p04-qvcache runs only the two 10% cells (the 1% cells run on triviaqa2); then p08, p09, p10, p11, p20
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
bad=0
RECAL_CELLS=triviaqa-ip-0.6:0.1,triviaqa-ip-0.99:0.1 "$PY" scripts/rounds/run.py p04-qvcache "$DS" || bad=1
for r in p08-k100prep p09-vark p10-ablations p11-updates p20-sensitivity; do
  "$PY" scripts/rounds/run.py "$r" "$DS" || bad=1
done
exit $bad
