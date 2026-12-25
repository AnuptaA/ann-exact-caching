#!/bin/bash
# p9zzc-tq-v6-sweeps-medrag: TriviaQA T sweep and K sweep on final-v6, hosted on the MedRAG instance, untimed; results in S3 under triviaqa-medrag
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
"$PY" scripts/rounds/run.py p08-k100prep "$DS" || exit 1
bad=0
for r in p92-tsweep-v6 p93-vark-v6; do
  "$PY" scripts/rounds/run.py "$r" "$DS" || bad=1
done
exit $bad
