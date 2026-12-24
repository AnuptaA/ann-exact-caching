#!/bin/bash
# p10c-oracle: medrag, then TriviaQA hosted here (untimed, results under triviaqa-medrag as in p27)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bad=0
"$PY" scripts/rounds/run.py p10c-oracle medrag || bad=1
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
"$PY" scripts/rounds/run.py p10c-oracle triviaqa || bad=1
exit $bad
