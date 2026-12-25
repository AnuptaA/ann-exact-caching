#!/bin/bash
# p9zlc-tq-qv-triviaqa2: p64-qvcache-newbudgets, TriviaQA Zipf 0.99 at 3% and 0.3% on the second TriviaQA instance (untimed steps only); results in S3 under triviaqa2
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
RECAL_CELLS=triviaqa-ip-0.99:0.03,triviaqa-ip-0.99:0.003 "$PY" scripts/rounds/run.py p64-qvcache-newbudgets "$DS"
