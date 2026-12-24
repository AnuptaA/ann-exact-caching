#!/bin/bash
# p64-qvcache-newbudgets: TriviaQA Zipf 0.6 at 3% on the LAION instance (untimed steps only); results in S3 under triviaqa-laion
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-laion RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
RECAL_CELLS=triviaqa-ip-0.6:0.03 exec "$PY" scripts/rounds/run.py p64-qvcache-newbudgets "$DS"
