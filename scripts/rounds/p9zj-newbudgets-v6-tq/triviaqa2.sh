#!/bin/bash
# p9zj-newbudgets-v6-tq: latency at 0.3% and 3% on final-v6 (timed); Zipf 0.99 on the second TriviaQA instance, measures its own DiskANN alone and node cache
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1
RECAL_V6_MEASURE=1 RECAL_CELLS=triviaqa-ip-0.99:0.03,triviaqa-ip-0.99:0.003 exec "$PY" scripts/rounds/run.py p9zj-newbudgets-v6-tq triviaqa
