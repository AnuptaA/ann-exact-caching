#!/bin/bash
# p9zi-latency-v6-tq: ReCal timed arms of p01e-latency on final-v6 (timed); Zipf 0.6 on the first TriviaQA instance
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
RECAL_CELLS=triviaqa-ip-0.6:0.01,triviaqa-ip-0.6:0.1 exec "$PY" scripts/rounds/run.py p9zi-latency-v6-tq triviaqa
