#!/bin/bash
# p9zi-latency-v6-tq: ReCal timed arms of p01e-latency on final-v6, both Zipf, on the timed TriviaQA instance (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
# Zipf 0.99 first
RECAL_CELLS=triviaqa-ip-0.99:0.01,triviaqa-ip-0.99:0.1 "$PY" scripts/rounds/run.py p9zi-latency-v6-tq triviaqa || exit 1
RECAL_CELLS=triviaqa-ip-0.6:0.01,triviaqa-ip-0.6:0.1 exec "$PY" scripts/rounds/run.py p9zi-latency-v6-tq triviaqa
