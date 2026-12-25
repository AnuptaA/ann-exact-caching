#!/bin/bash
# p9zh-ef1-newbudgets-tq: core_ef1 tuning at 0.3% and 3%, both Zipf, on the timed TriviaQA instance (untimed, CPU only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
# Zipf 0.99 first
RECAL_CELLS=triviaqa-ip-0.99:0.03,triviaqa-ip-0.99:0.003 "$PY" scripts/rounds/run.py p9zh-ef1-newbudgets-tq triviaqa || exit 1
RECAL_CELLS=triviaqa-ip-0.6:0.03,triviaqa-ip-0.6:0.003 exec "$PY" scripts/rounds/run.py p9zh-ef1-newbudgets-tq triviaqa
