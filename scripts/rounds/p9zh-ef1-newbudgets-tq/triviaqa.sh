#!/bin/bash
# p9zh-ef1-newbudgets-tq: core_ef1 tuning at 0.3% and 3% for Zipf 0.6 on the first TriviaQA instance (untimed, CPU only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
RECAL_CELLS=triviaqa-ip-0.6:0.03,triviaqa-ip-0.6:0.003 exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p9zh-ef1-newbudgets-tq triviaqa
