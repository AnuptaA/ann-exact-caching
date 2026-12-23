#!/bin/bash
# p38-qv-reselect: the TriviaQA Zipf 0.6 cell at 1% on triviaqa2 (its p04 cell folder), untimed; runs after p04-qvcache
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_STEPS=untimed RECAL_CELLS=triviaqa-ip-0.6:0.01
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p38-qv-reselect triviaqa
