#!/bin/bash
# p38-qv-reselect: the TriviaQA Zipf 0.99 cell at 1% on the LAION instance (its p29 cell folder), untimed
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_S3_LABEL=triviaqa-laion RECAL_STEPS=untimed RECAL_CELLS=triviaqa-ip-0.99:0.01
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p38-qv-reselect triviaqa
