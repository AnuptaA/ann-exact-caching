#!/bin/bash
# pbcd2-qvcache-retune: TriviaQA 0.99 at 0.3%, extended confirm only (published for triviaqa2, untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
export RECAL_AKER_TAG=_pbcc2
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbcd2-qvcache-retune triviaqa
